"""Regression tests for two failure modes of the long-poll read path.

1. A client that disconnects while ``GET /tokens?wait=N`` is still waiting
   must abort that read immediately, without advancing ``returned_seq`` for
   tokens the client will never receive.  Other readers and the generation
   loop of the same session carry on.

2. Deleting a session must wake reads that are still waiting and answer
   them 404 right away (not 200 after the long-poll timeout) — even if the
   same ``request_id`` has already been re-created.

The disconnect test uses a real uvicorn server in a thread because the
in-process ASGI transport never reports a mid-request disconnect.
"""

from __future__ import annotations

import asyncio
import functools
import http.client
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from httpx import ASGITransport, AsyncClient

from app.main import create_app
from app.settings import Settings

BASE = "/v1/generations"


def asynctest(fn):
    @functools.wraps(fn)
    def wrapper():
        asyncio.run(fn())

    return wrapper


def make_client(**overrides) -> tuple[AsyncClient, object]:
    kwargs = {"token_delay_ms": 0}
    kwargs.update(overrides)
    settings = Settings(**kwargs)
    app = create_app(settings)
    client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
    return client, app


async def wait_for_state(client: AsyncClient, rid: str, pred, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    while True:
        resp = await client.get(f"{BASE}/{rid}")
        assert resp.status_code == 200
        state = resp.json()
        if pred(state):
            return state
        assert time.monotonic() < deadline, f"timed out waiting; last state: {state}"
        await asyncio.sleep(0.01)


# ---- 1. client disconnect -------------------------------------------------


@asynctest
async def test_aborted_read_keeps_returned_seq_and_stream_healthy():
    """Cancelling a waiting read (what the endpoint does on disconnect) must
    not advance returned_seq, and must not disturb generation or other
    readers of the same session."""
    client, app = make_client(token_delay_ms=300)
    try:
        manager = app.state.manager
        session, _ = manager.create(
            request_id="abort1", prompt="cancel the wait", max_tokens=50, window=16
        )
        # Let two tokens generate, then read + ack so acked == returned == generated.
        deadline = time.monotonic() + 5
        while session.generated_seq < 2:
            assert time.monotonic() < deadline, "generator did not start"
            await asyncio.sleep(0.01)
        first = await session.read()
        await session.ack(first["end_seq"])
        frozen = session.returned_seq
        assert session.acked_seq == session.generated_seq == frozen

        # This read is still waiting for the next token when it is aborted.
        waiting = asyncio.create_task(session.read(wait=30))
        await asyncio.sleep(0.05)  # let it reach the wait (next token is ~300ms out)
        assert not waiting.done()
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert session.returned_seq == frozen, "aborted read advanced returned_seq"

        # Another reader on the same session is unaffected: it receives the
        # next tokens from the first unacked position, and only now does
        # returned_seq move.
        follow = await session.read(wait=5)
        assert follow["start_seq"] == frozen + 1
        assert follow["tokens"], "follow-up read must receive new tokens"
        assert session.returned_seq > frozen
        assert not session.done
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


class _UvicornThread(threading.Thread):
    """Run a real uvicorn server (own event loop) so client disconnects are
    delivered to the ASGI app exactly as in production."""

    def __init__(self, app, port: int) -> None:
        super().__init__(daemon=True)
        config = uvicorn.Config(
            app, host="127.0.0.1", port=port, log_level="error", access_log=False
        )
        self.server = uvicorn.Server(config)

    def run(self) -> None:
        self.server.run()

    def wait_started(self, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        while not self.server.started:
            assert time.monotonic() < deadline, "uvicorn did not start"
            time.sleep(0.02)

    def stop(self, timeout: float = 10.0) -> None:
        self.server.should_exit = True
        self.join(timeout=timeout)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_client_disconnect_during_long_poll_does_not_mark_tokens_returned():
    app = create_app(Settings(token_delay_ms=200))
    port = _free_port()
    server = _UvicornThread(app, port)
    server.start()
    try:
        server.wait_started()
        base = f"http://127.0.0.1:{port}"
        with httpx.Client(base_url=base, timeout=5) as client:
            resp = client.post(
                BASE,
                json={
                    "request_id": "disc1",
                    "prompt": "drop the connection",
                    "max_tokens": 100,
                },
            )
            assert resp.status_code == 201, resp.text
            # Generate a couple of tokens, then read + ack everything so the
            # next read has to long-poll for a fresh token.
            deadline = time.monotonic() + 5
            while True:
                state = client.get(f"{BASE}/disc1").json()
                if state["generated_seq"] >= 2:
                    break
                assert time.monotonic() < deadline, f"no tokens generated: {state}"
                time.sleep(0.02)
            read = client.get(f"{BASE}/disc1/tokens").json()
            g = read["end_seq"]
            assert g >= 2
            assert client.post(f"{BASE}/disc1/ack", json={"upto_seq": g}).status_code == 200

            # Long-poll, then kill the connection before the server answers.
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", f"{BASE}/disc1/tokens?wait=30")
            conn.close()  # client disconnects mid-long-poll

            time.sleep(0.7)  # several more tokens are generated meanwhile
            state = client.get(f"{BASE}/disc1").json()
            assert state["generated_seq"] > g, "generation must continue"
            assert state["returned_seq"] == g, (
                "tokens generated for the dead connection were marked returned"
            )

            # Those tokens are replayed to the next (connected) reader.
            replay = client.get(f"{BASE}/disc1/tokens", params={"wait": 2}).json()
            assert replay["start_seq"] == g + 1
            assert replay["tokens"], "undelivered tokens must be replayed"
    finally:
        server.stop()


# ---- 2. delete while a read is waiting ------------------------------------


@asynctest
async def test_delete_wakes_waiting_read_with_404_immediately():
    client, app = make_client(token_delay_ms=300)
    try:
        await client.post(
            BASE, json={"request_id": "del1", "prompt": "delete me", "max_tokens": 50}
        )
        await wait_for_state(client, "del1", lambda s: s["generated_seq"] >= 1)
        read = (await client.get(f"{BASE}/del1/tokens")).json()
        ack = await client.post(f"{BASE}/del1/ack", json={"upto_seq": read["end_seq"]})
        assert ack.status_code == 200
        # acked == generated now, so the next read long-polls for a fresh token.
        started = time.monotonic()
        pending = asyncio.create_task(
            client.get(f"{BASE}/del1/tokens", params={"wait": 30})
        )
        await asyncio.sleep(0.05)  # let the read reach its wait
        assert (await client.delete(f"{BASE}/del1")).status_code == 204
        resp = await pending
        elapsed = time.monotonic() - started
        assert resp.status_code == 404, resp.text
        assert elapsed < 5, (
            f"read must fail fast on delete, not after the 30s long-poll "
            f"(took {elapsed:.2f}s)"
        )
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_recreated_same_id_keeps_old_read_at_404():
    client, app = make_client(token_delay_ms=300)
    try:
        body = {
            "request_id": "del2",
            "prompt": "delete and rebuild",
            "max_tokens": 50,
        }
        assert (await client.post(BASE, json=body)).status_code == 201
        await wait_for_state(client, "del2", lambda s: s["generated_seq"] >= 1)
        read = (await client.get(f"{BASE}/del2/tokens")).json()
        await client.post(f"{BASE}/del2/ack", json={"upto_seq": read["end_seq"]})
        pending = asyncio.create_task(
            client.get(f"{BASE}/del2/tokens", params={"wait": 30})
        )
        await asyncio.sleep(0.05)  # let the read reach its wait
        assert (await client.delete(f"{BASE}/del2")).status_code == 204
        # Re-create the SAME request_id before observing the old read.
        assert (await client.post(BASE, json=body)).status_code == 201
        # The old read belonged to the deleted session: still 404.
        resp = await pending
        assert resp.status_code == 404, resp.text
        # The new session is independent and streams from seq 1.
        fresh = await client.get(f"{BASE}/del2/tokens", params={"wait": 5})
        assert fresh.status_code == 200
        assert fresh.json()["start_seq"] == 1
        assert fresh.json()["tokens"], "recreated session must generate anew"
    finally:
        await client.aclose()
        await app.state.manager.shutdown()
