"""End-to-end tests for the resumable inference protocol.

Runs the ASGI app in-process via httpx; no server or Docker required.
Each test is a sync wrapper around an async scenario so no pytest-asyncio
plugin is needed.
"""

from __future__ import annotations

import asyncio
import functools
import time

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
    settings = Settings(token_delay_ms=0, **overrides)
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


@asynctest
async def test_create_and_ordered_read():
    client, app = make_client()
    try:
        resp = await client.post(
            BASE, json={"request_id": "r1", "prompt": "hello world", "max_tokens": 6}
        )
        assert resp.status_code == 201, resp.text
        state = resp.json()
        assert state["status"] in ("running", "paused", "completed")
        assert state["acked_seq"] == 0 and state["generated_seq"] == 0

        # Long-poll read: tokens arrive in order starting at seq 1.
        resp = await client.get(f"{BASE}/r1/tokens", params={"wait": 2})
        assert resp.status_code == 200
        body = resp.json()
        assert body["start_seq"] == 1
        seqs = [t["seq"] for t in body["tokens"]]
        assert seqs == list(range(1, body["end_seq"] + 1))
        assert body["end_seq"] >= 1
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_reconnect_rereads_from_first_unacked():
    client, app = make_client()
    try:
        await client.post(
            BASE, json={"request_id": "r2", "prompt": "reconnect me", "max_tokens": 8}
        )
        first = (await client.get(f"{BASE}/r2/tokens", params={"wait": 2})).json()
        assert first["tokens"], "expected at least one token"

        # Simulate a reconnect: no ack sent, read again -> same tokens replayed.
        second = (await client.get(f"{BASE}/r2/tokens")).json()
        assert second["start_seq"] == 1
        assert second["tokens"][: len(first["tokens"])] == first["tokens"]

        # Ack 2, then "reconnect" again: stream resumes at seq 3.
        ack = await client.post(f"{BASE}/r2/ack", json={"upto_seq": 2})
        assert ack.status_code == 200
        assert ack.json()["acked_seq"] == 2
        third = (await client.get(f"{BASE}/r2/tokens", params={"wait": 2})).json()
        assert third["start_seq"] == 3
        assert [t["seq"] for t in third["tokens"]] == list(
            range(3, third["end_seq"] + 1)
        )
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_duplicate_and_stale_acks_are_noops():
    client, app = make_client()
    try:
        await client.post(
            BASE, json={"request_id": "r3", "prompt": "ack me", "max_tokens": 5}
        )
        await wait_for_state(client, "r3", lambda s: s["generated_seq"] >= 2)
        read = (await client.get(f"{BASE}/r3/tokens")).json()
        assert read["end_seq"] >= 2

        ack = (await client.post(f"{BASE}/r3/ack", json={"upto_seq": 2})).json()
        assert ack["acked_seq"] == 2
        # Duplicate ack: accepted, progress unchanged.
        again = await client.post(f"{BASE}/r3/ack", json={"upto_seq": 2})
        assert again.status_code == 200
        assert again.json()["acked_seq"] == 2
        # Stale ack (below current): accepted, progress unchanged.
        stale = await client.post(f"{BASE}/r3/ack", json={"upto_seq": 1})
        assert stale.status_code == 200
        assert stale.json()["acked_seq"] == 2
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_ack_beyond_returned_is_rejected():
    client, app = make_client()
    try:
        # Window 3: generation pauses at 3 unacked tokens, nothing read yet.
        await client.post(
            BASE,
            json={
                "request_id": "r4",
                "prompt": "out of range",
                "max_tokens": 10,
                "max_unacked": 3,
            },
        )
        await wait_for_state(client, "r4", lambda s: s["status"] == "paused")
        # Nothing has been returned to any client: even ack 1 must be rejected.
        resp = await client.post(f"{BASE}/r4/ack", json={"upto_seq": 1})
        assert resp.status_code == 409, resp.text
        detail = resp.json()["detail"]
        assert detail["error"] == "ack_out_of_range"
        assert detail["returned_seq"] == 0

        # Read 3 tokens, then ack one past what was returned -> still rejected.
        read = (await client.get(f"{BASE}/r4/tokens")).json()
        assert read["end_seq"] == 3
        resp = await client.post(f"{BASE}/r4/ack", json={"upto_seq": 4})
        assert resp.status_code == 409
        # Ack exactly the returned range -> accepted.
        resp = await client.post(f"{BASE}/r4/ack", json={"upto_seq": 3})
        assert resp.status_code == 200
        assert resp.json()["acked_seq"] == 3
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_window_pauses_only_that_request_and_ack_resumes():
    client, app = make_client()
    try:
        await client.post(
            BASE,
            json={
                "request_id": "paused-one",
                "prompt": "tiny window",
                "max_tokens": 12,
                "max_unacked": 3,
            },
        )
        await client.post(
            BASE,
            json={"request_id": "free-one", "prompt": "wide window", "max_tokens": 9},
        )

        # The windowed request stalls with exactly `window` unacked tokens.
        paused = await wait_for_state(
            client, "paused-one", lambda s: s["status"] == "paused"
        )
        assert paused["generated_seq"] == 3
        assert paused["unacked"] == 3
        await asyncio.sleep(0.1)
        still = (await client.get(f"{BASE}/paused-one")).json()
        assert still["generated_seq"] == 3, "paused request must not advance"

        # The other request runs to completion meanwhile.
        done = await wait_for_state(client, "free-one", lambda s: s["done"])
        assert done["generated_seq"] == 9

        # Ack frees window space -> the paused request resumes from where
        # it stopped (window 3 refills, so it pauses again at 5).
        await client.get(f"{BASE}/paused-one/tokens")  # mark 3 tokens returned
        ack = await client.post(f"{BASE}/paused-one/ack", json={"upto_seq": 2})
        assert ack.status_code == 200
        resumed = await wait_for_state(
            client, "paused-one", lambda s: s["generated_seq"] > 3
        )
        # Drain: keep reading + confirming until the request completes.
        while True:
            chunk = (
                await client.get(f"{BASE}/paused-one/tokens", params={"wait": 2})
            ).json()
            if chunk["tokens"]:
                resp = await client.post(
                    f"{BASE}/paused-one/ack", json={"upto_seq": chunk["end_seq"]}
                )
                assert resp.status_code == 200
            if chunk["done"]:
                break
        final = (await client.get(f"{BASE}/paused-one")).json()
        assert final["generated_seq"] == 12
        assert final["status"] == "completed"
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_full_stream_contiguous_until_done():
    client, app = make_client()
    try:
        await client.post(
            BASE,
            json={
                "request_id": "r6",
                "prompt": "stream everything",
                "max_tokens": 10,
                "max_unacked": 4,
            },
        )
        seen: list[dict] = []
        while True:
            chunk = (await client.get(f"{BASE}/r6/tokens", params={"wait": 2})).json()
            seen.extend(chunk["tokens"])
            if chunk["tokens"]:
                ack = await client.post(
                    f"{BASE}/r6/ack", json={"upto_seq": chunk["end_seq"]}
                )
                assert ack.status_code == 200
            if chunk["done"]:
                break
        assert [t["seq"] for t in seen] == list(range(1, 11))
        # Final state: everything generated, returned and acked.
        state = (await client.get(f"{BASE}/r6")).json()
        assert state["status"] == "completed"
        assert state["generated_seq"] == state["returned_seq"] == state["acked_seq"] == 10
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_idempotent_create_and_param_conflict():
    client, app = make_client()
    try:
        resp = await client.post(
            BASE, json={"request_id": "r7", "prompt": "same", "max_tokens": 5}
        )
        assert resp.status_code == 201
        # Re-attach with identical params -> 200, same session, progress kept.
        resp = await client.post(
            BASE, json={"request_id": "r7", "prompt": "same", "max_tokens": 5}
        )
        assert resp.status_code == 200
        # Same id, different params -> conflict.
        resp = await client.post(
            BASE, json={"request_id": "r7", "prompt": "different", "max_tokens": 5}
        )
        assert resp.status_code == 409
        resp = await client.post(
            BASE, json={"request_id": "r7", "prompt": "same", "max_tokens": 6}
        )
        assert resp.status_code == 409
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_validation_and_unknown_ids():
    client, app = make_client(max_tokens_cap=64, max_window=32)
    try:
        assert (await client.get(f"{BASE}/nope")).status_code == 404
        assert (await client.get(f"{BASE}/nope/tokens")).status_code == 404
        assert (
            await client.post(f"{BASE}/nope/ack", json={"upto_seq": 1})
        ).status_code == 404
        # Over the server caps -> 422.
        resp = await client.post(
            BASE, json={"prompt": "x", "max_tokens": 65}
        )
        assert resp.status_code == 422
        resp = await client.post(
            BASE, json={"prompt": "x", "max_tokens": 5, "max_unacked": 33}
        )
        assert resp.status_code == 422
        # Negative ack -> 422.
        await client.post(BASE, json={"request_id": "r8", "prompt": "x", "max_tokens": 2})
        resp = await client.post(f"{BASE}/r8/ack", json={"upto_seq": -1})
        assert resp.status_code == 422
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_delete_cancels_session():
    client, app = make_client()
    try:
        await client.post(
            BASE, json={"request_id": "r9", "prompt": "cancel me", "max_tokens": 50}
        )
        assert (await client.delete(f"{BASE}/r9")).status_code == 204
        assert (await client.get(f"{BASE}/r9")).status_code == 404
        assert (await client.delete(f"{BASE}/r9")).status_code == 404
    finally:
        await client.aclose()
        await app.state.manager.shutdown()
