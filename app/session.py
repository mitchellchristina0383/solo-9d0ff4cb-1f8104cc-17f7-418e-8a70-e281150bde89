"""Generation session: ordered token buffer + cumulative-ack sliding window.

State machine per session:

    running  --(unacked == window)-->  paused  --(ack frees space)-->  running
    running  --(generated == max_tokens)-->  completed

Sequence numbers are 1-based.  For each session we track:

    generated_seq  highest token produced by the model (== len(buffer))
    returned_seq   highest token ever included in a read response
    acked_seq      cumulative position confirmed by the client

Invariants:  acked_seq <= returned_seq <= generated_seq <= max_tokens
             generated_seq - acked_seq <= window   (enforced by pausing)
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from .model import TinyMarkov


class AckOutOfRange(Exception):
    """Client tried to acknowledge beyond what has been returned."""

    def __init__(self, upto_seq: int, returned_seq: int) -> None:
        self.upto_seq = upto_seq
        self.returned_seq = returned_seq
        super().__init__(
            f"cannot ack up to {upto_seq}: only {returned_seq} tokens returned so far"
        )


class SessionClosed(Exception):
    """The session was deleted while a read was still waiting for tokens.

    Raised on the Session *object*, not the request_id: a client that
    re-creates the same request_id gets a fresh Session, and reads still
    pending on the old object keep failing with SessionClosed.
    """

    def __init__(self, request_id: str) -> None:
        self.request_id = request_id
        super().__init__(f"session {request_id!r} was deleted")


class Session:
    def __init__(
        self,
        request_id: str,
        prompt: str,
        max_tokens: int,
        window: int,
        token_delay: float,
        model: TinyMarkov,
    ) -> None:
        self.request_id = request_id
        self.prompt = prompt
        self.max_tokens = max_tokens
        self.window = window
        self.created_at = time.time()
        self._tokens: list[str] = []  # seq = index + 1
        self._acked = 0
        self._returned = 0
        self._done = False
        self._closed = False
        self._token_delay = token_delay
        self._stream = model.stream(prompt)
        self._cond = asyncio.Condition()
        self._task = asyncio.create_task(self._generate(), name=f"gen:{request_id}")

    # ---- derived state -------------------------------------------------

    @property
    def generated_seq(self) -> int:
        return len(self._tokens)

    @property
    def returned_seq(self) -> int:
        return self._returned

    @property
    def acked_seq(self) -> int:
        return self._acked

    @property
    def unacked(self) -> int:
        return self.generated_seq - self._acked

    @property
    def done(self) -> bool:
        return self._done

    @property
    def status(self) -> str:
        if self._done:
            return "completed"
        if self.unacked >= self.window:
            return "paused"
        return "running"

    def state(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "status": self.status,
            "prompt": self.prompt,
            "max_tokens": self.max_tokens,
            "max_unacked": self.window,
            "generated_seq": self.generated_seq,
            "returned_seq": self.returned_seq,
            "acked_seq": self.acked_seq,
            "unacked": self.unacked,
            "done": self.done,
        }

    # ---- generation loop ------------------------------------------------

    async def _generate(self) -> None:
        try:
            while self.generated_seq < self.max_tokens:
                async with self._cond:
                    # Pause this request while its window is full; other
                    # sessions have their own tasks and keep progressing.
                    await self._cond.wait_for(lambda: self.unacked < self.window)
                    self._tokens.append(self._stream.next_token())
                    self._cond.notify_all()
                if self._token_delay:
                    await asyncio.sleep(self._token_delay)
                else:
                    await asyncio.sleep(0)  # stay a fair asyncio citizen
            async with self._cond:
                self._done = True
                self._cond.notify_all()
        except asyncio.CancelledError:
            raise

    # ---- client operations ----------------------------------------------

    async def read(self, wait: float = 0.0) -> dict[str, Any]:
        """Return tokens from the first unacknowledged position.

        With wait > 0, long-poll until at least one unacknowledged token is
        available (or generation finished), up to `wait` seconds.

        Raises SessionClosed if the session is deleted before or during the
        wait.  Cancelling this coroutine while it is waiting (e.g. because
        the client disconnected) is safe: `returned_seq` is only advanced
        after the wait, with no await points in between, so an aborted read
        never marks undelivered tokens as returned.
        """
        async with self._cond:
            if self._closed:
                raise SessionClosed(self.request_id)
            if wait > 0 and self.generated_seq == self._acked and not self._done:
                try:
                    await asyncio.wait_for(
                        self._cond.wait_for(
                            lambda: self.generated_seq > self._acked
                            or self._done
                            or self._closed
                        ),
                        timeout=wait,
                    )
                except TimeoutError:
                    pass
            if self._closed:
                raise SessionClosed(self.request_id)
            start = self._acked + 1
            end = self.generated_seq
            if end > self._returned:
                self._returned = end
            tokens = [
                {"seq": seq, "text": self._tokens[seq - 1]}
                for seq in range(start, end + 1)
            ]
            return {
                "request_id": self.request_id,
                "status": self.status,
                "done": self._done,
                "start_seq": start,
                "end_seq": end,
                "tokens": tokens,
            }

    async def ack(self, upto_seq: int) -> dict[str, Any]:
        """Cumulatively acknowledge all tokens up to `upto_seq`.

        Duplicate or stale acks are accepted as no-ops; acks beyond the
        returned range are rejected with AckOutOfRange.
        """
        async with self._cond:
            if upto_seq > self._returned:
                raise AckOutOfRange(upto_seq, self._returned)
            if upto_seq > self._acked:
                self._acked = upto_seq
                self._cond.notify_all()  # wake the generator if it was paused
            return {
                "request_id": self.request_id,
                "acked_seq": self._acked,
                "status": self.status,
                "unacked": self.unacked,
                "done": self._done,
            }

    async def close(self) -> None:
        # Wake pending readers first so they fail fast with SessionClosed
        # (the endpoint maps that to 404) instead of lingering until their
        # long-poll timeout.  This Session object is never reused — a client
        # that re-creates the same request_id gets a fresh Session.
        async with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass


class SessionManager:
    def __init__(self, model: TinyMarkov, token_delay: float, default_window: int, max_sessions: int) -> None:
        self._model = model
        self._token_delay = token_delay
        self._default_window = default_window
        self._max_sessions = max_sessions
        self._sessions: dict[str, Session] = {}

    def __len__(self) -> int:
        return len(self._sessions)

    def get(self, request_id: str) -> Session | None:
        return self._sessions.get(request_id)

    def create(
        self, request_id: str, prompt: str, max_tokens: int, window: int | None
    ) -> tuple[Session, bool]:
        """Idempotent create: same request_id + same params returns the
        existing session so a reconnecting client can re-attach."""
        existing = self._sessions.get(request_id)
        if existing is not None:
            return existing, False
        session = Session(
            request_id=request_id,
            prompt=prompt,
            max_tokens=max_tokens,
            window=window or self._default_window,
            token_delay=self._token_delay,
            model=self._model,
        )
        self._sessions[request_id] = session
        return session, True

    @property
    def full(self) -> bool:
        return len(self._sessions) >= self._max_sessions

    async def delete(self, request_id: str) -> bool:
        session = self._sessions.pop(request_id, None)
        if session is None:
            return False
        await session.close()
        return True

    async def shutdown(self) -> None:
        sessions = list(self._sessions.values())
        self._sessions.clear()
        for session in sessions:
            await session.close()
