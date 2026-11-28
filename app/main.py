"""Resumable single-process inference service.

Protocol overview (see README.md for the full walkthrough):

  1. POST /v1/generations            create (idempotently) a generation session
  2. GET  /v1/generations/{id}/tokens   read tokens from the first unacked seq
  3. POST /v1/generations/{id}/ack      cumulatively confirm received tokens

A client that disconnects simply repeats step 2: the stream resumes from the
first unacknowledged token.  Acks beyond the returned range are rejected;
duplicate acks are harmless no-ops.  Each request pauses when its window of
unacknowledged tokens is full and resumes once acks free space, without
affecting other requests.
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request, Response, status

from .model import TinyMarkov
from .schemas import (
    AckRequest,
    AckResponse,
    CreateGenerationRequest,
    SessionState,
    TokensResponse,
)
from .session import AckOutOfRange, SessionClosed, SessionManager
from .settings import Settings

# De-facto status (nginx) for "client went away before we answered".
CLIENT_CLOSED_REQUEST = 499


async def _wait_for_disconnect(request: Request) -> None:
    """Block until the ASGI server reports the client disconnected.

    Consumes messages from the receive channel; safe here because the
    tokens endpoint never reads a request body.
    """
    try:
        while True:
            message = await request.receive()
            if message["type"] == "http.disconnect":
                return
    except Exception:
        # A broken receive channel means the client is effectively gone.
        return


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    manager = SessionManager(
        model=TinyMarkov(),
        token_delay=settings.token_delay_ms / 1000.0,
        default_window=settings.default_window,
        max_sessions=settings.max_sessions,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        await manager.shutdown()

    app = FastAPI(
        title="Resumable Token Inference",
        version="1.0.0",
        description=(
            "Single-process inference service with a built-in tiny model. "
            "Tokens are delivered in order from the first unacknowledged "
            "position; clients confirm cumulatively and may reconnect at any "
            "time without losing or duplicating progress."
        ),
        lifespan=lifespan,
    )
    app.state.manager = manager
    app.state.settings = settings

    def get_session(request_id: str):
        session = manager.get(request_id)
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"unknown request_id: {request_id}",
            )
        return session

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(
        "/v1/generations",
        response_model=SessionState,
        summary="Create (or re-attach to) a generation session",
    )
    async def create_generation(body: CreateGenerationRequest, response: Response):
        if body.max_tokens > settings.max_tokens_cap:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"max_tokens exceeds server cap of {settings.max_tokens_cap}",
            )
        if body.max_unacked is not None and body.max_unacked > settings.max_window:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"max_unacked exceeds server cap of {settings.max_window}",
            )
        request_id = body.request_id or uuid.uuid4().hex

        existing = manager.get(request_id)
        if existing is not None:
            if (
                existing.prompt != body.prompt
                or existing.max_tokens != body.max_tokens
                or (body.max_unacked is not None and existing.window != body.max_unacked)
            ):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="request_id already exists with different parameters",
                )
            response.status_code = status.HTTP_200_OK
            return existing.state()

        if manager.full:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="too many active sessions",
            )
        session, _ = manager.create(
            request_id=request_id,
            prompt=body.prompt,
            max_tokens=body.max_tokens,
            window=body.max_unacked,
        )
        response.status_code = status.HTTP_201_CREATED
        return session.state()

    @app.get(
        "/v1/generations/{request_id}",
        response_model=SessionState,
        summary="Inspect session progress",
    )
    async def get_generation(request_id: str):
        return get_session(request_id).state()

    @app.get(
        "/v1/generations/{request_id}/tokens",
        response_model=TokensResponse,
        summary="Read tokens from the first unacknowledged position",
        responses={
            CLIENT_CLOSED_REQUEST: {
                "description": "Client disconnected while the read was still "
                "waiting for tokens; the read was aborted without advancing "
                "returned_seq."
            },
        },
    )
    async def read_tokens(
        request: Request,
        request_id: str,
        wait: float = Query(
            default=0.0,
            ge=0.0,
            le=60.0,
            description="long-poll seconds to wait for at least one new token",
        ),
    ):
        session = get_session(request_id)
        read_task = asyncio.create_task(session.read(wait=wait))
        disconnect_task = asyncio.create_task(_wait_for_disconnect(request))
        try:
            done, _ = await asyncio.wait(
                {read_task, disconnect_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if read_task in done:
                # The read finished (or failed) before any disconnect.
                try:
                    return read_task.result()
                except SessionClosed as exc:
                    # The session was deleted while this read was waiting.
                    # 404 even if the same request_id has since been
                    # re-created: this read belonged to the old session.
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"unknown request_id: {request_id}",
                    ) from exc
            # The client disconnected while the read was still waiting for
            # tokens: abort it so returned_seq is not advanced for tokens
            # the client will never receive.  Generation and other readers
            # of this session are unaffected.
            read_task.cancel()
            try:
                await read_task
            except (asyncio.CancelledError, SessionClosed):
                # CancelledError: aborted while waiting, nothing was marked
                # returned.  SessionClosed: the session was deleted at the
                # same moment; the client is gone either way.
                pass
            return Response(status_code=CLIENT_CLOSED_REQUEST)
        finally:
            for task in (read_task, disconnect_task):
                if not task.done():
                    task.cancel()

    @app.post(
        "/v1/generations/{request_id}/ack",
        response_model=AckResponse,
        summary="Cumulatively acknowledge tokens up to a sequence number",
    )
    async def ack_tokens(request_id: str, body: AckRequest):
        session = get_session(request_id)
        try:
            return await session.ack(body.upto_seq)
        except AckOutOfRange as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "error": "ack_out_of_range",
                    "message": str(exc),
                    "upto_seq": exc.upto_seq,
                    "returned_seq": exc.returned_seq,
                    "acked_seq": session.acked_seq,
                },
            ) from exc

    @app.delete(
        "/v1/generations/{request_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        summary="Cancel a session and release its resources",
    )
    async def delete_generation(request_id: str):
        if not await manager.delete(request_id):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"unknown request_id: {request_id}",
            )

    return app


app = create_app()
