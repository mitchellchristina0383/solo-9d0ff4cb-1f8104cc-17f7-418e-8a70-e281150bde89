"""Request/response schemas for the resumable inference API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class CreateGenerationRequest(BaseModel):
    # Client-supplied idempotency key.  Reconnecting clients re-attach by
    # posting the same request_id again.  If omitted the server mints one.
    request_id: str | None = Field(default=None, min_length=1, max_length=128)
    prompt: str = Field(min_length=1, max_length=8192)
    max_tokens: int = Field(ge=1, description="generation limit for this request")
    max_unacked: int | None = Field(
        default=None,
        ge=1,
        description="per-request cap on unacknowledged tokens; server default if omitted",
    )


class TokenOut(BaseModel):
    seq: int
    text: str


class SessionState(BaseModel):
    request_id: str
    status: Literal["running", "paused", "completed"]
    prompt: str
    max_tokens: int
    max_unacked: int
    generated_seq: int = Field(description="highest token generated so far")
    returned_seq: int = Field(description="highest token ever sent to a client")
    acked_seq: int = Field(description="cumulative client confirmation position")
    unacked: int
    done: bool


class TokensResponse(BaseModel):
    request_id: str
    status: Literal["running", "paused", "completed"]
    done: bool
    start_seq: int = Field(description="first unacknowledged sequence number")
    end_seq: int = Field(description="highest sequence number in this response")
    tokens: list[TokenOut]


class AckRequest(BaseModel):
    upto_seq: int = Field(
        ge=0, description="cumulative ack: every token up to and including this seq"
    )


class AckResponse(BaseModel):
    request_id: str
    acked_seq: int
    status: Literal["running", "paused", "completed"]
    unacked: int
    done: bool
