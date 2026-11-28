#!/usr/bin/env python3
"""Stdlib-only demo of the disconnect/reconnect resume protocol.

Run the service first (docker compose up), then:

    python3 examples/reconnect_demo.py
"""

from __future__ import annotations

import json
import urllib.request

BASE = "http://localhost:8000"
RID = "demo-reconnect-1"


def call(method: str, path: str, payload: dict | None = None) -> tuple[int, dict]:
    req = urllib.request.Request(
        BASE + path,
        method=method,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def main() -> None:
    # 1. Create (idempotently) a session with a small unacked window.
    status, state = call(
        "POST",
        "/v1/generations",
        {
            "request_id": RID,
            "prompt": "the system keeps a journal",
            "max_tokens": 24,
            "max_unacked": 5,
        },
    )
    print(f"create -> {status} {state['status']} (window={state['max_unacked']})")

    received: list[str] = []
    while True:
        # 2. Read from the first unacknowledged token (long-poll 5s).
        _, chunk = call("GET", f"/v1/generations/{RID}/tokens?wait=5")
        for tok in chunk["tokens"]:
            received.append(tok["text"])
            print(f"  got seq={tok['seq']:>2} {tok['text']!r}")

        if chunk["tokens"]:
            # 3. Simulate a flaky client: confirm only part of the batch.
            confirm = chunk["end_seq"] if chunk["end_seq"] % 2 == 0 else chunk["start_seq"]
            status, ack = call(
                "POST", f"/v1/generations/{RID}/ack", {"upto_seq": confirm}
            )
            print(f"  ack upto={confirm} -> {status} acked={ack['acked_seq']} "
                  f"status={ack['status']} unacked={ack['unacked']}")
            # Anything not confirmed is returned again on the next read —
            # that is what makes reconnects safe.

        if chunk["done"]:
            break

    print("done:", " ".join(received))


if __name__ == "__main__":
    main()
