"""Explicit, retryable OTLP/HTTP export to the local collector."""

from __future__ import annotations

import json
import os
import stat
from http.client import HTTPConnection, HTTPException

from .otlp import records
from .spool import MAX_BATCH, private_dir, required_env


def _payload(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError("Only regular private OTLP files can be forwarded.")
    with os.fdopen(
        os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
    ) as stream:
        info = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
        ):
            raise ValueError("Only regular private OTLP files can be forwarded.")
        data = stream.read(MAX_BATCH + 1)
    if not data or len(data) > MAX_BATCH:
        raise ValueError("OTLP batch must be nonempty and at most 8 MiB.")
    try:
        obj = json.loads(data)
        count = sum(1 for _ in records(obj))
        if set(obj) not in ({"resourceSpans"}, {"resourceLogs"}):
            raise ValueError
    except (ValueError, RecursionError):
        raise ValueError(
            "Expected an OTLP JSON batch in the selected directory."
        ) from None
    route = "/v1/traces" if "resourceSpans" in obj else "/v1/logs"
    return data, route, count


def _submit(port, route, data, token):
    headers = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
    if token:
        headers["Authorization"] = "Bearer " + token
    conn = HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request("POST", route, data, headers)
        reply = conn.getresponse()
        if reply.status != 200:
            raise ValueError(
                f"Collector returned HTTP {reply.status}. Keep the spool and retry."
            )
        body = json.loads(reply.read(65537))
    except (HTTPException, json.JSONDecodeError, UnicodeError):
        raise ValueError("Invalid collector reply. Keep the spool and retry.") from None
    finally:
        conn.close()
    if (
        not isinstance(body, dict)
        or set(body) - {"partialSuccess"}
        or body.get("partialSuccess", {}) != {}
    ):
        raise ValueError(
            "Collector did not acknowledge the full batch. Keep the spool and retry."
        )


def forward(directory, port, *, authenticated=False):
    """Preserve original IDs across retries. Never delete producer data."""
    if not 1 <= port <= 65535:
        raise ValueError("Use a collector port from 1 to 65535.")
    if not directory.is_dir():
        raise ValueError("Select an existing private OTLP directory.")
    paths = sorted(private_dir(directory).glob("*.json"))
    if not paths:
        raise ValueError("No OTLP JSON batches in this directory.")
    token = required_env("DRAFTFIT_PRODUCER_TOKEN") if authenticated else None
    counts = {"batches": 0, "spans": 0, "logs": 0}
    for path in paths:
        data, route, count = _payload(path)
        _submit(port, route, data, token)
        counts["batches"] += 1
        counts["spans" if route == "/v1/traces" else "logs"] += count
    return counts
