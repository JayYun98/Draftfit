"""Write a bounded, private OTLP call after the model has completed."""

import fcntl
import os
import secrets
import time

from .collector import atomic_write, encode
from .observations import capture_attribute, normalize_otlp
from .protocols import require

QUOTA = 1 << 30


def record_call(
    directory,
    client,
    session,
    started,
    request,
    prefix,
    reply,
    evidence,
    *,
    raw=None,
    response=None,
):
    for call in reply.get("tool_calls") or []:
        require(call["id"] and call[call["type"]]["name"])
    ident = secrets.token_hex(16)
    attrs = {
        "gen_ai.operation.name": "chat",
        "gen_ai.conversation.id": session,
        "gen_ai.request.model": request["model"],
        "gen_ai.input.messages": prefix,
        "gen_ai.output.messages": [reply],
        "draftfit.client": client,
    }
    if raw is not None and response is not None:
        attrs["draftfit.request.body"] = raw.decode("utf-8")
        attrs["draftfit.response.body"] = response.decode("utf-8")
    if "native_completion" in evidence:
        attrs["draftfit.native_completion"] = capture_attribute(
            "native_completion", evidence["native_completion"]
        )
    for canonical, alias in (
        ("chat_template_kwargs", "template_kwargs"),
        ("original_input_ids", "input_ids"),
    ):
        for record in (evidence, request):
            field = canonical if canonical in record else alias
            if field in record:
                attrs["draftfit." + canonical] = capture_attribute(
                    canonical, record[field]
                )
                break
    if "tools" in request:
        attrs["gen_ai.tool.definitions"] = request["tools"]
    span = {
        "traceId": ident,
        "spanId": secrets.token_hex(8),
        "name": "chat",
        "kind": 3,
        "startTimeUnixNano": str(started),
        "endTimeUnixNano": str(time.time_ns()),
        "attributes": [
            {
                "key": k,
                "value": {
                    "stringValue": v if isinstance(v, str) else encode(v).decode()
                },
            }
            for k, v in attrs.items()
        ],
    }
    batch = {
        "resourceSpans": [
            {"scopeSpans": [{"scope": {"name": "draftfit.gateway"}, "spans": [span]}]}
        ]
    }
    require(next(normalize_otlp(batch), None) is not None)
    data = encode(batch)
    dir_fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(dir_fd, fcntl.LOCK_EX)
        size = len(data)
        for count, path in enumerate(directory.glob("*.json"), 1):
            size += path.stat().st_size
            require(count < 10000 and size <= QUOTA)
        atomic_write(directory / (ident + ".json"), data)
    finally:
        os.close(dir_fd)
