"""Pair a local request with one completed generation and emit a validated span."""

import secrets
import time
from dataclasses import dataclass

from .observations import capture_attribute, normalize_otlp
from .protocols import require
from .spool import encode, publish_capture


@dataclass(frozen=True, kw_only=True)
class Capture:
    client: str
    session: str
    started: int
    request: dict
    prefix: list
    raw: bytes | None = None

    def commit(self, directory, *, reply, evidence, response=None):
        for call in reply.get("tool_calls") or []:
            require(call["id"] and call[call["type"]]["name"])
        attrs = {
            "gen_ai.operation.name": "chat",
            "gen_ai.conversation.id": self.session,
            "gen_ai.request.model": self.request["model"],
            "gen_ai.input.messages": self.prefix,
            "gen_ai.output.messages": [reply],
            "draftfit.client": self.client,
        }
        require((self.raw is None) == (response is None))
        if self.raw is not None:
            attrs["draftfit.request.body"] = self.raw.decode("utf-8")
            attrs["draftfit.response.body"] = response.decode("utf-8")
        if "tools" in self.request:
            attrs["gen_ai.tool.definitions"] = self.request["tools"]
        attrs.update(_evidence(self.request, evidence))
        ident = secrets.token_hex(16)
        batch = _envelope(ident, self.started, attrs)
        require(next(normalize_otlp(batch), None) is not None)
        publish_capture(directory, ident, encode(batch))


def _evidence(request, evidence):
    attrs = {}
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
    return attrs


def _envelope(ident, started, attrs):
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
    return {
        "resourceSpans": [
            {"scopeSpans": [{"scope": {"name": "draftfit.gateway"}, "spans": [span]}]}
        ]
    }
