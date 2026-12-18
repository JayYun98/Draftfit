"""Model-boundary inputs from OpenTelemetry and Langfuse."""

import json
from collections.abc import Iterator
from pathlib import Path

from .invocation import (
    INCOMPLETE,
    NormalizedCall,
    Rows,
    make_call,
    messages_for,
    normalize_blocks,
    skip,
)
from .otlp import records as otlp_records


def _single_response(reply, line):
    if isinstance(reply, str) and reply.lstrip().startswith(("[", "{")):
        try:
            decoded = json.loads(reply)
        except ValueError:
            decoded = None
        if (
            isinstance(decoded, list)
            or isinstance(decoded, dict)
            and ("role" in decoded or "choices" in decoded)
        ):
            reply = decoded
    if isinstance(reply, dict) and "choices" in reply:
        choices = reply["choices"]
        if len(choices) != 1:
            skip(line, "expected one recorded completion")
            return
        if choices[0].get("finish_reason") in INCOMPLETE:
            skip(line, "incomplete completion")
            return
        reply = choices[0].get("message")
    if isinstance(reply, list):
        if len(reply) != 1:
            skip(line, "expected one recorded response")
            return
        reply = reply[0]
    if isinstance(reply, str):
        reply = {"role": "assistant", "content": reply}
    if (
        isinstance(reply, dict)
        and reply.get("finish_reason", reply.get("stop_reason")) in INCOMPLETE
    ):
        skip(line, "incomplete assistant response")
        return
    if not isinstance(reply, dict):
        skip(line, "generation has no assistant message")
        return
    responses = messages_for(reply)
    if len(responses) != 1:
        skip(line, "generation has no single assistant response")
        return
    return responses[0]


def _observed(source, line, session, trace, ident, request, reply, meta):
    if request is None or reply is None:
        skip(line, "generation is missing captured input or output")
        return
    if isinstance(request, str) and request.lstrip().startswith(("[", "{")):
        request = json.loads(request)
    system = None
    if isinstance(request, dict):
        meta = {**meta, **request}
        system = request.get("system") or request.get("systemPrompt")
        request = request.get("messages")
    if not isinstance(request, list):
        skip(line, "generation has no structured message prefix")
        return
    first_message = request[0] if request else {}
    if system:
        request = [{"role": "system", "content": system}, *request]
    response = _single_response(reply, line)
    if response is None:
        return
    prefix = [msg for m in request for msg in messages_for(m)]
    if any(
        tool.get("type", "function") == "function"
        and tool.get("function", {}).get("arguments") is None
        for message in [*prefix, response]
        for tool in message.get("tool_calls", [])
    ):
        skip(line, "generation is missing captured tool arguments")
        return
    if (
        source == "langfuse"
        and meta.get("tools") is None
        and first_message.get("tools") is not None
    ):
        meta = {**meta, "tools": first_message["tools"]}
    yield from make_call(
        source,
        line,
        session or trace,
        trace,
        ident,
        prefix,
        response,
        "observed",
        meta,
    )


def langfuse(rows: Rows, _path: Path) -> Iterator[NormalizedCall]:
    for line, row in rows:
        records = row.get("observations", row.get("data", [row]))
        for obs in records:
            if obs["type"].upper() != "GENERATION":
                continue
            if obs.get("level") == "ERROR":
                skip(line, "failed generation")
                continue
            trace = obs.get("traceId") or row.get("id")
            yield from _observed(
                "langfuse",
                line,
                obs.get("sessionId") or row.get("sessionId"),
                trace,
                obs["id"],
                obs.get("input"),
                obs.get("output"),
                obs,
            )


def _any(value):
    for key in ("stringValue", "boolValue", "intValue", "doubleValue"):
        if key in value:
            return value[key]
    if "arrayValue" in value:
        return [_any(v) for v in value["arrayValue"].get("values", [])]
    if "kvlistValue" in value:
        return _attrs(value["kvlistValue"].get("values", []))
    raise ValueError("unsupported OTLP attribute value")


def _attrs(pairs):
    return {p["key"]: _any(p["value"]) for p in pairs}


def _structured(value):
    return json.loads(value) if isinstance(value, str) else value


def _otel_messages(messages):
    for msg in messages:
        if "parts" in msg:
            yield from normalize_blocks(msg["role"], msg["parts"])
        else:
            yield msg


_CAPTURE_FIELDS = ("chat_template_kwargs", "original_input_ids", "native_completion")
_CAPTURE_LIMIT = 256 * 1024


def capture_attribute(name, value):
    """Encode only bounded, typed evidence shared by the gateway and OTLP reader."""
    if name == "original_input_ids":
        if (
            not isinstance(value, list)
            or not 0 < len(value) <= 32768
            or not all(
                type(token) is int and 0 <= token <= 2147483647 for token in value
            )
        ):
            raise ValueError("Invalid captured input token IDs.")
    elif name == "native_completion":
        from .native import validate_evidence

        validate_evidence(value)
    elif name != "chat_template_kwargs" or not isinstance(value, dict):
        raise ValueError("Invalid captured template arguments.")
    encoded = json.dumps(value, separators=(",", ":"), allow_nan=False)
    if len(encoded) > _CAPTURE_LIMIT:
        raise ValueError("Capture metadata exceeds its size limit.")
    return encoded


def _otel_metadata(attrs):
    metadata = {"model": attrs.get("gen_ai.request.model")}
    if "gen_ai.tool.definitions" in attrs:
        metadata["tools"] = _structured(attrs["gen_ai.tool.definitions"])
    for name in _CAPTURE_FIELDS:
        key = "draftfit." + name
        if key not in attrs:
            continue
        raw = attrs[key]
        if not isinstance(raw, str) or len(raw) > _CAPTURE_LIMIT:
            raise ValueError("Invalid capture metadata attribute.")
        value = json.loads(raw)
        capture_attribute(name, value)
        metadata[name] = value
    if "native_completion" in metadata and "original_input_ids" not in metadata:
        raise ValueError("Native completion is missing its input tokens.")
    return metadata


def _otel_failed(record, attrs):
    code = record.get("status", {}).get("code", 0)
    severity = record.get("severityNumber", 0)
    return (
        code not in (0, 1, "STATUS_CODE_UNSET", "STATUS_CODE_OK")
        or attrs.get("gen_ai.response.status", "completed") != "completed"
        or int(severity) >= 17
        or record.get("severityText", "").upper().startswith(("ERROR", "FATAL"))
        or "error.type" in attrs
        or "exception.type" in attrs
    )


_COMPLETE_REASONS = {
    "stop",
    "end_turn",
    "stop_sequence",
    "tool_use",
    "tool_calls",
    "function_call",
    "completed",
}


def complete_reasons(reasons):
    """Only explicitly recognized stop markers are safe for paired replay."""
    return all(
        isinstance(reason, str) and reason.lower() in _COMPLETE_REASONS
        for reason in reasons
    )


def _otel_complete(attrs, output):
    if output.get("status", "completed") != "completed":
        return False
    reasons = attrs.get("gen_ai.response.finish_reasons", [])
    if isinstance(reasons, str):
        reasons = json.loads(reasons) if reasons.lstrip().startswith("[") else [reasons]
    if not isinstance(reasons, list) or len(reasons) > 1:
        return False
    reported = [
        output[key] for key in ("finish_reason", "stop_reason") if key in output
    ]
    return complete_reasons([*reasons, *reported])


_OTEL_ATTRIBUTES = {
    "draftfit.client",
    "error.type",
    "exception.type",
    "gen_ai.operation.name",
    "gen_ai.conversation.id",
    "gen_ai.request.model",
    "gen_ai.response.finish_reasons",
    "gen_ai.response.status",
    "gen_ai.input.messages",
    "gen_ai.output.messages",
    "gen_ai.system_instructions",
    "gen_ai.tool.definitions",
    *("draftfit." + name for name in _CAPTURE_FIELDS),
}


def _otel_attributes(record, line):
    pairs = [
        pair for pair in record.get("attributes", []) if pair["key"] in _OTEL_ATTRIBUTES
    ]
    attrs = _attrs(pairs)
    if not attrs or attrs.get("gen_ai.operation.name") not in (
        None,
        "chat",
        "generate_content",
        "text_completion",
    ):
        return
    if len(attrs) != len(pairs) or _otel_failed(record, attrs):
        skip(line, "failed or ambiguous generation")
        return
    if not all(
        isinstance(record.get(key), str) and record[key].strip()
        for key in ("traceId", "spanId")
    ):
        skip(line, "missing generation identity")
        return
    if "gen_ai.input.messages" not in attrs or "gen_ai.output.messages" not in attrs:
        skip(line, "generation has no captured message pair")
        return
    return attrs


def _event_provenance(record, attrs):
    provenance = {}
    client = attrs.get("draftfit.client")
    if client in ("pi", "hermes", "opencode", "claude", "codex"):
        provenance["client"] = client
    for name, field in (
        ("started_ns", "startTimeUnixNano"),
        ("event_ns", "timeUnixNano"),
    ):
        raw = str(record.get(field, ""))
        if (
            raw.isascii()
            and raw.isdecimal()
            and len(raw) <= 19
            and 0 < int(raw) < 2**63
        ):
            provenance[name] = int(raw)
    return provenance


def _otel_generation(record, line):
    attrs = _otel_attributes(record, line)
    if attrs is None:
        return
    inputs = _structured(attrs["gen_ai.input.messages"])
    outputs = _structured(attrs["gen_ai.output.messages"])
    if not isinstance(inputs, list) or not isinstance(outputs, list):
        raise TypeError("Invalid OTLP messages.")
    if not inputs or len(outputs) != 1 or outputs[0].get("role") != "assistant":
        skip(line, "expected a captured prompt and one assistant output")
        return
    if any("parts" in msg and "content" in msg for msg in [*inputs, *outputs]):
        skip(line, "ambiguous message content")
        return
    if not _otel_complete(attrs, outputs[0]):
        skip(line, "incomplete or ambiguous completion")
        return
    prefix = list(_otel_messages(inputs))
    if attrs.get("gen_ai.system_instructions"):
        system = _structured(attrs["gen_ai.system_instructions"])
        prefix[:0] = normalize_blocks("system", system)
    for call in _observed(
        "otel",
        line,
        attrs.get("gen_ai.conversation.id"),
        record["traceId"],
        record["spanId"],
        prefix,
        list(_otel_messages(outputs)),
        _otel_metadata(attrs),
    ):
        call["provenance"].update(_event_provenance(record, attrs))
        yield call


def normalize_otlp(row: dict, *, line: int = 1) -> Iterator[NormalizedCall]:
    """Yield observed calls from one OTLP trace or log envelope."""
    try:
        for record in otlp_records(row):
            yield from _otel_generation(record, line)
    except (
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        RecursionError,
        OverflowError,
    ):
        raise ValueError("Malformed OTLP record.") from None


def otel(rows: Rows) -> Iterator[NormalizedCall]:
    for line, row in rows:
        yield from normalize_otlp(row, line=line)
