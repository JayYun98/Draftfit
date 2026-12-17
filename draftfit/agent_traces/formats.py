"""Source formats and the JSON contract for normalized agent calls."""

import hashlib
import json
import re
import warnings
from collections.abc import Callable, Iterable, Iterator
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, TypeAlias, TypedDict, cast

from .otlp import records as otlp_records

SourceKind: TypeAlias = Literal[
    "codex", "claude", "pi", "transcript", "hermes", "langfuse", "otel"
]
Role: TypeAlias = Literal["system", "developer", "user", "assistant", "tool"]
Fidelity: TypeAlias = Literal["observed", "reconstructed"]
JsonValue: TypeAlias = (
    str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
)
ContentBlock: TypeAlias = dict[str, JsonValue]
Rows: TypeAlias = Iterable[tuple[int, dict]]


class _FunctionArguments(TypedDict, total=False):
    arguments: JsonValue


class Function(_FunctionArguments):
    name: str


class _FunctionFields(TypedDict, total=False):
    id: str
    type: Literal["function"]


class FunctionCall(_FunctionFields):
    function: Function


class Custom(TypedDict):
    name: str
    input: str


class CustomCall(TypedDict):
    id: str
    type: Literal["custom"]
    custom: Custom


class _MessageFields(TypedDict, total=False):
    content: str | list[ContentBlock]
    name: str
    tool_calls: list[FunctionCall | CustomCall]
    tool_call_id: str
    reasoning_content: str
    reasoning_details: list[ContentBlock]


class Message(_MessageFields):
    role: Role


class _EventEvidence(TypedDict, total=False):
    leading_text_event: Literal[True]


class Provenance(_EventEvidence):
    source: SourceKind
    line: int


class _CallFields(TypedDict, total=False):
    tools: list[dict[str, JsonValue]]
    template: str
    chat_template: str
    template_kwargs: dict[str, JsonValue]
    chat_template_kwargs: dict[str, JsonValue]
    model: str
    original_input_ids: list[int]
    input_ids: list[int]
    parent_session_id: str
    session_file_ref: str
    parent_session_ref: str
    response_boundary: Literal["before_tool"]


class NormalizedCall(_CallFields):
    source: SourceKind
    session_id: str
    trace_id: str
    call_id: str
    messages: list[Message]
    response: Message
    fidelity: Fidelity
    provenance: Provenance


def leading_text_before_tool(call: NormalizedCall) -> bool:
    """True only for a transcript event that certifies text before tool requests."""
    return (
        call.get("source") == "codex"
        and call.get("provenance", {}).get("leading_text_event") is True
        and bool(call["response"].get("tool_calls"))
    )


_INCOMPLETE = {
    "length",
    "max_tokens",
    "error",
    "aborted",
    "content_filter",
    "incomplete",
}


class IncompleteCallWarning(UserWarning):
    """A record could not supply a usable prompt/response pair."""


def _skip(line, reason):
    warnings.warn(f"line {line}: {reason}", IncompleteCallWarning, stacklevel=2)


def _id(value):
    if not isinstance(value, (str, int)) or isinstance(value, bool) or not str(value):
        raise ValueError("missing identifier")
    return str(value)


def _message(raw):
    role = raw["role"]
    if role not in ("developer", "system", "user", "assistant", "tool", "toolResult"):
        raise ValueError("unsupported message role")
    msg = {
        k: raw[k]
        for k in (
            "role",
            "content",
            "name",
            "tool_calls",
            "tool_call_id",
            "reasoning_content",
            "reasoning_details",
        )
        if raw.get(k) is not None
    }
    if role == "assistant" and raw.get("function_call") and not msg.get("tool_calls"):
        msg["tool_calls"] = [{"type": "function", "function": raw["function_call"]}]
    if role == "toolResult":
        msg.update(role="tool", tool_call_id=_id(raw["toolCallId"]))
    blocks = msg.get("content")
    if (
        isinstance(blocks, list)
        and blocks
        and all(
            isinstance(b, dict)
            and b.get("type") in ("input_text", "output_text", "text")
            and isinstance(b.get("text"), str)
            for b in blocks
        )
    ):
        msg["content"] = "".join(b["text"] for b in blocks)
    if not isinstance(msg.get("content"), (str, list)) and not (
        msg.get("tool_calls") or msg.get("reasoning_content")
    ):
        raise ValueError("missing message content")
    return msg


def _messages(raw):
    msg = _message(raw)
    if isinstance(msg.get("content"), list) and msg["role"] != "tool":
        return [_message(m) for m in normalize_blocks(msg["role"], msg["content"])]
    return [msg]


def _call(
    source: SourceKind,
    line: int,
    session,
    trace,
    key,
    prefix: list[Message],
    response: Message,
    fidelity: Fidelity,
    metadata=None,
) -> Iterator[NormalizedCall]:
    if response.get("role") != "assistant":
        raise ValueError("expected assistant response")
    if not prefix or not (
        response.get("content")
        or response.get("tool_calls")
        or response.get("reasoning_content")
    ):
        _skip(line, "missing prefix or assistant output")
        return
    call = NormalizedCall(
        source=source,
        session_id=_id(session),
        trace_id=_id(trace),
        call_id=_id(key),
        messages=prefix,
        response=response,
        fidelity=fidelity,
        provenance={"source": source, "line": line},
    )
    for name in (
        "tools",
        "template",
        "chat_template",
        "chat_template_kwargs",
        "template_kwargs",
        "original_input_ids",
        "input_ids",
        "model",
    ):
        if metadata and metadata.get(name) is not None:
            call[name] = metadata[name]
    yield deepcopy(call)


def _codex(rows: Rows, _path: Path) -> Iterator[NormalizedCall]:
    prefix, pending, context = [], [], {}
    waiting = False
    usable = True
    session = trace = None

    def flush():
        if not pending:
            return
        line, first = pending[0]
        response = dict(role="assistant", content="")
        for _, item in pending:
            if item["type"] == "message":
                content = _message(item)["content"]
                if not isinstance(content, str):
                    raise ValueError("unsupported assistant content")
                response["content"] += content
            else:
                custom = item["type"] == "custom_tool_call"
                tool = {
                    "id": _id(item["call_id"]),
                    "type": "custom" if custom else "function",
                }
                tool[tool["type"]] = (
                    {"name": item["name"], "input": item["input"]}
                    if custom
                    else {"name": item["name"], "arguments": item["arguments"]}
                )
                response.setdefault("tool_calls", []).append(tool)
        if not usable:
            pending.clear()
            return
        calls = _call(
            "codex",
            line,
            session,
            trace,
            first.get("id") or f"{session}:{line}",
            prefix,
            response,
            "reconstructed",
            context,
        )
        for call in calls:
            # Certify only a single text event followed exclusively by tool requests.
            if (
                first["type"] == "message"
                and len(pending) > 1
                and all(item["type"] != "message" for _, item in pending[1:])
            ):
                call["provenance"]["leading_text_event"] = True
            yield call
        prefix.append(response)
        pending.clear()

    for line, row in rows:
        kind, p = row["type"], row["payload"]
        if kind == "session_meta":
            yield from flush()
            session = trace = _id(p["id"])
            usable = True
            prefix = []
            context = {}
            waiting = False
            base = p.get("base_instructions") or {}
            if base.get("text"):
                prefix.append({"role": "system", "content": base["text"]})
        elif kind == "turn_context":
            yield from flush()
            context = {**context, **p}
            trace = p.get("turn_id") or session
        elif kind == "compacted":
            yield from flush()
            prefix = []
            for item in p.get("replacement_history") or []:
                if item.get("type") == "message":
                    prefix.append(_message(item))
            usable = bool(prefix) and all(
                item.get("type") == "message"
                for item in p.get("replacement_history") or []
            )
            if not usable:
                _skip(
                    line,
                    "compaction replacement history unavailable; skipping dependent calls",
                )
        elif kind == "response_item":
            if not session:
                raise ValueError("missing session header")
            typ = p["type"]
            if not usable and typ != "additional_tools":
                continue
            if typ in (
                "function_call",
                "custom_tool_call",
                "function_call_output",
                "custom_tool_call_output",
            ):
                try:
                    _id(p.get("call_id"))
                except ValueError:
                    if typ.endswith("_output"):
                        # The preceding response is still complete.
                        yield from flush()
                    else:
                        pending.clear()
                    usable = waiting = False
                    _skip(line, "missing tool call linkage; skipping dependent calls")
                    continue
            if typ == "message" and p["role"] == "assistant":
                waiting = False
                pending.append((line, p))
                if p.get("phase") == "final_answer":
                    yield from flush()
            elif typ in ("function_call", "custom_tool_call"):
                waiting = False
                pending.append((line, p))
            elif typ == "message":
                yield from flush()
                waiting = True
                prefix.append(_message(p))
            elif typ in ("function_call_output", "custom_tool_call_output"):
                yield from flush()
                waiting = True
                prefix.append(
                    _message(
                        dict(
                            role="tool",
                            tool_call_id=_id(p["call_id"]),
                            content=p["output"],
                        )
                    )
                )
            elif typ == "additional_tools":
                yield from flush()
                context["tools"] = [*context.get("tools", []), *p["tools"]]
            elif typ != "reasoning":
                yield from flush()
                usable = False
                _skip(line, "unsupported response item; skipping dependent calls")
        elif kind == "event_msg" and p.get("type") in (
            "task_complete",
            "turn_complete",
        ):
            yield from flush()
        elif kind == "event_msg" and p.get("type") == "turn_aborted":
            if pending:
                _skip(line, "aborted assistant output")
                pending.clear()
    yield from flush()
    if waiting:
        _skip(line, "no assistant output at end of transcript")


def _claude_rows(rows):
    """Claude can persist attachments before the user message that owns them."""
    seen, children = set(), {}
    for line, row in rows:
        pending = [(line, row)]
        while pending:
            entry_line, entry = pending.pop()
            parent = entry.get("parentUuid")
            key = entry.get("uuid")
            if key and parent and parent not in seen:
                children.setdefault(parent, []).append((entry_line, entry))
                continue
            yield entry_line, entry
            if key:
                seen.add(key)
                pending.extend(reversed(children.pop(key, [])))
    if children:
        raise ValueError("missing parent entry")


_PI_FILENAME = re.compile(r"\d{4}-\d\d-\d\dT\d\d-\d\d-\d\d-\d{3}Z_(.+)\.jsonl")


def _file_ref(path):
    return hashlib.sha256(str(path.resolve()).encode()).hexdigest()


def _tree(source, rows, path=None):
    pi = source == "pi"
    session, nodes, pending = None, {}, None
    lineage = {}
    waiting = False

    def emit():
        key, line, ident, sid, meta = pending
        parent, replies = nodes[key]
        history = []
        while parent is not None:
            parent, messages = nodes[parent]
            history.extend(reversed(messages))
        for call in _call(
            source,
            line,
            sid,
            sid,
            ident,
            history[::-1],
            replies[0],
            "reconstructed",
            meta,
        ):
            call.update(lineage)
            yield call

    for line, row in rows if pi else _claude_rows(rows):
        typ = row["type"]
        if pi and typ == "session":
            if pending:
                yield from emit()
                pending = None
            session, nodes = _id(row["id"]), {}
            lineage = {}
            if not _PI_FILENAME.fullmatch(path.name):
                lineage["session_file_ref"] = _file_ref(path.absolute())
            if row.get("parentSession") is not None:
                # Pi writes <ISO timestamp with punctuation replaced>_<session id>.jsonl.
                # Read only the reference, never open a path provided by a trace.
                filename = row["parentSession"].replace("\\", "/").rsplit("/", 1)[-1]
                match = _PI_FILENAME.fullmatch(filename)
                if match:
                    lineage["parent_session_id"] = match[1]
                else:
                    reference = Path(row["parentSession"])
                    lineage["parent_session_ref"] = _file_ref(
                        path.absolute().parent / reference
                    )
            continue
        key = row.get("id" if pi else "uuid")
        is_message = typ == "message" if pi else typ in ("assistant", "user")
        if not pi and not key and not is_message:
            continue
        key = _id(key)
        parent = row.get("parentId" if pi else "parentUuid")
        if parent is not None and parent not in nodes:
            raise ValueError("missing parent entry")
        if key in nodes:
            raise ValueError("duplicate entry identifier")
        messages = []
        ident, sid = key, session if pi else row.get("sessionId")
        if is_message:
            waiting = True
            raw = row["message"]
            _id(sid)
            messages = _messages(raw)
            ident = raw.get("id") or key
            if raw.get("stopReason", raw.get("stop_reason")) in _INCOMPLETE or row.get(
                "isApiErrorMessage"
            ):
                _skip(line, "unfinished assistant output")
                messages.clear()
        assistant = len(messages) == 1 and messages[0]["role"] == "assistant"
        if (
            pending
            and assistant
            and not pi
            and pending[2:4] == (ident, sid)
            and parent == pending[0]
        ):
            parent, previous = nodes[parent]
            current = messages[0]
            old = previous[0]
            for field in ("content", "reasoning_content", "tool_calls"):
                if old.get(field):
                    if current.get(field):
                        current[field] = old[field] + current[field]
                    else:
                        current[field] = old[field]
        elif pending and (is_message or pi):
            yield from emit()
            pending = None
        if pi and typ == "compaction":
            kept, first = [], row["firstKeptEntryId"]
            while parent != first:
                if parent is None:
                    raise ValueError("missing parent entry")
                parent, entries = nodes[parent]
                kept.extend(reversed(entries))
            kept.extend(reversed(nodes[first][1]))
            messages = [{"role": "user", "content": row["summary"]}, *reversed(kept)]
            parent = None
        elif pi and typ == "branch_summary":
            messages = [{"role": "user", "content": row["summary"]}]
        elif row.get("subtype") == "compact_boundary":
            parent = None
            _skip(line, "context boundary; earlier prefix unavailable")
        nodes[key] = parent, messages
        if assistant:
            waiting = False
            pending = key, line, ident, sid, raw
    if pending:
        yield from emit()
    if waiting:
        _skip(line, "no completed assistant output at end of transcript")


def _transcripts(rows: Rows, _path: Path) -> Iterator[NormalizedCall]:
    """Expand one ordered message history into causal assistant-text examples."""
    for line, row in rows:
        sid = _id(row["session_id"])
        trace = _id(row.get("trace_id", sid))
        history = []
        # Token IDs from an entire trajectory are not per-turn token evidence.
        metadata = {
            k: row[k]
            for k in ("model", "tools", "chat_template_kwargs", "chat_template")
            if k in row
        }
        for index, raw in enumerate(row["messages"]):
            for msg in _messages(raw):
                if (
                    msg["role"] == "assistant"
                    and not msg.get("tool_calls")
                    and isinstance(msg.get("content"), str)
                    and msg["content"].strip()
                ):
                    yield from _call(
                        "transcript",
                        line,
                        sid,
                        trace,
                        raw.get("id") or f"{trace}:{index}",
                        history,
                        msg,
                        "reconstructed",
                        metadata,
                    )
                history.append(msg)


def _hermes(rows: Rows, _path: Path) -> Iterator[NormalizedCall]:
    for line, row in rows:
        if row.get("completed") is False or row.get("partial"):
            _skip(line, "incomplete trajectory")
            continue
        trajectory = "conversations" in row
        sid = row.get("session_id") or row.get("id")
        if sid is None and trajectory:
            sid = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        _id(sid)
        prefix = []
        if row.get("system_prompt") and not any(
            m.get("role") == "system" for m in row.get("messages", [])
        ):
            prefix.append(_message(dict(role="system", content=row["system_prompt"])))
        for index, raw in enumerate(row["conversations" if trajectory else "messages"]):
            if trajectory:
                role = {
                    "human": "user",
                    "gpt": "assistant",
                    "system": "system",
                    "tool": "tool",
                }[raw["from"]]
                msg = _message(dict(role=role, content=raw["value"]))
            else:
                msg = _message(raw)
                if isinstance(msg.get("tool_calls"), str):
                    msg["tool_calls"] = json.loads(msg["tool_calls"])
            if msg["role"] == "assistant":
                yield from _call(
                    "hermes",
                    line,
                    sid,
                    sid,
                    raw.get("id") or f"{sid}:{index}",
                    prefix,
                    msg,
                    "reconstructed",
                    row,
                )
            prefix.append(msg)
        if not prefix or prefix[-1]["role"] != "assistant":
            _skip(line, "session ends without an assistant reply")


def _observed(source, line, session, trace, ident, request, reply, meta):
    if request is None or reply is None:
        _skip(line, "generation is missing captured input or output")
        return
    if isinstance(request, str) and request.lstrip().startswith(("[", "{")):
        request = json.loads(request)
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
    system = None
    if isinstance(request, dict):
        meta = {**meta, **request}
        system = request.get("system") or request.get("systemPrompt")
        request = request.get("messages")
    if not isinstance(request, list):
        _skip(line, "generation has no structured message prefix")
        return
    first_message = request[0] if request else {}
    if system:
        request = [{"role": "system", "content": system}, *request]
    if isinstance(reply, dict) and "choices" in reply:
        choices = reply["choices"]
        if len(choices) != 1:
            _skip(line, "expected one recorded completion")
            return
        if choices[0].get("finish_reason") in _INCOMPLETE:
            _skip(line, "incomplete completion")
            return
        reply = choices[0].get("message")
    if isinstance(reply, list):
        if len(reply) != 1:
            _skip(line, "expected one recorded response")
            return
        reply = reply[0]
    if isinstance(reply, str):
        reply = {"role": "assistant", "content": reply}
    if (
        isinstance(reply, dict)
        and reply.get("finish_reason", reply.get("stop_reason")) in _INCOMPLETE
    ):
        _skip(line, "incomplete assistant response")
        return
    if not isinstance(reply, dict):
        _skip(line, "generation has no assistant message")
        return
    responses = _messages(reply)
    if len(responses) != 1:
        _skip(line, "generation has no single assistant response")
        return
    response = responses[0]
    prefix = [msg for m in request for msg in _messages(m)]
    if any(
        tool.get("type", "function") == "function"
        and tool.get("function", {}).get("arguments") is None
        for message in [*prefix, response]
        for tool in message.get("tool_calls", [])
    ):
        _skip(line, "generation is missing captured tool arguments")
        return
    if (
        source == "langfuse"
        and meta.get("tools") is None
        and first_message.get("tools") is not None
    ):
        meta = {**meta, "tools": first_message["tools"]}
    yield from _call(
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


def _langfuse(rows: Rows, _path: Path) -> Iterator[NormalizedCall]:
    for line, row in rows:
        records = row.get("observations", row.get("data", [row]))
        for obs in records:
            if obs["type"].upper() != "GENERATION":
                continue
            if obs.get("level") == "ERROR":
                _skip(line, "failed generation")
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


def normalize_blocks(role: Role, parts: list[ContentBlock]) -> Iterator[Message]:
    """Normalize provider blocks, preserving unknown and multimodal content."""
    # Keep unrecognized or multimodal blocks structured for a capable tokenizer.
    text, calls, reasoning, mixed = [], [], [], False
    for part in parts:
        typ = part["type"]
        if typ in ("tool_result", "tool_call_response"):
            if text or calls:
                raise ValueError("mixed tool result and message content")
            yield {
                "role": "tool",
                "tool_call_id": _id(part.get("tool_use_id") or part.get("id")),
                "content": part.get(
                    "content", part.get("response", part.get("result"))
                ),
            }
        elif typ in ("tool_use", "toolCall", "tool_call"):
            args = part.get("arguments", part.get("input"))
            calls.append(
                {
                    "type": "function",
                    "id": _id(part["id"]),
                    "function": {"name": part["name"], "arguments": args},
                }
            )
        elif typ == "text":
            text.append(part.get("text", part.get("content")))
        elif typ in ("thinking", "reasoning"):
            reasoning.append(part.get("thinking", part.get("content", "")))
        else:
            mixed = True
    if mixed or text or calls or reasoning or not parts:
        msg = {"role": role, "content": parts if mixed else "".join(text)}
        if calls:
            msg["tool_calls"] = calls
        if reasoning:
            msg["reasoning_content"] = "".join(reasoning)
        yield msg


_CAPTURE_FIELDS = ("chat_template_kwargs", "original_input_ids")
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
    return all(
        isinstance(reason, str) and reason.lower() in _COMPLETE_REASONS
        for reason in [*reasons, *reported]
    )


_OTEL_ATTRIBUTES = {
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
        _skip(line, "failed or ambiguous generation")
        return
    if not all(
        isinstance(record.get(key), str) and record[key].strip()
        for key in ("traceId", "spanId")
    ):
        _skip(line, "missing generation identity")
        return
    if "gen_ai.input.messages" not in attrs or "gen_ai.output.messages" not in attrs:
        _skip(line, "generation has no captured message pair")
        return
    return attrs


def _otel_generation(record, line):
    attrs = _otel_attributes(record, line)
    if attrs is None:
        return
    inputs = _structured(attrs["gen_ai.input.messages"])
    outputs = _structured(attrs["gen_ai.output.messages"])
    if not isinstance(inputs, list) or not isinstance(outputs, list):
        raise TypeError("Invalid OTLP messages.")
    if not inputs or len(outputs) != 1 or outputs[0].get("role") != "assistant":
        _skip(line, "expected a captured prompt and one assistant output")
        return
    if any("parts" in msg and "content" in msg for msg in [*inputs, *outputs]):
        _skip(line, "ambiguous message content")
        return
    if not _otel_complete(attrs, outputs[0]):
        _skip(line, "incomplete or ambiguous completion")
        return
    prefix = list(_otel_messages(inputs))
    if attrs.get("gen_ai.system_instructions"):
        system = _structured(attrs["gen_ai.system_instructions"])
        prefix[:0] = normalize_blocks("system", system)
    yield from _observed(
        "otel",
        line,
        attrs.get("gen_ai.conversation.id"),
        record["traceId"],
        record["spanId"],
        prefix,
        list(_otel_messages(outputs)),
        _otel_metadata(attrs),
    )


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


def _otel(rows: Rows) -> Iterator[NormalizedCall]:
    for line, row in rows:
        yield from normalize_otlp(row, line=line)


@dataclass(frozen=True)
class _Format:
    extensions: frozenset[str]
    read: Callable[[Rows, Path], Iterator[NormalizedCall]]


_LINES = frozenset({".jsonl"})
_DOCUMENTS = _LINES | {".json"}
_FORMATS: dict[SourceKind, _Format] = {
    "transcript": _Format(_DOCUMENTS, _transcripts),
    "codex": _Format(_LINES, _codex),
    "pi": _Format(_LINES, lambda rows, path: _tree("pi", rows, path)),
    "claude": _Format(_LINES, lambda rows, _: _tree("claude", rows)),
    "hermes": _Format(_DOCUMENTS, _hermes),
    "langfuse": _Format(_DOCUMENTS, _langfuse),
    "otel": _Format(_DOCUMENTS, lambda rows, _: _otel(rows)),
}
EXTENSIONS = MappingProxyType({kind: fmt.extensions for kind, fmt in _FORMATS.items()})


def normalize_records(
    source: str, records: Rows, path: Path
) -> Iterator[NormalizedCall]:
    """Dispatch located records with content-free errors; Pi uses the file location for lineage."""
    if source == "otlp":
        source = "otel"
    if source not in _FORMATS:
        raise ValueError("unsupported trace source")
    reader = _FORMATS[cast(SourceKind, source)].read
    line = 0

    def located():
        nonlocal line
        for line, record in records:
            yield line, record

    try:
        yield from reader(located(), path)
        if line == 0:
            _skip(0, "empty input")
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
        reason = (
            str(exc)
            if isinstance(exc, ValueError)
            and str(exc)
            in {
                "missing parent entry",
                "duplicate entry identifier",
                "missing session header",
                "unsupported message role",
                "missing identifier",
                "missing message content",
            }
            else "malformed or unsupported record"
        )
        if (
            isinstance(exc, ValueError)
            and str(exc).startswith("line ")
            and str(exc).endswith(": invalid JSON")
        ):
            raise ValueError(f"{source}: {exc}") from None
        raise ValueError(f"{source}, record {line}: {reason}") from None
