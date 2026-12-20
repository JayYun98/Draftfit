"""The normalized invocation and message contract, independent of source formats."""

import warnings
from collections.abc import Iterable, Iterator
from copy import deepcopy
from typing import Literal, TypeAlias, TypedDict

from draftfit.artifacts import encode

SourceKind: TypeAlias = Literal[
    "codex", "claude", "pi", "transcript", "hermes", "langfuse", "otel", "calls"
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
    is_error: bool
    reasoning_content: str
    reasoning_details: list[ContentBlock]


class Message(_MessageFields):
    role: Role


class _EventEvidence(TypedDict, total=False):
    leading_text_event: Literal[True]
    contributor: str
    client: str
    started_ns: int
    event_ns: int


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
    native_completion: dict[str, JsonValue]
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


INCOMPLETE = {
    "length",
    "max_tokens",
    "error",
    "aborted",
    "content_filter",
    "incomplete",
}


class IncompleteCallWarning(UserWarning):
    """A record could not supply a usable prompt/response pair."""


def skip(line, reason):
    warnings.warn(f"line {line}: {reason}", IncompleteCallWarning, stacklevel=2)


def identifier(value):
    if (
        not isinstance(value, (str, int))
        or isinstance(value, bool)
        or not str(value).strip()
    ):
        raise ValueError("missing identifier")
    return str(value)


def _tool_status(raw):
    flags = [raw[k] for k in ("is_error", "isError") if k in raw]
    if any(type(value) is not bool for value in flags):
        raise ValueError("invalid tool error status")
    return {"is_error": True} if any(flags) else {}


def normalize_message(raw):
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
        msg.update(role="tool", tool_call_id=identifier(raw["toolCallId"]))
    if msg["role"] == "tool":
        msg.update(_tool_status(raw))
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


def messages_for(raw, *, preserve_fields=False):
    msg = normalize_message(raw)
    if isinstance(msg.get("content"), list) and msg["role"] != "tool":
        expanded = [
            normalize_message(m) for m in normalize_blocks(msg["role"], msg["content"])
        ]
        if preserve_fields:
            extras = {k: v for k, v in msg.items() if k not in ("role", "content")}
            if extras:
                if len(expanded) != 1 or expanded[0]["role"] != msg["role"]:
                    raise ValueError("Ambiguous block metadata")
                for key, value in extras.items():
                    if key in expanded[0] and encode(expanded[0][key]) != encode(value):
                        raise ValueError("Conflicting block metadata")
                    expanded[0][key] = value
        return expanded
    return [msg]


def make_call(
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
        skip(line, "missing prefix or assistant output")
        return
    call = NormalizedCall(
        source=source,
        session_id=identifier(session),
        trace_id=identifier(trace),
        call_id=identifier(key),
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
        "native_completion",
        "input_ids",
        "model",
    ):
        if metadata and metadata.get(name) is not None:
            call[name] = metadata[name]
    yield deepcopy(call)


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
                "tool_call_id": identifier(part.get("tool_use_id") or part.get("id")),
                **_tool_status(part),
                "content": part.get(
                    "content", part.get("response", part.get("result"))
                ),
            }
        elif typ in ("tool_use", "toolCall", "tool_call"):
            args = part.get("arguments", part.get("input"))
            calls.append(
                {
                    "type": "function",
                    "id": identifier(part["id"]),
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
