"""Declarative projection of one completed JSON model call into replay data."""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path

from .invocation import (
    Message,
    NormalizedCall,
    Rows,
    identifier,
    make_call,
    messages_for,
    skip,
)
from .observations import capture_attribute, complete_reasons

_FIELDS = (
    "session_id",
    "trace_id",
    "call_id",
    "parent_session_id",
    "messages",
    "response",
    "tools",
    "model",
    "chat_template",
    "chat_template_kwargs",
    "original_input_ids",
    "native_completion",
    "finish_reason",
    "stop_reason",
    "status",
    "completed",
    "partial",
)


def validate_field_map(fields: dict[str, str]) -> None:
    """Only named fields and literal object keys; no code or attribute access."""
    if not isinstance(fields, dict) or fields.keys() - set(_FIELDS):
        raise ValueError("Unknown destination in call field map.")
    for path in fields.values():
        if not isinstance(path, str) or not all(key.strip() for key in path.split(".")):
            raise ValueError("Use nonempty dotted paths in the call field map.")


def project(row: dict, fields: dict[str, str]) -> dict:
    projected = row.copy()
    for name, path in fields.items():
        value = row
        for key in path.split("."):
            value = value[key]
        projected[name] = value
    return projected


def _tool(tool: dict) -> None:
    if "id" in tool:
        tool["id"] = identifier(tool["id"])
    kind = tool.get("type", "function")
    if kind == "custom":
        payload = tool["custom"]
        if "id" not in tool or not isinstance(payload["input"], str):
            raise ValueError("Incomplete custom call")
    elif kind == "function":
        payload = tool["function"]
        if not isinstance(payload["arguments"], (dict, str)):
            raise ValueError("Incomplete function call")
    else:
        raise ValueError("Unsupported tool call")
    if not isinstance(payload["name"], str) or not payload["name"].strip():
        raise ValueError("Missing tool name")


def _validate_content(raw: dict) -> None:
    content = raw.get("content")
    if isinstance(content, list):
        if not content or not all(isinstance(block, dict) for block in content):
            raise ValueError("Expected content blocks")
    elif content is not None and not isinstance(content, str):
        raise ValueError("Expected text or content blocks")


def _message(raw: dict) -> Iterator[Message]:
    _validate_content(raw)
    for msg in messages_for(deepcopy(raw), preserve_fields=True):
        if msg["role"] != "assistant" and any(
            k in msg for k in ("tool_calls", "reasoning_content", "reasoning_details")
        ):
            raise ValueError("Expected assistant message")
        if msg["role"] != "tool" and "tool_call_id" in msg:
            raise ValueError("Expected tool result")
        for name in ("name", "reasoning_content"):
            if name in msg and not isinstance(msg[name], str):
                raise ValueError("Expected text")
        for name in ("reasoning_details", "tool_calls"):
            if name in msg and not (
                isinstance(msg[name], list)
                and all(isinstance(v, dict) for v in msg[name])
            ):
                raise ValueError("Expected objects")
        if msg["role"] == "tool" and "tool_call_id" not in msg:
            raise ValueError("Missing tool call ID")
        if "tool_call_id" in msg:
            msg["tool_call_id"] = identifier(msg["tool_call_id"])
        for tool in msg.get("tool_calls", []):
            _tool(tool)
        yield msg


def _metadata(row: dict) -> dict:
    if "tools" in row and not (
        isinstance(row["tools"], list)
        and all(isinstance(t, dict) for t in row["tools"])
    ):
        raise ValueError("Invalid tools")
    for key in ("model", "chat_template"):
        if key in row and not isinstance(row[key], str):
            raise ValueError("Invalid text field")
    for key in ("chat_template_kwargs", "original_input_ids", "native_completion"):
        if key in row:
            capture_attribute(key, row[key])
    if "native_completion" in row and not {"original_input_ids", "model"} <= row.keys():
        raise ValueError("Incomplete token evidence")
    return {name: row[name] for name in _FIELDS if name in row}


def _cast(row: dict, line: int) -> Iterator[NormalizedCall]:
    response = row["response"]
    if isinstance(response, str):
        response = {"role": "assistant", "content": response}
    if any(
        item.get("completed", True) is not True
        or item.get("partial", False) is not False
        or item.get("status", "completed") != "completed"
        or not complete_reasons(
            item[k] for k in ("finish_reason", "stop_reason") if k in item
        )
        for item in (row, response)
    ):
        skip(line, "incomplete generation")
        return
    messages = row["messages"]
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    if not isinstance(messages, list) or not messages:
        raise ValueError("Missing message prefix")
    prefix = [msg for raw in messages for msg in _message(raw)]
    (reply,) = _message(response)
    session = identifier(row["session_id"])
    for call in make_call(
        "calls",
        line,
        session,
        row.get("trace_id", session),
        row["call_id"],
        prefix,
        reply,
        "observed",
        _metadata(row),
    ):
        if "parent_session_id" in row:
            call["parent_session_id"] = identifier(row["parent_session_id"])
        yield call


def cast_calls(rows: Rows, _path: Path) -> Iterator[NormalizedCall]:
    """Validate one independent call at a time after field projection."""
    for line, row in rows:
        yield from _cast(row, line)
