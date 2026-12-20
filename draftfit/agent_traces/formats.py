"""File adapter registry and native session history reconstruction."""

import hashlib
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import cast

from .casting import cast_calls, project, validate_field_map
from .codex import codex
from .history import tree
from .invocation import (
    IncompleteCallWarning,
    NormalizedCall,
    Rows,
    SourceKind,
    identifier,
    leading_text_before_tool,
    make_call,
    messages_for,
    normalize_blocks,
    normalize_message,
    skip,
)
from .observations import capture_attribute, langfuse, normalize_otlp, otel

__all__ = [
    "EXTENSIONS",
    "IncompleteCallWarning",
    "NormalizedCall",
    "SourceKind",
    "capture_attribute",
    "leading_text_before_tool",
    "normalize_blocks",
    "normalize_otlp",
    "normalize_records",
    "validate_field_map",
]


def _transcripts(rows: Rows, _path: Path) -> Iterator[NormalizedCall]:
    """Expand one ordered message history into causal assistant-text examples."""
    for line, row in rows:
        sid = identifier(row["session_id"])
        trace = identifier(row.get("trace_id", sid))
        history = []
        # Token IDs from an entire trajectory are not per-turn token evidence.
        metadata = {
            k: row[k]
            for k in ("model", "tools", "chat_template_kwargs", "chat_template")
            if k in row
        }
        for index, raw in enumerate(row["messages"]):
            for msg in messages_for(raw):
                if (
                    msg["role"] == "assistant"
                    and not msg.get("tool_calls")
                    and isinstance(msg.get("content"), str)
                    and msg["content"].strip()
                ):
                    yield from make_call(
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
            skip(line, "incomplete trajectory")
            continue
        trajectory = "conversations" in row
        sid = row.get("session_id") or row.get("id")
        if sid is None and trajectory:
            sid = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        identifier(sid)
        prefix = []
        if row.get("system_prompt") and not any(
            m.get("role") == "system" for m in row.get("messages", [])
        ):
            prefix.append(
                normalize_message(dict(role="system", content=row["system_prompt"]))
            )
        for index, raw in enumerate(row["conversations" if trajectory else "messages"]):
            if trajectory:
                role = {
                    "human": "user",
                    "gpt": "assistant",
                    "system": "system",
                    "tool": "tool",
                }[raw["from"]]
                msg = normalize_message(dict(role=role, content=raw["value"]))
            else:
                msg = normalize_message(raw)
                if isinstance(msg.get("tool_calls"), str):
                    msg["tool_calls"] = json.loads(msg["tool_calls"])
            if msg["role"] == "assistant":
                yield from make_call(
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
            skip(line, "session ends without an assistant reply")


@dataclass(frozen=True)
class _Format:
    extensions: frozenset[str]
    read: Callable[[Rows, Path], Iterator[NormalizedCall]]


_LINES = frozenset({".jsonl"})
_DOCUMENTS = _LINES | {".json"}
_FORMATS: dict[SourceKind, _Format] = {
    "calls": _Format(_DOCUMENTS, cast_calls),
    "transcript": _Format(_DOCUMENTS, _transcripts),
    "codex": _Format(_LINES, codex),
    "pi": _Format(_LINES, lambda rows, path: tree("pi", rows, path)),
    "claude": _Format(_LINES, lambda rows, _: tree("claude", rows)),
    "hermes": _Format(_DOCUMENTS, _hermes),
    "langfuse": _Format(_DOCUMENTS, langfuse),
    "otel": _Format(_DOCUMENTS, lambda rows, _: otel(rows)),
}
EXTENSIONS = MappingProxyType({kind: fmt.extensions for kind, fmt in _FORMATS.items()})


def normalize_records(
    source: str, records: Rows, path: Path, *, field_map: dict[str, str] | None = None
) -> Iterator[NormalizedCall]:
    """Dispatch located records with content-free errors; Pi uses the file location for lineage."""
    if source == "otlp":
        source = "otel"
    if source not in _FORMATS:
        raise ValueError("unsupported trace source")
    if field_map is not None and source != "calls":
        raise ValueError("Field mapping requires the calls source.")
    if field_map is not None:
        validate_field_map(field_map)
    reader = _FORMATS[cast(SourceKind, source)].read
    line = 0

    def located():
        nonlocal line
        for line, record in records:
            yield line, project(record, field_map) if field_map else record

    try:
        yield from reader(located(), path)
        if line == 0:
            skip(0, "empty input")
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
