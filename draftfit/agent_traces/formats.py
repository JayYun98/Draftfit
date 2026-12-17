"""File adapter registry and native session history reconstruction."""

import hashlib
import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import cast

from .invocation import (
    INCOMPLETE,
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
]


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
                content = normalize_message(item)["content"]
                if not isinstance(content, str):
                    raise ValueError("unsupported assistant content")
                response["content"] += content
            else:
                custom = item["type"] == "custom_tool_call"
                tool = {
                    "id": identifier(item["call_id"]),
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
        calls = make_call(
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
            session = trace = identifier(p["id"])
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
                    prefix.append(normalize_message(item))
            usable = bool(prefix) and all(
                item.get("type") == "message"
                for item in p.get("replacement_history") or []
            )
            if not usable:
                skip(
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
                    identifier(p.get("call_id"))
                except ValueError:
                    if typ.endswith("_output"):
                        # The preceding response is still complete.
                        yield from flush()
                    else:
                        pending.clear()
                    usable = waiting = False
                    skip(line, "missing tool call linkage; skipping dependent calls")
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
                prefix.append(normalize_message(p))
            elif typ in ("function_call_output", "custom_tool_call_output"):
                yield from flush()
                waiting = True
                prefix.append(
                    normalize_message(
                        dict(
                            role="tool",
                            tool_call_id=identifier(p["call_id"]),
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
                skip(line, "unsupported response item; skipping dependent calls")
        elif kind == "event_msg" and p.get("type") in (
            "task_complete",
            "turn_complete",
        ):
            yield from flush()
        elif kind == "event_msg" and p.get("type") == "turn_aborted":
            if pending:
                skip(line, "aborted assistant output")
                pending.clear()
    yield from flush()
    if waiting:
        skip(line, "no assistant output at end of transcript")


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
        for call in make_call(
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
            session, nodes = identifier(row["id"]), {}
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
        key = identifier(key)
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
            identifier(sid)
            messages = messages_for(raw)
            ident = raw.get("id") or key
            if raw.get("stopReason", raw.get("stop_reason")) in INCOMPLETE or row.get(
                "isApiErrorMessage"
            ):
                skip(line, "unfinished assistant output")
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
            skip(line, "context boundary; earlier prefix unavailable")
        nodes[key] = parent, messages
        if assistant:
            waiting = False
            pending = key, line, ident, sid, raw
    if pending:
        yield from emit()
    if waiting:
        skip(line, "no completed assistant output at end of transcript")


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
    "transcript": _Format(_DOCUMENTS, _transcripts),
    "codex": _Format(_LINES, _codex),
    "pi": _Format(_LINES, lambda rows, path: _tree("pi", rows, path)),
    "claude": _Format(_LINES, lambda rows, _: _tree("claude", rows)),
    "hermes": _Format(_DOCUMENTS, _hermes),
    "langfuse": _Format(_DOCUMENTS, langfuse),
    "otel": _Format(_DOCUMENTS, lambda rows, _: otel(rows)),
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
