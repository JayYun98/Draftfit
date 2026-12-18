"""Keep Pi and Claude ancestry, compaction, and split assistant blocks together."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from .invocation import INCOMPLETE, identifier, make_call, messages_for, skip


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


def _pi_lineage(row, path):
    lineage = {}
    if not _PI_FILENAME.fullmatch(path.name):
        lineage["session_file_ref"] = _file_ref(path)
    parent = row.get("parentSession")
    if parent is not None:
        # Hash custom references without opening paths supplied by the producer.
        match = _PI_FILENAME.fullmatch(parent.replace("\\", "/").rsplit("/", 1)[-1])
        if match:
            lineage["parent_session_id"] = match[1]
        else:
            lineage["parent_session_ref"] = _file_ref(
                path.absolute().parent / Path(parent)
            )
    return lineage


def _history(nodes, parent):
    history = []
    while parent is not None:
        parent, messages = nodes[parent]
        history.extend(reversed(messages))
    return history[::-1]


def _compacted(nodes, parent, row):
    kept = []
    first = row["firstKeptEntryId"]
    while parent != first:
        if parent is None:
            raise ValueError("missing parent entry")
        parent, entries = nodes[parent]
        kept.extend(reversed(entries))
    kept.extend(reversed(nodes[first][1]))
    return [{"role": "user", "content": row["summary"]}, *reversed(kept)]


def _extend_message(previous, current):
    for field in ("content", "reasoning_content", "tool_calls"):
        if previous.get(field):
            extra = current.get(field)
            current[field] = previous[field] + extra if extra else previous[field]


@dataclass
class _Reply:
    key: str
    line: int
    ident: str
    session: str
    metadata: dict

    def emit(self, tree):
        parent, replies = tree.nodes[self.key]
        for call in make_call(
            tree.source,
            self.line,
            self.session,
            self.session,
            self.ident,
            _history(tree.nodes, parent),
            replies[0],
            "reconstructed",
            self.metadata,
        ):
            call.update(tree.lineage)
            yield call


class _History:
    def __init__(self, source):
        self.source = source
        self.pi = source == "pi"
        self.session = None
        self.nodes = {}
        self.lineage = {}
        self.waiting = False
        self.pending = None

    def flush(self):
        if self.pending:
            yield from self.pending.emit(self)
            self.pending = None

    def _messages(self, row, line):
        raw = row["message"]
        if raw.get("stopReason", raw.get("stop_reason")) in INCOMPLETE or row.get(
            "isApiErrorMessage"
        ):
            skip(line, "unfinished assistant output")
            return []
        return messages_for(raw)

    def _entry(self, row, message):
        key = row.get("id" if self.pi else "uuid")
        if not self.pi and not key and not message:
            return None, None
        key = identifier(key)
        parent = row.get("parentId" if self.pi else "parentUuid")
        if parent is not None and parent not in self.nodes:
            raise ValueError("missing parent entry")
        if key in self.nodes:
            raise ValueError("duplicate entry identifier")
        return key, parent

    def consume(self, line, row):
        typ = row["type"]
        message = typ == "message" if self.pi else typ in ("assistant", "user")
        key, parent = self._entry(row, message)
        if key is None:
            return
        messages = []
        if message:
            self.waiting = True
            sid = self.session if self.pi else row.get("sessionId")
            identifier(sid)
            messages = self._messages(row, line)
            ident = row["message"].get("id") or key
        assistant = len(messages) == 1 and messages[0]["role"] == "assistant"
        pending = self.pending
        if (
            pending
            and not self.pi
            and typ == "assistant"
            and pending.ident == ident
            and pending.session == sid
            and parent == pending.key
        ):
            parent, previous = self.nodes[parent]
            if assistant:
                _extend_message(previous[0], messages[0])
            else:
                # A terminal error applies to every block of this reply. Bypass
                # the prefix in descendants as well as dropping the pending call.
                self.pending = None
        elif message or self.pi:
            yield from self.flush()
        if self.pi and typ == "compaction":
            messages = _compacted(self.nodes, parent, row)
            parent = None
        elif self.pi and typ == "branch_summary":
            messages = [{"role": "user", "content": row["summary"]}]
        elif row.get("subtype") == "compact_boundary":
            parent = None
            skip(line, "context boundary; earlier prefix unavailable")
        self.nodes[key] = parent, messages
        if assistant:
            self.waiting = False
            self.pending = _Reply(key, line, ident, sid, row["message"])


def tree(source, rows, path=None):
    history = _History(source)
    for line, row in rows if history.pi else _claude_rows(rows):
        if history.pi and row["type"] == "session":
            yield from history.flush()
            history.nodes.clear()
            history.session = identifier(row["id"])
            history.lineage = _pi_lineage(row, path)
        else:
            yield from history.consume(line, row)
    yield from history.flush()
    if history.waiting:
        skip(line, "no completed assistant output at end of transcript")
