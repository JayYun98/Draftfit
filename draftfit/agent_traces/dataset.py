"""Prepare immutable, deduplicated training data from local producer files."""

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .formats import EXTENSIONS
from .selection import select_calls
from .storage import CallSnapshot, encode, save


def files(kind, path):
    path = path.resolve(strict=True)
    if path.is_file():
        yield path
    elif path.is_dir():
        for file in sorted(path.rglob("*")):
            if (
                file.suffix.lower() in EXTENSIONS[kind]
                and file.is_file()
                and file.resolve().is_relative_to(path)
            ):
                yield file
    else:
        raise ValueError("A registered trace source no longer exists.")


def source_files(source):
    path = Path(source["path"])
    if source["kind"] == "otel":
        from .team import INBOX

        if path.name == INBOX or (path / INBOX).is_dir():
            raise ValueError("Use --team or register individual member folders.")
        if path.parent.name == INBOX and source.get("contributor") != path.name:
            raise ValueError(
                "Match the registered team folder with its contributor ID."
            )
    if not source.get("project_cwd"):
        yield from files(source["kind"], path)
        return
    project = Path(source["project_cwd"])
    matches = []
    for log in path.rglob("rollout-*.jsonl"):
        if not log.is_file() or not log.resolve().is_relative_to(path):
            continue
        with log.open("rb") as stream:
            try:
                header = json.loads(stream.readline())
            except (ValueError, UnicodeError):
                continue
        if isinstance(header, dict) and header.get("type") == "session_meta":
            cwd = header.get("payload", {}).get("cwd")
            if isinstance(cwd, str) and Path(cwd).resolve() == project:
                matches.append((log.stat().st_mtime_ns, log))
    for _, log in sorted(matches, reverse=True)[: source["recent_sessions"]]:
        yield log


def _merge_record(old, incoming):
    # A retransmission can move lines. A span and a log can supplement
    # each other's clocks, but never each other's prompt or answer.
    prior = json.loads(old)
    left, right = prior.pop("provenance"), incoming.pop("provenance")
    line = min(left.pop("line"), right.pop("line"))
    if prior != incoming or any(
        left[k] != right[k] for k in left.keys() & right.keys()
    ):
        raise ValueError("Two source records disagree about the same call.")
    return {**prior, "provenance": {**left, **right, "line": line}}


def _index_call(index, call):
    key = tuple(str(call[k]) for k in ("session_id", "trace_id", "call_id"))
    old = index.execute(
        "SELECT body FROM calls WHERE session=? AND trace=? AND call=?", key
    ).fetchone()
    if old:
        call = _merge_record(old[0], call)
    info = call["provenance"]
    clock = info.get("started_ns", info.get("event_ns"))
    index.execute(
        "INSERT OR REPLACE INTO calls VALUES(?,?,?,?,?)",
        (*key, clock, encode(call)),
    )


_ORDERED = "SELECT body FROM calls ORDER BY session, clock IS NULL, clock, trace, call"


def snapshot(sources, folder):
    from .lineage import resolve_pi_file, scope_call
    from .sources import read_calls

    hasher = hashlib.sha256()
    pi_files = {}
    has_parent_refs = False
    with (
        TemporaryDirectory(dir=folder) as temp,
        closing(sqlite3.connect(Path(temp) / "index.db")) as index,
    ):
        index.execute(
            "CREATE TABLE calls (session, trace, call, clock, body, PRIMARY KEY(session, trace, call)) WITHOUT ROWID"
        )
        owners = {}
        for source in sources:
            contributor = source.get("contributor")
            for path in source_files(source):
                if owners.setdefault(path.resolve(), contributor) != contributor:
                    raise ValueError(
                        "The same trace file cannot belong to two contributors."
                    )
                for raw in read_calls(source["kind"], path):
                    call = scope_call(raw, contributor)
                    if ref := call.pop("session_file_ref", None):
                        pi_files.setdefault(ref, set()).add(call["session_id"])
                    has_parent_refs |= "parent_session_ref" in call
                    _index_call(index, call)
        count, sessions = index.execute(
            "SELECT count(*),count(distinct session) FROM calls"
        ).fetchone()
        if not count:
            raise ValueError(
                "No completed model responses were found in the selected sources."
            )
        with (folder / "calls.jsonl").open("xb") as stream:
            for (body,) in index.execute(_ORDERED):
                if has_parent_refs:
                    call = json.loads(body)
                    if ref := call.pop("parent_session_ref", None):
                        call["parent_session_id"] = resolve_pi_file(pi_files, ref)
                        body = encode(call)
                line = body.encode() + b"\n"
                hasher.update(line)
                stream.write(line)
    return {
        "call_count": count,
        "session_count": sessions,
        "snapshot_sha256": hasher.hexdigest(),
    }


@dataclass(frozen=True)
class PreparedSnapshot:
    calls: CallSnapshot
    lineage: CallSnapshot | None
    imported_digest: str
    summary: dict

    def discard_duplicate(self):
        self.calls.path.unlink()
        if self.lineage is not None:
            self.lineage.path.unlink()


def prepare_snapshot(sources, folder, *, text_tokenizer=None):
    """A supplied tokenizer selects long text; all source calls still establish lineage."""
    summary = snapshot(sources, folder)
    imported_digest = summary["snapshot_sha256"]
    selected = folder / "calls.jsonl"
    lineage = None
    if text_tokenizer is not None:
        original = folder / "all-calls.jsonl"
        selected.rename(original)
        lineage = CallSnapshot(original)
        selection = select_calls(original, selected, text_tokenizer)
        save(folder / "selection.json", selection)
        summary.update(
            imported_call_count=summary["call_count"],
            imported_session_count=summary["session_count"],
            call_count=selection["selected"],
            session_count=selection["sessions"],
            snapshot_sha256=selection["snapshot_sha256"],
            selection=selection,
        )
        if selection["sessions"] < 2:
            raise ValueError(
                "Need eligible long text responses from at least two independent sessions; see selection.json"
            )
    return PreparedSnapshot(CallSnapshot(selected), lineage, imported_digest, summary)
