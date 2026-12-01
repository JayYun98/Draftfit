"""Import a private snapshot, then train once per distinct dataset and recipe."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

EXTENSIONS = {
    "transcript": {".json", ".jsonl"},
    "pi": {".jsonl"},
    "codex": {".jsonl"},
    "claude": {".jsonl"},
    "hermes": {".json", ".jsonl"},
    "langfuse": {".json", ".jsonl"},
    "otel": {".json", ".jsonl"},
}


def encode(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(encode(value), encoding="utf8")
    os.replace(temp, path)


def checkpoint_digest(directory):
    directory = Path(directory)
    config = directory / "config.json"
    weights = sorted(directory.glob("*.safetensors"))
    if not config.is_file() or not weights:
        return None
    digest = hashlib.sha256()
    for item in [config, *weights, *sorted(directory.glob("*.safetensors.index.json"))]:
        digest.update(item.name.encode())
        with item.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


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


class CallSnapshot:
    """Reopen an immutable sorted snapshot for each pass of the trainer."""

    def __init__(self, path):
        self.path = path

    def __iter__(self):
        with self.path.open(encoding="utf8") as stream:
            for line in stream:
                yield json.loads(line)


def snapshot(sources, folder):
    from .lineage import resolve_pi_file
    from .sources import read_calls

    hasher = hashlib.sha256()
    pi_files = {}
    has_parent_refs = False
    with (
        TemporaryDirectory(dir=folder) as temp,
        closing(sqlite3.connect(Path(temp) / "index.db")) as index,
    ):
        index.execute(
            "CREATE TABLE calls (session, trace, call, body, PRIMARY KEY(session, trace, call)) WITHOUT ROWID"
        )
        for source in sources:
            if source.get("managed") and source["kind"] == "langfuse":
                from .collector import sync

                sync(Path(source["path"]), None)
            for path in source_files(source):
                for call in read_calls(source["kind"], path):
                    key = tuple(
                        str(call[k]) for k in ("session_id", "trace_id", "call_id")
                    )
                    if ref := call.pop("session_file_ref", None):
                        pi_files.setdefault(ref, set()).add(call["session_id"])
                    has_parent_refs |= "parent_session_ref" in call
                    body = encode(call)
                    try:
                        index.execute("INSERT INTO calls VALUES(?,?,?,?)", (*key, body))
                    except sqlite3.IntegrityError:
                        (old,) = index.execute(
                            "SELECT body FROM calls WHERE session=? AND trace=? AND call=?",
                            key,
                        ).fetchone()
                        if old == body:
                            continue
                        prior = json.loads(old)
                        # Retransmitted observations can occupy a different row in a new envelope.
                        for item in (prior, call):
                            item.get("provenance", {}).pop("line", None)
                        if prior != call:
                            raise ValueError(
                                "Two source records disagree about the same call."
                            ) from None
        count, sessions = index.execute(
            "SELECT count(*),count(distinct session) FROM calls"
        ).fetchone()
        if not count:
            raise ValueError(
                "No completed model responses were found in the selected sources."
            )
        with (folder / "calls.jsonl").open("xb") as stream:
            for (body,) in index.execute(
                "SELECT body FROM calls ORDER BY session,trace,call"
            ):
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


def run(manifest):
    folder = manifest.parent
    config = json.loads(manifest.read_text())
    summary = snapshot(config["sources"], folder)
    recipe = config["recipe"]
    snapshot_path = folder / "calls.jsonl"
    lineage_path = snapshot_path
    digest = hashlib.sha256()
    if recipe in {"qwen3-4b-dspark", "qwen3-4b-dspark-heads"}:
        from .selection import select_calls, target_tokenizer

        lineage_path = folder / "all-calls.jsonl"
        snapshot_path.rename(lineage_path)
        selection = select_calls(lineage_path, snapshot_path, target_tokenizer())
        save(folder / "selection.json", selection)
        digest.update(summary["snapshot_sha256"].encode())
        summary.update(
            imported_call_count=summary["call_count"],
            imported_session_count=summary["session_count"],
            call_count=selection["selected"],
            session_count=selection["sessions"],
            snapshot_sha256=selection["snapshot_sha256"],
            selection=selection,
        )
        print("Trace selection: " + encode(selection), flush=True)
        if selection["sessions"] < 2:
            raise ValueError(
                "Need eligible long text responses from at least two independent sessions; see selection.json"
            )
    digest.update(encode(recipe).encode())
    if config.get("base_draft"):
        base = Path(config["base_draft"])
        settings = {"recipe": "qwen3-4b-dspark", "base_draft": str(base)}
        if recipe == "qwen3-4b-dspark-smoke":
            settings.update(
                max_length=128,
                max_steps=1,
                max_eval_steps=1,
                num_anchors=2,
                trainable="heads",
            )
        elif recipe == "qwen3-4b-dspark-heads":
            settings.update(
                max_length=512,
                max_steps=16,
                max_eval_steps=4,
                num_anchors=16,
                trainable="heads",
            )
        digest.update(encode(settings).encode())
        base_digest = checkpoint_digest(base)
        if base_digest is None:
            raise ValueError(
                "The base draft no longer contains config.json and model weights."
            )
        digest.update(base_digest.encode())
        recipe_file = folder / "recipe.json"
        save(recipe_file, settings)
        recipe = str(recipe_file)
    digest.update(summary["snapshot_sha256"].encode())
    for package in ("torch", "transformers"):
        digest.update(version(package).encode())
    for module in ("trainer.py", "tokenization.py", "lineage.py"):
        digest.update(Path(__file__).with_name(module).read_bytes())
    fingerprint = digest.hexdigest()
    summary["fingerprint"] = fingerprint
    previous_split = None
    previous = config.get("previous")
    if previous:
        receipt = json.loads(Path(previous).read_text())
        split_file = Path(receipt["output"]) / "session-split.json"
        if split_file.is_file():
            previous_split = json.loads(split_file.read_text())
        else:
            original = (
                receipt
                if receipt.get("training")
                else json.loads(
                    (Path(receipt["output"]).parent / "result.json").read_text()
                )
            )
            previous_split = original["training"]["split"]
        if (
            receipt["fingerprint"] == fingerprint
            and receipt.get("checkpoint_sha256")
            and checkpoint_digest(Path(receipt["output"]) / "checkpoint")
            == receipt["checkpoint_sha256"]
        ):
            save(
                folder / "result.json",
                {
                    **summary,
                    "unchanged": True,
                    "output": receipt["output"],
                    "checkpoint_sha256": receipt["checkpoint_sha256"],
                },
            )
            (folder / "calls.jsonl").unlink()
            if lineage_path != snapshot_path:
                lineage_path.unlink()
            return
    output = folder / "training"
    from .trainer import train_batch

    result = train_batch(
        CallSnapshot(folder / "calls.jsonl"),
        recipe,
        output,
        previous_split=previous_split,
        lineage_calls=(
            CallSnapshot(lineage_path) if lineage_path != snapshot_path else None
        ),
    )
    summary["checkpoint_sha256"] = checkpoint_digest(output / "checkpoint")
    if not summary["checkpoint_sha256"]:
        raise ValueError("The trainer did not write a reloadable checkpoint.")
    save(folder / "result.json", {**summary, "output": str(output), "training": result})


if __name__ == "__main__":
    os.umask(0o077)
    run(Path(sys.argv[1]))
