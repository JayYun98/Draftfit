"""Export token-only model invocations without guessing a chat template or target."""

from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from draftfit.artifacts import encode, save

from .tokenization import Replay

_ID_FIELDS = ("root_id", "session_id", "invocation_id", "attempt_id", "request_id")
_FILES = {"train": "train.jsonl", "dev": "eval.jsonl", "test": "test.jsonl"}


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Ambiguous duplicate JSON key.")
    return result


def _record(data):
    obj = json.loads(data, object_pairs_hook=_object)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object.")
    return obj


def _valid_id(value):
    return isinstance(value, str) and bool(value.strip())


def _policy(data):
    policy = _record(data)
    if set(policy) != {"root_splits", "target_identity", "max_length"}:
        raise ValueError(
            "Set root_splits, target_identity and max_length in the policy."
        )
    roots = policy["root_splits"]
    target = policy["target_identity"]
    limit = policy["max_length"]
    if (
        not isinstance(roots, dict)
        or not roots
        or not all(
            _valid_id(k) and isinstance(v, str) and v in _FILES
            for k, v in roots.items()
        )
    ):
        raise ValueError("Require one train, dev or test assignment for each root.")
    if (
        not isinstance(target, dict)
        or not target
        or not all(_valid_id(k) for k in target)
    ):
        raise ValueError("Set the expected target identity.")
    if type(limit) is not int or limit < 4:
        raise ValueError("Choose a max_length of at least four.")
    vocab_size = target.get("vocab_size", 2**31)
    if type(vocab_size) is not int or not 0 < vocab_size <= 2**31:
        raise ValueError(
            "Set a positive integral target vocab_size within the token ID range."
        )
    return roots, encode(target), limit, vocab_size


def _tokens(value, vocab_size):
    if (
        not isinstance(value, list)
        or not value
        or not all(type(i) is int and 0 <= i < vocab_size for i in value)
    ):
        raise ValueError("Expected nonempty native token IDs.")
    return value


def _completion(row, vocab_size):
    if "outputs" not in row:
        return _tokens(row["completion_token_ids"], vocab_size)
    outputs = row["outputs"]
    if (
        "completion_token_ids" in row
        or not isinstance(outputs, dict)
        or set(outputs) != {"0"}
    ):
        raise ValueError("Require a single unambiguous completion.")
    output = outputs["0"]
    if (
        output.get("finish_reason", row["finish_reason"]) != row["finish_reason"]
        or type(output.get("index", 0)) is not int
        or output.get("index", 0) != 0
        or output.get("error") is not None
    ):
        raise ValueError("Inconsistent output status.")
    return _tokens(output["token_ids"], vocab_size)


def _invocation(row, policy):
    roots, target, limit, vocab_size = policy
    identity = {k: row[k] for k in _ID_FIELDS}
    if not all(map(_valid_id, identity.values())):
        raise ValueError("Missing invocation identity.")
    role = roots[row["root_id"]]
    if role != row.get("split", role) or encode(row["target_identity"]) != target:
        raise ValueError("Target or partition mismatch.")
    if (
        row["finished"] is not True
        or row["error"] is not None
        or row["finish_reason"] != "stop"
    ):
        raise ValueError("Only successfully stopped invocations are accepted.")
    prefix = _tokens(row["prompt_token_ids"], vocab_size)
    completion = _completion(row, vocab_size)
    if len(completion) < 2 or len(prefix) + len(completion) >= limit:
        raise ValueError("Too short or beyond policy length.")
    replay = Replay(prefix + completion, len(prefix))
    key = json.dumps(
        {**identity, "target_identity": row["target_identity"]},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    sample = encode({"input_ids": replay.ids, "loss_mask": replay.loss_mask})
    return role, hashlib.sha256(key.encode()).hexdigest(), sample


def _write(source, policy, directory):
    counts = {k: 0 for k in _FILES}
    seen, requests, sessions = {}, {}, {}
    with ExitStack() as stack:
        writers = {
            k: stack.enter_context((directory / v).open("x", encoding="utf8"))
            for k, v in _FILES.items()
        }
        ledger = stack.enter_context(
            (directory / "index.jsonl").open("x", encoding="utf8")
        )
        for line, raw in enumerate(source, 1):
            if not raw.strip():
                continue
            try:
                row = _record(raw)
                role, key, sample = _invocation(row, policy)
            except (KeyError, TypeError, ValueError, AttributeError, RecursionError):
                raise ValueError(
                    f"Invalid native invocation at line {line}. Check IDs, target, split, status and token lengths."
                ) from None
            if sessions.setdefault(row["session_id"], role) != role:
                raise ValueError(f"Session spans multiple partitions at line {line}.")
            if requests.setdefault(row["request_id"], key) != key:
                raise ValueError(f"Conflicting request identity at line {line}.")
            digest = hashlib.sha256(sample.encode()).hexdigest()
            if key in seen:
                if seen[key] != digest:
                    raise ValueError(f"Conflicting token evidence at line {line}.")
                continue
            seen[key] = digest
            writers[role].write(sample + "\n")
            counts[role] += 1
            ledger.write(
                encode(
                    {
                        "id": key,
                        "split": role,
                        "line": counts[role],
                        "sample_sha256": digest,
                    }
                )
                + "\n"
            )
    if not seen:
        raise ValueError("No invocations to export.")
    return counts


def export_invocations(source, policy_file, output):
    policy = _policy(policy_file.read_bytes())
    if output.exists():
        raise FileExistsError("Choose a new export directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "tokens"
        stage.mkdir(mode=0o700)
        with source.open("rb") as rows:
            counts = _write(rows, policy, stage)
        manifest = {
            "counts": counts,
            "files": _FILES,
            "max_length": policy[2],
            "target_sha256": hashlib.sha256(policy[1].encode()).hexdigest(),
            "root_splits_sha256": hashlib.sha256(
                encode(policy[0]).encode()
            ).hexdigest(),
        }
        save(stage / "manifest.json", manifest)
        stage.rename(output)
    return manifest
