"""Stable private JSON artifacts shared by trace jobs and dataset consumers."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .invocation import NormalizedCall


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


class CallSnapshot:
    """Reopen an immutable sorted snapshot for each pass of the trainer."""

    def __init__(self, path: Path):
        self.path = path

    def __iter__(self) -> Iterator[NormalizedCall]:
        with self.path.open(encoding="utf8") as stream:
            for line in stream:
                yield json.loads(line)


def _update_stream(digest, item):
    with item.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)


def file_digest(path):
    digest = hashlib.sha256()
    _update_stream(digest, path)
    return digest.hexdigest()


def local_target_digest(directory):
    """Cover the tokenizer, template and generation settings as well as weights."""
    digest = hashlib.sha256()
    for item in sorted(directory.rglob("*")):
        if item.is_file():
            digest.update(encode(item.relative_to(directory).as_posix()).encode())
            digest.update(file_digest(item).encode())
    return digest.hexdigest()


def checkpoint_digest(directory):
    directory = Path(directory)
    config = directory / "config.json"
    weights = sorted(directory.glob("*.safetensors"))
    if not config.is_file() or not weights:
        return None
    digest = hashlib.sha256()
    for item in [config, *weights, *sorted(directory.glob("*.safetensors.index.json"))]:
        digest.update(item.name.encode())
        _update_stream(digest, item)
    return digest.hexdigest()
