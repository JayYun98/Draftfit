"""Stable private JSON artifacts shared by trace jobs and dataset consumers."""

from __future__ import annotations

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
