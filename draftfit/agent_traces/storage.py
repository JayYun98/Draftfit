"""Read a selected, immutable call snapshot without keeping it in memory."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .invocation import NormalizedCall


class CallSnapshot:
    """Reopen an immutable sorted snapshot for each pass of the trainer."""

    def __init__(self, path: Path):
        self.path = path

    def __iter__(self) -> Iterator[NormalizedCall]:
        with self.path.open(encoding="utf8") as stream:
            for line in stream:
                yield json.loads(line)
