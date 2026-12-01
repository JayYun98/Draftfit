"""Stream records from a local trace file and normalize them using its source format."""

import json
from collections.abc import Iterator
from pathlib import Path

from .formats import (
    EXTENSIONS,
    IncompleteCallWarning,
    NormalizedCall,
    SourceKind,
    _otel as _otel,  # Compatibility for the web fixture that consumes located rows.
    capture_attribute,
    normalize_blocks,
    normalize_otlp,
    normalize_records,
)

# Compatibility for the replay tokenizer until its import is migrated.
_blocks = normalize_blocks

__all__ = [
    "EXTENSIONS",
    "IncompleteCallWarning",
    "NormalizedCall",
    "SourceKind",
    "capture_attribute",
    "normalize_blocks",
    "normalize_otlp",
    "read_calls",
]


def _rows(path):
    with path.open("rb") as stream:
        for line, raw in enumerate(stream, 1):
            if raw.strip():
                try:
                    row = json.loads(raw)
                except (UnicodeError, ValueError):
                    raise ValueError(f"line {line}: invalid JSON") from None
                if not isinstance(row, dict):
                    raise ValueError(f"line {line}: expected an object")
                yield line, row


def _document(path):
    # One collector envelope or session is atomic; a JSON array can contain many.
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8-sig") as stream:
        buffer = ""

        def nonblank():
            nonlocal buffer
            buffer = buffer.lstrip()
            while not buffer:
                chunk = stream.read(65536)
                if not chunk:
                    break
                buffer = chunk.lstrip()

        nonblank()
        if not buffer.startswith("["):
            record = json.loads(buffer + stream.read())
            if not isinstance(record, dict):
                raise ValueError("expected an object")
            yield 1, record
            return
        buffer = buffer[1:]
        nonblank()
        index = 0
        while not buffer.startswith("]"):
            while True:
                try:
                    record, end = decoder.raw_decode(buffer)
                    break
                except json.JSONDecodeError:
                    chunk = stream.read(65536)
                    if not chunk:
                        raise ValueError("invalid JSON document") from None
                    buffer += chunk
            if not isinstance(record, dict):
                raise ValueError("expected an object")
            index += 1
            buffer = buffer[end:]
            nonblank()
            if not buffer.startswith((",", "]")):
                raise ValueError("invalid JSON document")
            yield index, record
            if buffer.startswith(","):
                buffer = buffer[1:]
                nonblank()
                if buffer.startswith("]"):
                    raise ValueError("invalid JSON document")
        buffer = buffer[1:]
        nonblank()
        if buffer:
            raise ValueError("invalid JSON document")


def read_calls(source: str, path: Path) -> Iterator[NormalizedCall]:
    """Yield normalized calls. Warn on incomplete pairs; never echo malformed records."""
    path = Path(path)
    records = _document(path) if path.suffix.lower() == ".json" else _rows(path)
    yield from normalize_records(source, records, path)
