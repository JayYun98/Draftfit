"""OTLP/HTTP JSON signal envelopes shared by the receivers and file reader."""

from collections.abc import Iterator

_SIGNALS = {
    "/v1/traces": ("resourceSpans", "scopeSpans", "spans"),
    "/v1/logs": ("resourceLogs", "scopeLogs", "logRecords"),
}
OTLP_PATHS = frozenset(_SIGNALS)


def _objects(parent, field):
    items = parent.get(field)
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError(f"Expected {field} to be an array of objects.")
    return items


def records(batch: dict, path: str | None = None) -> Iterator[dict]:
    """Require one signal, matching the receiver path when supplied."""
    if not isinstance(batch, dict) or not batch:
        raise ValueError("Expected a nonempty OTLP object.")
    paths = [key for key, fields in _SIGNALS.items() if fields[0] in batch]
    if len(paths) != 1 or (path is not None and path != paths[0]):
        raise ValueError("Unexpected OTLP signal.")
    resources, scopes, entries = _SIGNALS[paths[0]]
    for resource in _objects(batch, resources):
        for scope in _objects(resource, scopes):
            yield from _objects(scope, entries)
