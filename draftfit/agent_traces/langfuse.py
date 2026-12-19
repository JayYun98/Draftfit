"""Pull a consistent generation window from the Langfuse API."""

import base64
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .spool import atomic_write, digest, encode, private_dir, required_env

MAX_PAGE = 32 * 1024 * 1024


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def timestamp(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("timestamps must include a timezone")
    return dt.astimezone(timezone.utc)


def _connection():
    base = required_env("LANGFUSE_BASE_URL").rstrip("/")
    url = urlsplit(base)
    local = url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}
    if (
        not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or not (local or url.scheme == "https")
    ):
        raise ValueError("use a Langfuse HTTPS URL or a loopback HTTP URL")
    public, secret = required_env("LANGFUSE_PUBLIC_KEY"), required_env(
        "LANGFUSE_SECRET_KEY"
    )
    header = "Basic " + base64.b64encode(f"{public}:{secret}".encode()).decode()
    opener = build_opener(NoRedirect)

    def fetch(path, query=None):
        target = base + "/api/public/" + path
        if query:
            target += "?" + urlencode(query)
        request = Request(
            target, headers={"Authorization": header, "Accept": "application/json"}
        )
        with opener.open(request, timeout=30) as response:
            body = response.read(MAX_PAGE + 1)
        if len(body) > MAX_PAGE:
            raise ValueError("Langfuse page exceeds size limit")
        return json.loads(body)

    return digest(encode([base, public])), fetch


def _pages(fetch, start, end):
    params = dict(
        type="GENERATION",
        fields="core,basic,io,model,usage,metadata",
        limit=50,
        fromStartTime=start.isoformat(),
        toStartTime=end.isoformat(),
    )
    path = "v2/observations"
    seen = set()
    while True:
        try:
            page = fetch(path, params)
        except HTTPError as exc:
            if exc.code != 404 or path != "v2/observations" or seen:
                raise
            exc.close()
            path = "observations"
            del params["fields"]
            params["page"] = 1
            continue
        if (
            not isinstance(page, dict)
            or not isinstance(page.get("data"), list)
            or not isinstance(page.get("meta"), dict)
        ):
            raise ValueError("invalid Langfuse page")
        legacy = path == "observations"
        yield page["data"], legacy
        meta = page["meta"]
        if legacy:
            total = meta.get("totalPages")
            if (
                meta.get("page") != params["page"]
                or type(total) is not int
                or total < 0
            ):
                raise ValueError("invalid Langfuse page number")
            if params["page"] >= total:
                return
            params["page"] += 1
        else:
            cursor = meta.get("cursor")
            if cursor is None:
                return
            if not isinstance(cursor, str) or not cursor or cursor in seen:
                raise ValueError("invalid or repeated pagination cursor")
            seen.add(cursor)
            params["cursor"] = cursor


def _session_id(fetch, trace_id):
    if trace_id in {".", ".."}:
        raise ValueError("invalid Langfuse trace ID")
    trace = fetch("traces/" + quote(trace_id, safe=""))
    if (
        not isinstance(trace, dict)
        or trace.get("id") != trace_id
        or "sessionId" not in trace
    ):
        raise ValueError("invalid Langfuse parent trace")
    return trace["sessionId"]


def _generations(fetch, start, end):
    for rows, legacy in _pages(fetch, start, end):
        sessions = {}
        for row in rows:
            if not isinstance(row, dict) or not all(
                isinstance(row.get(k), str) and row[k] for k in ("id", "traceId")
            ):
                raise ValueError("missing observation identity")
            if row.get("type") != "GENERATION":
                raise ValueError("expected a Langfuse generation")
            if legacy:
                key = row["traceId"]
                if key not in sessions:
                    sessions[key] = _session_id(fetch, key)
                row["sessionId"] = sessions[key]
            for field in ("input", "output"):
                if isinstance(row.get(field), str):
                    try:
                        parsed = json.loads(row[field])
                    except ValueError:
                        continue
                    if isinstance(parsed, (dict, list)):
                        row[field] = parsed
            yield row


def sync(directory, since):
    """Serialize per-source imports; advance the checkpoint only after a complete window."""
    import fcntl

    directory = private_dir(Path(directory))
    source, fetch = _connection()
    checkpoint = directory / (".checkpoint-" + source)
    lock_path = directory / (".lock-" + source)
    with os.fdopen(
        os.open(lock_path, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600), "w"
    ) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        end = datetime.now(timezone.utc)
        previous = timestamp(checkpoint.read_text()) if checkpoint.exists() else None
        start = (
            timestamp(since)
            if since
            else (
                previous - timedelta(minutes=10)
                if previous
                else end - timedelta(days=1)
            )
        )
        if start >= end or (previous and previous > end):
            raise ValueError("sync start or checkpoint is in the future")
        count = 0
        for row in _generations(fetch, start, end):
            name = digest(encode([source, row["traceId"], row["id"]]))
            atomic_write(directory / (name + ".json"), encode({"observations": [row]}))
            count += 1
        atomic_write(checkpoint, end.isoformat().encode())
        return count
