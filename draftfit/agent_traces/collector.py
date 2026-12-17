"""Receive local OTLP/HTTP JSON traces or sync Langfuse generation observations."""

import argparse
import base64
import hashlib
import hmac
import json
import os
import stat
import tempfile
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

MAX_BATCH = 8 * 1024 * 1024
MAX_PAGE = 32 * 1024 * 1024


def private_dir(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise ValueError("output must be an owned, private directory (chmod 700)")
    return path


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".pending-", delete=False
    ) as tmp:
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(tmp.name, path)
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def encode(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def required_env(name):
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"set {name}")
    return value


def validate_batch(value):
    if not isinstance(value, dict) or not isinstance(value.get("resourceSpans"), list):
        raise ValueError("expected resourceSpans")
    for resource in value["resourceSpans"]:
        if not isinstance(resource, dict) or not isinstance(
            resource.get("scopeSpans"), list
        ):
            raise ValueError("expected scopeSpans")
        for scope in resource["scopeSpans"]:
            if not isinstance(scope, dict) or not isinstance(scope.get("spans"), list):
                raise ValueError("expected spans")
            if not all(isinstance(span, dict) for span in scope["spans"]):
                raise ValueError("expected span objects")


def store_batch(directory, body):
    batch = json.loads(body)
    validate_batch(batch)
    data = encode(batch)
    atomic_write(directory / (digest(data) + ".json"), data)


def authorized(header, token):
    return bool(token) and hmac.compare_digest(
        header.encode(), b"Bearer " + token.encode()
    )


def receiver(directory, token, port):
    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def log_message(self, *args):
            pass

        def reply(self, status):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def do_POST(self):
            if self.path != "/v1/traces":
                return self.reply(404)
            if not authorized(self.headers.get("Authorization", ""), token):
                return self.reply(401)
            if (
                self.headers.get_content_type() != "application/json"
                or self.headers.get("Content-Encoding", "identity") != "identity"
            ):
                return self.reply(415)
            if self.headers.get("Transfer-Encoding") or not self.headers.get(
                "Content-Length"
            ):
                return self.reply(411)
            try:
                length = int(self.headers["Content-Length"])
                if length < 0 or length > MAX_BATCH:
                    return self.reply(413)
                body = self.rfile.read(length)
                if len(body) != length:
                    return self.reply(400)
                store_batch(directory, body)
            except (ValueError, RecursionError):
                return self.reply(400)
            except OSError:
                return self.reply(503)
            self.reply(200)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def timestamp(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("timestamps must include a timezone")
    return dt.astimezone(timezone.utc)


def refresh_sources(sources):
    """Pull managed sources before snapshotting. File and push sources are already local."""
    for source in sources:
        if source.get("managed") and source["kind"] == "langfuse":
            sync(Path(source["path"]), None)


def sync(directory, since):
    """Upsert generations into this spool and advance its completed time window."""
    directory = private_dir(Path(directory))
    base = required_env("LANGFUSE_BASE_URL").rstrip("/")
    url = urlsplit(base)
    if (
        not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or not (
            url.scheme == "https"
            or (
                url.scheme == "http"
                and url.hostname in {"localhost", "127.0.0.1", "::1"}
            )
        )
    ):
        raise ValueError("use a Langfuse HTTPS URL or a loopback HTTP URL")
    public = required_env("LANGFUSE_PUBLIC_KEY")
    secret = required_env("LANGFUSE_SECRET_KEY")
    authorization = "Basic " + base64.b64encode(f"{public}:{secret}".encode()).decode()
    source = digest(encode([base, public]))
    checkpoint = directory / (".checkpoint-" + source)
    opener = build_opener(NoRedirect)
    lock_path = directory / (".lock-" + source)
    with os.fdopen(
        os.open(lock_path, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600), "w"
    ) as lock:
        import fcntl

        fcntl.flock(lock, fcntl.LOCK_EX)
        end = datetime.now(timezone.utc)
        previous = timestamp(checkpoint.read_text()) if checkpoint.exists() else None
        if since:
            start = timestamp(since)
        elif previous:
            start = previous - timedelta(minutes=10)
        else:
            start = end - timedelta(days=1)
        if start >= end or (previous and previous > end):
            raise ValueError("sync start or checkpoint is in the future")
        params = dict(
            type="GENERATION",
            fields="core,basic,io,model,usage,metadata",
            limit=50,
            fromStartTime=start.isoformat(),
            toStartTime=end.isoformat(),
        )

        def fetch(path, query=None):
            target = base + "/api/public/" + path
            if query:
                target += "?" + urlencode(query)
            request = Request(
                target,
                headers={"Authorization": authorization, "Accept": "application/json"},
            )
            with opener.open(request, timeout=30) as response:
                body = response.read(MAX_PAGE + 1)
            if len(body) > MAX_PAGE:
                raise ValueError("Langfuse page exceeds size limit")
            return json.loads(body)

        path = "v2/observations"
        seen = set()
        count = 0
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
            sessions = {}
            for row in page["data"]:
                if not isinstance(row, dict) or not all(
                    isinstance(row.get(k), str) and row[k] for k in ("id", "traceId")
                ):
                    raise ValueError("missing observation identity")
                if row.get("type") != "GENERATION":
                    raise ValueError("expected a Langfuse generation")
                if path == "observations":
                    trace_id = row["traceId"]
                    if trace_id not in sessions:
                        if trace_id in {".", ".."}:
                            raise ValueError("invalid Langfuse trace ID")
                        trace = fetch("traces/" + quote(trace_id, safe=""))
                        if (
                            not isinstance(trace, dict)
                            or trace.get("id") != trace_id
                            or "sessionId" not in trace
                        ):
                            raise ValueError("invalid Langfuse parent trace")
                        sessions[trace_id] = trace["sessionId"]
                    row["sessionId"] = sessions[trace_id]
                for field in ("input", "output"):
                    if isinstance(row.get(field), str):
                        try:
                            parsed = json.loads(row[field])
                        except ValueError:
                            continue
                        if isinstance(parsed, (dict, list)):
                            row[field] = parsed
                name = digest(encode([source, row["traceId"], row["id"]]))
                atomic_write(
                    directory / (name + ".json"), encode({"observations": [row]})
                )
                count += 1
            if path == "observations":
                meta = page["meta"]
                total = meta.get("totalPages")
                if (
                    meta.get("page") != params["page"]
                    or type(total) is not int
                    or total < 0
                ):
                    raise ValueError("invalid Langfuse page number")
                if params["page"] >= total:
                    break
                params["page"] += 1
                continue
            cursor = page["meta"].get("cursor")
            if cursor is None:
                break
            if not isinstance(cursor, str) or not cursor or cursor in seen:
                raise ValueError("invalid or repeated pagination cursor")
            seen.add(cursor)
            params["cursor"] = cursor
        atomic_write(checkpoint, end.isoformat().encode())
        return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="receive OTLP JSON on loopback")
    serve.add_argument("--port", type=int, default=4318)
    sync_cmd = commands.add_parser(
        "sync", help="fetch Langfuse generation observations"
    )
    sync_cmd.add_argument(
        "--since", help="override the checkpoint with an ISO timestamp"
    )
    for cmd in (serve, sync_cmd):
        cmd.add_argument(
            "--output", type=Path, required=True, help="private spool root"
        )
    args = parser.parse_args(argv)
    try:
        root = private_dir(args.output.expanduser())
        if args.command == "sync":
            count = sync(root / "langfuse", args.since)
            print(f"Synced {count} observations.")
        else:
            with receiver(
                private_dir(root / "otlp"),
                required_env("DRAFTFIT_PRODUCER_TOKEN"),
                args.port,
            ) as server:
                print(
                    f"Listening on http://127.0.0.1:{server.server_port}/v1/traces",
                    flush=True,
                )
                server.serve_forever()
    except HTTPError as exc:
        parser.exit(1, f"Langfuse HTTP {exc.code}; checkpoint unchanged.\n")
    except (URLError, OSError, ValueError, RecursionError) as exc:
        parser.exit(1, f"Collector error: {exc}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
