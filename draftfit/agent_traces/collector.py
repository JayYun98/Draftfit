"""Receive local OTLP/HTTP JSON traces and logs or sync Langfuse generation observations."""

import argparse
import hmac
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError

from .langfuse import sync
from .otlp import OTLP_PATHS, records
from .spool import MAX_BATCH, atomic_write, digest, encode, private_dir, required_env


def validate_batch(value, path="/v1/traces"):
    for _ in records(value, path):
        pass


def store_batch(directory, body, path="/v1/traces"):
    batch = json.loads(body)
    validate_batch(batch, path)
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
            if self.path not in OTLP_PATHS:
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
                store_batch(directory, body, self.path)
            except (ValueError, RecursionError):
                return self.reply(400)
            except OSError:
                return self.reply(503)
            self.reply(200)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def refresh_sources(sources):
    """Pull managed sources before snapshotting. File and push sources are already local."""
    for source in sources:
        if source.get("managed") and source["kind"] == "langfuse":
            sync(Path(source["path"]), None)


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
