"""Receive local OTLP/HTTP JSON traces and logs or sync Langfuse generation observations."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError

from .langfuse import sync
from .otlp import OTLP_PATHS, records
from .spool import MAX_BATCH, atomic_write, digest, encode, private_dir, required_env
from .team import authorized, team_destination


def validate_batch(value, path="/v1/traces"):
    for _ in records(value, path):
        pass


def store_batch(directory, body, path="/v1/traces"):
    batch = json.loads(body)
    validate_batch(batch, path)
    data = encode(batch)
    atomic_write(directory / (digest(data) + ".json"), data)


def receiver(directory, token, port):
    return _listen(
        lambda header: directory if authorized(header, token) else None, port
    )


def _listen(destination, port):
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
            auth = self.headers.get_all("Authorization", [])
            directory = destination(auth[0]) if len(auth) == 1 else None
            if directory is None:
                return self.reply(401)
            if (
                self.headers.get_content_type() != "application/json"
                or self.headers.get("Content-Encoding", "identity") != "identity"
            ):
                return self.reply(415)
            lengths = self.headers.get_all("Content-Length", [])
            if self.headers.get_all("Transfer-Encoding") or len(lengths) != 1:
                return self.reply(411)
            try:
                length = int(self.headers["Content-Length"])
                if length < 0 or length > MAX_BATCH:
                    return self.reply(413)
                body = self.rfile.read(length)
                if len(body) != length:
                    return self.reply(400)
                store_batch(private_dir(directory), body, self.path)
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
    serve.add_argument(
        "--team",
        action="store_true",
        help="Use DRAFTFIT_TEAM_TOKENS for a separate spool per authenticated member",
    )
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
            if args.team:
                routes = team_destination(root, required_env("DRAFTFIT_TEAM_TOKENS"))
                listener = _listen(routes, args.port)
            else:
                listener = receiver(
                    private_dir(root / "otlp"),
                    required_env("DRAFTFIT_PRODUCER_TOKEN"),
                    args.port,
                )
            with listener as server:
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
