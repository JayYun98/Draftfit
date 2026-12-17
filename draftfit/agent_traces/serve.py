"""Serve one local model, with separate opt-ins for recording and tool calls."""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .capture import record_call
from .protocols import CHAT, MESSAGES, RESPONSES, ROUTES
from .replies import response_body
from .spool import MAX_BATCH, encode, private_dir

_DIRECT = {CHAT: "pi", MESSAGES: "claude", RESPONSES: "codex"}


@dataclass(frozen=True)
class Route:
    client: str
    session: str | None
    run: str | None
    tools: bool


def endpoint(path):
    """A recorded call must name its client and conversation on the wire."""
    if path.endswith(MESSAGES + "?beta=true"):
        path = path.removesuffix("?beta=true")
    match = re.fullmatch(
        r"(?:/run/([a-f0-9]{32}))?(/tools)?(?:/capture/([a-z]+)/([A-Za-z0-9_.:-]{1,128}))?(/v1/[^?]+)",
        path,
    )
    if not match:
        return None
    run, tools, client, session, route = match.groups()
    if client is None:
        client = _DIRECT.get(route)
    if not client or ROUTES.get(client) != route or session in (".", ".."):
        return None
    return Route(client, session, run, bool(tools))


class Service(ThreadingHTTPServer):
    daemon_threads = False
    allow_reuse_address = True

    def __init__(self, engine, port, capture=None, *, allow_tools=False):
        self.engine = engine
        self.spool = private_dir(private_dir(capture) / "otlp") if capture else None
        self.allow_tools = allow_tools
        self.slot = threading.Lock()
        self.receipts = OrderedDict()
        self.completed = 0
        self.captured = 0
        self.last = None
        super().__init__(("127.0.0.1", port), Handler)

    def handle_error(self, request, client_address):
        print("Local request failed.", file=sys.stderr, flush=True)

    def status(self):
        return {
            **self.engine.info,
            "capture_enabled": self.spool is not None,
            "tools_enabled": self.allow_tools,
            "supports_receipts": True,
            "completed": self.completed,
            "captured": self.captured,
            "last": self.last,
        }

    def execute(self, route, request):
        if not self.slot.acquire(blocking=False):
            return None
        try:
            started = time.time_ns()
            result = self.engine.generate(route.client, request, tools=route.tools)
            answer = result.answer
            capture = bool(
                route.session and answer.stopped and (answer.text or answer.tool)
            )
            if capture:
                record_call(
                    self.spool,
                    route.client,
                    route.session,
                    started,
                    {"model": self.engine.info["model"], **result.prompt},
                    result.prompt["messages"],
                    answer.message(),
                    result.evidence,
                )
            self._committed(route, result.stats, capture)
            return answer
        finally:
            self.slot.release()

    def _committed(self, route, stats, capture):
        self.completed += 1
        self.captured += int(capture)
        self.last = {**stats, "captured": capture}
        if route.run:
            old = self.receipts.get(route.run, {"completed": 0, "captured": 0})
            self.receipts[route.run] = dict(
                completed=old["completed"] + 1, captured=old["captured"] + int(capture)
            )
            self.receipts.move_to_end(route.run)
            if len(self.receipts) > 256:
                self.receipts.popitem(last=False)


class Handler(BaseHTTPRequestHandler):
    timeout = 15

    def log_message(self, *args):
        pass

    def _local(self):
        return (
            not self.headers.get_all("Origin")
            and len(self.headers.get_all("Host", [])) == 1
            and self.headers.get("Host")
            in (
                f"localhost:{self.server.server_port}",
                f"127.0.0.1:{self.server.server_port}",
            )
        )

    def _reply(self, code, data, media="application/json"):
        body = data if isinstance(data, bytes) else encode(data)
        self.send_response(code)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._local():
            return self._reply(403, {"error": "Local requests only."})
        if self.path == "/health":
            return self._reply(200, self.server.status())
        match = re.fullmatch(r"/receipts/([a-f0-9]{32})", self.path)
        if match:
            receipt = self.server.receipts.get(match[1])
            return self._reply(200 if receipt else 404, receipt or {})
        if self.path == "/v1/models":
            return self._reply(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.server.engine.info["model"],
                            "object": "model",
                            "owned_by": "local",
                        }
                    ],
                },
            )
        self._reply(404, {"error": "Unknown route."})

    def _read(self):
        lengths = self.headers.get_all("Content-Length", [])
        if (
            len(lengths) != 1
            or self.headers.get_all("Transfer-Encoding")
            or self.headers.get_content_type() != "application/json"
            or self.headers.get("Content-Encoding", "identity") != "identity"
        ):
            raise ValueError
        length = int(lengths[0])
        if not 0 < length <= MAX_BATCH:
            raise ValueError
        body = self.rfile.read(length)
        if len(body) != length:
            raise ValueError
        request = json.loads(body)
        if (
            not isinstance(request, dict)
            or not isinstance(request.get("model"), str)
            or not request["model"]
            or type(request.get("stream", False)) is not bool
        ):
            raise ValueError
        return request

    def do_POST(self):
        if not self._local():
            return self._reply(403, {"error": "Local requests only."})
        route = endpoint(self.path)
        if (
            route is None
            or (route.session and self.server.spool is None)
            or (route.tools and not self.server.allow_tools)
        ):
            return self._reply(404, {"error": "Unknown or disabled endpoint."})
        try:
            request = self._read()
            answer = self.server.execute(route, request)
            if answer is None:
                return self._reply(
                    429, {"error": "Local model is busy. Retry after this call."}
                )
            media, body = response_body(
                ROUTES[route.client], answer, request.get("stream", False)
            )
        except (
            KeyError,
            IndexError,
            ValueError,
            TypeError,
            AttributeError,
            RecursionError,
        ):
            return self._reply(
                400,
                {
                    "error": "Invalid text request or context limit. Check the model input."
                },
            )
        except Exception as exc:
            print(
                f"Generation failed ({type(exc).__name__}).",
                file=sys.stderr,
                flush=True,
            )
            return self._reply(500, {"error": "Generation or capture failed."})
        self._reply(200, body, media)


def serve(args):
    from .engine import Engine

    arm = args.arm or ("adapted" if args.batch else "target")
    engine = Engine(args.batch, arm, args.device, args.max_tokens, args.max_prompt)
    if args.expect_draft and (
        arm != "adapted" or engine.info["draft_sha256"] != args.expect_draft
    ):
        raise ValueError("The batch no longer matches the installed draft.")
    with Service(
        engine, args.port, args.capture, allow_tools=args.allow_tools
    ) as server:
        print(
            encode(
                {**engine.info, "url": f"http://127.0.0.1:{server.server_port}"}
            ).decode(),
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
