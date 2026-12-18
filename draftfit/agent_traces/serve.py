"""Serve one local model, with separate opt-ins for recording and tool calls."""

from __future__ import annotations

import re
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .capture import Capture
from .loopback import local_request, read_request
from .protocols import CHAT, MESSAGES, RESPONSES, ROUTES
from .read_profile import read_progress
from .replies import response_body
from .spool import encode, private_dir

_DIRECT = {CHAT: "pi", MESSAGES: "claude", RESPONSES: "codex"}


@dataclass(frozen=True)
class Route:
    client: str
    session: str | None
    run: str | None
    tools: bool
    read: bool = False


def endpoint(path):
    """A recorded call must name its client and conversation on the wire."""
    if path.endswith(MESSAGES + "?beta=true"):
        path = path.removesuffix("?beta=true")
    read = re.fullmatch(
        r"/run/([a-f0-9]{32})/read/([a-z]+)(?:/capture/([A-Za-z0-9_.:-]{1,128}))?(/v1/[^?]+)",
        path,
    )
    if read:
        run, client, session, route = read.groups()
        if ROUTES.get(client) != route or session in (".", ".."):
            return None
        return Route(client, session, run, tools=False, read=True)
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

    def __init__(
        self, engine, port, capture=None, *, allow_tools=False, allow_read=False
    ):
        self.engine = engine
        self.spool = private_dir(private_dir(capture) / "otlp") if capture else None
        self.allow_tools = allow_tools
        self.allow_read = allow_read or allow_tools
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
            "read_enabled": self.allow_read,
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
            result = self.engine.generate(
                route.client, request, tools=route.tools or route.read
            )
            progress = {}
            if route.read:
                progress = read_progress(
                    route.client, self.receipts.get(route.run, {}), result
                )
            answer = result.answer
            if not answer.stopped:
                progress["incomplete"] = True
            capture = bool(
                route.session and answer.stopped and (answer.text or answer.tool)
            )
            if capture:
                Capture(
                    client=route.client,
                    session=route.session,
                    started=started,
                    request={"model": self.engine.info["model"], **result.prompt},
                    prefix=result.prompt["messages"],
                ).commit(self.spool, reply=answer.message(), evidence=result.evidence)
            self._committed(route, result.stats, capture, progress)
            return answer
        finally:
            self.slot.release()

    def _committed(self, route, stats, capture, progress):
        self.completed += 1
        self.captured += int(capture)
        self.last = {**stats, "captured": capture}
        if route.run:
            old = self.receipts.get(route.run, {"completed": 0, "captured": 0})
            self.receipts[route.run] = dict(
                old,
                completed=old["completed"] + 1,
                captured=old["captured"] + int(capture),
                **progress,
            )
            self.receipts.move_to_end(route.run)
            if len(self.receipts) > 256:
                self.receipts.popitem(last=False)


class Handler(BaseHTTPRequestHandler):
    timeout = 15

    def log_message(self, *args):
        pass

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
        if not local_request(self):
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

    def do_POST(self):
        if not local_request(self):
            return self._reply(403, {"error": "Local requests only."})
        route = endpoint(self.path)
        if (
            route is None
            or (route.session and self.server.spool is None)
            or (route.tools and not self.server.allow_tools)
            or (route.read and not self.server.allow_read)
        ):
            return self._reply(404, {"error": "Unknown or disabled endpoint."})
        try:
            _, request = read_request(self)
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


def _service(args):
    from .engine import Engine

    arm = args.arm or ("adapted" if args.batch or args.bundle else "target")
    engine = Engine(
        args.batch,
        arm,
        args.device,
        args.max_tokens,
        args.max_prompt,
        bundle=args.bundle,
        expected=args.expect_draft,
    )
    return Service(
        engine,
        args.port,
        args.capture,
        allow_tools=args.allow_tools,
        allow_read=args.allow_read,
    )


def launch(args):
    """Own the HTTP listener for one foreground chat; never attach to existing services."""
    from .clients import chat, require_client

    require_client(args)
    if (args.capture is None) != (args.capture_session is None):
        raise ValueError(
            "To record, supply both --capture DIR and --capture-session ID."
        )
    print("Loading the local model for this conversation…", file=sys.stderr, flush=True)
    with _service(args) as server:
        args.port = server.server_port
        worker = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}
        )
        worker.start()
        try:
            chat(args)
        finally:
            server.shutdown()
            worker.join()


def serve(args):
    with _service(args) as server:
        print(
            encode(
                {**server.engine.info, "url": f"http://127.0.0.1:{server.server_port}"}
            ).decode(),
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
