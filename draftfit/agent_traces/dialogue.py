"""In-process conversation history for clients without isolated session resume."""

import json
import threading
from contextlib import closing, contextmanager
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, HTTPServer
from secrets import token_hex
from urllib.parse import urlsplit

from .invocation import normalize_message
from .loopback import frames, local_request, read_request
from .protocols import ROUTES, Stream, reply_for, require
from .spool import MAX_BATCH, encode


def _extend(client, request, history):
    field = "input" if client == "codex" else "messages"
    items = request[field]
    if client == "codex":
        require(
            not request.get("previous_response_id") and not request.get("conversation")
        )
        if isinstance(items, str):
            items = [{"role": "user", "content": items}]
    require(isinstance(items, list) and items)
    require(all(m.get("role") in ("system", "developer", "user") for m in items))
    final = normalize_message(items[-1])
    require(final["role"] == "user" and isinstance(final["content"], str))
    request[field] = [*items[:-1], *history, items[-1]]
    return {"role": "user", "content": final["content"]}


def _read_reply(client, response):
    require(response.status == 200)
    media = response.headers.get_content_type()
    if media == "text/event-stream":
        parser, reply = Stream(client), None
        body = bytearray()
        for frame, data in frames(response):
            body.extend(frame)
            if data:
                require(reply is None)
                reply = parser.event(data)
        require(reply is not None)
    else:
        require(media == "application/json")
        body = response.read(MAX_BATCH + 1)
        require(len(body) <= MAX_BATCH)
        reply = reply_for(client, json.loads(body))
    message = normalize_message(reply)
    require(message["role"] == "assistant" and not message.get("tool_calls"))
    require(isinstance(message["content"], str) and message["content"])
    return media, body, {"role": "assistant", "content": message["content"]}


class _Turn(BaseHTTPRequestHandler):
    """Relay exactly one complete text response to one ephemeral local profile."""

    timeout = 10

    def log_message(self, *args):
        pass

    def _reject(self, status):
        body = encode({"error": "Expected one complete local text exchange."})
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        server = self.server
        route = ROUTES[server.client]
        if not local_request(self) or self.path != server.prefix + route:
            return self._reject(404)
        if server.used:
            return self._reject(409)
        server.used = True
        try:
            _, request = read_request(self)
            user = _extend(server.client, request, server.history)
            raw = encode(request)
            require(len(raw) <= MAX_BATCH)
            with closing(
                HTTPConnection("127.0.0.1", server.upstream.port, timeout=300)
            ) as connection:
                connection.request(
                    "POST",
                    server.upstream.path + route,
                    raw,
                    {"Content-Type": "application/json"},
                )
                with connection.getresponse() as response:
                    media, body, reply = _read_reply(server.client, response)
        except (
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            RecursionError,
            OSError,
            HTTPException,
        ):
            return self._reject(502)
        self.send_response(200)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)
        server.pair = [user, reply]


@contextmanager
def forwarded_turn(client, origin, history):
    """Use a fresh capability per turn. Store neither client secrets nor responses on disk."""
    upstream = urlsplit(origin)
    require(
        upstream.hostname == "127.0.0.1"
        and upstream.port
        and client in ("codex", "hermes")
    )
    with HTTPServer(("127.0.0.1", 0), _Turn) as server:
        server.upstream = upstream
        server.client = client
        server.history = history
        server.used = False
        server.pair = None
        server.prefix = "/" + token_hex(16)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}
        )
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}{server.prefix}"
        finally:
            server.shutdown()
            thread.join()
        if not server.pair:
            raise ValueError("No complete response. This conversation cannot continue.")
        history.extend(server.pair)
