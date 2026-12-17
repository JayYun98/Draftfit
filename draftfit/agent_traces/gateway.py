"""Capture one opt-in local client's model HTTP exchanges as OTLP JSON."""

import argparse
import json
import re
import socket
import sys
import threading
import time
from contextlib import closing, contextmanager
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .capture import record_call
from .collector import private_dir
from .protocols import ROUTES, Stream, prefix_for, reply_for, require

LIMIT = 8 << 20


def frames(response):
    total = 0
    frame = bytearray()
    while True:
        line = response.readline(LIMIT - total + 1)
        total += len(line)
        require(total <= LIMIT)
        if not line:
            require(not frame)
            return
        frame.extend(line)
        if line in (b"\r\n", b"\n"):
            data = [
                s[5:].removeprefix(b" ")
                for s in frame.splitlines()
                if s.startswith(b"data:")
            ]
            yield bytes(frame), b"\n".join(data)
            frame.clear()


def persist(server, started, raw, request, prefix, response, reply, evidence):
    record_call(
        server.directory,
        server.client,
        server.session,
        started,
        request,
        prefix,
        reply,
        evidence,
        raw=raw,
        response=response,
    )


class Gateway(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, *args):
        self.slots = threading.BoundedSemaphore(4)
        super().__init__(*args)

    def process_request(self, request, client_address):
        if self.slots.acquire(blocking=False):
            super().process_request(request, client_address)
        else:
            self.shutdown_request(request)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def handle_error(self, request, client_address):
        print("Gateway connection failed.", file=sys.stderr, flush=True)


@contextmanager
def socket_deadline(sock):
    def expire():
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    deadline = threading.Timer(300, expire)
    deadline.start()
    try:
        yield
    finally:
        deadline.cancel()


class Handler(BaseHTTPRequestHandler):
    timeout = 60
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def handle(self):
        with socket_deadline(self.connection):
            super().handle()

    def do_POST(self):
        self.close_connection = True
        self.streaming = False
        route = ROUTES[self.server.client]
        paths = (
            (route, route + "?beta=true")
            if self.server.client == "claude"
            else (route,)
        )
        if self.headers.get("Origin") or self.headers.get("Host") not in (
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
        ):
            return self.send_error(403)
        if self.path not in paths:
            return self.send_error(404)
        if (
            self.headers.get_content_type() != "application/json"
            or self.headers.get("Content-Encoding", "identity") != "identity"
            or self.headers.get_all("Transfer-Encoding")
            or len(self.headers.get_all("Content-Length", [])) != 1
        ):
            return self.send_error(400)
        try:
            length = int(self.headers["Content-Length"])
            require(0 < length <= LIMIT)
            started = time.time_ns()
            raw = self.rfile.read(length)
            require(len(raw) == length)
            request = json.loads(raw)
            prefix = prefix_for(self.server.client, request)
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
            return self.send_error(
                400, "Expected a self-contained JSON generation request"
            )
        try:
            with closing(
                HTTPConnection("127.0.0.1", self.server.upstream, timeout=60)
            ) as conn:
                headers = {
                    "Content-Type": "application/json",
                    "Accept-Encoding": "identity",
                }
                for k in ("Anthropic-Version", "Anthropic-Beta", "Accept"):
                    if k in self.headers:
                        headers[k] = self.headers[k]
                conn.connect()
                with socket_deadline(conn.sock):
                    conn.request("POST", self.path, raw, headers)
                    with conn.getresponse() as res:
                        self.relay(res, started, raw, request, prefix)
        except (
            ValueError,
            OSError,
            HTTPException,
            TypeError,
            LookupError,
            AttributeError,
            RecursionError,
        ):
            print(
                "Gateway could not complete and store the generation.",
                file=sys.stderr,
                flush=True,
            )
            if not self.streaming:
                self.send_error(502, "Generation could not be paired or stored")

    def begin(self, res, length=None):
        self.send_response(res.status)
        self.send_header(
            "Content-Type", res.headers.get("Content-Type", "application/octet-stream")
        )
        for key in ("Retry-After", "X-Request-Id", "Request-Id"):
            if res.getheader(key):
                self.send_header(key, res.getheader(key))
        self.send_header("Connection", "close")
        if length is None:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def chunk(self, data):
        if data:
            self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")

    def relay(self, res, started, raw, request, prefix):
        require(res.headers.get("Content-Encoding", "identity") == "identity")
        if res.status != 200 or res.headers.get_content_type() != "text/event-stream":
            body = res.read(LIMIT + 1)
            require(len(body) <= LIMIT)
            if res.getheader("Content-Length") is not None:
                require(len(body) == int(res.getheader("Content-Length")))
            if 200 <= res.status < 300:
                evidence = json.loads(body)
                reply = reply_for(self.server.client, evidence)
                persist(
                    self.server, started, raw, request, prefix, body, reply, evidence
                )
            self.begin(res, len(body))
            self.wfile.write(body)
            return
        stream = Stream(self.server.client)
        self.begin(res)
        self.streaming = True
        body = bytearray()
        held = bytearray()
        reply = None
        for frame, data in frames(res):
            body.extend(frame)
            if data and not (
                reply is not None
                and data == b"[DONE]"
                and self.server.client == "codex"
            ):
                require(reply is None)
                reply = stream.event(data)
            if reply is None and not stream.finished:
                self.chunk(frame)
            else:
                held.extend(frame)
        if res.getheader("Content-Length") is not None:
            require(len(body) == int(res.getheader("Content-Length")))
        require(reply is not None)
        persist(
            self.server, started, raw, request, prefix, body, reply, stream.evidence
        )
        self.chunk(held)
        self.wfile.write(b"0\r\n\r\n")


def create_gateway(client, session_id, upstream_port, port, output):
    if (
        client not in ROUTES
        or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", session_id)
        or not 1 <= upstream_port <= 65535
        or not 0 <= port <= 65535
        or port == upstream_port
    ):
        raise ValueError("Invalid client, session ID or port selection.")
    directory = private_dir(private_dir(output) / "otlp")
    server = Gateway(("127.0.0.1", port), Handler)
    if server.server_port == upstream_port:
        server.server_close()
        raise ValueError("Listener and upstream ports must differ.")
    server.client, server.session = client, session_id
    server.upstream, server.directory = upstream_port, directory
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", required=True, choices=ROUTES)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--upstream-port", required=True, type=int)
    parser.add_argument("--port", type=int, default=4319)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        server = create_gateway(
            args.client, args.session_id, args.upstream_port, args.port, args.output
        )
    except ValueError as exc:
        parser.error(str(exc))
    with server:
        print(f"Listening on 127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
