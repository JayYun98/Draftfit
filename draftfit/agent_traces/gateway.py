"""Capture one opt-in local client's model HTTP exchanges as OTLP JSON."""

import argparse
import fcntl
import json
import os
import re
import secrets
import socket
import sys
import threading
import time
from contextlib import closing, contextmanager
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .collector import atomic_write, encode, private_dir
from .formats import capture_attribute, normalize_otlp

ROUTES = {
    "pi": "/v1/chat/completions",
    "hermes": "/v1/chat/completions",
    "codex": "/v1/responses",
    "claude": "/v1/messages",
}
LIMIT = 8 << 20
QUOTA = 1 << 30


def require(condition):
    if not condition:
        raise ValueError("unpairable generation")


def response_item(item):
    kind = item.get("type", "message")
    if kind == "message":
        return {"role": item["role"], "content": item["content"]}
    if kind in ("function_call", "custom_tool_call"):
        typ, arg = (
            ("function", "arguments")
            if kind == "function_call"
            else ("custom", "input")
        )
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": typ,
                    "id": item["call_id"],
                    typ: {"name": item["name"], arg: item[arg]},
                }
            ],
        }
    if kind in ("function_call_output", "custom_tool_call_output"):
        return {
            "role": "tool",
            "tool_call_id": item["call_id"],
            "content": item["output"],
        }
    if kind == "reasoning":
        return {"role": "assistant", "reasoning_details": [item], "content": ""}
    raise ValueError("unsupported response item")


def prefix_for(client, request):
    if client == "codex":
        require(
            not request.get("previous_response_id") and not request.get("conversation")
        )
        items = request["input"]
        prefix = (
            [{"role": "user", "content": items}]
            if isinstance(items, str)
            else [response_item(i) for i in items]
        )
        system = request.get("instructions")
    else:
        prefix = list(request["messages"])
        system = request.get("system")
    require(prefix)
    return ([{"role": "system", "content": system}] if system else []) + prefix


def reply_for(client, obj):
    if client == "codex":
        require(obj["status"] == "completed")
        parts = [response_item(i) for i in obj["output"]]
        reply = {"role": "assistant", "content": []}
        for p in parts:
            require(p["role"] == "assistant")
            if isinstance(p["content"], list):
                reply["content"].extend(p["content"])
            elif p["content"]:
                reply["content"].append({"type": "text", "text": p["content"]})
            for key in ("tool_calls", "reasoning_details"):
                if key in p:
                    reply.setdefault(key, []).extend(p[key])
        if not reply["content"]:
            reply["content"] = ""
        return reply
    if client == "claude":
        require(obj["stop_reason"] in ("end_turn", "stop_sequence", "tool_use"))
        return obj
    (choice,) = obj["choices"]
    require(choice["finish_reason"] in ("stop", "tool_calls"))
    return choice["message"]


class Stream:
    """Reduce provider events; a protocol terminal is required before publication."""

    def __init__(self, client):
        self.client = client
        self.message = {"role": "assistant", "content": ""}
        self.calls = {}
        self.finished = False
        self.started = False
        self.active_block = None
        self.fragments = 0
        self.evidence = {}
        self.items = {}

    def event(self, data):
        self.fragments += 1
        require(self.fragments <= 16384)
        if self.client in ("hermes", "pi") and data == b"[DONE]":
            require(self.finished)
            if self.calls:
                self.message["tool_calls"] = list(self.calls.values())
            return self.message
        obj = json.loads(data)
        require("error" not in obj)
        for record in (obj, obj.get("response"), obj.get("message")):
            if isinstance(record, dict):
                for field in (
                    "original_input_ids",
                    "input_ids",
                    "chat_template_kwargs",
                    "template_kwargs",
                ):
                    if field in record:
                        self.evidence[field] = record[field]
        kind = obj.get("type")
        if self.client == "codex":
            require(kind not in ("error", "response.failed", "response.incomplete"))
            if kind == "response.output_item.done":
                idx = obj["output_index"]
                require(idx not in self.items)
                self.items[idx] = obj["item"]
            if kind == "response.completed":
                final = obj["response"]
                if not final.get("output") and self.items:
                    final["output"] = [self.items[i] for i in range(len(self.items))]
                return reply_for(self.client, final)
        elif self.client == "claude":
            if kind == "message_start":
                require(not self.started)
                self.started = True
                self.message = obj["message"]
            elif kind == "content_block_start":
                require(
                    self.started
                    and self.active_block is None
                    and obj["index"] == len(self.message["content"])
                )
                self.active_block = obj["index"]
                self.message["content"].append(obj["content_block"])
            elif kind == "content_block_delta":
                idx, delta = obj["index"], obj["delta"]
                require(idx == self.active_block)
                block = self.message["content"][idx]
                key = {
                    "thinking_delta": "thinking",
                    "text_delta": "text",
                    "signature_delta": "signature",
                    "input_json_delta": "partial_json",
                }[delta["type"]]
                if key == "partial_json":
                    self.calls.setdefault(idx, []).append(delta[key])
                else:
                    block[key] = block.get(key, "") + delta[key]
            elif kind == "content_block_stop":
                idx = obj["index"]
                require(self.active_block == idx)
                self.active_block = None
                if idx in self.calls:
                    self.message["content"][idx]["input"] = json.loads(
                        "".join(self.calls.pop(idx))
                    )
            elif kind == "message_delta":
                self.message.update(obj["delta"])
                self.finished = bool(self.message.get("stop_reason"))
            elif kind == "message_stop":
                require(self.started and self.active_block is None and not self.calls)
                return reply_for(self.client, self.message)
            else:
                require(kind == "ping")
        else:
            for choice in obj["choices"]:
                require(choice["index"] == 0 and not self.finished)
                delta = choice["delta"]
                for key in ("content", "reasoning_content"):
                    if delta.get(key):
                        self.message[key] = self.message.get(key, "") + delta[key]
                for tc in delta.get("tool_calls") or []:
                    call = self.calls.setdefault(
                        tc["index"],
                        {"type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.get("id"):
                        call["id"] = tc["id"]
                    for k, v in tc.get("function", {}).items():
                        if v is not None:
                            call["function"][k] += v
                if choice["finish_reason"] is not None:
                    require(choice["finish_reason"] in ("stop", "tool_calls"))
                    self.finished = True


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
    for call in reply.get("tool_calls") or []:
        require(call["id"] and call[call["type"]]["name"])
    ident = secrets.token_hex(16)
    attrs = {
        "gen_ai.operation.name": "chat",
        "gen_ai.conversation.id": server.session,
        "gen_ai.request.model": request["model"],
        "gen_ai.input.messages": prefix,
        "gen_ai.output.messages": [reply],
        "draftfit.client": server.client,
        "draftfit.request.body": raw.decode("utf-8"),
        "draftfit.response.body": response.decode("utf-8"),
    }
    for canonical, alias in (
        ("chat_template_kwargs", "template_kwargs"),
        ("original_input_ids", "input_ids"),
    ):
        for record in (evidence, request):
            field = canonical if canonical in record else alias
            if field in record:
                attrs["draftfit." + canonical] = capture_attribute(
                    canonical, record[field]
                )
                break
    if "tools" in request:
        attrs["gen_ai.tool.definitions"] = request["tools"]
    span = {
        "traceId": ident,
        "spanId": secrets.token_hex(8),
        "name": "chat",
        "kind": 3,
        "startTimeUnixNano": str(started),
        "endTimeUnixNano": str(time.time_ns()),
        "attributes": [
            {
                "key": k,
                "value": {
                    "stringValue": v if isinstance(v, str) else encode(v).decode()
                },
            }
            for k, v in attrs.items()
        ],
    }
    batch = {
        "resourceSpans": [
            {"scopeSpans": [{"scope": {"name": "draftfit.gateway"}, "spans": [span]}]}
        ]
    }
    require(next(normalize_otlp(batch), None) is not None)
    data = encode(batch)
    dir_fd = os.open(server.directory, os.O_RDONLY)
    try:
        fcntl.flock(dir_fd, fcntl.LOCK_EX)
        size = len(data)
        for count, path in enumerate(server.directory.glob("*.json"), 1):
            size += path.stat().st_size
            require(count < 10000 and size <= QUOTA)
        atomic_write(server.directory / (ident + ".json"), data)
    finally:
        os.close(dir_fd)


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
