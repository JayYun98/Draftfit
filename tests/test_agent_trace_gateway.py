import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from draftfit.agent_traces.sources import read_calls


def fixture(client, streaming):
    messages = [{"role": "user", "content": "local fixture"}]
    request = {
        "model": "fixture",
        "tools": [{"name": "example"}],
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": streaming,
        "original_input_ids": [1, 2, 3],
    }
    if client == "codex":
        request.update(input=messages, instructions="use the fixture")
        reply = {
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "name": "example",
                    "arguments": "{}",
                    "call_id": "c",
                }
            ],
        }
        events = [
            {"type": "response.created"},
            {"type": "response.completed", "response": reply},
        ]
        route = "/v1/responses"
    elif client == "claude":
        request.update(messages=messages, system="use the fixture")
        block = {"type": "tool_use", "id": "c", "name": "example", "input": {"x": 2}}
        reply = {"role": "assistant", "content": [block], "stop_reason": "tool_use"}
        events = [
            {"type": "message_start", "message": {"role": "assistant", "content": []}},
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {**block, "input": {}},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": '{"x":2}'},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
            {"type": "message_stop"},
        ]
        route = "/v1/messages?beta=true"
    else:
        request.update(messages=messages)
        call = {
            "id": "c",
            "type": "function",
            "function": {"name": "example", "arguments": "{}"},
        }
        reply = {
            "choices": [
                {
                    "message": {"role": "assistant", "tool_calls": [call]},
                    "finish_reason": "tool_calls",
                }
            ]
        }
        events = [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": [{**call, "index": 0}]},
                        "finish_reason": None,
                    }
                ]
            },
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
            "[DONE]",
        ]
        route = "/v1/chat/completions"
    body = json.dumps(reply).encode()
    if streaming:
        body = b"".join(
            b"data: "
            + (e if isinstance(e, str) else json.dumps(e)).encode()
            + b"\r\n\r\n"
            for e in events
        )
    return route, json.dumps(request, indent=2).encode(), body


@contextmanager
def servers(client, body, streaming, pause=False, status=200):
    seen = []
    resume = threading.Event()

    class Upstream(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(
                (
                    self.path,
                    self.rfile.read(int(self.headers["Content-Length"])),
                    self.headers,
                )
            )
            self.send_response(status)
            self.send_header(
                "Content-Type", "text/event-stream" if streaming else "application/json"
            )
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if pause:
                first, rest = body.split(b"\r\n\r\n", 1)
                self.wfile.write(first + b"\r\n\r\n")
                resume.wait(5)
                self.wfile.write(rest)
            else:
                self.wfile.write(body)

        def log_message(self, *args):
            pass

    with (
        ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as upstream,
        tempfile.TemporaryDirectory() as tmp,
    ):
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        with subprocess.Popen(
            [
                sys.executable,
                "-m",
                "draftfit.agent_traces.gateway",
                "--client",
                client,
                "--session-id",
                "test-session",
                "--port",
                "0",
                "--upstream-port",
                str(upstream.server_port),
                "--output",
                tmp,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as proc:
            try:
                port = int(proc.stdout.readline().split(b":")[-1])
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    yield conn, Path(tmp, "otlp"), seen, resume
                finally:
                    conn.close()
            finally:
                resume.set()
                proc.terminate()
                _, logs = proc.communicate(timeout=5)
                assert b"secret-canary" not in logs
                upstream.shutdown()


class GatewayTests(unittest.TestCase):
    def test_clients_over_http_and_sse(self):
        for client in ("codex", "pi", "hermes", "claude", "opencode"):
            for streaming in (False, True):
                with self.subTest(client=client, streaming=streaming):
                    path, raw, body = fixture(client, streaming)
                    with servers(client, body, streaming, pause=streaming) as (
                        conn,
                        directory,
                        seen,
                        resume,
                    ):
                        conn.request(
                            "POST",
                            path,
                            raw,
                            {
                                "Content-Type": "application/json",
                                "Authorization": "Bearer secret-canary",
                                "X-Api-Key": "secret-canary",
                            },
                        )
                        res = conn.getresponse()
                        self.assertEqual(res.status, 200)
                        first = b""
                        if streaming:
                            first = res.readline()
                            self.assertTrue(first.startswith(b"data:"))
                            self.assertEqual(list(directory.glob("*.json")), [])
                            resume.set()
                        self.assertEqual(first + res.read(), body)
                        self.assertEqual(seen[0][:2], (path, raw))
                        self.assertNotIn("Authorization", seen[0][2])
                        self.assertNotIn("X-Api-Key", seen[0][2])
                        (file,) = directory.glob("*.json")
                        self.assertEqual(os.stat(file).st_mode & 0o777, 0o600)
                        self.assertNotIn(b"secret-canary", file.read_bytes())
                        span = json.loads(file.read_bytes())["resourceSpans"][0][
                            "scopeSpans"
                        ][0]["spans"][0]
                        attrs = {
                            a["key"]: a["value"]["stringValue"]
                            for a in span["attributes"]
                        }
                        self.assertEqual(attrs["draftfit.request.body"].encode(), raw)
                        self.assertEqual(attrs["draftfit.response.body"].encode(), body)
                        (call,) = read_calls("otel", file)
                        self.assertEqual(call["session_id"], "test-session")
                        self.assertEqual(call["provenance"]["client"], client)
                        self.assertEqual(
                            call["provenance"]["started_ns"],
                            int(span["startTimeUnixNano"]),
                        )
                        self.assertEqual(
                            call["response"]["tool_calls"][0]["function"]["name"],
                            "example",
                        )
                        self.assertEqual(call["original_input_ids"], [1, 2, 3])
                        self.assertEqual(
                            call["chat_template_kwargs"], {"enable_thinking": False}
                        )
                        self.assertEqual(call["tools"], json.loads(raw)["tools"])

    def test_missing_terminal_is_visible_and_not_published(self):
        path, raw, body = fixture("pi", True)
        with servers("pi", body.split(b"data: [DONE]")[0], True) as (
            conn,
            directory,
            _,
            _,
        ):
            conn.request("POST", path, raw, {"Content-Type": "application/json"})
            with self.assertRaises(http.client.IncompleteRead):
                conn.getresponse().read()
            self.assertEqual(list(directory.glob("*.json")), [])

    def test_unpairable_json_and_upstream_error(self):
        path, raw, _ = fixture("codex", False)
        for status, expected in [(200, 502), (429, 429)]:
            with servers("codex", b'{"error":"busy"}', False, status=status) as (
                conn,
                directory,
                _,
                _,
            ):
                conn.request("POST", path, raw, {"Content-Type": "application/json"})
                res = conn.getresponse()
                self.assertEqual(res.status, expected)
                if status == 429:
                    self.assertEqual(res.read(), b'{"error":"busy"}')
                self.assertEqual(list(directory.glob("*.json")), [])

    def test_only_configured_route_and_self_contained_requests(self):
        for path, raw, expected in [
            ("http://localhost:80/v1/responses", b"{}", 404),
            ("/v1/responses", b'{"previous_response_id":"other"}', 400),
        ]:
            with servers("codex", b"", False) as (conn, _, seen, _):
                conn.request("POST", path, raw, {"Content-Type": "application/json"})
                self.assertIn(
                    conn.getresponse().status,
                    (expected, 403) if expected == 404 else (expected,),
                )
                self.assertFalse(seen)

    def test_full_spool_never_signals_success(self):
        path, raw, body = fixture("pi", True)
        with servers("pi", body, True) as (conn, directory, _, _):
            existing = directory / "existing.json"
            with existing.open("wb") as f:
                f.truncate(1 << 30)
            conn.request("POST", path, raw, {"Content-Type": "application/json"})
            with self.assertRaises(http.client.IncompleteRead) as error:
                conn.getresponse().read()
            self.assertNotIn(b"[DONE]", error.exception.partial)
            self.assertNotIn(b'"finish_reason": "tool_calls"', error.exception.partial)
            self.assertEqual(list(directory.glob("*.json")), [existing])

    def test_valid_request_and_reply_must_also_fit_one_collector_batch(self):
        path, raw, body = fixture("pi", False)
        request = json.loads(raw)
        request["messages"] = [{"role": "user", "content": "x" * (4 << 20)}]
        with servers("pi", body, False) as (conn, directory, _, _):
            conn.request(
                "POST", path, json.dumps(request), {"Content-Type": "application/json"}
            )
            self.assertEqual(conn.getresponse().status, 502)
            self.assertFalse(list(directory.glob("*.json")))

    def test_codex_completed_item_text_without_terminal_snapshot(self):
        path, raw, _ = fixture("codex", True)
        events = [
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "hello"}],
                },
            },
            {
                "type": "response.completed",
                "response": {"status": "completed", "output": []},
            },
        ]
        body = (
            b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
            + b"data: [DONE]\n\n"
        )
        with servers("codex", body, True) as (conn, directory, _, _):
            conn.request("POST", path, raw, {"Content-Type": "application/json"})
            self.assertEqual(conn.getresponse().read(), body)
            (file,) = directory.glob("*.json")
            (call,) = read_calls("otel", file)
            self.assertEqual(call["response"]["content"], "hello")
