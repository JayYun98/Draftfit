import base64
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
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen

MODULE = "draftfit.agent_traces.collector"
PROMPT = [{"role": "user", "content": "hello"}]
REPLY = {"role": "assistant", "content": "world"}


@contextmanager
def langfuse_fixture(pages, requests):
    class API(BaseHTTPRequestHandler):
        def do_GET(self):
            target = urlsplit(self.path)
            requests.append(
                (target.path, parse_qs(target.query), self.headers["Authorization"])
            )
            status, page = pages.pop(0)
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(page).encode())

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), API) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


class CollectorTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.env = dict(os.environ, DRAFTFIT_PRODUCER_TOKEN="test-producer")

    def test_ambiguous_team_ownership_fails_without_printing_credentials(self):
        from draftfit.agent_traces.team import team_destination

        token = "canary-" + "1" * 32
        for spec in (
            json.dumps({"east": token, "west": token}),
            json.dumps({"../path": token}),
            '{"east":"%s","east":"%s"}' % (token, token + "2"),
            "[]",
            "{}",
            '{"east":"weak"}',
        ):
            with self.assertRaises(ValueError) as error:
                team_destination(self.root, spec)
            self.assertNotIn(token, str(error.exception))
        self.assertFalse(list(self.root.iterdir()))

    def test_authenticated_team_route_and_snapshot(self):
        from draftfit.agent_traces.dataset import snapshot
        from draftfit.agent_traces.team import team_sources

        members = {"east": "e" * 32, "west": "w" * 32}
        env = dict(self.env, DRAFTFIT_TEAM_TOKENS=json.dumps(members))
        span = {
            "traceId": "1" * 32,
            "spanId": "2" * 16,
            "attributes": [
                {"key": key, "value": {"stringValue": value}}
                for key, value in [
                    ("gen_ai.input.messages", json.dumps(PROMPT)),
                    ("gen_ai.output.messages", json.dumps([REPLY])),
                    ("draftfit.contributor", "west"),
                    ("gen_ai.conversation.id", "shared"),
                ]
            ],
        }
        payload = json.dumps(
            {"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]}
        ).encode()
        with subprocess.Popen(
            [
                sys.executable,
                "-m",
                MODULE,
                "serve",
                "--team",
                "--port",
                "0",
                "--output",
                str(self.root),
            ],
            env=env,
            stdout=subprocess.PIPE,
            text=True,
        ) as proc:
            try:
                endpoint = proc.stdout.readline().strip().split()[-1]
                for name in ("unregistered", "east", "east", "west"):
                    token = members.get(name, self.env["DRAFTFIT_PRODUCER_TOKEN"])
                    request = Request(
                        endpoint,
                        data=payload,
                        headers={
                            "Authorization": "Bearer " + token,
                            "Content-Type": "application/json",
                        },
                    )
                    if name not in members:
                        with self.assertRaises(HTTPError) as error:
                            urlopen(request, timeout=5)
                        self.assertEqual(error.exception.code, 401)
                        continue
                    with urlopen(request, timeout=5) as res:
                        self.assertEqual(res.status, 200)
            finally:
                proc.terminate()
                proc.wait(timeout=5)
        sources = team_sources(self.root)
        self.assertEqual([s["contributor"] for s in sources], ["east", "west"])
        with self.assertRaisesRegex(ValueError, "--team"):
            snapshot([dict(path=str(self.root), kind="otel")], self.root)
        (file,) = Path(sources[0]["path"]).glob("*.json")
        for contributor in (None, "west"):
            with self.assertRaisesRegex(ValueError, "contributor"):
                snapshot(
                    [dict(path=str(file), kind="otel", contributor=contributor)],
                    self.root,
                )
        self.assertEqual(snapshot(sources, self.root)["session_count"], 2)
        rows = [
            json.loads(row)
            for row in (self.root / "calls.jsonl").read_text().splitlines()
        ]
        self.assertEqual(
            [c["session_id"] for c in rows],
            ["df-member:east:shared", "df-member:west:shared"],
        )
        self.assertNotIn(members["east"], (self.root / "calls.jsonl").read_text())

    def test_otlp_exchange(self):
        from draftfit.agent_traces.sources import read_calls

        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                MODULE,
                "serve",
                "--port",
                "0",
                "--output",
                str(self.root),
            ],
            env=self.env,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            endpoint = proc.stdout.readline().strip().split()[-1]
            span = {
                "traceId": "1" * 32,
                "spanId": "2" * 16,
                "name": "chat",
                "attributes": [
                    {"key": key, "value": {"stringValue": json.dumps(value)}}
                    for key, value in [
                        ("gen_ai.input.messages", PROMPT),
                        ("gen_ai.output.messages", [REPLY]),
                    ]
                ],
            }
            batch = {"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]}

            def post(
                body, token="test-producer", path=endpoint, media="application/json"
            ):
                req = Request(
                    path,
                    data=json.dumps(body).encode(),
                    headers={"Authorization": "Bearer " + token, "Content-Type": media},
                )
                try:
                    with urlopen(req, timeout=5) as res:
                        return res.status
                except HTTPError as exc:
                    return exc.code

            self.assertEqual(post(batch, token="incorrect"), 401)
            logs = endpoint.removesuffix("traces") + "logs"
            record = {"resourceLogs": [{"scopeLogs": [{"logRecords": [span]}]}]}
            self.assertEqual(post(batch, path=endpoint + "/bad"), 404)
            self.assertEqual(post(batch, path=logs), 400)
            self.assertEqual(post(record), 400)
            self.assertEqual(post({**batch, **record}, path=logs), 400)
            self.assertEqual(post(record, path=logs, token="wrong"), 401)
            self.assertEqual(post(record, path=logs, media="text/plain"), 415)
            self.assertEqual(post({"resourceLogs": [{}]}, path=logs), 400)
            self.assertEqual(post(batch, media="application/x-protobuf"), 415)
            self.assertEqual(post({"resourceSpans": [None]}), 400)
            self.assertEqual(list((self.root / "otlp").iterdir()), [])
            self.assertEqual(post(batch), 200)
            self.assertEqual(post(batch), 200)
            (path,) = (self.root / "otlp").glob("*.json")
            self.assertEqual(json.loads(path.read_bytes()), batch)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            (call,) = read_calls("otel", path)
            self.assertEqual(call["response"]["content"], "world")
            self.assertEqual(post(record, path=logs), 200)
            self.assertEqual(post(record, path=logs), 200)
            (log_path,) = set(path.parent.glob("*.json")) - {path}
            self.assertEqual(list(read_calls("otel", log_path)), [call])

            from draftfit.agent_traces.dataset import snapshot

            source = {"kind": "otel", "path": str(path.parent)}
            self.assertEqual(snapshot([source], self.root)["call_count"], 1)
            from unittest.mock import patch

            from draftfit.agent_traces.forward import forward

            port = urlsplit(endpoint).port
            with self.assertRaisesRegex(ValueError, "401"):
                forward(path.parent, port)
            with patch.dict(os.environ, DRAFTFIT_PRODUCER_TOKEN="test-producer"):
                result = forward(path.parent, port, authenticated=True)
                self.assertEqual(result, {"batches": 2, "logs": 1, "spans": 1})
                self.assertEqual(set(path.parent.glob("*.json")), {path, log_path})
                link = path.parent / "a-link.json"
                link.symlink_to(path)
                with self.assertRaisesRegex(ValueError, "private"):
                    forward(path.parent, port, authenticated=True)
        finally:
            proc.terminate()
            proc.wait(5)
            proc.stdout.close()

    def test_langfuse_cursor_recovery_and_update(self):
        from draftfit.agent_traces.sources import read_calls

        row = {
            "id": "id/../unsafe",
            "traceId": "trace",
            "type": "GENERATION",
            "input": json.dumps(PROMPT),
            "output": json.dumps(REPLY),
        }
        first = (200, {"data": [row], "meta": {"cursor": "second"}})
        last = (200, {"data": [], "meta": {}})
        pages = [
            first,
            (503, {}),
            first,
            last,
            (200, {"data": [{**row, "output": "changed"}], "meta": {}}),
        ]
        requests = []
        with langfuse_fixture(pages, requests) as base:
            env = dict(
                self.env,
                LANGFUSE_BASE_URL=base,
                LANGFUSE_PUBLIC_KEY="public",
                LANGFUSE_SECRET_KEY="secret",
            )

            def run():
                return subprocess.run(
                    [sys.executable, "-m", MODULE, "sync", "--output", str(self.root)],
                    capture_output=True,
                    text=True,
                    env=env,
                )

            self.assertNotEqual(run().returncode, 0)
            store = self.root / "langfuse"
            self.assertFalse(list(store.glob(".checkpoint-*")))
            result = run()
            self.assertEqual(result.returncode, 0, result.stderr)
            (path,) = store.glob("*.json")
            (call,) = read_calls("langfuse", path)
            self.assertEqual(call["response"]["content"], "world")
            (check,) = store.glob(".checkpoint-*")
            checkpoint = check.read_text()
            self.assertEqual(run().returncode, 0)
        self.assertEqual(list(store.glob("*.json")), [path])
        self.assertEqual(
            json.loads(path.read_bytes())["observations"][0]["output"], "changed"
        )
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        path, query, auth = requests[-1]
        self.assertEqual(path, "/api/public/v2/observations")
        self.assertEqual(query["type"], ["GENERATION"])
        self.assertLess(query["fromStartTime"][0], checkpoint)
        self.assertGreater(
            query["fromStartTime"][0], requests[0][1]["fromStartTime"][0]
        )
        self.assertEqual(requests[1][1]["cursor"], ["second"])
        self.assertEqual(auth, "Basic " + base64.b64encode(b"public:secret").decode())

    def test_legacy_pages_join_parent_session_and_hold_checkpoint_on_failure(self):
        from unittest.mock import patch

        from draftfit.agent_traces.collector import sync
        from draftfit.agent_traces.sources import read_calls

        def page(n, trace):
            row = dict(
                id="gen", traceId=trace, type="GENERATION", input=PROMPT, output=REPLY
            )
            return 200, {"data": [row], "meta": {"page": n, "totalPages": 2}}

        def parent(trace):
            return 200, {"id": trace, "sessionId": "shared"}

        first = [(404, {}), page(1, "a/b"), parent("a/b"), page(2, "two")]
        replies = [*first, (503, {}), *first, parent("two"), (401, {})]
        requests = []
        with (
            langfuse_fixture(replies, requests) as base,
            patch.dict(
                os.environ,
                LANGFUSE_BASE_URL=base,
                LANGFUSE_PUBLIC_KEY="public",
                LANGFUSE_SECRET_KEY="secret",
            ),
        ):
            with self.assertRaises(HTTPError):
                sync(self.root, None)
            self.assertFalse(list(self.root.glob(".checkpoint-*")))
            self.assertEqual(sync(self.root, None), 2)
            calls = [
                call
                for p in self.root.glob("*.json")
                for call in read_calls("langfuse", p)
            ]
            self.assertEqual(
                {(c["trace_id"], c["session_id"]) for c in calls},
                {("a/b", "shared"), ("two", "shared")},
            )
            (checkpoint,) = self.root.glob(".checkpoint-*")
            before = checkpoint.read_bytes()
            with self.assertRaises(HTTPError) as error:
                sync(self.root, None)
            self.assertEqual(error.exception.code, 401)
            self.assertEqual(checkpoint.read_bytes(), before)
        self.assertFalse(replies)
        self.assertEqual(requests[2][0], "/api/public/traces/a%2Fb")
        self.assertEqual(requests[1][1]["page"], ["1"])
        self.assertEqual(requests[3][1]["page"], ["2"])
        self.assertNotIn("fields", requests[1][1])
        self.assertEqual(
            requests[1][1]["fromStartTime"], requests[3][1]["fromStartTime"]
        )

    def test_refuse_shared_output(self):
        self.root.chmod(0o755)
        command = [sys.executable, "-m", MODULE, "serve", "--output", str(self.root)]
        result = subprocess.run(command, capture_output=True, env=self.env, timeout=5)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "otlp").exists())
