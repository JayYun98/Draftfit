"""Run the trace CLI with disposable agents speaking their configured wire protocols."""

import io
import json
import shlex
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from draftfit.agent_traces.engine import Generation, model_input
from draftfit.agent_traces.replies import Answer
from draftfit.agent_traces.sources import read_calls
from draftfit.cli import main
from tests.test_agent_trace_serving import cli, running

CLIENTS = ("pi", "claude", "codex", "hermes", "opencode")
DIGEST = "a" * 64

AGENT = r"""
import json
import os
import sys
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlsplit

def option(flag):
    return sys.argv[sys.argv.index(flag) + 1]

client = Path(__file__).name
prompt = sys.argv[-1]
evidence = Path("evidence.txt")
reading = prompt.endswith("summarize")
assert evidence.exists() == reading
if reading:
    assert evidence.read_text() == "private evidence"
    assert evidence.name in prompt and "original.txt" not in prompt
    assert "private evidence" not in prompt
route = "/chat/completions"
field = "messages"
model = option("-m" if client in ("codex", "opencode") else "--model")
if client == "pi":
    folder = Path(os.environ["PI_CODING_AGENT_DIR"])
    assert folder.samefile(Path.cwd())
    config = json.loads((folder / "models.json").read_text())
    provider = config["providers"][option("--provider")]
    base = provider["baseUrl"]
    assert model in [m["id"] for m in provider["models"]]
    if reading:
        assert option("--tools") == "read"
    else:
        assert "--no-tools" in sys.argv
    if prompt in ("first", "second"):
        state = Path(option("--session"))
        assert state.resolve().is_relative_to(Path.cwd())
        assert state.exists() == (prompt == "second")
        state.touch()
elif client == "claude":
    base = os.environ["ANTHROPIC_BASE_URL"]
    route = "/v1/messages"
    assert option("--tools") == ("Read" if reading else "")
    if prompt == "first":
        Path("conversation").write_text(option("--session-id"))
    if prompt == "second":
        assert Path("conversation").read_text() == option("--resume")
    assert os.environ["ANTHROPIC_API_KEY"] == "draftfit-loopback"
elif client == "codex":
    options = dict(arg.split("=", 1) for arg in sys.argv[1:-1] if "=" in arg)
    provider = json.loads(options["model_provider"])
    prefix = "model_providers." + provider + "."
    base = json.loads(options[prefix + "base_url"])
    route = "/" + json.loads(options[prefix + "wire_api"])
    field = "input"
    assert not json.loads(options[prefix + "requires_openai_auth"])
    assert "--ignore-user-config" in sys.argv
    if reading:
        server = json.loads(options["mcp_servers.evidence.args"])[-1]
        assert Path(server).is_file() and Path(server).parent.samefile(Path.cwd())
        assert any(
            a == "--disable" and b == "shell_tool" for a, b in zip(sys.argv, sys.argv[1:])
        )
elif client == "hermes":
    base = option("--base_url")
    assert option("--enabled_toolsets") == ("file" if reading else "none")
else:
    config = json.loads(os.environ["OPENCODE_CONFIG_CONTENT"])
    provider, model = model.split("/")
    assert model in config["provider"][provider]["models"]
    base = config["provider"][provider]["options"]["baseURL"]
    assert config["permission"].get("*") == "deny"
    assert (config["permission"].get("read") == "allow") == reading
    assert ("--continue" in sys.argv) == (prompt == "second")

url = urlsplit(base)
if url.hostname != "127.0.0.1" or not url.port:
    raise SystemExit(8)
assert model == "draftfit-local"
body = {"model": model, field: [{"role": "user", "content": prompt}]}
conn = HTTPConnection("127.0.0.1", url.port, timeout=5)
conn.request("POST", url.path + route, json.dumps(body), {"Content-Type": "application/json"})
reply = conn.getresponse()
assert reply.status == 200 and b"local-answer" in reply.read()
conn.close()
"""


def generate(client, request, **_):
    answer = Answer("draftfit-local", "local-answer", 4, 2, True)
    return Generation(answer, model_input(client, request), {}, {})


class ClientContracts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="trace clients ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.capture = self.root / "capture"
        self.engine = SimpleNamespace(
            info=dict(
                mode="greedy-text", arm="adapted", draft_sha256=DIGEST, model="local"
            ),
            generate=generate,
        )
        scripts = self.root / "scripts"
        scripts.mkdir()
        for client in CLIENTS:
            path = self.root / client
            script = scripts / client
            script.write_text(AGENT)
            command = shlex.join([sys.executable, "-I", str(script)])
            path.write_text(f'#!/bin/sh\nexec {command} "$@"\n')
            path.chmod(0o700)

    def command(self, server, client, action="ask"):
        return [
            "trace",
            action,
            "--port",
            str(server.server_port),
            "--client-bin",
            f"{client}={self.root / client}",
            client,
        ]

    def calls(self):
        return [
            call
            for path in (self.capture / "otlp").glob("*.json")
            for call in read_calls("otel", path)
        ]

    def test_ask_only_records_enrolled_requests_with_their_own_client(self):
        with running(self.engine, self.capture) as server:
            main([*self.command(server, "pi"), "unrecorded"])
            self.assertEqual(self.calls(), [])
            for client in CLIENTS:
                with self.subTest(client=client):
                    main(
                        [
                            *self.command(server, client),
                            "--expect-draft",
                            DIGEST,
                            "--capture-session",
                            f"work:{client}",
                            "--",
                            f"ask {client}?",
                        ]
                    )
        calls = self.calls()
        self.assertCountEqual([c["provenance"]["client"] for c in calls], CLIENTS)
        for call in calls:
            name = call["provenance"]["client"]
            self.assertEqual(call["session_id"], f"work:{name}")
            self.assertEqual(
                call["messages"], [{"role": "user", "content": f"ask {name}?"}]
            )
            self.assertEqual(call["response"]["content"], "local-answer")

    def test_chat_resumes_the_same_conversation_until_exit(self):
        with running(self.engine, self.capture) as server:
            for client in CLIENTS:
                with (
                    self.subTest(client=client),
                    patch(
                        "sys.stdin", io.StringIO("first\n\nsecond\n/exit\nignored\n")
                    ),
                ):
                    main(
                        [
                            *self.command(server, client, "chat"),
                            "--capture-session",
                            client,
                        ]
                    )
        calls = self.calls()
        self.assertCountEqual([c["session_id"] for c in calls], CLIENTS * 2)
        for client in ("codex", "hermes"):
            (followup,) = [
                c for c in calls if c["session_id"] == client and len(c["messages"]) > 1
            ]
            self.assertEqual(
                followup["messages"],
                [
                    {"role": "user", "content": "first"},
                    {"role": "assistant", "content": "local-answer"},
                    {"role": "user", "content": "second"},
                ],
            )

    def test_read_requires_a_matching_tool_result_even_after_a_real_answer(self):
        source = self.root / "original.txt"
        source.write_text("private evidence")
        with running(self.engine, self.capture, tools=True) as server:
            for client in CLIENTS:
                with self.subTest(client=client):
                    self.refused(
                        [
                            *self.command(server, client),
                            "summarize",
                            "--read-file",
                            str(source),
                            "--capture-session",
                            "read:1",
                        ],
                        "matching file result",
                    )
        self.assertCountEqual(
            [(c["provenance"]["client"], c["session_id"]) for c in self.calls()],
            [(name, "read:1") for name in CLIENTS],
        )

    def refused(self, args, reason):
        errors = io.StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit) as failure:
            main(args)
        self.assertEqual(failure.exception.code, 2)
        self.assertIn(reason, errors.getvalue())

    def test_invalid_or_unavailable_options_never_start_the_agent(self):
        marker = self.root / "started"
        agent = self.root / "pi"
        agent.write_text(f"#!/bin/sh\n: > {shlex.quote(str(marker))}\n")
        with running(self.engine) as server:
            command = self.command(server, "pi")
            for args, reason in (
                ([" "], "nonempty"),
                (["--", "-p"], "dash"),
                (["ask", "--capture-session", ".."], "session ID"),
                (["ask", "--capture-session", "id"], "capture off"),
                (["ask", "--read-file", str(agent)], "reads are off"),
                (["ask", "--expect-draft", "b" * 64], "selected draft"),
                (["ask", "--client-bin", f"pi={agent}"], "once per"),
                (["ask", "--client-bin", "unknown=x"], "supported client"),
            ):
                with self.subTest(args=args):
                    self.refused([*command, *args], reason)
                    self.assertFalse(marker.exists())
            agent.unlink()
            self.refused([*command, "ask"], "PATH")

    def test_client_exit_and_missing_receipt_are_distinct_failures(self):
        agent = self.root / "pi"
        with running(self.engine) as server:
            command = [*self.command(server, "pi"), "question"]
            agent.write_text("#!/bin/sh\nexit 7\n")
            with self.assertRaises(SystemExit) as failure:
                main(command)
            self.assertEqual(failure.exception.code, 7)
            agent.write_text("#!/bin/sh\nexit 0\n")
            self.refused(command, "receipt")

    def test_install_pins_status_to_the_selected_server_and_executables(self):
        batch = self.root / "batch"
        batch.mkdir()
        dest = self.root / "commands"
        probe = [
            sys.executable,
            "-I",
            "-c",
            "import json,sys; print(json.dumps(sys.argv[1:]))",
        ]
        binaries = [f"--client-bin={name}={self.root / name}" for name in CLIENTS]
        with (
            running(self.engine) as server,
            patch(
                "draftfit.agent_traces.installation._installed_python",
                return_value=probe,
            ),
            patch(
                "draftfit.application.trace_serving.serving_artifact",
                return_value=({"device": "cpu"}, None, DIGEST),
            ),
        ):
            plan = cli(
                "install",
                "--batch",
                batch,
                "--output",
                dest,
                "--port",
                server.server_port,
                *binaries,
            )
            self.assertEqual(plan["clients"], dict.fromkeys(CLIENTS, True))
            args = json.loads(subprocess.check_output([dest / "status"], timeout=5))
            status = args[args.index("trace") + 1 :]
            (self.root / "hermes").unlink()
            self.assertEqual(
                cli(*status)["clients"], {**plan["clients"], "hermes": False}
            )
            self.engine.info["draft_sha256"] = "b" * 64
            self.refused(["trace", *status], "selected draft")
