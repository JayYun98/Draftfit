"""Bounded file tools are available only through a per-run read profile."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from draftfit.agent_traces.clients import _get
from draftfit.agent_traces.engine import Generation
from draftfit.agent_traces.evidence_mcp import serve
from draftfit.agent_traces.read_profile import stage_text
from draftfit.agent_traces.replies import Answer
from tests.test_agent_trace_serving import QUESTION, RUN, post, running


def generation(name, arguments, ident="read-1"):
    call = dict(
        type="function",
        id=ident,
        function=dict(name=name, arguments=json.dumps(arguments)),
    )
    answer = Answer("local", "", 4, 2, True, call if name else None)
    return Generation(answer, QUESTION, {}, {})


class ReadProfileTests(unittest.TestCase):
    def test_mcp_ignores_notifications_and_never_accepts_a_path_or_second_read(self):
        inputs = [{"method": "notifications/initialized"}]
        for i, args in enumerate([{"path": "secret"}, {}, {}]):
            inputs.append(
                {
                    "method": "tools/call",
                    "id": i,
                    "params": {"name": "read_evidence", "arguments": args},
                }
            )
        out = io.StringIO()
        serve("only this", map(json.dumps, inputs), out)
        denied, accepted, repeated = map(json.loads, out.getvalue().splitlines())
        self.assertIn("error", denied)
        self.assertEqual(accepted["result"]["content"][0]["text"], "only this")
        self.assertIn("error", repeated)

    def test_file_question_uses_a_private_copy_of_only_regular_utf8_text(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "original"
            alias = root / "link"
            alias.symlink_to(source)
            for content in (b"", b"\x00", b"\xff", b"x" * 16385):
                source.write_bytes(content)
                with self.assertRaises(ValueError):
                    stage_text(source, root)
            source.write_text("read me")
            with self.assertRaises(OSError):
                stage_text(alias, root)
            stage_text(source, root)
            source.unlink()
            self.assertEqual((root / "evidence.txt").read_text(), "read me")

    def test_failed_read_results_do_not_count_as_evidence(self):
        from draftfit.agent_traces.invocation import messages_for
        from draftfit.agent_traces.read_profile import read_progress

        for message in (
            dict(
                role="user",
                content=[
                    dict(
                        type="tool_result",
                        tool_use_id="x",
                        content="denied",
                        is_error=True,
                    )
                ],
            ),
            dict(role="toolResult", toolCallId="x", content="denied", isError=True),
            dict(role="tool", tool_call_id="x", content="denied", is_error=True),
        ):
            with self.subTest(message=message):
                final = Generation(
                    Answer("local", "ok", 4, 2, True),
                    dict(messages=messages_for(message)),
                    {},
                    {},
                )
                with self.assertRaisesRegex(ValueError, "failed"):
                    read_progress("claude", {"read_id": "x"}, final)

    def test_read_routes_reject_unsafe_proposals_and_bind_the_real_tool_result(self):
        engine = SimpleNamespace(info={"model": "local"})
        path = f"/run/{RUN}/read/pi/v1/chat/completions"
        with running(engine) as server:
            self.assertEqual(post(server, path, QUESTION)[0], 404)
        with running(engine, tools=True) as server:
            for name, args in [
                ("read", {"path": "../evidence.txt"}),
                ("read", {"path": "evidence.txt", "command": "echo"}),
                ("write", {"path": "evidence.txt"}),
                ("read", {"path": "/etc/hosts"}),
            ]:
                engine.generate = lambda *a, **kw: generation(name, args)
                self.assertNotEqual(post(server, path, QUESTION)[0], 200)
            self.assertEqual(server.completed, 0)
            first = generation("read", {"path": "evidence.txt"})
            engine.generate = lambda *a, **kw: first
            self.assertEqual(post(server, path, QUESTION)[0], 200)
            self.assertNotEqual(post(server, path, QUESTION)[0], 200)
            result = {"role": "tool", "content": "first", "tool_call_id": "read-other"}
            final = Generation(
                Answer("local", "ok", 4, 2, True), dict(messages=[result]), {}, {}
            )
            engine.generate = lambda *a, **kw: final
            self.assertEqual(post(server, path, QUESTION)[0], 200)
            self.assertFalse(
                _get(server.server_port, "/receipts/" + RUN).get("read_returned")
            )
            result["tool_call_id"] = "read-1"
            self.assertEqual(post(server, path, QUESTION)[0], 200)
            self.assertTrue(
                _get(server.server_port, "/receipts/" + RUN)["read_returned"]
            )
