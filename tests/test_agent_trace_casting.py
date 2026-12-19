"""Exercise user-defined call layouts through the same importer as built-in agents."""

import io
import json
import tempfile
import unittest
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from draftfit.agent_traces.native import completion_evidence
from draftfit.agent_traces.sources import IncompleteCallWarning, read_calls
from draftfit.agent_traces.tokenization import (
    prompt_ids,
    tokenize_call,
    validate_snapshot,
)
from draftfit.application.trace_cli import main
from draftfit.data.qwen3_4b import TARGET


class CastingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "calls.jsonl"
        self.row = dict(
            session_id=0,
            call_id=42,
            messages="private prefix",
            response="private answer",
        )
        self.mapping = dict(
            session_id="session.id",
            call_id="id",
            messages="request.turns",
            response="answer",
        )
        self.external = dict(
            session={"id": 0},
            id=42,
            request={"turns": "private prefix"},
            answer="private answer",
        )

    def read(self, row, **kwargs):
        self.path.write_text(json.dumps(row))
        return list(read_calls("calls", self.path, **kwargs))

    def test_nested_fields_match_flat_input_across_json_and_jsonl(self):
        (canonical,) = self.read(self.row)
        self.assertEqual(canonical["session_id"], "0")
        self.assertEqual(
            canonical["response"], {"role": "assistant", "content": "private answer"}
        )
        self.path = self.path.with_suffix(".json")
        incoming = {
            **self.external,
            "source": "pi",
            "fidelity": "reconstructed",
            "provenance": {"contributor": "someone", "leading_text_event": True},
        }
        self.assertEqual(self.read([incoming], field_map=self.mapping), [canonical])
        config = self.path.with_name("fields.json")
        config.write_text(json.dumps(self.mapping))
        out = io.StringIO()
        with redirect_stdout(out):
            main(
                [
                    "inspect",
                    "--member",
                    "alice",
                    "calls",
                    str(self.path),
                    "--field-map",
                    str(config),
                ]
            )
        self.assertNotIn("private", out.getvalue())
        self.assertEqual(
            json.loads(out.getvalue())["calls_by_client_or_source"], {"calls": 1}
        )
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(
                [
                    "inspect",
                    "--source",
                    "pi",
                    str(self.path),
                    "--field-map",
                    str(config),
                ]
            )

    def test_history_and_only_current_response_are_supervised(self):
        from draftfit.training.dspark_replay import _tiny_models

        _, tokenizer, _ = _tiny_models()
        history = [
            {"role": "user", "content": "Read"},
            {
                "role": "assistant",
                "reasoning_content": "look",
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "t",
                        "function": {"name": "read", "arguments": {}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "t", "content": "private result"},
        ]
        row = dict(
            self.row, messages=history, parent_session_id=3, tools=[{"name": "read"}]
        )
        (call,) = self.read(row)
        self.assertEqual(call["messages"], history)
        self.assertEqual(call["parent_session_id"], "3")
        self.assertEqual(call["tools"], row["tools"])
        window = tokenize_call(call, tokenizer, 512)
        self.assertEqual(
            window.loss_mask,
            [0] * len(prompt_ids(call, tokenizer))
            + [1] * len(tokenizer.encode("private answer\n")),
        )
        self.assertEqual(
            tokenizer.decode(window.ids[window.prompt_length :]), "private answer\n"
        )

    def test_casting_never_establishes_native_parity(self):
        from draftfit.training.dspark_replay import _tiny_models

        _, tokenizer, _ = _tiny_models()
        tokenizer.eos_token = tokenizer.convert_ids_to_tokens(255)
        (call,) = self.read(self.row)
        with self.assertRaisesRegex(ValueError, "lacks native"):
            validate_snapshot([call], tokenizer)
        prompt = prompt_ids(call, tokenizer)
        evidence = completion_evidence(
            tokenizer, tokenizer.encode("private answer") + [255]
        )
        row = dict(
            self.row,
            model=TARGET,
            native_completion=evidence,
            original_input_ids=prompt,
        )
        self.assertEqual(
            validate_snapshot(self.read(row), tokenizer)["prompt_tokens"], len(prompt)
        )
        with self.assertRaisesRegex(ValueError, "Native token check failed"):
            validate_snapshot(
                self.read(dict(row, original_input_ids=prompt[1:])), tokenizer
            )

    def test_unsafe_casts_and_missing_paths_never_echo_payload(self):
        for extra in [
            dict(session_id=True),
            dict(session_id=" "),
            dict(messages=[{"role": "user", "content": []}]),
            dict(
                response=dict(role="assistant", content=1, reasoning_content="private")
            ),
            dict(messages=[dict(role="user", content="x", tool_call_id="t")]),
            dict(call_id=None),
            dict(original_input_ids=[True]),
            dict(original_input_ids=["1"]),
            dict(native_completion={}),
            dict(messages=[]),
            dict(messages=[dict(role="tool", content="private")]),
            dict(tools={}),
            dict(response={"role": "user", "content": "private"}),
            dict(
                response={
                    "role": "assistant",
                    "tool_calls": [{"function": {"name": "bad"}}],
                }
            ),
        ]:
            with (
                self.subTest(fields=list(extra)),
                self.assertRaisesRegex(ValueError, "calls, record 1") as exc,
            ):
                self.read(dict(self.row, **extra))
            self.assertNotIn("private", str(exc.exception))
        for fields in [
            dict(fidelity="private"),
            dict(response="x..y"),
            dict(messages=12),
            dict(response="missing.path"),
        ]:
            with self.subTest(fields=fields), self.assertRaises(ValueError) as exc:
                self.read(self.row, field_map=fields)
            self.assertNotIn("private", str(exc.exception))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", IncompleteCallWarning)
            self.assertEqual(self.read(dict(self.row, finish_reason="length")), [])
        self.assertEqual([w.category for w in caught], [IncompleteCallWarning])

    def test_mixed_message_fields_survive_and_conflicts_fail(self):
        reply = dict(
            role="assistant",
            name="planner",
            content=[
                dict(type="thinking", thinking="plan"),
                dict(type="text", text="now"),
            ],
            tool_calls=[
                dict(type="function", id="t", function={"name": "ls", "arguments": {}})
            ],
        )
        (call,) = self.read(dict(self.row, response=reply, finish_reason="tool_calls"))
        self.assertEqual(
            call["response"], dict(reply, content="now", reasoning_content="plan")
        )
        with self.assertRaises(ValueError):
            self.read(dict(self.row, response=dict(reply, reasoning_content="other")))

    def test_duplicate_tool_evidence_preserves_argument_types(self):
        reply = dict(
            role="assistant",
            content=[
                dict(type="tool_use", id="t", name="list", input={"flags": [True]})
            ],
            tool_calls=[
                dict(
                    type="function",
                    id="t",
                    function={"name": "list", "arguments": {"flags": [True]}},
                )
            ],
        )
        (call,) = self.read(dict(self.row, response=reply))
        self.assertIs(
            call["response"]["tool_calls"][0]["function"]["arguments"]["flags"][0], True
        )
        for untyped in (1, 1.0):
            reply["tool_calls"][0]["function"]["arguments"]["flags"] = [untyped]
            with self.assertRaises(ValueError):
                self.read(dict(self.row, response=reply))

    def test_unknown_stop_reasons_do_not_authorize_an_update(self):
        for key in ("finish_reason", "stop_reason"):
            for reason in ("max_output_tokens", "LENGTH", 1, True, "other"):
                with (
                    self.subTest(key=key, reason=reason),
                    warnings.catch_warnings(record=True) as caught,
                ):
                    warnings.simplefilter("always", IncompleteCallWarning)
                    self.assertEqual(self.read({**self.row, key: reason}), [])
                    self.assertEqual(
                        self.read(
                            dict(
                                self.row,
                                response={
                                    "role": "assistant",
                                    "content": "answer",
                                    key: reason,
                                },
                            )
                        ),
                        [],
                    )
                    self.assertEqual(
                        [w.category for w in caught], [IncompleteCallWarning] * 2
                    )

    def test_custom_tool_and_ambiguous_json(self):
        tool = dict(id=0, type="custom", custom={"name": "read", "input": "path"})
        response = dict(role="assistant", tool_calls=[tool])
        (call,) = self.read(dict(self.row, response=response))
        self.assertEqual(call["response"]["tool_calls"], [{**tool, "id": "0"}])
        for suffix in (".jsonl", ".json"):
            self.path = self.path.with_suffix(suffix)
            self.path.write_text('{"session_id":2,' + json.dumps(self.row)[1:])
            with self.assertRaises(ValueError) as exc:
                list(read_calls("calls", self.path))
            self.assertNotIn("private", str(exc.exception))
