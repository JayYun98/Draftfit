import json
import tempfile
import unittest
import warnings
from pathlib import Path

from draftfit.agent_traces.sources import IncompleteCallWarning, read_calls


def msg(role, content, **extra):
    return dict(role=role, content=content, **extra)


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "example.jsonl"

    def read(self, source, *rows):
        self.path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return read_calls(source, self.path)

    def test_langfuse_envelopes_distinguish_messages_from_json_text(self):
        user = msg("user", "ask")
        reply = msg("assistant", "answer")
        request = json.dumps({"systemPrompt": "instructions", "messages": [user]})
        outputs = [
            json.dumps({"choices": [{"message": reply, "finish_reason": "stop"}]}),
            json.dumps([reply]),
            json.dumps(reply),
            '{"answer": 42}',
            "{literal",
        ]
        records = [
            dict(type="generation", id=i, input=request, output=out)
            for i, out in enumerate(outputs)
        ]
        calls = list(
            self.read(
                "langfuse", dict(id="trace", sessionId="session", observations=records)
            )
        )
        self.assertEqual(
            [c["response"]["content"] for c in calls], ["answer"] * 3 + outputs[3:]
        )
        for i, call in enumerate(calls):
            self.assertEqual(call["messages"], [msg("system", "instructions"), user])
            self.assertEqual(
                (call["trace_id"], call["session_id"], call["call_id"]),
                ("trace", "session", str(i)),
            )

    def test_incomplete_observations_never_reuse_a_nearby_answer(self):
        valid = dict(
            type="GENERATION", input=[msg("user", "private")], output="complete"
        )
        bad = [
            dict(level="ERROR"),
            dict(input="unstructured private request"),
            dict(output={"choices": []}),
            dict(output={"choices": [{"finish_reason": "length"}]}),
            dict(output=["private", "private"]),
            dict(output={"stop_reason": "max_tokens"}),
            dict(output=42),
            dict(
                output=msg(
                    "assistant",
                    [
                        {"type": "tool_result", "id": str(i), "content": "private"}
                        for i in range(2)
                    ],
                )
            ),
        ]
        records = [{**valid, **fields, "id": i} for i, fields in enumerate(bad)]
        records.extend([{"type": "SPAN"}, dict(valid, id="retry")])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", IncompleteCallWarning)
            (retry,) = self.read("langfuse", dict(id="trace", data=records))
        self.assertEqual(retry["call_id"], "retry")
        self.assertEqual(len(caught), len(bad))
        for warning in caught:
            self.assertIs(warning.category, IncompleteCallWarning)
            self.assertNotIn("private", str(warning.message))

    def test_malformed_documents_reject_trailing_or_ambiguous_content(self):
        path = self.path.with_suffix(".json")
        for document in ("42", "[42]", "[{}{}]", "[{},]", "[]{}", '[{"private":'):
            with (
                self.subTest(document=document),
                self.assertRaises(ValueError) as error,
            ):
                path.write_text(document)
                list(read_calls("langfuse", path))
            self.assertNotIn("private", str(error.exception))

    def test_codex_parallel_calls_and_outputs(self):
        def item(typ, **payload):
            return {"type": "response_item", "payload": dict(type=typ, **payload)}

        a, b = self.read(
            "codex",
            {"type": "session_meta", "payload": {"id": "session"}},
            {"type": "turn_context", "payload": {"turn_id": "turn"}},
            item("additional_tools", tools=[{"name": "lookup"}]),
            item(
                "message", role="user", content=[{"type": "input_text", "text": "go"}]
            ),
            item("function_call", call_id="a", name="lookup", arguments="{}"),
            item("custom_tool_call", call_id="b", name="patch", input="diff"),
            item("function_call_output", call_id="a", output="first"),
            item("custom_tool_call_output", call_id="b", output="second"),
            item("message", phase="final_answer", role="assistant", content="done"),
        )
        self.assertEqual(a["trace_id"], "turn")
        self.assertEqual(a["tools"], [{"name": "lookup"}])
        self.assertEqual(a["messages"], [msg("user", "go")])
        self.assertEqual(b["messages"][1], a["response"])
        self.assertEqual([m["tool_call_id"] for m in b["messages"][2:]], ["a", "b"])
        self.assertEqual(a["response"]["tool_calls"][1]["custom"]["input"], "diff")

    def test_only_leading_text_event_becomes_a_partial_training_response(self):
        from draftfit.agent_traces.selection import write_examples
        from draftfit.agent_traces.storage import CallSnapshot

        def item(typ, **fields):
            return dict(type="response_item", payload=dict(type=typ, **fields))

        def tool(key):
            return item("function_call", call_id=key, name="lookup", arguments="{}")

        def result(key):
            return item("function_call_output", call_id=key, output="lookup result")

        calls = self.read(
            "codex",
            dict(type="session_meta", payload=dict(id="session")),
            item("message", role="user", content="question"),
            item("message", role="assistant", content="checking"),
            tool("a"),
            result("a"),
            tool("b"),
            item("message", role="assistant", content="late"),
            result("b"),
            item("message", role="assistant", content="final", phase="final_answer"),
        )
        dest = self.path.parent / "selected"
        stats = write_examples(calls, dest, None, 1)
        first, final = CallSnapshot(dest)
        self.assertEqual(stats["selected_before_tool"], 1)
        self.assertEqual(first["response"], msg("assistant", "checking"))
        self.assertEqual(first["messages"], [msg("user", "question")])
        self.assertEqual(first["response_boundary"], "before_tool")
        self.assertNotIn("response_boundary", final)
        self.assertEqual(final["messages"][1]["tool_calls"][0]["id"], "a")
        self.assertEqual(final["messages"][-1]["role"], "tool")

    def test_pi_branch_does_not_inherit_sibling(self):
        def entry(key, parent, role, content):
            return dict(
                type="message", id=key, parentId=parent, message=msg(role, content)
            )

        calls = list(
            self.read(
                "pi",
                dict(type="session", id="session"),
                entry("u", None, "user", "question"),
                entry("a", "u", "assistant", "first"),
                dict(type="model_change", id="m", parentId="u"),
                entry("b", "m", "assistant", "alternative"),
            )
        )
        self.assertEqual(calls[1]["messages"], [msg("user", "question")])
        self.assertEqual([c["call_id"] for c in calls], ["a", "b"])

    def test_claude_split_response_and_tool_result(self):
        def row(key, parent, role, content, **fields):
            return dict(
                type=role,
                sessionId="s",
                uuid=key,
                parentUuid=parent,
                message=msg(role, content, **fields),
            )

        first, second = self.read(
            "claude",
            row("u", None, "user", "look"),
            row("a", "u", "assistant", "checking", id="reply"),
            row(
                "b",
                "a",
                "assistant",
                [dict(type="tool_use", name="lookup", id="x", input={})],
                id="reply",
            ),
            row(
                "r",
                "b",
                "user",
                [dict(type="tool_result", tool_use_id="x", content="found")],
            ),
            row("c", "r", "assistant", "done", id="done"),
        )
        self.assertEqual(first["call_id"], "reply")
        self.assertEqual(
            second["messages"],
            [
                msg("user", "look"),
                first["response"],
                msg("tool", "found", tool_call_id="x"),
            ],
        )
        self.assertEqual(
            first["response"]["tool_calls"][0]["function"]["name"], "lookup"
        )

    def test_interrupted_claude_reply_drops_all_fragments_before_retry(self):
        def entry(key, parent, role, text, **kwargs):
            return dict(
                type=role,
                sessionId="s",
                uuid=key,
                parentUuid=parent,
                message=msg(role, text, **kwargs),
            )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", IncompleteCallWarning)
            calls = list(
                self.read(
                    "claude",
                    entry("u", None, "user", "question"),
                    entry("a", "u", "assistant", "prefix", id="reply"),
                    entry("b", "a", "assistant", "partial", id="reply"),
                    entry(
                        "c",
                        "b",
                        "assistant",
                        "cut",
                        id="reply",
                        stop_reason="max_tokens",
                    ),
                    entry(
                        "d",
                        "c",
                        "assistant",
                        "retry",
                        id="done",
                        stop_reason="end_turn",
                    ),
                )
            )
        self.assertTrue(any(w.category is IncompleteCallWarning for w in caught))
        self.assertEqual([c["call_id"] for c in calls], ["done"])
        self.assertEqual(calls[0]["messages"], [msg("user", "question")])

    def test_hermes_backup_trajectory_and_failed(self):
        self.path = self.path.with_suffix(".json")
        self.path.write_text(
            json.dumps(
                [
                    {
                        "id": "session",
                        "messages": [
                            msg("user", "one"),
                            msg("assistant", "two", id=42),
                        ],
                    },
                    {
                        "completed": True,
                        "conversations": [
                            {"from": "human", "value": "task"},
                            {"from": "gpt", "value": "answer"},
                        ],
                    },
                    {"completed": False, "conversations": []},
                ]
            )
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", IncompleteCallWarning)
            backup, trajectory = read_calls("hermes", self.path)
        self.assertEqual(
            [(w.category, str(w.message)) for w in caught],
            [(IncompleteCallWarning, "line 3: incomplete trajectory")],
        )
        self.assertEqual(backup["call_id"], "42")
        self.assertEqual(trajectory["messages"], [msg("user", "task")])

    def test_missing_content_and_private_malformed_record(self):
        valid = {
            "type": "GENERATION",
            "traceId": "t",
            "id": "g",
            "input": {"tools": [{"name": "lookup"}], "messages": [msg("user", "ask")]},
            "output": {"choices": [{"message": msg("assistant", "answer")}]},
        }
        calls = self.read("langfuse", {**valid, "output": None}, valid)
        with self.path.open("a") as f:
            f.write('{"private-prompt":')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", IncompleteCallWarning)
            call = next(calls)
        self.assertEqual(
            [(w.category, str(w.message)) for w in caught],
            [
                (
                    IncompleteCallWarning,
                    "line 1: generation is missing captured input or output",
                )
            ],
        )
        self.assertEqual(call["tools"], [{"name": "lookup"}])
        self.assertEqual(call["fidelity"], "observed")
        with self.assertRaisesRegex(ValueError, "^langfuse: line 3: invalid JSON$"):
            next(calls)

    def test_snapshot_array_yields_before_invalid_later_item(self):
        self.path = self.path.with_suffix(".json")
        row = {
            "id": "s",
            "messages": [msg("user", "question"), msg("assistant", "answer")],
        }
        self.path.write_text("[" + json.dumps(row) + ",broken")
        calls = read_calls("hermes", self.path)
        self.assertEqual(next(calls)["response"]["content"], "answer")
        with self.assertRaises(ValueError):
            next(calls)

    def test_pi_compaction_keeps_only_selected_entries(self):
        def entry(i, parent, role, text):
            return dict(type="message", id=i, parentId=parent, message=msg(role, text))

        _, after = self.read(
            "pi",
            dict(type="session", id="s"),
            entry("a", None, "user", "old"),
            entry("b", "a", "assistant", "old reply"),
            entry("c", "b", "user", "keep"),
            dict(
                type="compaction",
                id="d",
                parentId="c",
                firstKeptEntryId="c",
                summary="summary",
            ),
            entry("e", "d", "assistant", "after"),
        )
        self.assertEqual(
            after["messages"], [msg("user", "summary"), msg("user", "keep")]
        )

    def test_otel_semantic_parts(self):
        def attr(k, v):
            return dict(key="gen_ai." + k, value={"stringValue": json.dumps(v)})

        attrs = [
            attr(
                "input.messages",
                [dict(role="user", parts=[dict(type="text", content="q")])],
            ),
            attr("system_instructions", [dict(type="text", content="rules")]),
            attr(
                "output.messages",
                [
                    dict(
                        role="assistant",
                        parts=[
                            dict(
                                type="tool_call",
                                id="a",
                                name="lookup",
                                arguments={"q": "q"},
                            )
                        ],
                    )
                ],
            ),
        ]
        (call,) = self.read(
            "otel",
            {
                "resourceSpans": [
                    {
                        "scopeSpans": [
                            {"spans": [dict(traceId="t", spanId="s", attributes=attrs)]}
                        ]
                    }
                ]
            },
        )
        self.assertEqual(list(read_calls("otlp", self.path)), [call])
        self.assertEqual(call["source"], "otel")
        self.assertEqual(call["messages"], [msg("system", "rules"), msg("user", "q")])
        self.assertEqual(
            call["response"]["tool_calls"][0]["function"]["arguments"], {"q": "q"}
        )

    def test_otlp_log_and_span_preserve_the_same_evidence(self):
        tools = [{"type": "function", "function": {"name": "lookup"}}]
        fields = {
            "gen_ai.operation.name": "chat",
            "gen_ai.conversation.id": "session",
            "gen_ai.request.model": "model",
            "gen_ai.input.messages": [msg("user", "ask")],
            "gen_ai.output.messages": [
                {"role": "assistant", "parts": [{"type": "text", "content": "ok"}]}
            ],
            "gen_ai.tool.definitions": tools,
            "draftfit.chat_template_kwargs": {"enable_thinking": False},
            "draftfit.original_input_ids": [1, 42],
        }
        attrs = [
            {
                "key": k,
                "value": {"stringValue": v if isinstance(v, str) else json.dumps(v)},
            }
            for k, v in fields.items()
        ]
        record = {"traceId": "t", "spanId": "s", "attributes": attrs}
        span = {"resourceSpans": [{"scopeSpans": [{"spans": [record]}]}]}
        log = dict(
            record,
            severityNumber=9,
            eventName="gen_ai.client.inference.operation.details",
        )
        logs = {"resourceLogs": [{"scopeLogs": [{"logRecords": [log]}]}]}
        (call,) = self.read("otel", logs)
        self.assertEqual(list(self.read("otlp", span)), [call])
        self.assertEqual(call["session_id"], "session")
        self.assertEqual(call["messages"], [msg("user", "ask")])
        self.assertEqual(call["response"], msg("assistant", "ok"))
        self.assertEqual(call["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(call["original_input_ids"], [1, 42])
        self.assertEqual(call["tools"], tools)

    def test_otlp_skips_unusable_records_without_joining_or_echoing_them(self):
        def attr(key, value):
            return {"key": key, "value": {"stringValue": json.dumps(value)}}

        prompt = attr("gen_ai.input.messages", [msg("user", "private-example")])
        answer = msg("assistant", "done")
        output = attr("gen_ai.output.messages", [answer])
        pair = [prompt, output]
        valid = {"traceId": "t", "spanId": "good", "attributes": pair}
        failed = dict(valid, spanId="bad")
        incomplete = {
            "role": "assistant",
            "parts": [{"type": "text", "content": "part"}],
            "finish_reason": "length",
        }
        reasons = {
            "key": "gen_ai.response.finish_reasons",
            "value": {"arrayValue": {"values": [{"stringValue": "max_tokens"}]}},
        }
        status = {
            "key": "gen_ai.response.status",
            "value": {"stringValue": "incomplete"},
        }
        tool_only = {
            "role": "assistant",
            "parts": [{"type": "tool_call", "id": "a", "name": "lookup"}],
        }
        ambiguous = dict(answer, parts=[{"type": "text", "content": "other"}])

        def with_output(*messages):
            return dict(
                failed, attributes=[prompt, attr("gen_ai.output.messages", messages)]
            )

        records = [
            {"body": {"stringValue": "private-example"}},
            {"attributes": pair},
            dict(failed, attributes=[prompt]),
            dict(failed, attributes=[output]),
            dict(failed, severityNumber=17),
            dict(failed, severityText="FATAL"),
            dict(failed, status={"code": 2}),
            dict(failed, attributes=pair + [attr("error.type", "private-example")]),
            dict(failed, attributes=pair + [reasons]),
            dict(failed, attributes=pair + [status]),
            dict(failed, attributes=pair + [output]),
            with_output(tool_only),
            with_output(ambiguous),
            with_output(incomplete),
            with_output(answer, answer),
            valid,
        ]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", IncompleteCallWarning)
            (call,) = self.read(
                "otel", {"resourceLogs": [{"scopeLogs": [{"logRecords": records}]}]}
            )
        self.assertEqual(call["call_id"], "good")
        self.assertTrue(caught)
        self.assertNotIn("private-example", str([str(w.message) for w in caught]))

    def test_otlp_malformed_messages_fail_without_content(self):
        record = {
            "traceId": "t",
            "spanId": "s",
            "attributes": [
                {
                    "key": "gen_ai.input.messages",
                    "value": {"stringValue": "private-example"},
                },
                {"key": "gen_ai.output.messages", "value": {"stringValue": "[]"}},
            ],
        }
        logs = {"resourceLogs": [{"scopeLogs": [{"logRecords": [record]}]}]}
        with self.assertRaises(ValueError) as error:
            list(self.read("otel", logs))
        self.assertNotIn("private-example", str(error.exception))

    def test_pi_plugin_schemas_and_missing_arguments(self):
        schema = {
            "name": "lookup",
            "description": "Search",
            "parameters": {"type": "object"},
        }
        first = msg("system", "rules", tools=[schema])
        request = [first, msg("user", "ask")]
        incomplete = {
            "role": "assistant",
            "tool_calls": [
                {"id": "private-id", "type": "function", "function": {"name": "lookup"}}
            ],
        }
        row = {"type": "GENERATION", "traceId": "t", "input": request}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", IncompleteCallWarning)
            (call,) = self.read(
                "langfuse",
                dict(row, id="a", output=incomplete),
                dict(
                    row,
                    id="b",
                    input=request + [incomplete],
                    output=msg("assistant", "done"),
                ),
                dict(row, id="c", output=msg("assistant", "done")),
            )
        self.assertEqual(call["tools"], [schema])
        self.assertEqual(call["messages"], [msg("system", "rules"), msg("user", "ask")])
        self.assertEqual(
            [(w.category, str(w.message)) for w in caught],
            [
                (
                    IncompleteCallWarning,
                    f"line {n}: generation is missing captured tool arguments",
                )
                for n in (1, 2)
            ],
        )

    def test_codex_missing_linkage_requires_a_new_prefix(self):
        def item(kind, **p):
            return {"type": "response_item", "payload": dict(type=kind, **p)}

        user = item("message", role="user", content="question")
        reply = item(
            "message", role="assistant", content="answer", phase="final_answer"
        )
        known = item("function_call", call_id="known", name="lookup", arguments="{}")
        for kind in (
            "function_call",
            "custom_tool_call",
            "function_call_output",
            "custom_tool_call_output",
        ):
            with (
                self.subTest(kind=kind),
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always", IncompleteCallWarning)
                records = list(
                    self.read(
                        "codex",
                        {"type": "session_meta", "payload": {"id": "s"}},
                        user,
                        known,
                        item(
                            kind,
                            id="item-not-link",
                            name="private-tool",
                            namespace="private",
                            output="private",
                            internal_chat_message_metadata_passthrough={},
                        ),
                        {"type": "turn_context", "payload": {"turn_id": "next"}},
                        user,
                        reply,
                        {
                            "type": "compacted",
                            "payload": {"replacement_history": [user["payload"]]},
                        },
                        reply,
                    )
                )
                self.assertEqual(len(records), 2 if kind.endswith("_output") else 1)
                self.assertEqual(records[-1]["messages"], [msg("user", "question")])
                self.assertEqual(
                    [(w.category, str(w.message)) for w in caught],
                    [
                        (
                            IncompleteCallWarning,
                            "line 4: missing tool call linkage; skipping dependent calls",
                        )
                    ],
                )

    def test_transcript_preserves_blocks_without_assigning_trajectory_tokens(self):
        image = {"type": "image_url", "image_url": {"url": "synthetic"}}
        raw = dict(
            session_id="session",
            trace_id="trace",
            original_input_ids=[123],
            messages=[
                msg("user", [image]),
                msg(
                    "assistant", "", function_call={"name": "lookup", "arguments": "{}"}
                ),
                msg("tool", "ok"),
                msg("assistant", "answer", id="reply"),
            ],
        )
        (call,) = self.read("transcript", raw)
        self.assertEqual(
            (call["session_id"], call["trace_id"], call["call_id"]),
            ("session", "trace", "reply"),
        )
        self.assertEqual(call["messages"][0]["content"], [image])
        self.assertEqual(
            call["messages"][1]["tool_calls"],
            [{"type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
        )
        self.assertNotIn("original_input_ids", call)

    def test_format_catalog_matches_discovery_and_dispatch(self):
        from typing import get_args

        from draftfit.agent_traces.sources import EXTENSIONS, SourceKind

        lines = {".jsonl"}
        docs = {".json", ".jsonl"}
        self.assertEqual(
            EXTENSIONS,
            {
                "codex": lines,
                "claude": lines,
                "pi": lines,
                "transcript": docs,
                "calls": docs,
                "hermes": docs,
                "langfuse": docs,
                "otel": docs,
            },
        )
        self.assertEqual(set(get_args(SourceKind)), set(EXTENSIONS))
        for kind, extensions in EXTENSIONS.items():
            for extension in extensions:
                with self.subTest(kind=kind, extension=extension):
                    path = self.path.with_suffix(extension)
                    path.write_text("[]" if extension == ".json" else "")
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", IncompleteCallWarning)
                        self.assertEqual(list(read_calls(kind, path)), [])
                    self.assertEqual(
                        [w.category for w in caught], [IncompleteCallWarning]
                    )

    def test_snapshot_evidence_requires_leading_text_and_tool_request(self):
        from draftfit.agent_traces.formats import leading_text_before_tool

        row = dict(
            source="codex",
            provenance={"line": 1, "source": "codex", "leading_text_event": True},
            response=msg(
                "assistant",
                "checking",
                tool_calls=[
                    {
                        "type": "custom",
                        "id": "c",
                        "custom": {"name": "patch", "input": "diff"},
                    }
                ],
            ),
        )
        self.assertTrue(leading_text_before_tool(json.loads(json.dumps(row))))
        for change in (
            {"source": "transcript"},
            {"provenance": {}},
            {"provenance": {"leading_text_event": 1}},
            {"response": msg("assistant", "checking")},
        ):
            self.assertFalse(leading_text_before_tool({**row, **change}))
        del row["provenance"]
        self.assertFalse(leading_text_before_tool(row))
