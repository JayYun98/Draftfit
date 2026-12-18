import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from draftfit.agent_traces.dataset import snapshot
from draftfit.agent_traces.storage import CallSnapshot


class BatchSnapshotTest(unittest.TestCase):
    def test_replay_keeps_start_order_when_span_ids_and_log_clocks_disagree(self):
        def record(ident, clock, value):
            attrs = {
                "gen_ai.input.messages": [{"role": "user", "content": "hello"}],
                "gen_ai.output.messages": [{"role": "assistant", "content": "ok"}],
                "draftfit.client": "opencode",
                "gen_ai.conversation.id": "shared",
            }
            return {
                "traceId": ident,
                "spanId": ident,
                clock: str(value),
                "attributes": [
                    {
                        "key": key,
                        "value": {
                            "stringValue": v if isinstance(v, str) else json.dumps(v)
                        },
                    }
                    for key, v in attrs.items()
                ],
            }

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            spans = [
                record("a", "startTimeUnixNano", 11),
                record("z", "startTimeUnixNano", 9),
            ]
            logs = [record("a", "timeUnixNano", 20)]
            path = folder / "input.jsonl"
            batches = [
                {"resourceLogs": [{"scopeLogs": [{"logRecords": logs}]}]},
                {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]},
            ]
            for order in (batches, batches[::-1]):
                path.write_text("".join(json.dumps(b) + "\n" for b in order))
                snapshot([dict(kind="otel", path=str(path))], folder)
                calls = list(CallSnapshot(folder / "calls.jsonl"))
                self.assertEqual([c["call_id"] for c in calls], ["z", "a"])
                self.assertEqual(
                    [c["provenance"]["started_ns"] for c in calls], [9, 11]
                )
                self.assertEqual(calls[0]["provenance"]["client"], "opencode")
                (folder / "calls.jsonl").unlink()

    def test_colliding_team_ids_are_separate_and_retries_are_idempotent(self):
        fixture = Path("examples/data/agent_traces/message-trace.json")
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            sources = []
            for name in ("one", "two"):
                path = folder / (name + ".json")
                path.write_text(fixture.read_text().replace("12", name))
                sources.append(
                    {"kind": "transcript", "path": str(path), "contributor": name}
                )
            report = snapshot([*sources, sources[0]], folder)
            self.assertEqual((report["session_count"], report["call_count"]), (2, 4))
            calls = list(CallSnapshot(folder / "calls.jsonl"))
            self.assertEqual(len({call["session_id"] for call in calls}), 2)
            for call in calls:
                self.assertIn(
                    call["provenance"]["contributor"], call["messages"][2]["content"]
                )
            with self.assertRaisesRegex(ValueError, "two contributors"):
                snapshot([sources[0], {**sources[0], "contributor": "two"}], folder)

    def test_one_transcript_emits_exactly_two_causal_text_examples(self):
        from draftfit.agent_traces.sources import read_calls

        fixture = (
            Path(__file__).resolve().parents[1]
            / "examples/data/agent_traces/message-trace.json"
        )
        messages = json.loads(fixture.read_text())["messages"]
        calls = list(read_calls("transcript", fixture))
        self.assertEqual([c["messages"] for c in calls], [messages[:3], messages[:5]])
        self.assertEqual([c["response"] for c in calls], [messages[3], messages[5]])
        self.assertEqual({c["session_id"] for c in calls}, {"example-session"})
        self.assertNotEqual(calls[0]["call_id"], calls[1]["call_id"])

    def test_long_text_selection_preserves_tool_history_and_exact_boundary(self):
        from draftfit.agent_traces.selection import select_calls

        class Words:
            def encode(self, content, *, add_special_tokens):
                assert not add_special_tokens
                return content.split()

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            history = [{"role": "tool", "content": "private lookup result"}]
            text = "a b c"
            replies = [
                {"content": text, "tool_calls": [{"id": "t"}]},
                {"content": "a b", "reasoning_content": text * 10},
                {"content": text},
                {"content": text + " d"},
            ]
            calls = [
                dict(messages=history, session_id="s", call_id=i, response=r)
                for i, r in enumerate(replies)
            ]
            raw, output = root / "raw", root / "selected"
            raw.write_text("".join(json.dumps(c) + "\n" for c in calls))
            report = select_calls(raw, output, Words(), 3)
            self.assertEqual(list(CallSnapshot(output)), calls[2:])
            self.assertEqual(
                (report["tool_call"], report["short_text"], report["selected"]),
                (1, 1, 2),
            )
            self.assertEqual(
                report["snapshot_sha256"],
                hashlib.sha256(output.read_bytes()).hexdigest(),
            )

    def test_filtered_parent_still_groups_eligible_forks(self):
        from draftfit.agent_traces.lineage import split_call_sessions
        from draftfit.agent_traces.replay_dataset import session_split

        calls = [
            dict(session_id="p"),
            dict(session_id="b", parent_session_id="p"),
            dict(session_id="c", parent_session_id="p"),
            dict(session_id="other"),
        ]
        split, history = split_call_sessions(
            calls,
            {"train": ["p"]},
            session_split,
            eligible_sessions={"b", "c", "other"},
        )
        self.assertEqual(split["train"], ["b", "c"])
        self.assertEqual(split["eval"], ["other"])
        self.assertIn("p", history["train"])

    def test_overlapping_sources_dedupe_without_masking_conflicts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "logs"
            data.mkdir()
            row = {
                "type": "GENERATION",
                "traceId": "trace",
                "id": "call",
                "input": {"messages": [{"role": "user", "content": "question"}]},
                "output": {"role": "assistant", "content": "reply"},
            }
            log = data / "item.json"
            log.write_text(json.dumps(row))
            (data / "retry.jsonl").write_text("\n" + json.dumps(row) + "\n")
            kind = "langfuse"
            sources = [{"kind": kind, "path": str(p)} for p in [data, log]]
            result = snapshot(sources, root)
            self.assertEqual(result["call_count"], 1)
            file = root / "calls.jsonl"
            self.assertEqual(
                result["snapshot_sha256"], hashlib.sha256(file.read_bytes()).hexdigest()
            )
            self.assertEqual(
                next(iter(CallSnapshot(file)))["response"]["content"], "reply"
            )
            row["output"]["content"] = "different"
            (data / "conflict.json").write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "disagree"):
                snapshot(sources, root)

    def test_project_watch_selects_only_latest_matching_rollouts(self):
        import os

        from draftfit.agent_traces.dataset import source_files

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            for stamp in range(5):
                path = root / f"rollout-{stamp}.jsonl"
                path.write_text(
                    json.dumps(
                        {
                            "type": "session_meta",
                            "payload": {"cwd": str(root if stamp < 4 else root.parent)},
                        }
                    )
                    + "\n"
                )
                os.utime(path, (stamp, stamp))
            files = source_files(
                {
                    "kind": "codex",
                    "path": str(root),
                    "project_cwd": str(root),
                    "recent_sessions": 2,
                }
            )
            self.assertEqual(
                [p.name for p in files], ["rollout-3.jsonl", "rollout-2.jsonl"]
            )

    def test_pi_custom_parent_reference_and_duplicate_export(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            logs = root / "selected"
            logs.mkdir()
            parent = logs / "custom.jsonl"

            def write(path, header):
                rows = [
                    dict(type="session", **header),
                    dict(
                        type="message",
                        id="u",
                        parentId=None,
                        message=dict(role="user", content="q"),
                    ),
                    dict(
                        type="message",
                        id="a",
                        parentId="u",
                        message=dict(role="assistant", content="answer"),
                    ),
                ]
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))

            write(parent, {"id": "original"})
            write(logs / "copy.jsonl", {"id": "original"})
            write(logs / "branch.jsonl", {"id": "fork", "parentSession": str(parent)})
            snapshot([{"kind": "pi", "path": str(logs)}], root)
            fork, original = CallSnapshot(root / "calls.jsonl")
            self.assertEqual(fork["parent_session_id"], original["session_id"])
            self.assertNotIn("session_file_ref", original)
