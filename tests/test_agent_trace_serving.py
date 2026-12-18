"""Exercise capture through real HTTP and the installed CLI's model and receipt boundaries."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from draftfit.agent_traces.clients import _get, health
from draftfit.agent_traces.engine import Engine, Generation, model_input
from draftfit.agent_traces.functions import proposal
from draftfit.agent_traces.protocols import ROUTES, Stream, reply_for
from draftfit.agent_traces.replies import Answer, response_body
from draftfit.agent_traces.serve import Service
from draftfit.agent_traces.sources import read_calls
from draftfit.agent_traces.tokenization import prompt_ids, tokenize_call
from draftfit.application.trace_serving import load_engine
from draftfit.cli import main
from draftfit.data.qwen3_4b import TARGET
from draftfit.inference.dspark import GreedySession
from draftfit.training.dspark_replay import _tiny_models

TOOL = {
    "type": "function",
    "function": {
        "name": "lookup",
        "parameters": {"type": "object", "properties": {"key": {"type": "string"}}},
    },
}
COMMAND = '<tool_call>\n{"name": "lookup", "arguments": {"key":"birch"}}\n</tool_call>'
QUESTION = {"model": "local", "messages": [{"role": "user", "content": "Find birch."}]}
RUN = "a" * 32


def cli(*args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        main(["trace", *map(str, args)])
    return json.loads(out.getvalue().splitlines()[-1])


@contextlib.contextmanager
def running(engine, capture=None, *, tools=False):
    with Service(engine, 0, capture, allow_tools=tools) as server:
        worker = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}
        )
        worker.start()
        try:
            yield server
        finally:
            server.shutdown()
            worker.join(3)


def post(server, path, body, headers=None):
    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    try:
        conn.request(
            "POST",
            path,
            json.dumps(body),
            {"Content-Type": "application/json", **(headers or {})},
        )
        r = conn.getresponse()
        if r.headers.get_content_type() == "text/event-stream":
            return r.status, r.read()
        return r.status, json.loads(r.read())
    finally:
        conn.close()


class ServerTests(unittest.TestCase):
    def test_session_ledger_validation_survives_the_move_out_of_training(self):
        from draftfit.agent_traces.receipts import assignment_history

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "session-split.json"
            active = dict(train=["first"], eval=["last"])
            training = dict(split=active)
            receipt = dict(output=temp, training=training)
            self.assertEqual(assignment_history(receipt), active)  # pre-ledger
            history = dict(train=["first", "expired"], eval=["last"], test=["future"])
            path.write_text(json.dumps(history))
            self.assertEqual(assignment_history(receipt), history)
            for invalid in (
                dict(train=["first"]),
                dict(train="first", eval=["last"]),
                dict(train=["first"], eval=["first"]),
                dict(train=[], eval=["last"]),
                dict(train=["last"], eval=["first"]),
            ):
                training["split"] = invalid
                with (
                    self.subTest(split=invalid),
                    self.assertRaisesRegex(ValueError, "session-split"),
                ):
                    assignment_history(receipt)
            training.update(
                split=active, split_history=str(path.with_name("alternate.json"))
            )
            with self.assertRaisesRegex(ValueError, "session-split"):
                assignment_history(receipt)

    def test_serving_requires_an_unambiguous_source_and_the_recorded_target(self):
        from draftfit.application.trace_artifacts import serving_artifact
        from draftfit.data.qwen3_4b import REVISION, TARGET

        self.assertEqual(
            serving_artifact(None, "target"),
            (dict(target=TARGET, target_revision=REVISION), None, None),
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for batch, arm, options, reason in (
                (None, "baseline", {}, "completed batch"),
                (None, "target", {"expected": "0" * 64}, "adapted"),
                (root, "adapted", {"bundle": root}, "bundle"),
                (None, "target", {"bundle": root}, "bundle"),
            ):
                with self.subTest(arm=arm), self.assertRaisesRegex(ValueError, reason):
                    serving_artifact(batch, arm, **options)
            training = dict(target=TARGET, target_revision=REVISION)
            receipt = dict(output=str(root / "training"), training=training)

            def record():
                (root / "result.json").write_text(json.dumps(receipt))

            record()
            self.assertEqual(serving_artifact(root, "target"), (training, None, None))
            for overrides, reason in (
                (dict(checkpoint=str(root / "other")), "Draft location"),
                (dict(target_revision="mutable"), "Unsupported"),
                (
                    dict(profile="tiny-cpu", target=str(root / "other")),
                    "target location",
                ),
            ):
                receipt["training"] = {**training, **overrides}
                record()
                with self.assertRaisesRegex(ValueError, reason):
                    serving_artifact(root, "adapted")
            receipt.update(output=str(root / "other"))
            record()
            with self.assertRaisesRegex(ValueError, "training directory"):
                serving_artifact(root, "target")

    def test_engine_enforces_request_limits_before_running_the_session(self):
        class Session:
            tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **kw: [3, 4])
            budgets = []

            def generate(self, ids, budget):
                self.budgets.append(budget)
                return [5], [], 0.1, False

        session = Session()
        session.tokenizer.decode = lambda *a, **kw: "partial"
        info = dict(model=TARGET, max_tokens=8, max_prompt=2)
        engine = Engine(session, info)
        for params, reason in (
            (dict(n=2), "one text"),
            (dict(tool_choice="required"), "one text"),
            (dict(tool_choice={"type": "function"}), "require a tool"),
            (dict(max_tokens=0), "positive"),
            (dict(max_output_tokens=True), "positive"),
        ):
            with (
                self.subTest(params=params),
                self.assertRaisesRegex(ValueError, reason),
            ):
                engine.generate("pi", {**QUESTION, **params})
        with self.assertRaisesRegex(ValueError, "context budget"):
            Engine(session, {**info, "max_prompt": 1}).generate("pi", QUESTION)
        self.assertEqual(session.budgets, [])
        for limits in (
            dict(max_output_tokens=4),
            dict(max_completion_tokens=5),
            dict(max_tokens=20),
        ):
            response = engine.generate("pi", {**QUESTION, **limits}, tools=True)
            self.assertEqual(response.stats["finish"], "length")
            self.assertNotIn("native_completion", response.evidence)
        self.assertEqual(session.budgets, [4, 5, 8])

    def test_three_members_train_reload_reuse_and_reject_corrupt_export(self):
        fixture = Path("examples/data/agent_traces/message-trace.json")
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            train = ["train", "--recipe", "tiny-cpu"]
            for member in ("alice", "bob", "carol"):
                path = folder / (member + ".json")
                path.write_text(fixture.read_text().replace("12", member))
                train.extend(["--member", member, "transcript", path])
            fresh = folder / "batch"
            original = cli(*train, "--output", fresh)
            self.assertEqual(original["sessions"], 3)
            self.assertGreater(original["metrics"]["optimizer_steps"], 0)
            reused = folder / "reused"
            again = cli(*train, "--previous", fresh, "--output", reused)
            self.assertTrue(again["unchanged"])
            self.assertEqual(original["checkpoint_sha256"], again["checkpoint_sha256"])
            with self.assertRaisesRegex(ValueError, "selected draft"):
                cli(
                    "evaluate",
                    "--batch",
                    reused,
                    "--expect-draft",
                    "0" * 64,
                    "--output",
                    folder / "stale.jsonl",
                )
            self.assertFalse((folder / "stale.jsonl").exists())
            evaluation = cli(
                "evaluate",
                "--expect-draft",
                again["checkpoint_sha256"],
                "--batch",
                reused,
                "--tokens",
                "5",
                "--trials",
                "1",
                "--output",
                folder / "evaluation.jsonl",
            )
            self.assertEqual(
                set(evaluation["arms"]), {"baseline", "adapted", "target_only"}
            )
            for arm in evaluation["arms"].values():
                self.assertEqual(arm["parity"], arm["requests"])
            prompt = {**QUESTION, "max_tokens": 6}
            output = []
            args = SimpleNamespace(
                batch=reused,
                bundle=None,
                device="cpu",
                expect_draft=None,
                max_tokens=16,
                max_prompt=256,
            )
            for arm in ("target", "baseline", "adapted"):
                args.arm = arm
                engine = load_engine(args)
                with running(engine) as server:
                    status = health(server.server_port)
                    code, body = post(server, "/v1/chat/completions", prompt)
                    self.assertEqual(code, 200)
                    output.append(body["choices"][0]["message"]["content"])
                    self.assertEqual(health(server.server_port)["captured"], 0)
                    if arm == "adapted":
                        self.assertEqual(
                            status["draft_sha256"], again["checkpoint_sha256"]
                        )
                        self.assertGreater(
                            health(server.server_port)["last"]["draft_rounds"], 0
                        )
                        self.check_launchers(folder, reused, server.server_port, status)
            self.assertEqual(output, [output[0]] * 3)
            checkpoint = Path(again["checkpoint"]) / "model.safetensors"
            with checkpoint.open("ab") as f:
                f.write(b"corrupt")
            with self.assertRaisesRegex(ValueError, "digest"):
                load_engine(args)

    def test_replay_and_evaluation_require_the_recorded_snapshot_and_assignments(self):
        from draftfit.agent_traces.replay_dataset import _ledger
        from draftfit.application.trace_artifacts import comparison
        from draftfit.artifacts import file_digest, save

        with tempfile.TemporaryDirectory() as temp:
            batch = Path(temp) / "first"
            cli(
                "train",
                "--recipe",
                "tiny-cpu",
                "--source",
                "transcript",
                "examples/data/agent_traces/three-sessions.jsonl",
                "--output",
                batch,
            )
            receipt = batch / "result.json"
            calls_path = batch / "calls.jsonl"
            recorded = json.loads(receipt.read_text())
            split = recorded["training"]["split"]
            split["test"], split["train"] = split["train"], split["test"]
            save(receipt, recorded)
            with (
                self.subTest("swapped split"),
                self.assertRaisesRegex(ValueError, "session-split"),
            ):
                comparison(batch)
            split["test"], split["train"] = split["train"], split["test"]
            save(receipt, recorded)
            content = calls_path.read_bytes()
            calls_path.write_bytes(content + b" ")
            with (
                self.subTest("modified call"),
                self.assertRaisesRegex(ValueError, "snapshot"),
            ):
                _ledger(calls_path, None)
            calls_path.write_bytes(content)
            history = batch / "all-calls.jsonl"
            history.write_bytes(content)
            save(
                receipt,
                {**recorded, "selection": {}, "imported_sha256": file_digest(history)},
            )
            history.write_bytes(content + b" ")
            with (
                self.subTest("modified lineage"),
                self.assertRaisesRegex(ValueError, "snapshot"),
            ):
                _ledger(calls_path, None)

    def test_broken_reuse_never_loses_the_session_history_or_fresh_snapshot(self):
        from draftfit.agent_traces.replay_dataset import _ledger
        from draftfit.application.trace_batch import _previous, _reuse

        fixture = Path("examples/data/agent_traces/message-trace.json")
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            args = ["train", "--recipe", "tiny-cpu"]
            for name in ("alice", "bob", "carol"):
                path = folder / (name + ".json")
                path.write_text(fixture.read_text().replace("12", name))
                args.extend(["--member", name, "transcript", path])
            batch = folder / "first"
            cli(*args, "--output", batch)
            receipt = batch / "result.json"
            previous, split = _previous(receipt)
            ledger = batch / "training/session-split.json"
            data = ledger.read_bytes()
            for broken in (None, {**split, "train": [*split["train"], "unknown"]}):
                with self.subTest(broken=broken):
                    if broken is None:
                        ledger.unlink()
                    else:
                        ledger.write_text(json.dumps(broken))
                    with self.assertRaisesRegex(ValueError, "session-split"):
                        _previous(receipt)
                    with self.assertRaisesRegex(ValueError, "session-split"):
                        _ledger(batch / "calls.jsonl", None)
            ledger.write_bytes(data)
            self.assertTrue(_reuse(previous, previous))
            for name in (
                "calls.jsonl",
                "training/baseline/config.json",
                "training/target/tokenizer.json",
            ):
                with self.subTest(name=name):
                    path = batch / name
                    data = path.read_bytes()
                    path.write_bytes(data + b" ")
                    self.assertIsNone(_reuse(previous, previous))
                    path.unlink()
                    self.assertIsNone(_reuse(previous, previous))
                    path.write_bytes(data)
            (batch / "calls.jsonl").unlink()
            fresh = folder / "repaired"
            cli(*args, "--previous", batch, "--output", fresh)
            self.assertTrue((fresh / "calls.jsonl").is_file())
            self.assertEqual(_previous(fresh / "result.json")[1], split)

    def check_launchers(self, folder, reused, port, status):
        dest = folder / "draft's commands"
        with patch(
            "draftfit.agent_traces.installation._installed_python",
            return_value=[sys.executable],
        ):
            args = ["install", "--batch", reused, "--output", dest, "--port", port]
            hermes = folder / "old-hermes"
            hermes.symlink_to(sys.executable)
            args += [
                "--client-bin",
                "hermes=" + str(hermes),
                "--client-bin",
                "pi=" + sys.executable,
            ]
            result = cli(*args)
            hermes.unlink()
            self.assertEqual(result["draft_sha256"], status["draft_sha256"])
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                cli(*args)
        after = json.loads(subprocess.check_output([dest / "status"]))
        self.assertEqual(after["arm"], "adapted")
        self.assertTrue(after["clients"]["pi"])
        self.assertFalse(after["clients"]["hermes"])
        with (
            patch("draftfit.agent_traces.clients._execute") as run,
            patch("draftfit.agent_traces.clients._completed"),
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                main(["trace", "ask", "pi", "hi", "--port", str(port), *args[-4:]])
            self.assertEqual(run.call_args.args[1][0][0], sys.executable)
        for client in ROUTES:
            self.assertEqual((dest / ("ask-" + client)).stat().st_mode & 0o777, 0o700)
            self.assertEqual(
                (dest / ("capture-" + client)).stat().st_mode & 0o777, 0o700
            )
        missing = subprocess.run([dest / "serve-capture"], capture_output=True)
        self.assertEqual(missing.returncode, 2)
        self.assertIn(b"directory", missing.stderr)
        with self.assertRaisesRegex(ValueError, "does not match"):
            health(port, "a" * 64)
        extra = subprocess.run(
            [dest / "ask-pi", "hello", "--port", "80"], capture_output=True
        )
        self.assertEqual(extra.returncode, 2)

    def test_capture_launchers_quote_data_without_reinterpreting_it(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dest = root / "commands"
            (root / "batch").mkdir()
            probe = [
                sys.executable,
                "-c",
                "import sys, json; print(json.dumps(sys.argv[1:]))",
            ]
            with (
                patch(
                    "draftfit.agent_traces.installation._installed_python",
                    return_value=probe,
                ),
                patch(
                    "draftfit.application.trace_serving.serving_artifact",
                    return_value=({"device": "mps"}, None, "a" * 64),
                ),
            ):
                hermes = root / "agent's actual executable"
                hermes.symlink_to(sys.executable)
                override = "hermes=" + str(hermes)
                cli(
                    "install",
                    "--batch",
                    root / "batch",
                    "--output",
                    dest,
                    "--client-bin",
                    override,
                )
            chat = json.loads(
                subprocess.check_output([dest / "capture-chat", "hermes", "a:1"])
            )
            self.assertIn("--client-bin=" + override, chat)
            self.assertEqual(chat[-3:], ["--capture-session=a:1", "--", "hermes"])
            launch = json.loads(
                subprocess.check_output(
                    [dest / "launch-capture", "pi", "dir 1", "topic"]
                )
            )
            self.assertIn("--client-bin=" + override, launch)
            self.assertNotIn("--port", launch)
            self.assertEqual(
                launch[-4:], ["--capture=dir 1", "--capture-session=topic", "--", "pi"]
            )
            prompt = '--port $(echo other) "line"\nnext'
            args = json.loads(
                subprocess.check_output([dest / "capture-codex", "session:2", prompt])
            )
            self.assertEqual(args[-3:], ["--capture-session=session:2", "--", prompt])
            logdir = str(root / "agent's logs")
            server = json.loads(
                subprocess.check_output([dest / "serve-capture", logdir])
            )
            self.assertIn("--capture=" + logdir, server)
            ordinary = json.loads(subprocess.check_output([dest / "serve"]))
            self.assertFalse(any(x.startswith("--capture") for x in ordinary))
            self.assertNotIn("--allow-read", ordinary)
            self.assertNotIn("--client-bin=" + override, ordinary)
            read = json.loads(
                subprocess.check_output(
                    [dest / "capture-read", "pi", "case", logdir, prompt]
                )
            )
            self.assertEqual(
                read[-5:],
                ["--capture-session=case", "--read-file=" + logdir, "--", "pi", prompt],
            )

    def test_only_deliberate_complete_sessions_are_recorded(self):
        engine = SimpleNamespace(info={"model": TARGET, "mode": "greedy-text"})

        def generate(client, request, **kwargs):
            answer = Answer("local", "ok", 4, 2, request.get("max_tokens") != 1)
            return Generation(
                answer, model_input(client, request), {}, {"finish": "stop"}
            )

        engine.generate = generate
        base = "/v1/chat/completions"
        enrolled = f"/run/{RUN}/capture/pi/work" + base
        with running(engine) as server:
            self.assertEqual(post(server, enrolled, QUESTION)[0], 404)
            self.assertEqual(post(server, "/tools" + base, QUESTION)[0], 404)
        with (
            tempfile.TemporaryDirectory() as temp,
            running(engine, Path(temp)) as server,
        ):
            for headers in ({"Origin": "null"}, {"Host": "example.org"}):
                self.assertEqual(post(server, base, QUESTION, headers)[0], 403)
            self.assertEqual(
                post(server, "/capture/codex/other" + base, QUESTION)[0], 404
            )
            self.assertEqual(post(server, base, QUESTION)[0], 200)
            with self.assertRaisesRegex(ValueError, "receipt"):
                _get(server.server_port, "/receipts/" + RUN)
            with server.slot:
                self.assertEqual(post(server, enrolled, QUESTION)[0], 429)
            self.assertEqual(
                post(server, enrolled, {**QUESTION, "max_tokens": 1})[0], 200
            )
            self.assertEqual(post(server, enrolled, QUESTION)[0], 200)
            self.assertEqual(
                _get(server.server_port, "/receipts/" + RUN),
                {"completed": 2, "captured": 1, "incomplete": True},
            )
            self.assertEqual(health(server.server_port)["completed"], 3)
            files = list((Path(temp) / "otlp").glob("*.json"))
            self.assertEqual(len(files), 1)
            (call,) = read_calls("otel", files[0])
            self.assertEqual(call["session_id"], "work")
            self.assertEqual(call["messages"], QUESTION["messages"])


class NativeToolTests(unittest.TestCase):
    def test_rejects_ambiguous_function_declarations_before_prompt_rendering(self):
        lookup = dict(type="function", **TOOL["function"])
        scope = dict(type="namespace", name="search", tools=[lookup])
        for specs, reason in (
            ([dict(type="unknown")], "function tool"),
            ([dict(lookup, parameters={"type": "array"})], "object arguments"),
            ([dict(scope, tools=[])], "nonempty"),
            ([dict(scope, tools=[scope])], "one level"),
            ([dict(scope, name="bad.name")], "namespace"),
            ([lookup] * 129, "128 function"),
            ([dict(scope, tools=[lookup] * 128), lookup], "across namespaces"),
        ):
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(ValueError, reason),
            ):
                model_input("codex", dict(input="test", tools=specs), tools=True)
        disabled = model_input(
            "pi", dict(QUESTION, tools=[TOOL], tool_choice={"type": "none"}), tools=True
        )
        self.assertNotIn("tools", disabled)
        with self.assertRaisesRegex(ValueError, "automatic"):
            model_input(
                "pi",
                dict(QUESTION, tools=[TOOL], tool_choice={"type": "function"}),
                tools=True,
            )
        self.assertEqual(
            model_input(
                "pi",
                dict(QUESTION, tools=[dict(lookup, description="query")]),
                tools=True,
            )["tools"][0]["function"]["description"],
            "query",
        )

    def test_cli_rejects_ambiguous_source_ownership_before_writing(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "batch"
            for args, reason in (
                (["inspect"], "Specify --source"),
                (["inspect", "--member", "alice", "typo", temp], "source type"),
                (["inspect", "--team", temp, "--source", "otel", temp], "--team alone"),
                (
                    [
                        "train",
                        "--source",
                        "otel",
                        temp,
                        "--output",
                        output,
                        "--recipe",
                        "tiny-cpu",
                    ],
                    "outside",
                ),
            ):
                errors = io.StringIO()
                with (
                    self.subTest(reason=reason),
                    contextlib.redirect_stderr(errors),
                    self.assertRaises(SystemExit),
                ):
                    cli(*args)
                self.assertIn(reason, errors.getvalue())
                self.assertFalse(output.exists())

    def test_codex_namespaces_roundtrip_without_ambiguous_leaf_calls(self):
        specs = [
            {
                "type": "namespace",
                "name": server,
                "tools": [{"type": "function", **TOOL["function"]}],
            }
            for server in ("mcp__first", "mcp__second")
        ]
        body = dict(input="Find birch.", tools=specs)
        tools = model_input("codex", body, tools=True)["tools"]
        with self.assertRaisesRegex(ValueError, "Undeclared"):
            proposal(COMMAND, tools)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            model_input("codex", dict(body, tools=[specs[0], specs[0]]), tools=True)
        name = "mcp__second.lookup"
        command = COMMAND.replace("lookup", name)
        call = proposal(command, tools).as_call("id1")
        answer = Answer("local", command, 8, 12, True, call)
        _, output = response_body(ROUTES["codex"], answer, False)
        response = json.loads(output)
        (wire,) = response["output"]
        self.assertEqual((wire["namespace"], wire["name"]), ("mcp__second", "lookup"))
        self.assertEqual(reply_for("codex", response)["tool_calls"], [call])
        history = dict(
            body,
            input=[
                wire,
                {"type": "function_call_output", "call_id": "id1", "output": "record"},
            ],
        )
        self.assertEqual(
            model_input("codex", history, tools=True)["messages"][0]["tool_calls"],
            [call],
        )

    def test_tool_history_and_real_token_boundaries_survive_capture(self):
        target, tokenizer, _ = _tiny_models()
        target.config.max_position_embeddings = 32768
        tokenizer.eos_token = tokenizer.convert_ids_to_tokens(255)
        engine = Engine(
            GreedySession(target, tokenizer),
            {"model": TARGET, "max_tokens": 512, "max_prompt": 32768},
        )

        def emit(text):
            return (
                engine.tokenizer.encode(text, add_special_tokens=False) + [255],
                [],
                0.0,
            )

        first = {**QUESTION, "tools": [TOOL]}
        path = "/tools/capture/pi/abc/v1/chat/completions"
        with (
            tempfile.TemporaryDirectory() as temp,
            running(engine, Path(temp), tools=True) as server,
            patch(
                "draftfit.inference.dspark.decode",
                side_effect=[emit(COMMAND), emit("Result 513")],
            ),
        ):
            status, body = post(server, path, first)
            self.assertEqual(status, 200)
            reply = body["choices"][0]["message"]
            (fn,) = reply["tool_calls"]
            result = {"role": "tool", "tool_call_id": fn["id"], "content": "513"}
            second = {**first, "messages": [*first["messages"], reply, result]}
            self.assertEqual(post(server, path, second)[0], 200)
            calls = sorted(
                (
                    next(read_calls("otel", p))
                    for p in (Path(temp) / "otlp").glob("*.json")
                ),
                key=lambda c: len(c["messages"]),
            )
            self.assertEqual(len(calls), 2)
            self.assertNotIn("513", json.dumps(calls[0]["messages"]))
            self.assertEqual(calls[1]["messages"][-1], result)
            for call, text in zip(calls, (COMMAND, "Result 513"), strict=True):
                replay = tokenize_call(call, engine.tokenizer, 4096)
                ids = call["original_input_ids"]
                completion = emit(text)[0]
                self.assertEqual(ids, prompt_ids(call, engine.tokenizer))
                self.assertEqual(replay.ids, ids + completion)
                self.assertEqual(
                    replay.loss_mask, [0] * len(ids) + [1] * len(completion)
                )
            from draftfit.agent_traces.spool import private_dir
            from draftfit.agent_traces.team import INBOX

            inbox = private_dir(Path(temp) / INBOX)
            (Path(temp) / "otlp").rename(inbox / "alice")
            with patch(
                "draftfit.application.trace_batch.target_tokenizer",
                return_value=tokenizer,
            ):
                summary = cli("inspect", "--team", temp, "--verify-native")
            self.assertEqual(summary["verified_pairs"], 2)
            self.assertEqual(summary["calls_by_client_or_source"], {"pi": 2})
            self.assertEqual(
                summary["native_replay"]["prompt_tokens"],
                sum(len(c["original_input_ids"]) for c in calls),
            )
            self.assertNotIn("Result 513", json.dumps(summary))
            calls[0]["response"]["tool_calls"][0]["function"]["arguments"] = "{}"
            with self.assertRaisesRegex(ValueError, "tool call"):
                tokenize_call(calls[0], engine.tokenizer, 4096)

    def test_undeclared_partial_or_ambiguous_calls_fail(self):
        for raw in (
            COMMAND.replace("lookup", "remove"),
            COMMAND + COMMAND,
            '<tool_call>{"name":"lookup"}</tool_call>',
            COMMAND[:-1],
            COMMAND.replace('"key"', '"key":1,"key"'),
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                proposal(raw, [TOOL])

    def test_sse_and_json_return_the_same_call_for_each_agent(self):
        from draftfit.agent_traces.invocation import messages_for

        answer = Answer(
            "local", COMMAND, 8, 12, True, proposal(COMMAND, [TOOL]).as_call("id1")
        )
        for client, path in ROUTES.items():
            with self.subTest(client=client):
                _, body = response_body(path, answer, False)
                whole = reply_for(client, json.loads(body))
                _, stream = response_body(path, answer, True)
                reader = Stream(client)
                events = [
                    reader.event(l[6:])
                    for l in stream.splitlines()
                    if l.startswith(b"data: ")
                ]
                for msg in (whole, events[-1]):
                    (clean,) = messages_for(msg)
                    (fn,) = clean["tool_calls"]
                    self.assertEqual(fn["id"], "id1")
                    self.assertEqual(fn["function"]["name"], "lookup")
                    args = fn["function"]["arguments"]
                    self.assertEqual(
                        json.loads(args) if isinstance(args, str) else args,
                        {"key": "birch"},
                    )
