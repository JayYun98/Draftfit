"""Offline acceptance: real DSpark gradients, session isolation and checkpoint reload."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from draftfit.agent_traces.replay_dataset import session_split
from draftfit.agent_traces.tokenization import (
    prompt_agreement,
    prompt_ids,
    tokenize_call,
)
from draftfit.agent_traces.trainer import train_batch
from draftfit.modeling.draft.dspark import DSparkDraftModel
from draftfit.training.dspark_replay import _tiny_models


def calls():
    return [
        {
            "session_id": s,
            "trace_id": s,
            "call_id": str(i),
            "fidelity": "reconstructed",
            "messages": [
                {"role": "user", "content": "prompt " + s},
                {"role": "assistant", "content": "earlier reply"},
                {"role": "user", "content": "continue"},
            ],
            "response": {"role": "assistant", "content": "new reply"},
        }
        for i, s in enumerate(("a", "a", "b"))
    ]


class TraceTrainingTest(unittest.TestCase):
    def test_invalid_training_inputs_fail_before_render_or_capture(self):
        call = calls()[0]
        for overrides, error, reason in (
            (dict(messages=[]), ValueError, "nonempty"),
            (dict(response={"role": "user"}), ValueError, "assistant"),
            (dict(response={"content": ""}), ValueError, "empty"),
            (
                dict(response={"content": [{"type": "tool_result", "id": "r"}]}),
                ValueError,
                "one assistant",
            ),
            (dict(template_kwargs=[]), TypeError, "template kwargs"),
            (
                dict(messages=[{"role": "user", "content": [{"type": "image"}]}]),
                TypeError,
                "multimodal",
            ),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(error, reason):
                tokenize_call({**call, **overrides}, None, 100)
        with self.assertRaisesRegex(ValueError, "four"):
            tokenize_call(call, None, 3)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            prompt_agreement([1], [True])

    def test_template_must_preserve_prompt_and_adjacent_labels(self):
        class Template:
            completion = []

            def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
                self.first = messages[0]
                return [3, 4] if add_generation_prompt else self.completion

        renderer = Template()
        call = calls()[0]
        call["messages"].insert(0, {"role": "developer", "content": "policy"})
        for rendered, reason in (
            ([3, 5, 6, 7], "preserve"),
            ([3, 4, 6], "consecutive"),
        ):
            renderer.completion = rendered
            with self.assertRaisesRegex(ValueError, reason):
                tokenize_call(call, renderer, 5)
        renderer.completion = [3, 4, 6, 7]
        replay = tokenize_call(call, renderer, 5)
        self.assertEqual(renderer.first, {"role": "system", "content": "policy"})
        self.assertEqual(replay.loss_mask, [0, 0, 1, 1])
        with self.assertRaisesRegex(ValueError, "four"):
            list(replay.windows(3))

    def test_recipe_errors_do_not_create_an_output(self):
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            recipe, destination = root / "recipe.json", root / "out"
            with self.assertRaisesRegex(ValueError, "recipe JSON"):
                train_batch(calls(), str(recipe), destination)
            base = dict(recipe="qwen3-4b-dspark", base_draft=".")
            for bad, reason in (
                (dict(recipe="unknown"), "recipe"),
                (dict(extra=True), "recipe"),
                (dict(max_steps=True), "positive integer"),
                (dict(trainable="all_heads"), "trainable"),
            ):
                recipe.write_text(json.dumps({**base, **bad}))
                with self.assertRaisesRegex(ValueError, reason):
                    train_batch(calls(), str(recipe), destination)
                self.assertFalse(destination.exists())
            destination.write_text("existing")
            with self.assertRaises(FileExistsError):
                train_batch(calls(), "tiny-cpu", destination)
            self.assertEqual(destination.read_text(), "existing")

    def test_finite_corruption_cannot_be_served_even_with_a_matching_digest(self):
        from safetensors.torch import save_file

        from draftfit.application.trace_artifacts import serving_artifact
        from draftfit.artifacts import checkpoint_digest
        from draftfit.data.qwen3_4b import REVISION, TARGET

        with tempfile.TemporaryDirectory() as tmp:
            batch = Path(tmp)
            output = batch / "training"
            training = dict(
                target=TARGET,
                target_revision=REVISION,
                device="mps",
                trainable="heads",
                metrics={"optimizer_steps": 8},
            )
            receipt = dict(output=str(output), training=training)

            def export(name, value):
                path = output / name
                path.mkdir(parents=True, exist_ok=True)
                training[name] = str(path)
                (path / "config.json").write_text("{}")
                save_file(
                    {
                        "confidence_head.proj.weight": torch.tensor(
                            [[value]], dtype=torch.bfloat16
                        )
                    },
                    path / "model.safetensors",
                )
                receipt[name + "_sha256"] = checkpoint_digest(path)
                (batch / "result.json").write_text(json.dumps(receipt))

            export("baseline", 0.232)
            export("checkpoint", 0.233)
            serving_artifact(batch, "adapted")
            export("checkpoint", 1112.0)
            with self.assertRaisesRegex(ValueError, "confidence"):
                serving_artifact(batch, "adapted")
            serving_artifact(batch, "baseline")

    def test_native_completion_keeps_noncanonical_bytes_and_its_real_stop(self):
        from draftfit.agent_traces.native import completion_evidence
        from draftfit.agent_traces.tokenization import validate_snapshot
        from draftfit.data.qwen3_4b import TARGET

        _, tokenizer, _ = _tiny_models()
        tokenizer.eos_token = tokenizer.convert_ids_to_tokens(255)
        call = calls()[0]
        prompt = prompt_ids(call, tokenizer)
        tokens = tokenizer.encode("new reply", add_special_tokens=False) + [255]
        call.update(
            model=TARGET,
            original_input_ids=prompt,
            native_completion=completion_evidence(tokenizer, tokens),
        )
        length = len(prompt) + len(tokens)
        self.assertEqual(
            validate_snapshot([call], tokenizer, length),
            dict(
                max_length=length,
                longest_call=length,
                prompt_tokens=len(prompt),
                completion_tokens=len(tokens),
            ),
        )
        with self.assertRaisesRegex(ValueError, "Call 1 needs"):
            validate_snapshot([call], tokenizer, length - 1)
        actual = tokenize_call(call, tokenizer, 4096)
        self.assertEqual(actual.ids, prompt + tokens)
        self.assertEqual(actual.loss_mask, [0] * len(prompt) + [1] * len(tokens))
        for evidence in [
            {"ids": tokens[:-1]},
            {"ids": [True, 255]},
            {"ids": [999, 255]},
            {"ids": [255, 255]},
            {"ids": [42, 255]},
            {"revision": "other"},
            {"template_sha256": "other"},
        ]:
            with self.subTest(evidence=evidence), self.assertRaises(ValueError):
                tokenize_call(
                    {
                        **call,
                        "native_completion": {**call["native_completion"], **evidence},
                    },
                    tokenizer,
                    128,
                )
        with self.assertRaisesRegex(ValueError, "prompt"):
            tokenize_call({**call, "original_input_ids": prompt[1:]}, tokenizer, 128)
        with self.assertRaisesRegex(ValueError, "Call 2"):
            validate_snapshot([call, calls()[0]], tokenizer)

    def test_leading_text_has_no_synthetic_end_of_turn(self):
        _, tokenizer, _ = _tiny_models()
        call = {**calls()[0], "response_boundary": "before_tool"}
        replay = tokenize_call(call, tokenizer, 512)
        self.assertEqual(
            tokenizer.decode(replay.ids[replay.prompt_length :]), "new reply"
        )

    def test_masks_everything_before_current_reply(self):
        _, tokenizer, _ = _tiny_models()
        replay = tokenize_call(calls()[0], tokenizer, 2048)
        supervised = [t for t, active in zip(replay.ids, replay.loss_mask) if active]
        self.assertEqual(tokenizer.decode(supervised), "new reply\n")
        self.assertIn(
            "earlier reply", tokenizer.decode(replay.ids[: replay.prompt_length])
        )
        for limit in (4, 5, 8, 9, 10, 11, 15, 512):
            windows = list(replay.windows(limit))
            self.assertTrue(all(len(w.ids) <= limit for w in windows))
            self.assertTrue(all(sum(w.loss_mask) >= 2 for w in windows))
            reconstructed = [
                token
                for i, w in enumerate(windows)
                for token in w.ids[w.prompt_length + int(i > 0) :]
            ]
            self.assertEqual(reconstructed, supervised)

    def test_replay_kwargs_original_tokens_and_tool_calls(self):
        _, tokenizer, _ = _tiny_models()
        tokenizer.chat_template = "{{ marker }}" + tokenizer.chat_template
        call = {
            **calls()[0],
            "chat_template_kwargs": {"marker": "header"},
            "response": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "name": "echo",
                        "id": "call-1",
                        "input": {"x": "marker"},
                    }
                ],
            },
        }
        replay = tokenize_call(call, tokenizer, 64)
        ids = prompt_ids({k: v for k, v in call.items() if k != "response"}, tokenizer)
        self.assertTrue(tokenizer.decode(ids).startswith("header"))
        self.assertEqual(replay.ids[: replay.prompt_length], ids)
        self.assertIn("echo", tokenizer.decode(replay.ids[replay.prompt_length :]))
        self.assertTrue(prompt_agreement(ids, ids)["exact"])
        self.assertEqual(
            prompt_agreement(ids, ids[:-1])["first_difference"], len(ids) - 1
        )
        with self.assertRaisesRegex(ValueError, "tokenizer controls"):
            tokenize_call(
                {**call, "chat_template_kwargs": {"truncation": True}}, tokenizer, 64
            )

    def test_persistent_assignments(self):
        split, ledger = session_split(["a", "b", "c", "d"])
        self.assertTrue(all(split.values()))
        later, history = session_split(["a", "b", "c", "d", "e"], ledger)
        for name in split:
            self.assertTrue(set(split[name]) <= set(later[name]))
        inactive = next(iter(later["test"]))
        removed, history = session_split(set("abcde") - {inactive}, history)
        self.assertNotIn(inactive, removed["test"])
        self.assertIn(inactive, history["test"])
        restored, _ = session_split("abcde", history)
        self.assertIn(inactive, restored["test"])

    def test_alignment_survives_both_draft_layouts_and_export(self):
        from draftfit.training.dspark_replay import _models

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, _, config = _tiny_models()
            config.dflash_config["sample_from_anchor"] = False
            DSparkDraftModel(config).save_pretrained(root / "base")
            path = root / "base/config.json"
            for layout in ("local", "published"):
                with self.subTest(layout=layout):
                    if layout == "published":
                        payload = json.loads(path.read_text())
                        payload.update(payload.pop("dflash_config"))
                        payload["architectures"] = ["Qwen3DSparkModel"]
                        path.write_text(json.dumps(payload))
                    *_, wrapper = _models("tiny-cpu", "cpu", root / "base", {})
                    self.assertIs(wrapper.sample_from_anchor, False)
                    settings = root / "recipe.json"
                    settings.write_text(
                        json.dumps(
                            {"recipe": "tiny-cpu", "base_draft": str(root / "base")}
                        )
                    )
                    trained = train_batch(calls(), str(settings), root / layout)
                    for name in ("baseline", "checkpoint"):
                        reloaded = DSparkDraftModel.from_pretrained(trained[name])
                        self.assertIs(
                            reloaded.config.dflash_config["sample_from_anchor"], False
                        )

    def test_warm_start_and_untouched_test(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = calls() + [{**calls()[0], "session_id": "third"}]
            first = train_batch(rows, "tiny-cpu", root / "first")
            test_sessions = first["split"]["test"]
            self.assertTrue(test_sessions)
            self.assertFalse(
                set(test_sessions) & {r["session_id"] for r in first["replay"]}
            )
            settings = root / "recipe.json"
            settings.write_text(
                json.dumps({"recipe": "tiny-cpu", "base_draft": first["checkpoint"]})
            )
            second = train_batch(rows, str(settings), root / "second")
            original = DSparkDraftModel.from_pretrained(first["checkpoint"])
            before = DSparkDraftModel.from_pretrained(second["baseline"])
            after = DSparkDraftModel.from_pretrained(second["checkpoint"])
            for a, b in zip(original.parameters(), before.parameters(), strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertFalse(torch.equal(before.fc.weight, after.fc.weight))

    @unittest.skipUnless(
        torch.backends.mps.is_available()
        and torch.backends.mps.is_macos_or_newer(14, 0),
        "requires BF16 MPS",
    )
    def test_mps_head_smoke_with_published_config_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = calls()
            for row in rows:
                row["response"]["content"] *= 30
            first = train_batch(rows, "tiny-cpu", root / "first")
            base = Path(first["checkpoint"])
            path = base / "config.json"
            config = json.loads(path.read_text())
            config.update(config.pop("dflash_config"))
            config["architectures"] = ["Qwen3DSparkModel"]
            path.write_text(json.dumps(config))
            settings = root / "recipe.json"
            settings.write_text(
                json.dumps(
                    {
                        "recipe": "tiny-cpu",
                        "base_draft": str(base),
                        "device": "mps",
                        "max_length": 32,
                        "num_anchors": 1,
                        "max_steps": 1,
                        "trainable": "heads",
                    }
                )
            )
            result = train_batch(rows, str(settings), root / "second")
            self.assertEqual(result["dtype"], "torch.bfloat16")
            self.assertEqual(result["metrics"]["optimizer_steps"], 1)
            self.assertEqual(result["metrics"]["eval_windows"], 1)
            self.assertTrue(
                all(
                    r["processed_response_tokens"] < r["response_tokens"]
                    for r in result["replay"]
                )
            )
            before = DSparkDraftModel.from_pretrained(
                result["baseline"], dtype="auto"
            ).state_dict()
            after = DSparkDraftModel.from_pretrained(
                result["checkpoint"], dtype="auto"
            ).state_dict()
            changed = {k for k in before if not torch.equal(before[k], after[k])}
            self.assertTrue(changed)
            self.assertTrue(
                all(k.startswith(("markov_head.", "confidence_head.")) for k in changed)
            )

    def test_split_updates_and_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = calls()
            with self.assertRaisesRegex(ValueError, "two independent sessions"):
                train_batch(rows[:2], "tiny-cpu", Path(directory))
            result = train_batch(rows, "tiny-cpu", Path(directory) / "first")
            json.dumps(result, allow_nan=False)
            held = set(result["split"]["eval"])
            self.assertFalse(held.intersection(result["split"]["train"]))
            steps = sum(row["session_id"] not in held for row in rows)
            self.assertEqual(result["metrics"]["optimizer_steps"], steps)
            self.assertEqual(result["metrics"]["eval_calls"], len(rows) - steps)
            trained = DSparkDraftModel.from_pretrained(result["checkpoint"])
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(29)
                _, _, config = _tiny_models()
                before = DSparkDraftModel(config)
            self.assertFalse(torch.equal(trained.fc.weight, before.fc.weight))
            for row in rows:
                if row["session_id"] in held:
                    row["response"]["content"] = "different evaluation data"
            other = train_batch(rows, "tiny-cpu", Path(directory) / "second")
            again = DSparkDraftModel.from_pretrained(other["checkpoint"])
            for a, b in zip(trained.parameters(), again.parameters(), strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertNotEqual(
                result["metrics"]["eval_loss"], other["metrics"]["eval_loss"]
            )


class PiForkSplitTests(unittest.TestCase):
    def test_nested_forks_keep_legacy_test_owner(self):
        from draftfit.agent_traces.lineage import split_call_sessions
        from draftfit.agent_traces.sources import read_calls

        with tempfile.TemporaryDirectory() as temp:

            def session(sid, parent=None):
                header = {"type": "session", "id": sid}
                if parent:
                    header["parentSession"] = str(
                        Path(temp) / f"2026-01-01T00-00-00-000Z_{parent}.jsonl"
                    )
                path = Path(temp) / f"2026-01-01T00-00-00-000Z_{sid}.jsonl"
                family = sid in ("root", "child", "leaf")
                entries = [
                    header,
                    {
                        "type": "message",
                        "id": "u",
                        "parentId": None,
                        "message": {
                            "role": "user",
                            "content": "same" if family else sid,
                        },
                    },
                    {
                        "type": "message",
                        "id": "a",
                        "parentId": "u",
                        "message": {"role": "assistant", "content": "answer"},
                    },
                ]
                path.write_text("".join(json.dumps(e) + "\n" for e in entries))
                return next(read_calls("pi", path))

            root, child, leaf = (
                session("root"),
                session("child", "root"),
                session("leaf", "child"),
            )
            others = [session("train"), session("eval")]
            previous = {"train": ["train"], "eval": ["eval"], "test": ["child"]}
            result = train_batch(
                [leaf, child, root, *others],
                "tiny-cpu",
                Path(temp) / "trained",
                previous_split=previous,
            )
            self.assertEqual(result["split"]["test"], ["child", "leaf", "root"])
            self.assertEqual(
                {r["session_id"] for r in result["replay"]}, {"train", "eval"}
            )
            for family in ([leaf, child, root], [leaf, root]):
                split, history = split_call_sessions(
                    [*family, *others], previous, session_split
                )
                self.assertEqual(split["test"], sorted(c["session_id"] for c in family))
                self.assertEqual(history["test"], ["child", "leaf", "root"])
            with self.assertRaisesRegex(ValueError, "overlapping"):
                split_call_sessions(
                    [leaf, child, root, *others],
                    {**previous, "train": ["train", "leaf"]},
                    session_split,
                )


if __name__ == "__main__":
    unittest.main()
