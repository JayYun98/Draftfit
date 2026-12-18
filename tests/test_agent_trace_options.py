"""Observe the public batch interface and independently compute accumulated updates."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import torch
from safetensors.torch import load_file

from draftfit.agent_traces.tokenization import Replay
from draftfit.application.trace_cli import main
from draftfit.application.trace_recipes import (
    RecipeName,
    recipe_catalog,
    resolve_recipe,
)
from draftfit.training.dspark_replay import _models, fit_windows


class BatchOptionsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_tail_and_grouped_updates_match_direct_adamw(self):
        samples = [Replay([4, 5, i, 3, 2], 2) for i in (9, 12, 7, 19, 16)]
        _, _, draft, capture, wrapper = _models("tiny-cpu", "cpu", None, {})
        rate = 0.0003
        opt = torch.optim.AdamW(draft.parameters(), lr=rate)
        losses = []
        for chunk in [samples[:3], samples[3:]]:
            opt.zero_grad(set_to_none=True)
            for sample in chunk:
                ids = torch.tensor([sample.ids])
                feat = capture.capture(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    loss_mask=torch.tensor([sample.loss_mask]),
                )
                loss, _, _ = wrapper(
                    input_ids=ids,
                    hidden_states=feat.hidden_states,
                    target_last_hidden_states=feat.last_hidden_states,
                    loss_mask=feat.loss_mask,
                )
                losses.append(loss.item())
                (loss / len(chunk)).backward()
            torch.nn.utils.clip_grad_norm_(draft.parameters(), 1.0)
            opt.step()

        def groups(role, tokenizer, limit, budget):
            if role == "train":
                self.assertEqual(budget, 6)
                return [samples[:2], samples[2:]]
            self.assertEqual(budget, 1)
            return [samples[:1]]

        settings = dict(
            learning_rate=rate, accumulation_steps=3, max_steps=2, max_eval_steps=1
        )
        result = fit_windows(
            groups,
            self.root,
            profile="tiny-cpu",
            base_draft=None,
            settings=settings,
            trainable="all",
        )
        metrics = result["metrics"]
        self.assertEqual((metrics["train_windows"], metrics["optimizer_steps"]), (5, 2))
        self.assertAlmostEqual(
            metrics["train_loss"], (sum(losses[:2]) / 2 + sum(losses[2:]) / 3) / 2
        )
        actual = load_file(self.root / "checkpoint" / "model.safetensors")
        for key, expected in draft.state_dict().items():
            torch.testing.assert_close(actual[key], expected, rtol=0, atol=0, msg=key)

    def test_cli_persists_settings_and_checks_reuse(self):
        data = self.root / "rows.jsonl"
        data.write_text(
            "".join(
                json.dumps(
                    dict(
                        session_id=s, call_id=i, messages="Question", response="Answer"
                    )
                )
                + "\n"
                for s in range(3)
                for i in range(5)
            )
        )

        def fit(name, previous=None, rate="0.0004"):
            path = self.root / name
            args = [
                "train",
                "--recipe",
                "tiny-cpu",
                "--source",
                "calls",
                str(data),
                "--output",
                str(path),
                "--max-steps",
                "1",
                "--accumulation-steps",
                "2",
                "--max-eval-steps",
                "3",
                "--num-anchors",
                "2",
                "--max-length",
                "48",
                "--trainable",
                "heads",
                "--learning-rate",
                rate,
                "--device",
                "cpu",
            ]
            if previous:
                args += ["--previous", str(self.root / previous)]
            with redirect_stdout(io.StringIO()):
                main(args)
            return json.loads((path / "result.json").read_text())

        first = fit("first")
        train = first["training"]
        self.assertEqual(
            (train["max_length"], train["num_anchors"], train["trainable"]),
            (48, 2, "heads"),
        )
        self.assertEqual(
            (train["learning_rate"], train["accumulation_steps"]), (0.0004, 2)
        )
        self.assertEqual(
            [
                train["metrics"][k]
                for k in ("train_windows", "optimizer_steps", "eval_windows")
            ],
            [2, 1, 3],
        )
        again = fit("again", "first")
        self.assertTrue(again["unchanged"])
        changed = fit("changed", "again", "0.0002")
        self.assertNotEqual(changed["fingerprint"], first["fingerprint"])
        self.assertNotEqual(changed["checkpoint_sha256"], first["checkpoint_sha256"])
        self.assertEqual(changed["training"]["split"], train["split"])

    def test_invalid_overrides_rejected_before_writing(self):
        for options in [
            dict(max_length=4097),
            dict(learning_rate=float("nan")),
            dict(learning_rate=True),
            dict(learning_rate=0),
            dict(accumulation_steps=257),
            dict(trainable="other"),
            dict(num_anchors=False),
            dict(device="cpu"),
            dict(max_steps="2"),
            dict(batch_size=42),
            dict(recipe="tiny-cpu"),
        ]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                resolve_recipe(RecipeName.NATIVE, "base", options)
        dest = self.root / "must-not-exist"
        data = self.root / "empty.jsonl"
        data.touch()
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            main(
                [
                    "train",
                    "--recipe",
                    "tiny-cpu",
                    "--source",
                    "calls",
                    str(data),
                    "--output",
                    str(dest),
                    "--max-steps",
                    "0",
                ]
            )
        self.assertFalse(dest.exists())

    def test_advertised_defaults_match_unmodified_cpu_recipe(self):
        data = self.root / "rows.json"
        data.write_text(
            json.dumps(
                [
                    dict(
                        session_id=s, call_id=1, messages="Question", response="Answer"
                    )
                    for s in range(3)
                ]
            )
        )
        defaults = next(
            r["defaults"] for r in recipe_catalog() if r["name"] == "tiny-cpu"
        )

        def run(name, flags):
            dest = self.root / name
            with redirect_stdout(io.StringIO()):
                main(
                    [
                        "train",
                        "--source",
                        "calls",
                        str(data),
                        "--recipe",
                        "tiny-cpu",
                        "--output",
                        str(dest),
                        *flags,
                    ]
                )
            return json.loads((dest / "result.json").read_text())

        original = run("no-flags", [])
        self.assertEqual({k: original["training"][k] for k in defaults}, defaults)
        explicit = run("explicit", ["--device", "auto", "--accumulation-steps", "1"])
        self.assertEqual(original["checkpoint_sha256"], explicit["checkpoint_sha256"])
