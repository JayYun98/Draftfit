import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from sources import adapt, digest
from stage import (
    GROUP_IDENTITY_VERSION,
    RECIPE,
    SPLITS,
    freeze_groups,
    jsonl,
    put,
    read_recipe,
    requests,
    sha,
    write_json,
)


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            put(handle, row)


class DatasetRecipeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, str(RECIPE.with_name("prepare.py")), *map(str, args)],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_stage_keeps_related_tasks_together_and_links_tool_history(self):
        prompt = "Write Python code to format the two fields."
        call = {"id": "call-1", "function": {"name": "lookup", "arguments": {"x": 8}}}
        tools = [
            {
                "type": "function",
                "function": {"name": "lookup", "parameters": {"type": "object"}},
            }
        ]
        turn = [
            {"role": "system", "content": ""},
            {"role": "user", "content": "Look up the local value."},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "content": {"value": 8}},
            {"role": "assistant", "content": "The source answer."},
        ]
        raw = {
            "perfectblend": [
                {
                    "source": "theblackcat102/evol-codealpaca-v1",
                    "conversations": [
                        {"from": "human", "value": prompt},
                        {"from": "gpt", "value": "Old source answer."},
                    ],
                }
            ],
            "opencode": [{"id": "1", "input": prompt}],
            "nemotron_interactive": [{"uuid": "1", "tools": tools, "messages": turn}],
            "nemotron_tool": [
                {
                    "uuid": "2",
                    "tools": tools,
                    "messages": [
                        *turn,
                        {"role": "user", "content": prompt},
                        {
                            "role": "assistant",
                            "content": "The original answer to the same coding task.",
                        },
                        {"role": "user", "content": "Why is that output correct?"},
                        {"role": "assistant", "content": "The final answer."},
                    ],
                }
            ],
            "swe_smith": [
                {
                    "traj_id": ident,
                    "instance_id": "same-repository-issue",
                    "messages": json.dumps(
                        [
                            {
                                "role": "user",
                                "content": f"Inspect repo issue variant {ident}.",
                            },
                            *turn[2:],
                        ]
                    ),
                }
                for ident in ("first", "second")
            ],
            "openthoughts": [
                {
                    "domain": "science",
                    "conversations": [
                        {"from": "human", "value": "Why does ice float?"},
                        {"from": "gpt", "value": str(i)},
                    ],
                }
                for i in range(3)
            ],
            "longmit": [
                {
                    "question": "When was it built?",
                    "clue_docs": [{"id": "a", "content": "Built in 2020."}],
                    "all_docs": [{"id": "b", "content": "An irrelevant document."}],
                }
            ],
            "longcite": [
                {
                    "prompt": "Cite.\n[Document Start]\n<C0>Built in 2020.\n[Document End]\nWhen was it built?",
                    "response": "Do not pass this answer.",
                }
            ],
        }
        for pool, rows in raw.items():
            write_rows(self.root / f"{pool}.jsonl", rows)
        stage = self.root / "stage"
        result = self.cli("stage", "--raw-dir", self.root, "--output", stage)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = [
            row for name in SPLITS for row in jsonl(stage / f"requests.{name}.jsonl")
        ]
        self.assertEqual(set(raw), {row["pool"] for row in rows})
        for related in (
            {"perfectblend", "opencode", "nemotron_tool"},
            {"swe_smith"},
            {"longmit", "longcite"},
        ):
            selected = [row for row in rows if row["pool"] in related]
            self.assertEqual(
                len({(row["group_id"], row["split"]) for row in selected}), 1
            )
        tool_after_result = next(
            row
            for row in rows
            if row["pool"] == "nemotron_tool" and len(row["prefix"]) == 4
        )
        self.assertEqual(tool_after_result["prefix"][-1]["tool_call_id"], "call-1")
        self.assertEqual(
            json.loads(tool_after_result["prefix"][-1]["content"]), {"value": 8}
        )
        self.assertEqual(tool_after_result["prefix"][0]["content"], "")
        self.assertFalse(tool_after_result["missing_tool_schemas"])
        self.assertTrue(
            any(
                row["missing_tool_schemas"] == ["lookup"]
                for row in rows
                if row["pool"] == "swe_smith"
            )
        )
        self.assertEqual(sum(row["pool"] == "openthoughts" for row in rows), 1)
        self.assertNotIn("Old source answer", json.dumps(rows))
        self.assertNotIn("Do not pass this answer", json.dumps(rows))

    def test_swe_observations_stay_in_the_prefix_without_linking_issues(self):
        config = read_recipe(RECIPE)
        observation = "Observation: the process printed the same status."
        no_output = "Your command ran successfully and did not produce any output."

        def user_observation(text):
            return {
                "role": "user",
                "message_type": "observation",
                "content": [{"type": "text", "text": text}],
            }

        tasks = [
            adapt(
                "swe_smith",
                f"fixture:{ident}",
                {
                    "traj_id": ident,
                    "instance_id": ident,
                    "messages": json.dumps(
                        [
                            user_observation(f"Investigate issue {ident}."),
                            {"role": "assistant", "content": "Checking the state."},
                            {"role": "user", "content": observation},
                            {"role": "assistant", "content": "Trying again."},
                            {"role": "user", "content": no_output},
                            {"role": "assistant", "content": "Finished."},
                        ]
                    ),
                },
                {},
                [],
                24000,
            )
            for ident in ("alpha", "beta")
        ]
        matching_issue = adapt(
            "opencode",
            "fixture:copy",
            {"id": "copy", "input": "Investigate issue alpha."},
            {},
            [],
            24000,
        )
        assigned = freeze_groups([*tasks, matching_issue], config, {}, [], {})
        alpha, beta, copy = (
            assigned[task.aliases[0]] for task in [*tasks, matching_issue]
        )
        self.assertNotEqual(alpha[0], beta[0])
        self.assertEqual(alpha, copy)
        observed = [
            row
            for row in requests(tasks, assigned, config, {}, {})
            if row["variant"] == "5"
        ]
        self.assertEqual(len(observed), 2)
        for row in observed:
            self.assertEqual(row["observation_user_positions"], [2, 4])
            self.assertEqual(row["prefix"][2], {"role": "user", "content": observation})
            self.assertEqual(row["prefix"][4], {"role": "user", "content": no_output})

    def test_new_duplicate_link_cannot_join_an_absent_frozen_evaluation_group(self):
        config = read_recipe(RECIPE)
        train = adapt(
            "opencode",
            "new-scan",
            {"id": "0", "input": "A library formatting task."},
            {},
            [],
            24000,
        )
        inherited = {
            "source:opencode:0": ("training-group", "train"),
            "source:opencode:17": ("evaluation-group", "test"),
        }
        with self.assertRaisesRegex(ValueError, "join two frozen groups"):
            freeze_groups(
                [train], config, inherited, [["opencode:0", "opencode:17"]], {}
            )

    def test_inherited_rendered_prefix_cannot_move_to_train(self):
        def stage_args(name, **rows_by_pool):
            raw = self.root / name
            raw.mkdir()
            for pool in read_recipe(RECIPE)["pools"]:
                write_rows(raw / f"{pool}.jsonl", rows_by_pool.get(pool, []))
            return "stage", "--raw-dir", raw, "--output", self.root / f"{name}-stage"

        original = stage_args(
            "original",
            longmit=[
                {
                    "question": "What year is listed in document 6?",
                    "clue_docs": [{"id": "6", "content": "The listed year is 1926."}],
                    "all_docs": [],
                }
            ],
        )
        result = self.cli(*original)
        self.assertEqual(result.returncode, 0, result.stderr)
        (previous,) = jsonl(original[-1] / "requests.test.jsonl")

        middle = stage_args(
            "middle", opencode=[{"id": "unrelated", "input": "A different prompt."}]
        )
        result = self.cli(*middle, "--inherit-splits", original[-1])
        self.assertEqual(result.returncode, 0, result.stderr)

        copy = stage_args(
            "copy",
            opencode=[{"id": "exact-copy", "input": previous["prefix"][0]["content"]}],
        )
        result = self.cli(*copy, "--inherit-splits", middle[-1])
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertIn("an identical prefix crosses splits", result.stderr)
        self.assertFalse((copy[-1] / "manifest.json").exists())

    def selection_inputs(self):
        stage = self.root / "stage"
        stage.mkdir()
        config = read_recipe(RECIPE)
        (stage / "recipe.yaml").write_bytes(RECIPE.read_bytes())
        (stage / "groups.jsonl").touch()
        (stage / "documents.jsonl").touch()
        profile = self.root / "profile.json"
        write_json(
            profile,
            {
                "target_id": "fixture",
                "target_revision": "a" * 40,
                "tokenizer_id": "fixture",
                "tokenizer_revision": "b" * 40,
                "template_sha256": "c" * 64,
                "runtime": "fixture",
                "reasoning_mode": "none",
                "context_limit": 12288,
                "vocab_size": 2048,
                "decode_settings": {"temperature": 0},
            },
        )
        teacher = self.root / "teacher.jsonl"
        profile_digest = sha(profile)
        requests, responses = {split: [] for split in SPLITS}, []
        sample_prefixes = [400, 2151, 4120, 8210]
        length_choices = {
            domain: iter(p for p, n in zip(sample_prefixes, counts) for _ in range(n))
            for domain, counts in config["domain_length_percent"].items()
        }

        def add(split, pool, domain, prefix_width, truncated=False):
            n = len(responses) + 1
            ident = f"event-{n}"
            event = {
                "id": ident,
                "pool": pool,
                "primary_domain": domain,
                "group_id": f"task-{n}",
                "split": split,
                "domain_label": "reviewed",
                "missing_tool_schemas": [],
                "prefix": [{"role": "user", "content": f"New prompt number {n}"}],
                "tags": [],
                "tools": [],
                "source_row_id": f"{pool}:{n}",
                "source_locator": str(n),
                "source_tag": None,
            }
            event["request_sha256"] = digest(event)
            requests[split].append(event)
            responses.append(
                {
                    "id": ident,
                    "profile_sha256": profile_digest,
                    "request_sha256": event["request_sha256"],
                    "finish_reason": "length" if truncated else "stop",
                    "assistant": {"role": "assistant", "content": "Teacher response."},
                    "prefix_ids": [n] + [11] * (prefix_width - 1),
                    "output_ids": [7, 8, 9],
                }
            )

        for pool, spec in config["pools"].items():
            for domain, pct in spec["domain_percent"].items():
                for _ in range(pct):
                    add("train", pool, domain, next(length_choices[domain]))
        add("train", "perfectblend", "general", 200, truncated=True)
        for split in SPLITS[1:]:
            for domain in config["domain_length_percent"]:
                pool = next(
                    key
                    for key, spec in config["pools"].items()
                    if domain in spec["domain_percent"]
                )
                add(split, pool, domain, 100)
        for split, rows in requests.items():
            write_rows(stage / f"requests.{split}.jsonl", rows)
        manifest = {
            "kind": "draft_dataset_v2_stage",
            "group_identity_version": GROUP_IDENTITY_VERSION,
            "sha256": {path.name: sha(path) for path in stage.iterdir()},
        }
        write_json(stage / "manifest.json", manifest)
        write_rows(teacher, responses)
        return stage, profile, teacher

    def test_select_exact_mix_and_mask_or_explain_shortfall(self):
        stage, profile, teacher = self.selection_inputs()
        args = (
            "select",
            "--stage",
            stage,
            "--teacher-profile",
            profile,
            "--teacher-results",
            teacher,
            "--validation-per-domain",
            1,
            "--test-per-domain",
            1,
        )
        output = self.root / "selected"
        result = self.cli(*args, "--output", output, "--train-events", 100)
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual(manifest["recipe_run"], "custom")
        counts = manifest["counts"]
        self.assertEqual([counts[name]["events"] for name in SPLITS], [100, 5, 5])
        self.assertEqual(
            counts["train"]["length_bucket"],
            {"le_2k": 40, "2k_4k": 30, "4k_8k": 20, "8k_12k": 10},
        )
        self.assertEqual(counts["train"]["pooled"]["nemotron_tool"], 10)
        self.assertEqual(
            counts["train"]["views"],
            {"train_core": 70, "train_mid": 20, "train_long": 10},
        )
        self.assertEqual(counts["train"]["supervised_tokens"], 300)
        self.assertEqual(manifest["teacher_audit"]["excluded"], {"train:length": 1})
        eval_requests = list(jsonl(output / "test.requests.jsonl"))
        self.assertEqual(len(eval_requests), 5)
        self.assertTrue(
            all(row["messages"][-1]["role"] == "user" for row in eval_requests)
        )
        for row in jsonl(output / "train.tokens.jsonl"):
            self.assertEqual(row["input_ids"][-3:], [7, 8, 9])
            self.assertEqual(
                row["loss_mask"], [0] * (len(row["input_ids"]) - 3) + [1] * 3
            )
        report, incomplete = self.root / "shortfall.json", self.root / "incomplete"
        failure = self.cli(*args, "--output", incomplete, "--report", report)
        self.assertEqual(failure.returncode, 2, failure.stderr)
        self.assertFalse(incomplete.exists())
        details = json.loads(report.read_text())
        self.assertEqual(details["split"], "train")
        self.assertEqual(details["requested"]["domain_counts"]["general"], 4000)
        self.assertEqual(details["availability"]["domain_counts"]["general"], 20)

    def test_select_rejects_token_prefix_shared_by_train_and_test(self):
        stage, profile, teacher = self.selection_inputs()
        rows = list(jsonl(teacher))
        rows[-1]["prefix_ids"] = rows[0]["prefix_ids"]
        duplicate = self.root / "teacher-leak.jsonl"
        write_rows(duplicate, rows)
        output = self.root / "leaked"
        result = self.cli(
            "select",
            "--stage",
            stage,
            "--teacher-profile",
            profile,
            "--teacher-results",
            duplicate,
            "--output",
            output,
            "--train-events",
            100,
        )
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertIn("the same prefix in two splits", result.stderr)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
