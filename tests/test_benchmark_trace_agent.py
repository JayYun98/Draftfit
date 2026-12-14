import unittest

from scripts.benchmark_trace_agent import CATALOG, KEY, run_agent, trajectory_parity


class LookupContractTest(unittest.TestCase):
    def test_result_reaches_next_turn_and_must_be_returned(self):
        for correct in (True, False):

            def reply(messages):
                if messages[-1]["role"] == "user":
                    self.assertNotIn(CATALOG[KEY], str(messages))
                    return f"LOOKUP {KEY}", {}
                self.assertEqual(messages[-1], dict(role="tool", content=CATALOG[KEY]))
                return messages[-1]["content"] if correct else "wrong", {}

            result = run_agent(reply)
            self.assertEqual(len(result["tool_calls"]), 1)
            self.assertEqual(result["correct"], correct)

    def test_unguarded_guess_cannot_pass(self):
        result = run_agent(lambda _: (CATALOG[KEY], {}))
        self.assertFalse(result["correct"])
        self.assertEqual(result["tool_calls"], [])

    def test_parity_checks_each_prompt_and_raw_tokens_including_stop(self):
        first = {"prompt_sha256": "prompt", "token_ids": [5, 2]}
        last = {"prompt_sha256": "after-tool", "token_ids": [8, 2]}
        reference = {"turns": [first, last]}
        for variant in (
            [first],
            [first, dict(last, token_ids=[8])],
            [first, dict(last, prompt_sha256="different")],
        ):
            parity = trajectory_parity(
                {
                    "baseline": {"turns": variant},
                    "target_only": reference,
                    "adapted": reference,
                }
            )
            self.assertEqual(
                parity, {"target_only": True, "baseline": False, "adapted": True}
            )

    def test_fresh_entry_is_shared_by_question_tool_and_grader(self):
        from scripts.benchmark_trace_agent import lookup_fixture

        key, value = lookup_fixture("fresh-entry")
        self.assertNotEqual((key, value), lookup_fixture())
        self.assertEqual((key, value), lookup_fixture("fresh-entry"))

        def reply(messages):
            if messages[-1]["role"] == "user":
                self.assertIn(key, messages[-1]["content"])
                self.assertNotIn(value, messages[-1]["content"])
                return f"LOOKUP {key}", {}
            return messages[-1]["content"], {}

        result = run_agent(reply, key, value)
        self.assertTrue(result["correct"])
        self.assertEqual(
            result["tool_calls"], [dict(tool="lookup", key=key, result=value)]
        )
