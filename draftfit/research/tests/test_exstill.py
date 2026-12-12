"""Check pass boundaries against a sequential greedy verifier."""

import itertools
import unittest

from draftfit.research.papers.exstill.method import committed_lengths


class CachedAnswerTests(unittest.TestCase):
    def test_short_sequences_against_serial_rollout(self):
        # A draft predicts 1 after 0 and 0 otherwise, including at the prompt.
        for size in range(1, 7):
            for tokens in itertools.product((0, 1), repeat=size):
                for answer in (tokens, (*tokens, 2)):
                    guesses = [0] + [1 - x for x in answer[:-1]]
                    for k in (1, 2, 3, 6, 15):
                        emitted = []
                        lengths = []
                        while len(emitted) < len(answer):
                            start = len(emitted)
                            proposed = emitted.copy()
                            for _ in range(k):
                                proposed.append(1 - proposed[-1] if proposed else 0)
                            for token in proposed[start:]:
                                if (
                                    len(emitted) == len(answer)
                                    or token != answer[len(emitted)]
                                ):
                                    break
                                emitted.append(token)
                            if len(emitted) < len(answer):
                                emitted.append(answer[len(emitted)])
                            lengths.append(len(emitted) - start)
                        self.assertEqual(
                            committed_lengths(answer, guesses, k, eos_id=2), lengths
                        )

    def test_budget_eos_and_correction(self):
        self.assertEqual(committed_lengths([1, 2], [1, 2], 6, eos_id=2), [2])
        self.assertEqual(
            committed_lengths([1, 2, 3, 4], [1, 2, 9, 4], 2, eos_id=9), [3, 1]
        )
        self.assertEqual(
            committed_lengths([1, 2, 3, 4], [1, 0, 3, 4], 6, eos_id=9), [2, 2]
        )
        for answer, pred, k in [
            ([], [], 1),
            ([1], [1, 2], 1),
            ([2, 1], [2, 1], 2),
            ([1], [1], 0),
            ([1], [1], True),
        ]:
            with self.assertRaises(ValueError):
                committed_lengths(answer, pred, k, eos_id=2)
