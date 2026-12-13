"""Small hand-computed oracles and mechanism-specific regressions."""

import json
import unittest

from draftfit.research.papers.reference_studies import STUDIES

EXPECTED = {
    "2502.18779v2": 0.8,
    "2605.04543v2": [0.2, 0.3, 0.5],
    "2609.21827v2": [0.4, [0, 2], [0, 0, 1], 1],
    "2608.03447v4": [[0, 0, 1], 0.25],
    "2610.33368v1": [0.25, 0.75],
    "2611.34010v2": [0, 1],
    "2601.23180v2": [[0, 0], True],
    "2609.39972v2": [
        [0.880797077978, 0.119202922022],
        [0.119202922022, 0.880797077978],
    ],
    "2611.05724v1": [[0.5, 0.25, 0.25], 3.5],
    "2611.25436v1": [1, 0.8, 0.5],
    "2611.11371v1": [0, 2],
    "2611.32269v1": [[1, 0], 1],
    "2611.38572v1": [2, 0.875],
    "2612.01605v1": [7],
    "2611.27217v1": [2, [2, 9, 1, 2, -1]],
    "2612.14213v1": [4],
    "2611.12464v1": [[-1, 1], [0, 2], [0, 3], [-1, 4]],
    "2611.02297v1": [4, 6],
    "2611.28349v2": [[1, "grammar"], [2, "grammar"]],
    "2611.05611v1": [[1, 2], [0.8, 0.4]],
    "2611.13442v2": [[1], 1, 1.4],
    "2612.05252v1": [1, [1, 1.3333333333333333, 1.25, 1]],
    "2612.00644v1": 1,
    "2612.13901v1": 1,
    "2610.41177v2": [0.4, 0.6],
    "2608.01651v2": [[2, 8, 4], 2],
    "2609.37029v2": [3, 3.46211715726],
    "2611.07263v1": [6, [12, 18]],
    "2610.34436v2": [[4, 5, 3], [4, 5, 6]],
    "2612.05672v1": [[1, 2], [[1, 1], [0, 3]]],
    "2601.21744v2": [0.75, 0.25],
    "2605.09329v3": [0.125, -0.125],
    "2611.31966v1": [1.3862943611198906, 0.5198603854199589],
    "2610.38095v1": 0.6931471805599453,
    "2611.24636v1": [[0], [0, 1], [0, 1, 2], [3, 4], [3, 4], [0, 1, 5]],
    "2612.01575v1": [[1, 0], [2, 0]],
    "2612.05048v1": 3,
    "2612.04869v1": [1, 0.6931471805599453],
    "2612.05507v1": 0.6931471805599453,
    "2605.30580v3": [[0.75, 0.25], [0, 1]],
    "2608.30427v2": [2.75, 0.5],
    "2610.24993v3": [1.5, 2, 0.75],
    "2610.40287v1": [9, False],
    "2611.12737v2": "b",
    "2611.20771v1": [1.5, 1.25],
    "2611.29663v2": [2, 2, 1, 1],
    "2611.27554v1": [1, 2, 1],
    "2611.04042v1": [0, 2],
    "2610.38981v1": 2.5,
    "2611.08804v2": [[0, 0, 1]],
    "2611.22115v3": [[1], [1], [0]],
    "2611.38571v1": [1, 2.6, 0.6],
    "2612.03576v1": [0],
    "2612.09298v1": [0.8, "suffix"],
    "2612.10981v1": [3, [2, 6], [6]],
    "2605.19049v3": 6.5,
    "2607.21535v2": [0, 1, 5, 6, 7],
    "2608.08097v2": [2],
    "2609.37538v2": [[2, 0], [5, 4, 5, 3]],
    "2610.09025v3": [1],
    "2609.33184v2": 2,
    "2611.05926v1": [2, 2],
    "2611.07542v1": [[0, 0, None], [1, 1, None], [2, 2, None], [3, 3, None], [4, 1, 1]],
    "2611.04055v1": 8,
    "2510.10302v3": [[0]],
    "2604.14626v3": [2, 1.5],
    "2610.34440v1": 7,
    "2610.34721v1": [1],
    "2610.35957v1": [0, 1],
    "2610.39761v1": [8, 3, 5],
    "2611.00506v1": [[3, 5], [2, 4]],
    "2611.04032v1": [6, 18],
    "2611.07149v1": 2,
    "2611.18459v1": [1, 3],
    "2611.18963v1": 1,
    "2611.20565v1": [[1, 100], [0, 0]],
    "2611.27477v1": [[0, 3], [2, 3]],
    "2611.27701v2": 4500,
    "2611.28550v1": [[1], [2]],
    "2611.35587v1": [["repair", 5], ["verify", 6], ["verify", 7]],
    "2612.11575v1": [0, 0],
    "2612.03838v2": [[1, 0], [1, 2]],
    "2611.39994v1": [[1], [0]],
    "2611.36722v2": [1, 1],
    "2611.37439v1": [[8, 0, 2], [3, 3, 4], [1, 4, 5]],
    "2611.38629v2": [6, False],
    "2611.39543v1": 4,
    "2612.04294v1": 1,
    "2612.04814v1": [1, -1.9616585060234524],
    "2612.13627v1": [[0.89, 0.1, 0.001], [2, 0, 0]],
    "2612.15798v1": [[2, [0]], [5, [1, 0]]],
    "2606.10820v3": [1, 0],
    "2606.11552v3": 0.2916666666666667,
    "2608.02438v2": [1, 1, 0],
    "2610.02665v2": [1.8, 3.2],
    "2610.31439v1": [[1, 2, "|"], [1, 1, "/"], [2, 2, "/"]],
    "2610.31819v1": [[0.5, 0.5], 0.7],
    "2610.35804v1": [1, 0],
    "2610.40847v1": 0.6931471805599453,
    "2611.08669v1": [4, 3],
    "2610.22543v2": [1, [1, 1]],
    "2610.33379v1": [[1, 3], [7, 8]],
    "2611.08362v1": [0.36787944117144233, [0, 1], False],
    "2612.16051v1": [[1, 2], [-1], [-1, -1]],
    "2610.25004v2": [0, 1],
    "2611.30205v1": 4,
    "2611.19896v1": [[1, 4], 1],
    "2611.24301v1": [1, [1]],
    "2611.19649v1": [[-1, 1], [0, 2], [0, 3], [-1, 2]],
    "2610.21594v2": [[0, 1], [2]],
    "2612.03418v1": 2.039720770839918,
    "2612.11533v1": 0.8465735902799727,
    "2612.05572v1": [3, 4],
    "2612.10513v1": [[0, 1], []],
    "2611.34492v1": 8,
    "2611.28227v1": [[1, 3], 0.5],
    "2611.33896v1": [3],
    "2611.40037v1": [2, 4, 3],
    "2612.00989v1": [[1, 3], 3],
    "2612.08874v1": [[-1, 2], [0, 4], [-1, 3], [2, 5]],
    "2608.22788v3": 6.5,
    "2610.16491v2": [[0.5, 0.5], 1],
    "2610.38126v1": [0.25, 0.75],
    "2610.40613v1": [1, 0],
    "2612.12290v1": [[0.75, 0.25], [0.25, 0.75]],
    "2611.06876v1": True,
    "2611.02501v1": [1.5, 2],
    "2611.05345v1": 0.7231435513142097,
    "2611.07634v1": 0.4,
    "2611.14844v1": ["A", "lemma", "result"],
    "2605.07230v1": [0.5, 0.2],
    "2611.02780v1": [1, 2],
}


class ReferenceTests(unittest.TestCase):
    def test_adatree_uses_stopping_level(self):
        from draftfit.research.papers.reference_studies.trees import adatree

        # One certain child per level: expected lengths including the root are 2, 3, 4.
        levels = [[(i, [0], 0)] for i in range(3)]
        self.assertEqual(adatree(levels, [1, 2, 1], 1), [2, 1.5])
        self.assertEqual(adatree(levels, [1, 1.5, 1], 1), [2, 2])
        self.assertEqual(adatree(levels, [1, 1, 1], 1), [3, 4])

    def compare(self, value, expected):
        if isinstance(expected, list):
            self.assertEqual(len(value), len(expected))
            for a, b in zip(value, expected):
                self.compare(a, b)
        elif isinstance(expected, float):
            self.assertAlmostEqual(value, expected, places=6)
        else:
            self.assertEqual(value, expected)

    def test_paper_examples(self):
        self.assertEqual(set(EXPECTED), set(STUDIES))
        for paper, example in STUDIES.items():
            with self.subTest(paper=paper):
                result = json.loads(json.dumps(example(), allow_nan=False))
                self.compare(result["value"], EXPECTED[paper])

    def test_parent_and_token_marginals(self):
        from draftfit.research.papers.reference_studies.verification import rheo, univer

        p, q = [0.25, 0.05, 0.7], [0.4, 0.4, 0.2]
        for parent in (0, 0.2, 0.75, 1):
            rows = [univer(p, q, i, parent) for i in range(3)]
            for expected, col in zip(
                [x * parent for x in p] + [1 - parent], zip(*rows)
            ):
                self.assertAlmostEqual(sum(x * y for x, y in zip(col, q)), expected)
        for budget in (1, 2, 3):
            a, b = [rheo(p, q, 1, i, budget) for i in (1, 2)]
            self.assertEqual(a[0], b[0])
            for x, y, z in zip(a[2], b[2], p):
                self.assertAlmostEqual((2 * x + y) / 3, z)

    def test_upstream_identity_and_budget_boundaries(self):
        from draftfit.research.papers.reference_studies.pipeline import draft_quant
        from draftfit.research.papers.reference_studies.verification import asd

        self.assertEqual(asd([1], [[0, 0], [0, 1]], 1, 0, 1)[0], [0])
        self.assertEqual(
            asd([1, 1], [[0.3, 0.2], [0.1, 0], [1, 0]], 0.2, 1, 2)[0], [1, 1, 0]
        )
        self.assertEqual(
            asd([1, 1], [[0.1, 0], [0, 0], [1, 0]], 0.1, 1, 2)[0], [1, 1, 0]
        )
        self.assertEqual(draft_quant([[0.123456, 1]], 16, False), [[0.123456, 1]])

    def test_strict_and_unsupported(self):
        from draftfit.research.papers.reference_studies.verification import (
            asd,
            guided_mis,
        )

        for knobs in ((0, 1, 1), (1, 0, 1), (1, 1, 0)):
            self.assertEqual(asd([1], [[0.5, 0], [0, 1]], *knobs)[0], [0])
        with self.assertRaises(ValueError):
            guided_mis([0.5, 0.5], [1, 0], [[1, 0]], [[0]], 1)

    def test_bad_parent(self):
        from draftfit.research.papers.reference_studies.trees import d3tree

        with self.assertRaises(ValueError):
            d3tree([(0, 1, 2, 1, -1)], 1)

    def test_no_completion_or_cross_gap(self):
        from draftfit.research.papers.reference_studies.copying import (
            factorspec,
            grammar_draft,
            tess,
        )

        with self.assertRaises(ValueError):
            factorspec([[1], [2]], [([0, 1], [[1, 3]])], [])
        self.assertEqual(tess([[1], [2, 3]], [1], 2), [])
        self.assertEqual(
            grammar_draft([[1, 2], [2, 3]], [1, 3], 2), [[1, "model"], [2, "grammar"]]
        )

    def test_scheduling_reversal(self):
        from draftfit.research.papers.reference_studies.budgets import curve_k, elias

        self.assertEqual(elias([(1, 1, 1, 1), (4, 3, 1, 1)], 1, 0, 0), 4)
        self.assertEqual(curve_k([0, 0], 0.1, 3)[0], 0)
        with self.assertRaises(ValueError):
            curve_k([-1], 0.1, 3)

    def test_retained_only(self):
        from draftfit.research.papers.reference_studies.state import (
            hyflash,
            longspark,
            ripe,
        )

        self.assertEqual(longspark([1], [[(1000, 1), (1000, 3)]]), [2])
        self.assertEqual(hyflash([], 1, [100], 3)[0], 3)
        self.assertEqual(ripe([[1], [2]], 0), [[2], [2]])

    def test_alignment_step_improves(self):
        from draftfit.research.papers.reference_studies.alignment import temporal, tts
        from draftfit.research.papers.reference_studies.core import softmax

        z = [0.0, 0.0]
        for _ in range(128):
            z = tts(z, [0.8, 0.2], softmax(z), 1, 0.25)
        self.assertAlmostEqual(softmax(z)[0], 0.8, places=4)
        with self.assertRaises(ValueError):
            temporal([0.5, 0.5], [0, 1], 1, 0.5)

    def test_unpaired_controls(self):
        from draftfit.research.papers.reference_studies.diagnostics import bolt, ceiling

        with self.assertRaises(ValueError):
            bolt([("gemma", 10, "bolt", 11)])
        with self.assertRaises(ValueError):
            ceiling([4], 4)

    def test_rollback_after_overwrite(self):
        from draftfit.research.papers.reference_studies.reports import rollback

        cache = [1, [0], [2]]
        self.assertEqual(rollback(cache, [10, 20], 0), cache)
        self.assertEqual(cache, [1, [0], [2]])

    def test_uneven_split(self):
        from draftfit.research.papers.reference_studies.residency import split_kv
        from draftfit.research.papers.reference_studies.state import longspark

        chunks = [[(100.0, 2.0)], [(99.0, 3.0), (101.0, 5.0)]]
        for x, y in zip(split_kv([1, -1], chunks), longspark([1, -1], chunks)):
            self.assertAlmostEqual(x, y)

    def test_replay_mismatch(self):
        from draftfit.research.papers.reference_studies.systems import disco

        with self.assertRaises(ValueError):
            disco(0, 0.9, 0.5, [0.5, 0.5], [0.8, 0.2])

    def test_provisional_output_stays_private(self):
        from draftfit.research.papers.reference_studies.pipeline import callo, glimpse

        self.assertEqual(callo([1], [], False), [])
        self.assertEqual(glimpse([[1]], 1, 1, [1], [])[1], [])

    def test_drift_changes_batch(self):
        from draftfit.research.papers.reference_studies.scheduling import (
            cadence,
            closed_loop,
        )

        self.assertEqual(len(closed_loop([[0, 0], [1]], [0.25, 0.4])), 3)
        self.assertIsNone(cadence(10, [-3], 0.1, 0.5, [(10, 1)]))

    def test_jacobi_not_serial(self):
        from draftfit.research.papers.reference_studies.diffusion import (
            chain_reward,
            xpress,
        )

        self.assertEqual(xpress([0, 0], 1, [[0, 0]] * 2, [[1, 0], [0, 1]], 1), [1, 0])
        self.assertEqual(chain_reward([0, 1]), 0)

    def test_ctmc_accept_and_no_error(self):
        from draftfit.research.papers.reference_studies.iterations import ctmc, guide

        self.assertEqual(ctmc(1, 1, 0, [1], [1], 0, 0.8), [1, [1], True])
        self.assertEqual(guide([[1]], None, -1), [[1]])

    def test_short_branch_and_impossible_overlap(self):
        from draftfit.research.papers.reference_studies.loops import transx
        from draftfit.research.papers.reference_studies.reports import ipf

        self.assertEqual(
            transx({1: [2, 3], 3: [4]}, 1, 2, 3), [[-1, 2], [-1, 3], [1, 4]]
        )
        with self.assertRaises(ValueError):
            ipf(4, [0.1, 0.2], [(0, 1, 0.4)], 20)

    def test_forest_capacity(self):
        from draftfit.research.papers.reference_studies.loops import loop_seer

        with self.assertRaises(ValueError):
            loop_seer([[(-1, 0.9)]], 2, 1)

    def test_transport_marginals(self):
        from draftfit.research.papers.reference_studies.adjacent import adler, textgrain

        keys = textgrain([0.2, 0.8], [[0, 1, 2], [1, 0, 1]], 1, 120)
        self.assertAlmostEqual(sum(row[0] for row in keys) / 3, 0.2)
        self.assertAlmostEqual(adler([0.5, 0.5], [1, 0], 0)[0], 0.5, places=6)

    def test_no_lookahead_override_without_acceptance(self):
        from draftfit.research.papers.reference_studies.historical import lpavr

        self.assertEqual(lpavr([0], [1], [0.1, 0.9], 0, 0.5), [0])
