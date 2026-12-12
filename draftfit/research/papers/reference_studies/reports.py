"""Small oracles for system and model reports."""

from itertools import product
from math import prod
from statistics import mean

from .core import Example, distribution, ranked, require


def ipf(experts, marginals, overlaps, iterations):
    """Maximum-entropy binary activity model for an exchangeable expert."""
    require(0 < len(marginals) <= 12 and iterations > 0 and experts > 0)
    states = list(product((0, 1), repeat=len(marginals)))
    weights = [1 / len(states)] * len(states)
    events = [([i], p) for i, p in enumerate(marginals)] + [
        ([i, j], p) for i, j, p in overlaps
    ]
    for _ in range(iterations):
        for indices, target in events:
            require(0 <= target <= 1)
            flags = [all(state[i] for i in indices) for state in states]
            mass = sum(w for w, f in zip(weights, flags) if f)
            require((mass > 0 or target == 0) and (mass < 1 or target == 1))
            weights = [
                w * (target / mass if f else (1 - target) / (1 - mass)) if w else 0
                for w, f in zip(weights, flags)
            ]
    for indices, target in events:
        observed = sum(
            w for state, w in zip(states, weights) if all(state[i] for i in indices)
        )
        require(
            abs(observed - target) < 1e-6, "infeasible or unconverged IPF constraints"
        )
    return experts * (1 - weights[0])


def catalog_topk(heads, catalog, k):
    require(k > 0 and all(distribution(p) for p in heads))
    scores = [prod(p[i] for p, i in zip(heads, row, strict=True)) for row in catalog]
    return [catalog[i] for i in ranked(scores)[:k]]


def index_share(scores, stride, k):
    require(stride > 0 and k > 0)
    return [ranked(scores[i - i % stride])[:k] for i in range(len(scores))]


def trex(rl, auxiliary, gates):
    """Eq. 10 for scalar E,H,P coordinates, using per-response gates."""
    require(len(rl) == 3 and rl[-1] == 0 and auxiliary and len(auxiliary) == len(gates))
    return [
        g + 0.3 * mean(a[i] * mask[i] for a, mask in zip(auxiliary, gates))
        for i, g in enumerate(rl)
    ]


def far_context(sentences, recent, budget):
    """Sentence max scores on reduced head attention. Keep whole distant sentences."""
    require(0 <= recent <= budget)
    left = budget - recent
    selected = []
    for i in ranked([max(sentence) for sentence in sentences]):
        if len(sentences[i]) <= left:
            selected.append(i)
            left -= len(sentences[i])
    return selected


def reuse_router(calibration, estimated):
    """Fit the copy-rate crossing by minimizing replay time, then route a held-out call."""
    require(calibration and 0 <= estimated <= 1)

    def latency(cut):
        return sum(
            copy if rate >= cut else neural for rate, copy, neural in calibration
        )

    threshold = min(sorted({0, 2, *[x[0] for x in calibration]}), key=latency)
    return [threshold, "suffix" if estimated >= threshold else "neural"]


def transactional_verify(state, candidates, accepted, step):
    """Keep an isolated snapshot at the exact commit boundary, even mid-block."""
    from copy import deepcopy

    require(0 <= accepted <= len(candidates))
    scratch = deepcopy(state)
    committed = deepcopy(state)
    for i, x in enumerate(candidates, 1):
        step(scratch, x)
        if i == accepted:
            committed = deepcopy(scratch)
    return committed


def rollback(state, candidates, accepted):
    def update(cache, x):
        cache[0] = (cache[0] + x) * 0.5
        cache[1][:] = cache[1][1:] + [x]
        cache[2][:] = sorted(cache[2] + [x], reverse=True)[: len(cache[2])]

    return transactional_verify(state, candidates, accepted, update)


STUDIES = {
    "2610.38981v1": Example(
        ipf,
        (
            4,
            [0.5, 0.5],
            [(0, 1, 0.375)],
            100,
        ),
        "Pairwise maximum-entropy prediction of unique experts",
    ),
    "2611.08804v2": Example(
        catalog_topk,
        (
            [[0.75, 0.25], [0.8, 0.2], [0.6, 0.4]],
            [[0, 0, 1], [1, 0, 0]],
            1,
        ),
        "Parallel codeword ranking restricted to catalog IDs",
    ),
    "2611.22115v3": Example(
        index_share,
        (
            [[0, 1], [1, 0], [1, 0]],
            2,
            1,
        ),
        "Groupwise reuse of sparse attention indices in v3",
    ),
    "2611.38571v1": Example(
        trex,
        (
            [1, 2, 0],
            [[1, 2, 3], [2, 2, 1]],
            [[0, 1, 1], [0, 1, 1]],
        ),
        "Response-level gradient routing for shared and private MTP blocks",
    ),
    "2612.03576v1": Example(
        far_context,
        (
            [[0.1, 0.8], [0.6], [0.2, 0.1]],
            2,
            4,
        ),
        "Distant sentence selection after reserving recent context",
    ),
    "2612.09298v1": Example(
        reuse_router,
        (
            [(0.1, 3, 1), (0.8, 1, 2)],
            0.9,
        ),
        "Trace-calibrated crossover for mutually exclusive drafters",
    ),
    "2612.10981v1": Example(
        rollback,
        (
            [0, [1, 2], [4]],
            [6, 10],
            1,
        ),
        "Isolated partial commit for state, ring and top-k bank",
    ),
}
