"""Prefix survival, budget allocation and edge scheduling."""

from itertools import accumulate, product
from operator import mul

from .core import Example, distribution, normalize, ranked, require


def survival(row):
    require(all(0 <= x <= 1 for x in row))
    return list(accumulate(row, mul))


def hybrid_spark(draft, confidence, copy, hazards, price):
    require(
        len(draft) == len(confidence) and len(copy) == len(hazards) and 0 <= price <= 1
    )
    d, g = map(survival, (confidence, hazards))
    if draft and len(copy) > len(draft) and copy[: len(draft)] == draft:
        joint = list(map(max, d, g))
        return [copy, joint + [joint[-1] * x for x in survival(hazards[len(d) :])]]

    def gain(row):
        return sum(max(0, x - price) for x in row)

    return [copy, g] if copy and gain(g) >= gain(d) else [draft, d]


def forespark(options, draft_cost, verify_cost):
    """Exact small-batch oracle. Each request lists hazards for each possible length."""
    require(options and min(verify_cost) > 0 and min(draft_cost) >= 0)
    best = -1
    for selection in product(*options):
        lengths = list(map(len, selection))
        gains = sorted((g for row in selection for g in survival(row)), reverse=True)
        require(len(gains) < len(draft_cost))
        for budget, cost in enumerate(verify_cost[: len(gains) + 1]):
            rate = (len(options) + sum(gains[:budget])) / (
                draft_cost[len(gains)] + cost
            )
            if rate > best:
                best = rate
                choice = [lengths, budget, rate]
    return choice


def curve_k(depths, relative_cost, maximum):
    require(depths and min(depths) >= 0 and relative_cost >= 0 and maximum >= 0)
    curve = [
        (1 + sum(min(x, k) for x in depths) / len(depths)) / (1 + k * relative_cost)
        for k in range(maximum + 1)
    ]
    return [ranked(curve)[0], curve]


def spec_router(lengths, costs):
    require(len(lengths) == len(costs) and min(lengths) > 0 and min(costs) > 0)
    return min(range(len(costs)), key=lambda i: costs[i] / lengths[i])


def elias(actions, weight, edge, cloud):
    """(draft length, expected progress, RTT, service) at round start."""
    require(
        actions
        and min(weight, edge, cloud) >= 0
        and all(k >= 1 and rtt > 0 and service >= 0 for k, _, rtt, service in actions)
    )
    return max(
        actions, key=lambda a: weight * a[1] / a[2] + (edge - cloud * a[0]) * a[3]
    )[0]


def trace_spec(blocks, base, cost, mix, bounds):
    """Teacher-forced overlap inputs grouped by segment, without optional shrinkage."""
    require(
        len(blocks) == len(distribution(base)) == len(cost)
        and min(cost) > 0
        and 0 <= mix <= 1
    )
    difficulty = []
    for segment in blocks:
        gains = [x for row in segment for x in survival(row)]
        require(gains)
        difficulty.append(1 - sum(gains) / len(gains))
    mean = sum(x * y for x, y in zip(base, difficulty))
    ratios = [
        min(bounds[1], max(bounds[0], (x + 1e-8) / (mean + 1e-8))) for x in difficulty
    ]
    tilted = normalize([x * y for x, y in zip(base, ratios)])
    return normalize(
        [((1 - mix) * b + mix * t) / c for b, t, c in zip(base, tilted, cost)]
    )


STUDIES = {
    "2611.05611v1": Example(
        hybrid_spark,
        (
            [1],
            [0.8],
            [1, 2],
            [0.5, 0.5],
            0.25,
        ),
        "Common-price chain selection with agreement merge",
    ),
    "2611.13442v2": Example(
        forespark,
        (
            [[[], [0.75], [0.8, 0.1]]],
            [0, 0.25, 1],
            [1, 1, 2],
        ),
        "Exhaustive joint length and verification budget oracle",
    ),
    "2612.05252v1": Example(
        curve_k,
        (
            [1, 2],
            0.5,
            3,
        ),
        "Batch throughput curve on supplied depth estimates",
    ),
    "2612.00644v1": Example(
        spec_router,
        (
            [1, 3, 5],
            [1, 2, 4],
        ),
        "Reuse predicted committed lengths with deployment costs",
    ),
    "2612.13901v1": Example(
        elias,
        (
            [(1, 1, 1, 1), (4, 3, 1, 1)],
            1,
            0,
            1,
        ),
        "Edge/cloud drift-plus-penalty length decision",
    ),
    "2610.41177v2": Example(
        trace_spec,
        (
            [[[1, 1]], [[0, 1]]],
            [0.5, 0.5],
            [1, 2],
            1,
            [0.5, 1.5],
        ),
        "Segment difficulty, clipped allocation and cost correction",
    ),
}
