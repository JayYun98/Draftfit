"""Historical calculations only. Both papers were withdrawn at v2."""

from math import hypot

from .core import Example, distribution, require


def cascade(target, token, features, reference, threshold, budget):
    """One cosine neighborhood, charged atomically to the remaining TV allowance."""
    require(
        0 <= token < len(distribution(target)) == len(features) and 0 <= budget <= 1
    )
    extra = 0
    for i, vector in enumerate(features):
        scale = hypot(*vector) * hypot(*reference)
        require(scale > 0)
        cosine = sum(x * y for x, y in zip(vector, reference, strict=True)) / scale
        if i != token and cosine > threshold:
            extra += target[i]
    if extra > budget:
        extra = 0
    return [target[token] + extra, budget - extra]


def lpavr(history, lookahead, attention, accepted, threshold):
    """Attention-weighted coverage and speculation-guided visual override (7–8)."""
    require(0 <= threshold <= 1 and accepted >= 0 and min(attention) >= 0)
    mass = sum(attention[i] for i in set(lookahead))
    shared = sum(attention[i] for i in set(lookahead).intersection(history))
    coverage = shared / (mass + 1e-8)
    return lookahead if accepted > 0 and coverage < threshold else history


STUDIES = {
    "2605.07230v1": Example(
        cascade,
        (
            [0.2, 0.3, 0.5],
            0,
            [[1, 0], [1, 0], [0, 1]],
            [1, 0],
            0.9,
            0.5,
        ),
        "Withdrawn at v2: v1 cosine neighborhood and TV charge only",
    ),
    "2611.02780v1": Example(
        lpavr,
        (
            [0],
            [1, 2],
            [0.1, 0.3, 0.6],
            1,
            0.25,
        ),
        "Withdrawn at v2: v1 weighted coverage override only",
    ),
}
