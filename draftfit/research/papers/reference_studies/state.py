"""Bounded memory and channel selection references."""

from math import exp

from .core import Example, ranked, require


def twig(rows, initial, leaf):
    """Scalar gated delta factorization: store a rank-one update per node only."""
    updates = []

    def restore(node):
        state = 0
        decay = 1
        while node != -1:
            node, gamma, delta = updates[node]
            state += decay * delta
            decay *= gamma
        return state + decay * initial

    outputs = []
    for i, (parent, gamma, beta, key, value, query) in enumerate(rows):
        require(-1 <= parent < i)
        pre = gamma * restore(parent)
        update = key * beta * (value - pre * key)
        updates.append((parent, gamma, update))
        outputs.append(query * (pre + update))
    require(0 <= leaf < len(rows))
    return [outputs, restore(leaf)]


def longspark(queries, chunks):
    """Stream fixed-query attention over retained scalar key/value pairs."""
    result = []
    for q in queries:
        peak = -float("inf")
        numerator = denominator = 0
        for chunk in chunks:
            for k, v in chunk:
                score = q * k
                top = max(peak, score)
                a, b = exp(peak - top), exp(score - top)
                numerator = numerator * a + v * b
                denominator = denominator * a + b
                peak = top
        require(denominator > 0)
        result.append(numerator / denominator)
    return result


def hyflash(committed, rate, queries, initial):
    """One scalar state head; only committed projections carry write parameters."""
    require(rate > 0)
    state = initial
    for delta, value, b in committed:
        require(delta > 0)
        state = exp(-delta * rate) * state + delta * value * b
    return [state, [state * c for c in queries]]


def ripe(planes, window):
    """Map old positions to deepest KV; retain every depth for recent tokens."""
    require(window >= 0 and planes and len(set(map(len, planes))) == 1)
    split = max(0, len(planes[0]) - window)
    return [planes[-1][:split] + row[split:] for row in planes]


def subnet(weights, inverse_diagonal, keep):
    require(
        len(weights) == len(inverse_diagonal)
        and min(inverse_diagonal) > 0
        and 0 < keep <= len(weights)
    )
    score = [sum(x * x for x in row) / h for row, h in zip(weights, inverse_diagonal)]
    selected = sorted(ranked(score)[:keep])
    return [selected, [weights[i] for i in selected]]


STUDIES = {
    "2608.01651v2": Example(
        twig,
        (
            [(-1, 1, 0.5, 1, 4, 1), (0, 0.5, 1, 1, 8, 1), (0, 1, 0.5, 1, 2, 2)],
            0,
            2,
        ),
        "Scalar gated delta updates with branch-local reconstruction",
    ),
    "2609.37029v2": Example(
        longspark,
        (
            [0, 1],
            [[(0, 2)], [(1, 4)]],
        ),
        "Fixed-query streaming attention over retained rows",
    ),
    "2611.07263v1": Example(
        hyflash,
        (
            [(1, 2, 3)],
            1,
            [2, 3],
            0,
        ),
        "Committed-only scalar recurrent memory and parallel reads",
    ),
    "2610.34436v2": Example(
        ripe,
        (
            [[1, 2, 3], [4, 5, 6]],
            1,
        ),
        "Recent full-depth cache with deepest-plane sharing",
    ),
    "2612.05672v1": Example(
        subnet,
        (
            [[2, 0], [1, 1], [0, 3]],
            [4, 1, 3],
            2,
        ),
        "Inverse-Hessian sensitivity and physical MLP row selection",
    ),
}
