"""Distribution alignment and head primitives."""

from math import exp, log

from .core import Example, distribution, normalize, require, softmax


def temporal(expert, past, alpha, cutoff):
    require(
        len(distribution(expert)) == len(distribution(past))
        and min(past) > 0
        and 0 < cutoff <= 1
    )
    return softmax(
        [
            (
                (1 + alpha) * log(x) - alpha * log(y)
                if x >= cutoff * max(expert)
                else -float("inf")
            )
            for x, y in zip(expert, past)
        ]
    )


def tts(logits, teacher, anchor, penalty, rate):
    """A request-local logit SGD step for forward KL plus old-draft KL."""
    require(
        rate > 0
        and penalty >= 0
        and len(logits) == len(distribution(teacher)) == len(distribution(anchor))
    )
    return [
        z - rate * ((q - p) + penalty * (q - old))
        for z, q, p, old in zip(logits, softmax(logits), teacher, anchor)
    ]


def dual_mtp(full, masked, label, weight):
    require(
        weight > 0
        and len(distribution(full)) == len(distribution(masked))
        and 0 <= label < len(full)
    )
    loss = -log(full[label]) - weight * log(masked[label])
    return [loss, log(2) * (1 - exp(-loss / min(1, weight)))]


def boost(pairs, assistant):
    require(all(len(p) == len(q) for p, q in pairs))
    lk = [
        -log(sum(map(min, distribution(p), distribution(q))))
        for (p, q), use in zip(pairs, assistant, strict=True)
        if use
    ]
    require(lk)
    return sum(lk) / len(lk)


def clover(length, block):
    require(length > 0 and block > 0)
    clean = [list(range(i + 1)) for i in range(length)]
    noisy = []
    for i in range(length):
        start = i // block * block
        noisy.append(
            list(range(start))
            + list(range(length + start, length + min(length, start + block)))
        )
    return clean + noisy


def domino(parallel, contexts, up):
    """Rank-r vocabulary residual using already recurrently conditioned GRU projections."""
    return [
        [
            x + sum(a * b for a, b in zip(h, w, strict=True))
            for x, w in zip(row, up, strict=True)
        ]
        for row, h in zip(parallel, contexts, strict=True)
    ]


def span_null(scores, values, null_score):
    weights = softmax([*scores, null_score])
    return sum(w * v for w, v in zip(weights[:-1], values, strict=True))


def budget_law(target, draft, power):
    require(
        power > 0
        and len(distribution(target)) == len(distribution(draft))
        and min(draft) > 0
    )
    q = normalize([x**power for x in draft])
    return [sum(map(min, target, q)), -sum(p * log(x) for p, x in zip(target, q))]


def vai(rows, roles, labels):
    losses = [
        -log(distribution(p)[y])
        for p, r, y in zip(rows, roles, labels, strict=True)
        if r in ("assistant", "action")
    ]
    require(losses, "no supervised tokens")
    return sum(losses) / len(losses)


STUDIES = {
    "2601.21744v2": Example(
        temporal,
        (
            [0.5, 0.5],
            [0.25, 0.75],
            1,
            0.5,
        ),
        "Expert plausibility mask and past MTP contrast",
    ),
    "2605.09329v3": Example(
        tts,
        (
            [0, 0],
            [0.75, 0.25],
            [0.5, 0.5],
            1,
            0.5,
        ),
        "One request-local regularized forward-KL logit step",
    ),
    "2611.31966v1": Example(
        dual_mtp,
        (
            [0.5, 0.5],
            [0.5, 0.5],
            0,
            1,
        ),
        "Dual-prefix supervision and JS upper bound",
    ),
    "2610.38095v1": Example(
        boost,
        (
            [([0.5, 0.5], [0.5, 0.5]), ([0.75, 0.25], [0.25, 0.75])],
            [False, True],
        ),
        "Assistant-only overlap distillation for MTP boosting",
    ),
    "2611.24636v1": Example(
        clover,
        (
            3,
            2,
        ),
        "Clean/noisy two-stream visible key indices",
    ),
    "2612.01575v1": Example(
        domino,
        (
            [[1, 0], [0, 2]],
            [[0], [2]],
            [[1], [-1]],
        ),
        "Low-rank logit correction from recurrent projections",
    ),
    "2612.05048v1": Example(
        span_null,
        (
            [0, 0],
            [3, 6],
            0,
        ),
        "Null-key attention with zero null value",
    ),
    "2612.04869v1": Example(
        budget_law,
        (
            [0.5, 0.5],
            [0.5, 0.5],
            2,
        ),
        "Power calibration, chain overlap and tree cross entropy",
    ),
    "2612.05507v1": Example(
        vai,
        (
            [[0.1, 0.9], [0.5, 0.5]],
            ["tool", "action"],
            [0, 1],
        ),
        "Action and assistant masking for head refresh",
    ),
}
