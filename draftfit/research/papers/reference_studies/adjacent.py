"""Agent, transport and watermark components."""

from math import exp, log

from .core import Example, distribution, normalize, require, softmax


def tail_sieve(lengths, latencies):
    """Exact simultaneous-start makespan with batch-dependent iteration time."""
    require(len(lengths) <= len(latencies) and min(lengths) >= 0)
    ordered = sorted(lengths, reverse=True) + [0]
    return sum((a - b) * t for a, b, t in zip(ordered, ordered[1:], latencies))


def spec_rsi(scores, epsilon, completed):
    require(0 <= epsilon <= 1 and len(scores) == len(completed))
    policy = [(1 - epsilon) * p + epsilon / len(scores) for p in softmax(scores)]
    eligible = [(value, i) for i, value in enumerate(completed) if value is not None]
    return [policy, max(eligible)[1] if eligible else None]


def adler(public, scores, budget):
    """Find the highest admissible exponential tilt for this step."""
    require(
        min(distribution(public)) > 0 and len(scores) == len(public) and budget >= 0
    )
    low, high = 0, 1
    result = list(public)
    for _ in range(60):
        mid = (low + high) / 2
        law = softmax([log(p) + mid * s for p, s in zip(public, scores)])
        kl = sum(p * log(p / q) for p, q in zip(law, public) if p)
        if kl <= budget:
            result, low = law, mid
        else:
            high = mid
    return result


def textseal(exponentials, proposals, residual):
    """Residual race on a supplied joint correction plan (zero at draft winners)."""
    races = []
    for i, (row, q, plan) in enumerate(
        zip(exponentials, proposals, residual, strict=True)
    ):
        require(
            len(row) == len(distribution(q)) == len(plan)
            and min(row) > 0
            and min(plan) >= 0
        )
        tau, winner = min((x / y, j) for j, (x, y) in enumerate(zip(row, q)) if y)
        require(plan[winner] == 0)
        races.extend(
            ((x - tau * y) / w, i, j)
            for j, (x, y, w) in enumerate(zip(row, q, plan))
            if w
        )
    require(races)
    return list(min(races)[1:])


def textgrain(blocks, cost, temperature, iterations):
    """Fixed regularization inner transport solve; return conditional block laws per key."""
    require(
        min(distribution(blocks)) > 0
        and temperature > 0
        and iterations > 0
        and len(blocks) == len(cost)
    )
    plan = [softmax([-c / temperature for c in row]) for row in cost]
    for _ in range(iterations):
        plan = [[p * x for x in normalize(row)] for p, row in zip(blocks, plan)]
        columns = [normalize(col) for col in zip(*plan, strict=True)]
        plan = [[x / len(columns) for x in row] for row in zip(*columns)]
    return columns


def compact(topk, positive, negative, threshold):
    values = topk.values()
    require(0 <= sum(values) <= 1 and min(values) >= 0)

    def score(tokens):
        return max(
            (topk[x] for x in tokens if x in topk),
            default=min(1 - sum(values), min(values)),
        )

    a, b = score(positive), score(negative)
    require(a + b > 0)
    return a / (a + b) >= threshold


def specpilot(target_bytes, bandwidth, stock, accepted):
    require(min(target_bytes, bandwidth, stock, accepted) > 0)
    floor = target_bytes / bandwidth
    return [accepted / floor, stock / floor]


def adversarial(winner, loser, beta, alpha, nll):
    def ratio(rows):
        return sum(w * log(p / q) for p, q, w in rows) / sum(w for _, _, w in rows)

    d = beta * (ratio(loser) - ratio(winner))
    return max(d, 0) + log(1 + exp(-abs(d))) + alpha * nll


def apply_reward(errors, effects, alpha, beta):
    require(min(errors, effects, alpha, beta) >= 0)
    return max(0, 1 - alpha * errors - beta * effects)


def assumption(dependencies, changed):
    """Transitive reproof set when a hypothesis changes, not a proof checker."""
    invalid = set(changed)
    while True:
        previous = len(invalid)
        invalid.update(
            k for k, deps in dependencies.items() if invalid.intersection(deps)
        )
        if len(invalid) == previous:
            return sorted(invalid)


STUDIES = {
    "2608.22788v3": Example(
        tail_sieve,
        (
            [2, 5, 1],
            [1, 1.5, 2],
        ),
        "Batch-dependent rollout tail makespan",
    ),
    "2610.16491v2": Example(
        spec_rsi,
        (
            [0, 0],
            0.1,
            [None, 3],
        ),
        "Exploratory plan policy and fully evaluated adoption gate",
    ),
    "2610.38126v1": Example(
        adler,
        (
            [0.5, 0.5],
            [0, log(3)],
            1,
        ),
        "Public-reference exponential tilt with a per-step KL cap",
    ),
    "2610.40613v1": Example(
        textseal,
        (
            [[1, 3], [2, 1]],
            [[0.5, 0.5], [0.5, 0.5]],
            [[0, 0.5], [0.5, 0]],
        ),
        "Residual exponential race on the joint replacement plan",
    ),
    "2612.12290v1": Example(
        textgrain,
        (
            [0.5, 0.5],
            [[0, log(3)], [log(3), 0]],
            1,
            50,
        ),
        "Entropy-regularized block transport inner solve",
    ),
    "2611.06876v1": Example(
        compact,
        (
            {"Yes": 0.6, "other": 0.3},
            ["Yes", "yes"],
            ["No"],
            0.8,
        ),
        "Line verification with missing-label probability cap",
    ),
    "2611.02501v1": Example(
        specpilot,
        (
            100,
            50,
            4,
            3,
        ),
        "Target-weight bandwidth ceiling and stock timing headroom",
    ),
    "2611.05345v1": Example(
        adversarial,
        (
            [(0.5, 0.25, 1)],
            [(0.25, 0.5, 1)],
            1,
            0.5,
            1,
        ),
        "Weighted critical-window preference and NLL objective",
    ),
    "2611.07634v1": Example(
        apply_reward,
        (
            1,
            2,
            0.4,
            0.1,
        ),
        "Patch error and side-effect reward",
    ),
    "2611.14844v1": Example(
        assumption,
        (
            {"lemma": ["A"], "result": ["lemma"], "other": ["B"]},
            ["A"],
        ),
        "Transitive invalidation of dependent proof obligations",
    ),
}
