"""Agent routing and draft-budget controls on supplied decisions."""

from itertools import accumulate
from math import log
from operator import mul

from .learning import entropy


def cascade(actions, judge, threshold, fallback):
    """Vanguard: judge each unique action once; never score draft reasoning."""
    scores = {a: judge(a) for a in dict.fromkeys(actions)}
    best = max(scores, key=scores.get) if scores else None
    use_target = best is None or scores[best] < threshold
    return {
        "action": fallback() if use_target else best,
        "fallback": use_target,
        "calls": len(scores),
    }


def vanguard():
    return cascade(
        ["up", "up", "down"], {"up": 0.6, "down": 0.1}.__getitem__, 0.7, lambda: "stay"
    )


def control(previous, draft, target, full, floor=0.1, beta=0.8, recovery=0.1):
    """CGSpec Eqs. 6–11. Rows are normalized on a shared union of top-k tokens."""
    middle = [(p + q) / 2 for p, q in zip(draft, target, strict=True)]
    js = entropy(middle) - (entropy(draft) + entropy(target)) / 2
    instantaneous = max(floor, (1 - min(1.0, js / log(2))) ** 2)
    return (
        min(1.0, previous + recovery)
        if full
        else beta * previous + (1 - beta) * instantaneous
    )


def cgspec():
    contracted = control(0.8, [1.0, 0.0], [0.0, 1.0], False)
    return {
        "contracted": contracted,
        "recovered": control(contracted, [0.5] * 2, [0.5] * 2, True),
    }


def allocate(confidence, counts, budget, weight, prior):
    """SpecGUI Eq. 2, after deducting any shared branch prefix."""
    if not 0 <= budget <= len(confidence) + len(counts) or weight <= 0:
        raise ValueError("Invalid remaining budget or smoothing weight")
    rates = [(hits + weight * prior) / (trials + weight) for hits, trials in counts]
    draft = list(accumulate(confidence, mul))
    history = list(accumulate(rates, mul))
    options = range(max(0, budget - len(history)), min(budget, len(draft)) + 1)

    def useful(k):
        return sum(draft[:k]) + sum(history[: budget - k])

    k = max(options, key=useful)
    return {"draft": k, "retrieval": budget - k, "expected": useful(k)}


def specgui():
    return allocate([0.9, 0.1, 0.1], [(9, 10), (8, 10), (1, 10)], 3, 2, 0.5)
