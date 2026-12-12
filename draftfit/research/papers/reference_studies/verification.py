"""Finite-vocabulary proposal and verification laws."""

from math import exp

from .core import Example, distribution, normalize, ranked, require


def tail_proposal(q, lead):
    order = ranked(distribution(q))
    require(0 <= lead < len(q))
    return normalize([0 if i in order[:lead] else x for i, x in enumerate(q)])


def greedy_optimum(p, q, width):
    """Top width-1 fixed slots plus a draw from the complementary proposal."""
    require(len(distribution(p)) == len(q))
    tail = tail_proposal(q, width - 1)
    return sum(p[i] for i in ranked(q)[: width - 1]) + sum(map(min, p, tail))


def univer(p, tail, sample, parent):
    """One top-down allocation, including the virtual parent-rejection bin."""
    require(
        len(distribution(p)) == len(distribution(tail))
        and 0 <= sample < len(tail)
        and tail[sample] > 0
        and 0 <= parent <= 1
    )
    accept = min(1, parent * p[sample] / tail[sample])
    residual = [max(parent * x - y, 0) for x, y in zip(p, tail)] + [1 - parent]
    scale = (1 - accept) / sum(residual) if accept < 1 else 0
    mass = [x * scale for x in residual]
    mass[sample] += accept
    return mass


def rheo(p, q, lead, sample, budget):
    """Local ranking and conditional output law; the sampled slot wins fill ties."""
    tail = tail_proposal(q, lead)
    order = ranked(q)
    require(
        0 < budget <= len(q)
        and 0 <= sample < len(q)
        and tail[sample] > 0
        and len(distribution(p)) == len(q)
    )
    proxy = min(q[order[lead - 1]], sum(q[i] for i in order[lead:])) if lead else max(q)
    candidates = (order[:lead] + [sample] + [i for i in order[lead:] if i != sample])[
        :budget
    ]
    law = univer(p, tail, sample, 1)[:-1] if sample in candidates else list(p)
    return [proxy, candidates, law, sum(law[i] for i in candidates)]


def asd(tokens, logits, remaining, gate, cap):
    """Return committed block including the target correction/bonus and unused budget."""
    require(len(logits) == len(tokens) + 1 and min(remaining, gate, cap) >= 0)
    strict = remaining == 0 or gate == 0 or cap == 0
    spent = 0.0
    committed = []
    for i, t in enumerate(tokens):
        row = logits[i]
        require(0 <= t < len(row))
        best = ranked(row)[0]
        if t != best:
            regret = row[best] - row[t]
            if (
                strict
                or not cap
                or regret / (len(tokens) - i) > gate
                or spent + regret > remaining + 1e-9
            ):
                return [committed + [best], max(0.0, remaining - spent)]
            spent += regret
            cap -= 1
        committed.append(t)
    return [committed + [ranked(logits[-1])[0]], max(0.0, remaining - spent)]


def guided_mis(base, reward, drafts, draws, beta):
    """Balance heuristic: normalize likelihood ratios over observed step samples."""
    counts = list(map(len, draws))
    require(
        len(distribution(base)) == len(reward)
        and len(drafts) == len(counts)
        and all(n > 0 for n in counts)
    )
    require(all(len(distribution(q)) == len(base) for q in drafts))
    mix = normalize([sum(n * x for n, x in zip(counts, col)) for col in zip(*drafts)])
    require(all(not p or q for p, q in zip(base, mix)), "proposal support gap")
    tilt = [beta * r for r in reward]
    samples = [
        x for row, q in zip(draws, drafts) for x in row if 0 <= x < len(q) and q[x] > 0
    ]
    require(len(samples) == sum(counts))
    peak = max(tilt[i] for i in samples)
    return normalize([base[i] * exp(tilt[i] - peak) / mix[i] for i in samples])


def asymmetric(draft_prompt, target_prompt, committed, draws, draft, target):
    """Replay (candidate, uniform, residual uniform) with independent prompt states."""
    history = list(committed)
    for token, u, v in draws:
        q = distribution(draft(list(draft_prompt) + history))
        p = distribution(target(list(target_prompt) + history))
        require(
            len(q) == len(p)
            and 0 <= token < len(q)
            and q[token] > 0
            and 0 <= u < 1
            and 0 <= v < 1
        )
        if u * q[token] >= p[token]:
            residual = normalize([max(0, x - y) for x, y in zip(p, q)])
            for i, mass in enumerate(residual):
                v -= mass
                if v < 0:
                    return history + [i]
            return history + [max(i for i, x in enumerate(residual) if x)]
        history.append(token)
    return history


def asym_example(draft_prompt, target_prompt, draws):
    def model(prefix):
        return [0.8, 0.2] if prefix[0] == 1 else [0.3, 0.7]

    return asymmetric(draft_prompt, target_prompt, [], draws, model, model)


STUDIES = {
    "2502.18779v2": Example(
        greedy_optimum,
        (
            [0.2, 0.7, 0.1],
            [0.6, 0.2, 0.2],
            2,
        ),
        "Greedy proposal optimal acceptance, section 5",
    ),
    "2605.04543v2": Example(
        univer,
        (
            [0.4, 0.6],
            [0, 1],
            1,
            0.5,
        ),
        "Top-down conditional tree mass with parent rejection",
    ),
    "2609.21827v2": Example(
        rheo,
        (
            [0.5, 0.25, 0.25],
            [0.6, 0.3, 0.1],
            1,
            2,
            2,
        ),
        "Rheostat slot ranking and conditional verification law",
    ),
    "2608.03447v4": Example(
        asd,
        (
            [0, 0],
            [[0, 0.25], [1, 0], [0, 1]],
            0.5,
            0.2,
            1,
        ),
        "Block verification with request regret ledger",
    ),
    "2610.33368v1": Example(
        guided_mis,
        (
            [0.25, 0.75],
            [0, 0],
            [[1, 0], [0, 1]],
            [[0], [1]],
            1,
        ),
        "Balance-heuristic resampling of reward-tilted steps",
    ),
    "2611.34010v2": Example(
        asym_example,
        (
            [1],
            [0],
            [(0, 0.1, 0.2), (0, 0.9, 0.3), (0, 0.2, 0.2)],
        ),
        "Separate prompt paths with positive-part residual and rollback",
    ),
}
