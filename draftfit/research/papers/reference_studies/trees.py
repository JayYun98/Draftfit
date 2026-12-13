"""Shortlist, halt, survival and rejection decisions."""

from .core import Example, distribution, ranked, require, softmax


def trispec(draft, proxy, target, threshold):
    """Greedy proxy correction or target fallback at first untrusted row."""
    require(0 < threshold < 1 and len(proxy) == len(target) == len(draft) + 1)
    out = []
    delegated = False
    for i, row in enumerate(proxy):
        a, b = ranked(distribution(row))[:2]
        delegated |= row[a] - row[b] < threshold
        token = target[i] if delegated else a
        out.append(token)
        if i == len(draft) or token != draft[i]:
            break
    return [out, delegated]


def ubtree(logits, previous, current, context, alpha, scale):
    """Conditional bigram selector on projected shortlist features."""
    require(len(logits) == len(current) and alpha > 0 and scale > 0)
    return [
        softmax(
            [
                alpha * u
                + scale * sum(x * y * z for x, y, z in zip(a, b, context, strict=True))
                for u, b in zip(logits, current)
            ]
        )
        for a in previous
    ]


def reconsider(halt, losses):
    """Truncated halt law and forward value of the three stop-gradient loss terms."""
    require(len(losses) == len(halt) + 1 and all(0 <= x <= 1 for x in halt))
    q = []
    left = 1
    for h in [*halt, 1]:
        q.append(left * h)
        left *= 1 - h
    weighted = [x * y for x, y in zip(q, losses)]
    return [q, losses[0] + sum(weighted[1:]) + sum(weighted)]


def raptor(paths, target_rows, depths, frontier, p):
    """Coverage deficit at the rejected parent and fraction of wasted nodes."""

    def prefix(path, target):
        return next(
            (i for i, (x, y) in enumerate(zip(path, target, strict=True)) if x != y),
            len(path),
        )

    accepted = max(prefix(x, y) for x, y in zip(paths, target_rows, strict=True))
    require(depths and all(0 <= i < len(p) for i in frontier))
    return [
        accepted,
        1 - sum(distribution(p)[i] for i in set(frontier)),
        sum(d > accepted for d in depths) / len(depths),
    ]


def d3tree(nodes, budget):
    """Rows are (parent, hidden score, embedding score, alpha, log proposal)."""
    survival = []
    require(0 <= budget <= len(nodes))
    for i, (parent, h, e, a, logp) in enumerate(nodes):
        require(-1 <= parent < i)
        conditional = softmax([0, h + e + a * logp])[1]
        survival.append(conditional * (1 if parent < 0 else survival[parent]))
    return sorted(ranked(survival)[:budget])


def pando(q, target_logits, noise, weight, temperature):
    """Use the same per-prefix Gumbels for shortlist scoring and target sampling."""
    from math import log

    require(
        len(distribution(q)) == len(target_logits) == len(noise)
        and 0 <= weight <= 1
        and temperature > 0
    )
    perturbed = softmax(
        [log(x) / temperature + g if x else -float("inf") for x, g in zip(q, noise)]
    )
    scores = [weight * x + (1 - weight) * y for x, y in zip(q, perturbed)]
    return [
        ranked(scores),
        ranked([x / temperature + g for x, g in zip(target_logits, noise)])[0],
    ]


def adatree(levels, costs, temperature):
    """Replay one full-tree budget per depth with supplied total runtimes."""
    require(levels and len(levels) == len(costs) and min(costs) > 0 and temperature > 0)
    mass = [1]
    previous_cost = float("inf")
    for level, cost in zip(levels, costs):
        for parent, logits, token in level:
            require(0 <= parent < len(mass) and 0 <= token < len(logits))
            mass.append(
                mass[parent] * softmax([x / temperature for x in logits])[token]
            )
        expected_length = sum(mass)
        unit_cost = cost / expected_length
        # The upstream loop commits the current budget even when expansion stops.
        if unit_cost >= previous_cost:
            break
        previous_cost = unit_cost
    return [len(mass) - 1, expected_length / cost]


STUDIES = {
    "2601.23180v2": Example(
        trispec,
        (
            [0, 1],
            [[0.9, 0.1], [0.49, 0.51], [0.8, 0.2]],
            [1, 0, 0],
            0.3,
        ),
        "Greedy ternary verification including bonus routing",
    ),
    "2609.39972v2": Example(
        ubtree,
        (
            [0, 0],
            [[1], [-1]],
            [[1], [-1]],
            [1],
            1,
            1,
        ),
        "Depth-calibrated bigram interactions on a shortlist",
    ),
    "2611.05724v1": Example(
        reconsider,
        (
            [0.5, 0.5],
            [2, 1, 0],
        ),
        "Truncated reconsideration halt and forward loss",
    ),
    "2611.25436v1": Example(
        raptor,
        (
            [[1, 2], [2, 1]],
            [[1, 1], [1, 2]],
            [1, 1, 2, 2],
            [2],
            [0.3, 0.5, 0.2],
        ),
        "Dual verification feedback at a rejected frontier",
    ),
    "2611.11371v1": Example(
        d3tree,
        (
            [(-1, 0, 0, 1, 0), (0, 1, 1, 1, 0), (-1, 0, 0, 1, 0)],
            2,
        ),
        "Factorized survival head and ancestor-closed global pruning",
    ),
    "2611.32269v1": Example(
        pando,
        (
            [0.8, 0.2],
            [1, 0],
            [0, 4],
            0.25,
            1,
        ),
        "Noise-coupled child scoring and target draw",
    ),
    "2611.38572v1": Example(
        adatree,
        (
            [[(0, [0, 0], 0)], [(1, [1, 1], 1)]],
            [1, 2],
            1.2,
        ),
        "Calibrated expansion stop from supplied runtime profiles",
    ),
}
