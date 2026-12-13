"""Looped-model training and scheduling components."""

from .core import Example, require
from .pipeline import verified


def loop_seer(requests, total, cap):
    """Root-inclusive global budget. Nodes are (local parent -1 for root child, conditional)."""
    require(cap >= 1 and total >= len(requests))
    widths = [1] * len(requests)
    frontier = []
    for b, nodes in enumerate(requests):
        probs = []
        for i, (parent, p) in enumerate(nodes):
            require(-1 <= parent < i and 0 <= p <= 1)
            probs.append(p * (1 if parent < 0 else probs[parent]))
            frontier.append((probs[-1], b, i))
    kept = [[] for _ in requests]
    for _, b, i in sorted(frontier, key=lambda x: -x[0]):
        if sum(widths) == total:
            break
        if widths[b] < cap:
            kept[b].append(i)
            widths[b] += 1
    require(sum(widths) == total, "insufficient forest capacity")
    return kept


def flying_start(calibration, prelude, previous, ridge):
    """Scalar response ridge fit to [prelude, previous exit, intercept]."""
    require(ridge > 0 and calibration)
    x = [[a, b, 1] for a, b, y in calibration]
    y = [row[-1] for row in calibration]
    columns = list(zip(*x))
    aug = [
        [
            sum(a * b for a, b in zip(left, right)) + (ridge if i == j else 0)
            for j, right in enumerate(columns + [y])
        ]
        for i, left in enumerate(columns)
    ]
    for i, row in enumerate(aug):
        pivot = row[i]
        row[:] = [x / pivot for x in row]
        for j, other in enumerate(aug):
            if i != j:
                other[:] = [x - other[i] * v for x, v in zip(other, row)]
    return sum(row[-1] * x for row, x in zip(aug, [prelude, previous, 1]))


def feedback(hidden, projection, target):
    z = [sum(x * y for x, y in zip(hidden, row, strict=True)) for row in projection]
    return [z, sum((x - y) ** 2 for x, y in zip(z, target, strict=True)) / len(z)]


def floodgates(prefix_levels, anchor, masks, query):
    """Single-head mask reads from the final-loop prefix and shared draft block."""
    from .state import longspark

    return longspark(query, [prefix_levels[-1], [anchor], masks])


def automaton(history, branch, bonus, k):
    """Build outgoing transitions from history plus reversible branch-local predictions."""
    edges = {}
    for sequence in [history, branch]:
        for a, b in zip(sequence, sequence[1:]):
            edges.setdefault(a, []).append(b)
    return list(dict.fromkeys([*bonus, *reversed(edges.get(branch[-1], []))]))[:k]


def speculative_loop(shallow, deep, depth, full):
    require(0 < depth < full)
    emitted = verified(shallow, deep)
    return [emitted, (depth * len(shallow) + full) / len(emitted)]


def transx(entries, root, levels, width):
    """Breadth-limited rollout of a table populated from historical and intermediate predictions."""
    from .copying import phrase_tree

    require(levels >= 0 and width >= 0)
    paths = [[]]
    # Keep terminal branches and cap the frontier before expanding deeper.
    for _ in range(levels):
        expanded = []
        for path in paths:
            children = entries.get(path[-1] if path else root, [])
            if not children:
                expanded.append(path)
            for token in dict.fromkeys(children):
                if len(expanded) >= width:
                    break
                expanded.append(path + [token])
            if len(expanded) >= width:
                break
        paths = expanded
    return phrase_tree(paths, width)


STUDIES = {
    "2612.10513v1": Example(
        loop_seer,
        (
            [[(-1, 0.9), (0, 0.8)], [(-1, 0.5)]],
            4,
            3,
        ),
        "Global forest allocation under root and width constraints",
    ),
    "2611.34492v1": Example(
        flying_start,
        (
            [(1, 0, 3), (-1, 0, -3), (0, 1, 6), (0, -1, -6)],
            2,
            1,
            1,
        ),
        "Ridge warm start from prelude and previous exit",
    ),
    "2611.28227v1": Example(
        feedback,
        (
            [1, 2],
            [[1, 0], [1, 1]],
            [1, 2],
        ),
        "Linear feedback stand-in and squared alignment diagnostic",
    ),
    "2611.33896v1": Example(
        floodgates,
        (
            [[(0, 99)], [(0, 2)]],
            (0, 4),
            [(0, 3)],
            [0],
        ),
        "Mask query over deep prefix and block KV",
    ),
    "2611.40037v1": Example(
        automaton,
        (
            [1, 2, 1, 3],
            [1, 4, 1],
            [2],
            3,
        ),
        "Request-local history and branch transition union",
    ),
    "2612.00989v1": Example(
        speculative_loop,
        (
            [1, 2],
            [1, 3, 4],
            1,
            4,
        ),
        "Greedy shallow verification and serial loop-call accounting",
    ),
    "2612.08874v1": Example(
        transx,
        (
            {1: [2, 3], 2: [4], 3: [5]},
            1,
            2,
            4,
        ),
        "Multi-token tree lookup from intermediate prediction tables",
    ),
}
