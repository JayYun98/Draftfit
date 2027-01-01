"""Visual autoregression: allocation, generation order, and relaxed acceptance."""

from heapq import heappop, heappush
from itertools import permutations
from math import dist, floor, log

from .learning import binary, entropy


def prefix_tree(rows, budget):
    """Sightline: best-first independent-position prefix products."""
    queue = [(-1.0, ())]
    prefixes = []
    while queue and len(prefixes) < budget:
        negative, path = heappop(queue)
        if path:
            prefixes.append(list(path))
        if len(path) < len(rows):
            for token, p in enumerate(rows[len(path)]):
                if p:
                    heappush(queue, (negative * p, path + (token,)))
    return prefixes


def sightline():
    return {"paths": prefix_tree([[0.8, 0.2], [0.6, 0.4], [0.9, 0.1]], 5)}


def janus_window(topic, bucket):
    """TopicRoute: take classifier output and precomputed prompt hash byte."""
    if not 0 <= bucket < 256:
        raise ValueError("Expected a byte")
    if bucket < 160:
        if topic == "multi_object_counting":
            return 32
        if topic in {
            "color_diversity",
            "commonsense_violation",
            "perspective_rules_overlap",
        }:
            return 20
    return 16


def t2ispec():
    return {
        "count": janus_window("multi_object_counting", 100),
        "color": janus_window("color_diversity", 100),
        "passthrough": janus_window("color_diversity", 200),
    }


def ordering_cost(influence, order, window):
    """SAO Eqs. 15–16, aggregated over all truncated window starts."""
    if not order or sorted(order) != list(range(len(influence))) or window < 1:
        raise ValueError("Need a permutation and positive window")
    cost = 0.0
    for start in range(len(order)):
        block = order[start : start + window]
        for j in range(1, len(block)):
            cost += (len(block) - 1 - j) * sum(
                influence[i][block[j]] for i in block[:j]
            )
    return cost / len(order)


def sao():
    matrix = [[0.0, 0.8, 0.2], [0.05, 0.0, 0.4], [0.2, 0.3, 0.0]]
    order = min(permutations(range(3)), key=lambda x: ordering_cost(matrix, x, 3))
    return {
        "order": list(order),
        "cost": ordering_cost(matrix, order, 3),
        "raster": ordering_cost(matrix, [0, 1, 2], 3),
    }


def topology(rows, nodes, length):
    """FlexJacobi VTS: main path is free; allocate auxiliary nodes by log priority."""
    if nodes < 0 or length < 1:
        raise ValueError("Invalid topology budget")
    prefix = 0.0
    slots = []
    for pos, row in enumerate(rows):
        main, *alternates = sorted(row, reverse=True)
        slots.extend(
            (-(prefix + log(p)), pos, rank)
            for rank, p in enumerate(alternates, 1)
            if p > 0
        )
        prefix += log(main)
    selected = []
    for _, pos, rank in sorted(slots):
        if not nodes:
            break
        count = min(length, nodes)
        selected.append([pos, rank, count])
        nodes -= count
    return selected


def flexjacobi():
    return {"auxiliary": topology([[0.8, 0.2], [0.6, 0.4], [0.7, 0.3]], 3, 2)}


def cosine(x, y):
    return (
        sum(a * b for a, b in zip(x, y, strict=True))
        / dist(x, [0] * len(x))
        / dist(y, [0] * len(y))
    )


def quality_gate(proposal, probs, codes, maximum, minimum, increment, midpoint, scale):
    """EAAR quality mode: exact bypass, adaptive range AND mass tests."""
    if len(probs) != len(codes) or len(probs) < 2 or scale <= 0:
        raise ValueError("Need aligned codebook and positive scale")
    best = max(range(len(probs)), key=probs.__getitem__)
    if proposal == best:
        return True
    h = entropy(probs) / log(len(probs))
    k = floor(1 + (maximum - 1) * h)
    threshold = minimum + increment * binary((midpoint - h) / scale)
    near = sorted(range(len(probs)), key=lambda i: -cosine(codes[best], codes[i]))[:k]
    return proposal in near and sum(probs[i] for i in near) >= threshold


def eaar():
    return {
        "accepted": quality_gate(
            1, [0.5, 0.3, 0.2], [[1, 0], [1, 0.1], [-1, 0]], 3, 0.7, 0.1, 0.5, 0.1
        )
    }


def replace_rejected(draft, rejected, draws, correction, codes, threshold):
    """RRSD replay with pre-sampled target draws and standard residual corrections."""
    committed = []
    rebuild = None
    for i, token in enumerate(draft):
        if i not in rejected:
            committed.append(token)
            continue
        hit = next(
            (x for x in draws[i] if cosine(codes[token], codes[x]) >= threshold), None
        )
        if hit is None:
            if rebuild is None:
                committed.append(correction[i])
                rebuild = i
            break
        if rebuild is None:
            rebuild = i
        committed.append(hit)
    return {
        "committed": committed,
        "recompute_from": rebuild,
        "deferred": draft[len(committed) :],
    }


def rrsd():
    return replace_rejected(
        [0, 1, 2], {0, 2}, {0: [2, 1], 2: [1]}, {}, [[1, 0], [1, 0.1], [-1, 0]], 0.95
    )
