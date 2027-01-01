"""Draft transport, gated commits and rollback traces."""

from math import log

from .core import Example, distribution, ranked, require


def verified(draft, target):
    require(len(target) == len(draft) + 1)
    n = next((i for i, x in enumerate(draft) if x != target[i]), len(draft))
    return target[: n + 1]


def callo(stale, exact, ready):
    """No stale suffix is publishable until recomputed target rows arrive."""
    return verified(stale, exact) if ready else []


def relay(neighbors, k, latencies, reference, weight):
    """Nearest-neighbor quality plus profiled completion cost, including RTT."""
    require(0 < k <= len(neighbors) and 0 <= weight <= 1 and reference > 0)
    nearest = sorted(neighbors, key=lambda x: x[0])[:k]
    quality = [sum(column) / k for column in list(zip(*nearest, strict=True))[1:]]
    costs = [
        (1 - weight) * (1 - a) + weight * t / reference
        for a, t in zip(quality, latencies, strict=True)
    ]
    return min(range(len(costs)), key=costs.__getitem__)


def draft_quant(rows, bits, per_channel):
    require(2 <= bits <= 16)
    if bits == 16:
        return list(map(list, rows))

    def quant(xs):
        scale = max(1e-8, max(map(abs, xs))) / (2 ** (bits - 1) - 1)
        return [round(x / scale) * scale if scale else 0 for x in xs]

    if per_channel:
        return list(map(list, zip(*(quant(col) for col in zip(*rows, strict=True)))))
    return list(map(quant, rows))


def ald(state, layers, width, threshold):
    """Shared-proxy windows for supplied linear layer maps, including restart."""
    from math import hypot

    require(width >= 1 and -1 <= threshold <= 1)
    start = 0
    boundaries = []
    while start < len(layers):
        base = state
        for j, matrix in enumerate(layers[start : start + width]):
            candidate = [
                sum(x * y for x, y in zip(row, base, strict=True)) for row in matrix
            ]
            if j:
                denom = hypot(*candidate) * hypot(*base)
                require(denom > 0)
                if (
                    sum(x * y for x, y in zip(candidate, base, strict=True)) / denom
                    < threshold
                ):
                    break
            state = candidate
            start += 1
        boundaries.append(start)
    return [state, boundaries]


def forest(utilization, tps, hardware, years, operations, energy):
    require(
        0 <= utilization <= 1
        and years > 0
        and min(tps, hardware, operations, energy) >= 0
    )
    return 3600 * utilization * tps / (hardware / (8760 * years) + operations + energy)


def cca_moe(logits, resident, k):
    """Keep the original prefetch hints separate from draft-only resident routing."""
    require(0 < k <= len(set(resident)) and all(0 <= i < len(logits) for i in resident))
    order = ranked(logits)
    return [order[:k], [i for i in order if i in resident][:k]]


def repair(missing, tree, width):
    require(0 <= len(missing) < width)
    return [["repair", x] for x in missing] + [
        ["verify", x] for x in tree[: width - len(missing)]
    ]


def same_path(draft, probabilities, gumbels, start):
    require(start >= 0)
    target = []
    for i, p in enumerate(probabilities, start):
        scores = [
            log(x) + g if x else -float("inf")
            for x, g in zip(distribution(p), gumbels[i], strict=True)
        ]
        target.append(ranked(scores)[0])
    return verified(draft, target)


def mesh(states, draft, target):
    """Restore the recurrent and convolution state after anchor + matched proposals."""
    require(len(states) == len(draft) + 1)
    published = verified(draft, target)
    return [published, states[len(published) - 1]]


def glimpse(attention, chunk, k, provisional, full):
    require(chunk > 0 and k > 0)
    scores = [sum(col) for col in zip(*attention, strict=True)]
    chunks = ranked([sum(scores[i : i + chunk]) for i in range(0, len(scores), chunk)])[
        :k
    ]
    return [chunks, verified(provisional, full) if full else []]


STUDIES = {
    "2611.18459v1": Example(
        callo,
        (
            [1, 2],
            [1, 3, 0],
            True,
        ),
        "Stale proposals gated on exact cache availability",
    ),
    "2611.18963v1": Example(
        relay,
        (
            [(0.1, 0.5, 0.8), (0.2, 0.6, 0.9), (0.8, 1, 0)],
            2,
            [1, 2],
            2,
            0.25,
        ),
        "Neighbor correctness and normalized profiled latency routing",
    ),
    "2611.20565v1": Example(
        draft_quant,
        (
            [[1, 100], [0.4, 0]],
            2,
            True,
        ),
        "Symmetric draft-only channel or token fake quantization",
    ),
    "2611.27477v1": Example(
        ald,
        (
            [1, 0],
            [[[2, 0], [0, 2]], [[3, 0], [0, 3]], [[0, 1], [1, 0]]],
            3,
            0.9,
        ),
        "Shared-proxy layer window with cosine rejection and restart",
    ),
    "2611.27701v2": Example(
        forest,
        (
            0.5,
            10,
            8760,
            1,
            2,
            1,
        ),
        "Hardware lifetime and operating cost normalized throughput",
    ),
    "2611.28550v1": Example(
        cca_moe,
        (
            [1, 3, 2],
            [0, 2],
            1,
        ),
        "Original routing hints and resident-only draft candidates",
    ),
    "2611.35587v1": Example(
        repair,
        (
            [5],
            [6, 7, 8],
            3,
        ),
        "Previous accepted suffix repair before fixed-width tree rows",
    ),
    "2612.11575v1": Example(
        same_path,
        (
            [0, 1],
            [[0.5, 0.5], [0.25, 0.75], [0.5, 0.5]],
            [[1, 0], [1, 0], [2, 0], [0, 1]],
            1,
        ),
        "Absolute-position Gumbel table with first mismatch commit",
    ),
    "2612.03838v2": Example(
        mesh,
        (
            [[0, 0], [1, 2], [3, 4]],
            [1, 2],
            [1, 0, 1],
        ),
        "Select post-anchor GDN and convolution snapshots on rejection",
    ),
    "2611.39994v1": Example(
        glimpse,
        (
            [[0, 0.1, 0.7, 0.2]],
            2,
            1,
            [1, 2],
            [0, 1, 1],
        ),
        "Draft-informed chunk selection and provisional chain rollback",
    ),
}
