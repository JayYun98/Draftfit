"""Expert, transport and execution cost models."""

from .core import Example, distribution, normalize, ranked, require


def sp_moe(draft, routers, depth, k):
    """Apply early target gates to corresponding draft attention outputs."""
    require(0 <= depth <= min(len(draft), len(routers)) and k > 0)
    return [
        ranked([sum(x * y for x, y in zip(row, h, strict=True)) for row in gate])[:k]
        for gate, h in zip(routers[:depth], draft[:depth])
    ]


def elastic_sd(ar, arms):
    """Each pool profile gives (horizon, accepted, draft time, verification time)."""
    require(ar > 0 and all(0 <= a <= d and td >= 0 and tv > 0 for d, a, td, tv in arms))
    return [(1 + a) * ar / (d * td + tv) for d, a, td, tv in arms]


def kernel_cost(routes, expert_bytes, bandwidth, fixed, grouped):
    require(bandwidth > 0 and expert_bytes > 0)
    requests = [e for row in routes for e in row]
    reads = len(set(requests)) if grouped else len(requests)
    return fixed + reads * expert_bytes / bandwidth


def psr(logits, logical_mask, gap, scale, k):
    require(k > 0 and gap >= 0 and scale >= 0)
    return ranked(
        [z + scale * gap * flag for z, flag in zip(logits, logical_mask, strict=True)]
    )[:k]


def disco(token, draft_mass, uniform, p, replayed):
    require(
        len(distribution(p)) == len(distribution(replayed))
        and 0 <= token < len(p)
        and draft_mass > 0
        and 0 <= uniform < 1
    )
    require(replayed[token] == draft_mass, "draft replay disagrees")
    if uniform * draft_mass < p[token]:
        return [int(i == token) for i in range(len(p))]
    return normalize([max(0, x - y) for x, y in zip(p, replayed)])


def webgpu(cache, tree, accepted_path):
    """Gather through temporary storage before contiguous KV compaction."""
    require(
        len(set(accepted_path)) == len(accepted_path)
        and all(0 <= i < len(tree) for i in accepted_path)
    )
    return cache + [tree[i] for i in accepted_path]


def resident_head(rows, states):
    """Loop interchange: each vocabulary row is reused across all projected states."""
    columns = [
        [sum(w * x for w, x in zip(row, h, strict=True)) for h in states]
        for row in rows
    ]
    return list(map(list, zip(*columns)))


def infera(anchor, fixed, ratios):
    require(0 <= fixed <= anchor and min(ratios) > 0)
    return [fixed + (anchor - fixed) * r for r in ratios]


def fastafd(batch_a, batch_v, time_a, time_v, ratio):
    require(min(batch_a, batch_v, time_a, time_v, ratio) > 0)
    return batch_a / batch_v * time_v / time_a * ratio / (ratio + 1)


STUDIES = {
    "2510.10302v3": Example(
        sp_moe,
        (
            [[1, 2], [1, 0]],
            [[[0, 1], [1, 0]], [[1, 0]]],
            1,
            1,
        ),
        "Early target gate projection for expert prefetch",
    ),
    "2604.14626v3": Example(
        elastic_sd,
        (
            4,
            [(2, 1, 1, 2), (3, 2, 2, 2)],
        ),
        "Elastic pool acceptance and latency profile replay",
    ),
    "2610.34440v1": Example(
        kernel_cost,
        (
            [[1, 2], [2, 3]],
            100,
            50,
            1,
            True,
        ),
        "Effective bandwidth with grouped or repeated expert reads",
    ),
    "2610.34721v1": Example(
        psr,
        (
            [0.51, 0.49],
            [0, 1],
            0.2,
            0.2,
            1,
        ),
        "Deterministic logical cache steering independent of transfer completion",
    ),
    "2610.35957v1": Example(
        disco,
        (
            0,
            0.75,
            0.9,
            [0.25, 0.75],
            [0.75, 0.25],
        ),
        "Server draft replay and conditional rejection distribution",
    ),
    "2610.39761v1": Example(
        webgpu,
        (
            [8],
            [3, 4, 5],
            [0, 2],
        ),
        "Path-indexed verification cache compaction",
    ),
    "2611.00506v1": Example(
        resident_head,
        (
            [[1, 2], [2, 3]],
            [[1, 1], [2, 0]],
        ),
        "Projection shard reuse across supplied serial states",
    ),
    "2611.04032v1": Example(
        infera,
        (
            10,
            2,
            [0.5, 2],
        ),
        "Fixed-cost-preserving step anchor scaling",
    ),
    "2611.07149v1": Example(
        fastafd,
        (
            8,
            4,
            2,
            3,
            2,
        ),
        "Batch and overlap gain after dedicated FFN cost",
    ),
}
