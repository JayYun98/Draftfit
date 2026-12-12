"""KV residence, prediction and folding over scalar traces."""

from math import exp

from .core import Example, ranked, require


def kvbuffer(initial, buffer, accepted):
    """Fold only the retained linear-attention updates and invalidate speculative rows."""
    require(0 <= accepted <= len(buffer))
    for decay, key, value in buffer[:accepted]:
        initial = decay * initial + key * value
    return initial


def window_mtp(size, sinks, window):
    require(min(size, sinks, window) >= 0)
    return list(range(min(sinks, size))) + list(range(max(sinks, size - window), size))


def oasiskv(lookahead, bounds, resident, budget):
    """Quest-style sign-aware upper bound using the extra lookahead query."""
    require(0 <= budget <= len(bounds))
    scores = [
        sum(max(q * lo, q * hi) for q, (lo, hi) in zip(lookahead, block, strict=True))
        for block in bounds
    ]
    return [i for i in ranked(scores)[:budget] if i not in resident]


def avsg(requested, resident, host):
    """Unique misses plus an inverse map to restore sparse selection order."""
    misses = list(dict.fromkeys(i for i in requested if i not in resident))
    require(all(0 <= i < len(host) for i in requested))
    cache = dict(resident)
    cache.update((i, host[i]) for i in misses)
    return [misses, [cache[i] for i in requested]]


def spin(vertical, diagonal, position, block, k):
    require(
        position >= len(vertical) - 1
        and position < len(diagonal)
        and block > 0
        and k >= 0
    )
    predictions = [max(v, diagonal[position - i]) for i, v in enumerate(vertical)]
    return ranked(
        [max(predictions[i : i + block]) for i in range(0, len(predictions), block)]
    )[:k]


def merge_attention(parts):
    """Reduce local (log normalizer, value average) pairs."""
    peak = max(z for z, _ in parts)
    weights = [exp(z - peak) for z, _ in parts]
    return sum(w * x for w, (_, x) in zip(weights, parts)) / sum(weights)


def split_kv(queries, shards):
    outputs = []
    for q in queries:
        parts = []
        for shard in shards:
            if not shard:
                continue
            scores = [q * k for k, _ in shard]
            from math import log

            top = max(scores)
            parts.append(
                (
                    top + log(sum(exp(x - top) for x in scores)),
                    merge_attention([(q * k, v) for k, v in shard]),
                )
            )
        require(parts)
        outputs.append(merge_attention(parts))
    return outputs


def flash_offload(layers):
    """Layer 0 is pinned. Check buffer retirement before reuse in the three-way rotation."""
    require(layers >= 1)
    return [
        [i, 0 if i == 0 else 1 + (i - 1) % 3, i - 3 if i >= 4 else None]
        for i in range(layers)
    ]


def hybrid_fold(initial, updates, accepted):
    """Rebuild committed GDN state from cached (log cumulative decay, z, k)."""
    require(0 <= accepted <= len(updates))
    if not accepted:
        return initial
    final = updates[accepted - 1][0]
    return exp(final) * initial + sum(
        exp(final - g) * z * k for g, z, k in updates[:accepted]
    )


STUDIES = {
    "2605.19049v3": Example(
        kvbuffer,
        (
            1,
            [(0.5, 2, 3), (1, 7, 8)],
            1,
        ),
        "Commit-only linear state fold",
    ),
    "2607.21535v2": Example(
        window_mtp,
        (
            8,
            2,
            3,
        ),
        "Draft-only sink plus rolling window addresses",
    ),
    "2608.08097v2": Example(
        oasiskv,
        (
            [-1],
            [[(-3, 1)], [(0, 2)], [(-2, 0)]],
            [0],
            2,
        ),
        "Lookahead block prefetch after residency filtering",
    ),
    "2609.37538v2": Example(
        avsg,
        (
            [2, 1, 2, 0],
            {1: 4},
            [3, 4, 5],
        ),
        "Post-index sparse cache gather and miss deduplication",
    ),
    "2610.09025v3": Example(
        spin,
        (
            [0.1, 0.2, 0.3],
            [0.8, 0.1, 0.1],
            2,
            2,
            1,
        ),
        "Vertical and relative-lag shadow score fusion",
    ),
    "2609.33184v2": Example(
        merge_attention,
        ([(1000, 1), (1000, 3)],),
        "Stable host/device split-attention reduction",
    ),
    "2611.05926v1": Example(
        split_kv,
        (
            [0, 1],
            [[(0, 1)], [], [(0, 2), (0, 3)]],
        ),
        "Replicated queries, uneven KV shards and exact log-normalizer merge",
    ),
    "2611.07542v1": Example(
        flash_offload, (5,), "Pinned first layer and three-way prefill buffer rotation"
    ),
    "2611.04055v1": Example(
        hybrid_fold,
        (
            2,
            [(0, 2, 3), (0, 4, 1)],
            1,
        ),
        "Prefix-only GDN reconstruction from cached deltas",
    ),
}
