# DForkTree scoring

[method.py](method.py) implements equations 3 and 4 of DForkTree v2 on CPU.
It takes candidate probabilities and branch evidence supplied by the caller.

Run the [sample recipe](../../../../examples/configs/research/dforktree-scoring.yaml)
with the [scoring guide](../../../../docs/research/dforktree-scoring.md).
The [specification](../../../../docs/specs/dforktree-scoring.md) describes the
numerical contract exercised by the [tests](../../tests/test_dforktree.py).

See [source attribution](../../NOTICE.md#dforktree-scoring-reference) for the
upstream revision and implementation differences. The original
[license](DFORKTREE_LICENSE) and [notice](DFORKTREE_NOTICE) are included here.

## Trained scoring checks

On 2026-12-12 we retrained the [CPA control draft](../cpa/controls.py)
on SmolLM2-135M (width 144, seed 17, 576 updates). Supply the top 16
marginals at each of three positions after the greedy anchor. Estimate
unigrams from the 2,304 training prefixes with add-one smoothing. For each
pair of preceding tokens in the branch, use the training trigram count
plus the smoothed unigram probability, divided by the pair's continuation
count plus one. An unseen pair gives a neutral correction. This smoothing
is a local choice. Use the default weights and clip.

| Prefixes | Conditional hits, raw → corrected | Accepted at budget 8 | Accepted at budget 16 |
| --- | ---: | ---: | ---: |
| 128 validation | 28 → 39 / 256 | 60 → 67 | 67 → 75 |
| First 512 test | 92 → 127 / 1,024 | 250 → 258 | 299 → 317 |

The first column of counts gives the scorer the target parent at positions
two and three. A direct exponential reweighting including the tail agreed
within 4e-16. The two budget columns build a tree **without** target labels:
pop the largest cumulative probability from a heap, classify its path by
agreement with the original marginal argmax at every previous position,
and enqueue its children. Count consecutive greedy target matches in the
tree, excluding the anchor and bonus. We also checked packed CAST verification
through the bonus on the first 16 validation prompts (64 comparisons).

At budget 8 only 10 test prompts improved and three regressed. At budget 16,
18 improved and two regressed. These are small, single-seed effects from
a local CPU harness. The packaged recipe scores candidates only. No upstream
GPU builder, runtime speed or general quality claim follows.
