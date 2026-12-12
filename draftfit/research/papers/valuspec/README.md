# ValuSpec

[ValuSpec](https://arxiv.org/abs/2610.31338v2) scores proposed branches with a frozen
autoregressive model. This [independent
implementation](../../NOTICE.md#independently-implemented-published-algorithms)
calibrates a threshold on target-greedy traces. It scores each CAST leaf path, retains
its ancestors if the path passes, and lets the target verify the remaining tree. The
linear quantile and ancestor union are local conventions.

**Run.** The [ValuSpec + CAST
recipe](../../../../examples/configs/research/valuspec-cast.yaml) uses `method: cast`
and a `valuation` section. Supply a target, DFlash draft, and scorer with
target-compatible token IDs; use disjoint evaluation and calibration prompts. From the
repository root:

```sh
python -m draftfit.research -c examples/configs/research/valuspec-cast.yaml --plan
```

Remove `--plan` to execute. Filtering supports greedy decoding only. An empty retained
tree is valid; filtering does not guarantee a speed gain.

**Tests.** [KV/tree regressions](../../tests/test_latest_kv_tree.py)
compare conditional scores with explicit autoregressive scores, check calibration
leakage, and verify greedy parity when every candidate is filtered out.

## Trained CAST comparison

On 2026-12-12 we tested one round per prefix on CPU. For each SmolLM2 target
we trained a fresh width-144 DFlash draft using the [CPA control](../cpa/controls.py)
schedule (384 WikiText training prefixes, six epochs, 576 steps, seed 17).
Use target width/depth 576/30 or 960/32 and keep taps 0, 15 and 29. Use the
first 128 additional training prefixes for calibration, with three greedy
tokens after the target anchor, and the 128 disjoint
[`draft_validation` rows](../../../../docs/research/results/causal-losses-20261212-rows.json)
for evaluation. Each prompt has 16 tokens.

The table counts **candidate nodes / accepted proposals**, excluding the
anchor and bonus. CAST uses top three, depth three and a budget of eight.
Both filters start from the same unfiltered tree.

| Target / scorer | Greedy chain | CAST | Filter δ = .10 | Filter δ = .05 | Scorer calls per filtered run |
| --- | ---: | ---: | ---: | ---: | ---: |
| 135M / 360M | 384 / 36 | 1,024 / 57 | 105 / 31 | 120 / 31 | 640 |
| 360M / 135M | 384 / 15 | 1,024 / 23 | 62 / 14 | 79 / 14 | 666 |

At δ = .10 the filter removed every branch on 93 and 106 prompts respectively.
Lowering δ to .05 left more nodes but recovered no accepted tokens. Every
packed verification, including its correction or bonus, matched sequential
target decoding (2 × 128 × 4 checks). These small drafts have low acceptance.
The reference scores each leaf separately. Fewer candidate nodes alone do
not establish a speedup or a benefit for a stronger draft.
