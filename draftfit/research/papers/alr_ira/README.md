# ALR/IRA: prepare target rollouts for distillation

[Preparation](method.py) selects anchors from supervised positions in a JSONL
corpus and greedily extends each prefix with the target. It captures the target
features and labels used by the DFlash trainer. Enabling
`training.in_rollout_anchors` allows a secondary anchor to reuse a primary
rollout's features without another target forward.

Set `training.anchor_budget: blocks` on **both** arms to compare ALR and IRA
at equal block budgets, as in [the author's split](https://github.com/js-lee-AI/ALR-IRA/blob/fa473642d48ea2667675d706ca8f16a74111183e/alr_ira/anchors.py).
For four eligible draws IRA keeps two primaries and reuses their features for
two secondary blocks. Early stops can drop a secondary. The default
`primaries` counts primary draws and adds secondaries on top.

Run `python -m draftfit.research -c recipe.json` with the
[ALR/IRA recipe example](../../../../docs/specs/research-methods.md#alrira-preparation-and-training).
Each input row needs integer `input_ids` and a same-length binary `loss_mask`.
Use a dense Llama, Qwen2, or Qwen3 target and a fresh output directory. The
producer writes feature blocks, `capture_manifest.json`, and a per-anchor
receipt in `preparation.json`.

To train, set `training.strategy=alr_ira`, `training.loss_type=dflash`, and
`data.hidden_states_path` to the prepared directory. Target identity, taps and
block size must match. The [registered algorithm](../../../algorithms/alr_ira/providers.py)
owns the cache reader and resume contract; its [model](../../../algorithms/alr_ira/model.py)
and [sparse distillation loss](../../../algorithms/alr_ira/loss.py) own the
training objective. Generic offline teacher captures do not contain ALR anchors.

The [source catalog](../../catalog.py) pins js-lee-AI/ALR-IRA. See the
[source notice](../../NOTICE.md#alr-ira-and-redline) for licensing.

The [regression tests](../../tests/test_research_methods.py) cover ALR/IRA preparation and cache reuse. The [MIT license](LICENSE) is included with this package.

## Matched CPU controls

On 2026-12-12, we used the [CPA prefix order](../cpa/controls.py), SmolLM2-135M
in eager FP32 and a synthetic loss mask on the last four of 16 input tokens.
Use four draws, block size four, taps 0/15/29, seed 42 and EOS stopping.
Common primaries had identical tokens, features and teacher states.
IRA halved preparation forwards but supervised fewer slots: one per secondary
versus three per primary. No rollout ended early.

| Train / evaluation prefixes | Blocks per arm | Forwards ALR / IRA | Steps per draft | Accepted ALR | Accepted IRA |
| --- | ---: | ---: | ---: | --- | --- |
| train 0:32 / 128 validation | 128 | 512 / 256 | 192 | 18, 7, 22 | 19, 7, 29 |
| train 32:128 / first 256 test | 384 | 1,536 / 768 | 288 | 37, 36, 36 | 41, 38, 19 |

For each seed (17, 29, 43), initialize the width-144 draft from the CPA
control and train through `ALRTrainingModel` with top-eight plus tail,
no decay envelope and a masked width adapter. Shuffle once per epoch with
a dedicated generator seeded identically in both arms. Use batches of four,
AdamW (peak 0.001, weight decay 0.01), gradient clipping at 1, linear warmup
for 1/24 of the steps and cosine decay to zero. Count consecutive matches
to three target-greedy tokens after the target anchor, one round per prompt.

Mean IRA minus ALR accepted proposals per prefix were +0.021 and −0.014.
Paired 95% percentile intervals were [−0.021, +0.068] and [−0.043, +0.013]
(average seeds first, resample prompts 10,000 times with NumPy default_rng
seed 23835). These intervals condition on the three seeds. Neither panel
establishes an acceptance improvement or a serving speedup.
