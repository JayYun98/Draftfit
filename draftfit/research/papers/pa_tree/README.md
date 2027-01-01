# PA-Tree: sparse cumulative distribution function (CDF) audit

A draft shortlist loses the probability between its candidates. This recipe
keeps that mass in gap bins. It compares one prediction with a dense teacher
and scores candidates for a supplied uniform draw at one output position.

```sh
python -m draftfit.research -c examples/configs/research/pa-tree.yaml --plan
python -m draftfit.research -c examples/configs/research/pa-tree.yaml
python -m draftfit.research -c examples/configs/research/pa-tree.yaml draw=0.7 output_dir=outputs/pa-right
```

Supply full target logits, strictly increasing vocabulary IDs, and 2K+1
predicted logits alternating gaps and candidates (both ends are gaps).
Empty gaps are masked. The example uses K=2. Read `result.json` in each
output directory. At depth one, changing only the draw from 0.3 to 0.7
switches the highest score from token 1 to 5. Ranking uses log scores, so probabilities rounded to zero can still be ordered.
A computed tie favors the smaller ID.
At depths five through seven, only candidate mass matters.

## CPU calibration control

Point MODEL_DIR at a local [Qwen3-0.6B snapshot](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
(Apache-2.0). The optional probe reads local weights and prints JSON.

```sh
python -m draftfit.research.papers.pa_tree.probe "$MODEL_DIR"
```

The target uses all 28 layers. The draft skips layers 12–15 (zero-based).
Use the last eight prefix positions of 12 fixed sentences. Hold out four
whole sentences at a time (starting indices 8, 0, 4). At each position take
the draft's top 16 tokens, then sort by ID. Distribute omitted draft mass
uniformly across nonempty gaps. Two small networks adjust the log masses
using only log mass and relative bin index. Each arm starts with zero
adjustments and fits 64 records for 100 full-batch AdamW steps (0.0015,
seed 47627). The probe checks exact prediction replay after reloading
the final calibration weights. No training resume or base-model update.

Mean of three equal folds, CPU, Torch 2.11.0 and Transformers 5.8.1.
CE is soft cross-entropy. MSE is mean squared cumulative probability error.

| Objective | Train CDF MSE | Held-out CDF MSE | Held-out CE |
| --- | ---: | ---: | ---: |
| Initial | 0.009744 | 0.009744 | 2.020124 |
| CE | 0.008999 | 0.009478 | 2.000809 |
| CE + 3 × CDF MSE | 0.008966 | 0.009557 | 2.001295 |

The extra term lowered training CDF error but lost to CE on held-out CDF
error in all three folds. Both arms worsened that metric versus initialization
on the fold starting at 4. These are correlated positions from a small
constructed set, not a quality or acceptance benchmark.

## Scope

Independent CPU implementation of [Chen et al., PA-Tree v1](https://arxiv.org/html/2612.47627v1),
equations 3, 4 and 7. No author code or weights used. We use double
precision for the audit. The probe substitutes measured draft tail mass
for the paper's OTHER head and omits path features and record weighting.
No calibration tables, tree allocation, target sampler or serving integration.
