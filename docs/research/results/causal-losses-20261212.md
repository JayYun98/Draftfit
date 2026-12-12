# Small causal drafts: do the loss changes increase acceptance?

**No consistent gain across three seeds.** REAL and D-REAL tied on total accepted proposals in two comparisons. On a pruned pretrained draft, training helped on average, but adding the D3D label correction did not beat uncorrected KL.

These are controlled checks of [REAL](https://github.com/JayYun98/Draftfit/blob/2071a4e780928739d90e05b7ac1b9347ed5919cd/draftfit/research/papers/real/README.md), [D-REAL](https://github.com/JayYun98/Draftfit/blob/2071a4e780928739d90e05b7ac1b9347ed5919cd/draftfit/research/papers/dreal/README.md) and [D3D corrected KL](https://github.com/JayYun98/Draftfit/blob/2071a4e780928739d90e05b7ac1b9347ed5919cd/draftfit/research/papers/d3d/README.md) in causal language models. They do not test a diffusion drafter, the complete D3D objective, or serving throughput.

## What we counted

For each seed (17, 29, 43), each trained arm took 100 AdamW updates. We used the same schedule across arms within a comparison. All blocks started with 16 tokens and allowed four proposals. We counted a matching end-of-sequence token, excluded corrective and bonus tokens, and stopped at the first rejection.

L2–L4 used the same 128 held-out prefixes in each seed. The totals below cover 384 blocks, **not 384 distinct inputs**. On each draft-sampled path, the verifier accepted token `x` with probability `min(1, p(x)/q(x))` for target distribution `p` and draft distribution `q`. We also summed the four cumulative products of these probabilities to estimate accepted proposals conditional on the path. This removes noise from drawing the acceptance uniforms, but not from drawing the proposals.

| Comparison | Arm | Accepted: 17 / 29 / 43 | Total | Conditional mean per block | Natural NLL |
| --- | --- | ---: | ---: | ---: | ---: |
| L2: four layers after CE | Initial | 22 / 23 / 14 | 59 | 0.12654 | 13.63151 |
| | CE | 23 / 27 / 18 | 68 | 0.14465 | 13.49163 |
| | REAL | 24 / 24 / 18 | 66 | 0.14298 | 13.60226 |
| | D-REAL | 21 / 27 / 18 | 66 | 0.14631 | 13.57863 |
| L3: pretrained draft | Initial | 256 / 231 / 226 | 713 | 1.92972 | 3.87701 |
| | CE | 261 / 231 / 217 | 709 | 1.88926 | 3.90816 |
| | REAL | 257 / 231 / 226 | 714 | 1.91037 | 3.88012 |
| | D-REAL | 255 / 233 / 226 | 714 | 1.92372 | 3.87820 |
| L4: two layers removed | Initial | 87 / 77 / 75 | 239 | 0.67275 | 5.12295 |
| | Uncorrected KL | 97 / 76 / 101 | 274 | 0.77381 | 5.03558 |
| | D3D corrected KL | 98 / 76 / 93 | 267 | 0.76129 | 5.03893 |

In L3 the conditional estimate favored D-REAL over REAL by 0.01335 per block, yet fell 0.00600 below the initial draft. In L4 the corrected loss reduced the conditional estimate relative to uncorrected KL in all three seeds. Neither effect supports preferring the more complex objective here. Three seeds on one corpus cannot establish equivalence or rule out a benefit at a different scale.

## Why we repeated the comparison

The [earlier single-seed run](paper-components-small100-20261113.md) favored the REAL mixture over CE at step 100. We repeated the small-model setup on CPU, varying training paths and example order. L1 used 32 **target-sampled** validation paths fixed at seed 20261201. Its estimate sums the full-vocabulary overlap at each position weighted by prior survival, using `min(1, q(x)/p(x))` on earlier target draws. It is not a count from the L2–L4 verifier.

| L1: estimated accepted proposals per block | Mean | Natural NLL |
| --- | ---: | ---: |
| Target-argmax CE | 0.13000 | 13.63151 |
| 90% REAL + 10% CE | 0.13610 | 13.53196 |
| Uncorrected KL | 0.12119 | 20.52711 |
| D3D corrected KL | 0.12293 | 13.96164 |

The REAL mixture minus CE was +0.02995, −0.02520 and +0.01357 across seeds (mean +0.00611, paired sample SD 0.02832). The D3D correction minus uncorrected KL averaged +0.00174 (SD 0.00782). The very high natural NLL of the uncorrected arm motivated L4's stronger teacher.

## Controlled inputs and updates

Use the [pinned SmolLM2 models](https://github.com/JayYun98/Draftfit/blob/2071a4e780928739d90e05b7ac1b9347ed5919cd/draftfit/research/papers/draft_calibration/README.md#run-the-experiment) and [WikiText2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3). [Row indices](causal-losses-20261212-rows.json) are zero-based within each split; all groups except `train` use the validation split. Strip surrounding whitespace only for `draft_validation`. Tokenize without special tokens. Natural NLL is the token-weighted next-token loss over 2,004 predictions in 32 separate rows truncated to 64 tokens, averaged across seeds. Lower is better.

- **L1.** Freeze a 135M target and its first eight layers as a separate teacher. Train all parameters of a four-layer copy on 64 fixed target paths. Batch four, learning rate 1e-4. Reload each endpoint and match the state digest.
- **L2.** Rebuild each L1 CE endpoint, check the digest and restart AdamW at 1e-5. Batch four. CE and pure REAL share fresh target paths. D-REAL draws from the current draft.
- **L3.** Repeat L2's path comparison with a 135M draft against a 360M target. Train only the 576 final RMSNorm scales. Batch two, learning rate 0.001, zero weight decay.
- **L4.** Remove layers 24 and 25 (zero-based) from the 135M draft. Train the last remaining layer and final norm against the original 135M draft on fixed 360M target paths. Batch four, learning rate 1e-5. Both KL comparisons (L1 and L4) weight positions by `exp(-offset/2)`; only the corrected arm applies the 0.01 label margin.

All arms used FP32, eager CPU execution, gradient clipping at 1, and AdamW weight decay 0.01 unless specified. Python 3.12.8, Torch 2.11.0, Transformers 5.8.1. L1 used Draftfit `1d74848`. L2 used the D-REAL sampler at `6537892`; [18 controls](https://github.com/JayYun98/Draftfit/pull/21#issuecomment-7644077675) matched the later implementation at `4ea12f1`, used for L3 and L4. The comparison harness called the loss components directly. [Trainer restart](https://github.com/JayYun98/Draftfit/pull/21#issuecomment-7644076316) was checked separately.

## Recompute the summaries

The [seed-level CSV](causal-losses-20261212.csv) contains the 36 trained endpoints and nine initial states. `warm` means the starting state in that comparison. `estimated_per_block` is the target-path estimate in L1 and the conditional draft-path mean elsewhere. Empty cells mean unmeasured. `first_overlap` is the full-vocabulary overlap at the first proposal. State digests are for equality checks, not downloadable weights.

From the repository root:

```sh
python - <<'PY'
import csv
from collections import defaultdict
from statistics import mean

groups = defaultdict(list)
with open("docs/research/results/causal-losses-20261212.csv") as f:
    for row in csv.DictReader(f):
        groups[row["experiment"], row["arm"]].append(row)
for key, rows in sorted(groups.items()):
    assert [int(r["seed"]) for r in rows] == [17, 29, 43]
    counts = [int(r["accepted"]) for r in rows if r["accepted"]]
    print(*key, counts, sum(counts) if counts else "-",
          *(round(mean(float(r[k]) for r in rows), 5)
            for k in ("estimated_per_block", "natural_nll")))
PY
```
