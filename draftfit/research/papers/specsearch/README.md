# SpecSearch: replay static policies and train a compact selector on MI300X data

On the 12 published MI300X workloads, two selectors pick the fastest static policy eight times each.
Their misses differ: the inverse-distance weighting (IDW) selector retains 99.48% of the static ceiling on average;
the source-tuned Jev selector retains 97.52%. These are calculations on the authors' rounded means, not new GPU measurements.

[SpecSearch, by Selin Yildirim, Ali Zeyrek and Deming Chen](https://arxiv.org/abs/2611.22296v1),
selects autoregressive decoding (AR) or speculative decoding (SD), draft length and key/value (KV) cache precision for a device and workload.
The paper separates static startup choices from dynamic draft length based on the scheduled batch.
[TableTune](../tabletune/README.md) chooses draft length from cost and acceptance profiles.
[Redline](../redline/README.md) screens configurations using paired correctness and cost.
Neither supplies the per-policy measurements for this comparison.

## Replay the comparison

Use the 15.7 GiB MI300X results at output caps 256, 1,024 and 2,048 and concurrency 8, 32, 64 and 128.
Join the AR columns from [Table III](https://arxiv.org/html/2611.22296v1#S5.T3)
to the six static SD columns from [Table XIV](https://arxiv.org/html/2611.22296v1#A1.T14).
Use the saved choices in [Table XVI](https://arxiv.org/html/2611.22296v1#A2.T16); exclude dynamic mappings.
For each workload, divide the selected policy's throughput by the highest of the eight static means.
Weight each workload equally. The fixed-length comparator uses the better measured KV precision at k=15 in each row.

Before scoring, require all 24 default SD values in Table III to match the k=15 values in Table XIV.
As a negative control, reverse Table III's two default KV columns: the same check must reject the join.
The [transcribed inputs](measurements.py) include all 24 overlapping cells. The [tests](../../tests/test_specsearch.py) check the reversed join, the loss gradient and held-out data isolation.

From the project root, run the [CPU experiment](method.py):

```sh
python -m draftfit.research.papers.specsearch.method
```

The command needs PyTorch and no downloads. It prints the following replay, then trains seven small models in memory. Action indices 0–7 refer to AR, k=3, k=7 and k=15 in that order, each with fp16 KV first and fp8 second.

| Choice | Rows at the printed maximum (of 12) | Mean fraction of static ceiling |
| --- | ---: | ---: |
| IDW | 8 | 99.48% |
| Jev | 8 | 97.52% |
| Best KV at k=15 | 1 | 89.64% |

At cap 1,024 and concurrency 8, Jev chooses k=15 with fp16 KV (3.58 thousand tokens/s).
IDW chooses k=7 with fp8 KV (4.31), the highest static mean. Counting wins hides the size of this miss.

## Train the compact selector on one device

[Appendix B](https://arxiv.org/html/2611.22296v1#A2) describes a compact numerical model.
We have a complete eight-action table only for MI300X. To test generalization within that table, train without one output cap at a time (three folds) or without one concurrency level at a time (four folds). Each row receives one held-out prediction per split scheme. Fit a fresh fixed-action baseline on the same training rows by maximizing the mean fraction of the static ceiling. Ties favor the first action.

| Held-out group | Compact: best rows / mean fraction | Fixed: best rows / mean fraction |
| --- | ---: | ---: |
| Output cap | 5 of 12 / 98.04% | 5 of 12 / 97.25% |
| Concurrency | 7 of 12 / 96.81% | 3 of 12 / 92.35% |

The compact selector retained more throughput on average in both splits. It still chose poorly on some rows: held out at concurrency 128 and cap 1,024, it chose k=15 with fp8 KV (10.13) instead of k=3 with fp8 KV (11.92).
These splits reuse one set of rounded measurements. They do not test the paper's transfer across GPUs or permit a direct comparison with the saved zero-shot selectors.

The ranker uses separate width-32 GELU encoders and a shared width-32 GELU scoring head. Our encoding scales log₂ concurrency and log₂ cap to [0,1] using the published grid, and represents an action by the SD flag, k/15 and the fp8 flag. We minimize the mean squared difference of centered log rates plus 0.1 times soft-target cross entropy (temperature 0.1 on both distributions). We use full batches, AdamW with learning rate 0.003 and weight decay 0.01, 900 updates per fold, seed 0, no residual correction. The encoding, layer layout, batching and splits are local choices. Results above used PyTorch 2.11.0 on macOS CPU.

## What the replay cannot recover

[Table IX](https://arxiv.org/html/2611.22296v1#S6.T9) reports a 1.80% MI300X gap.
Our mean per-workload gap is 2.48%; pooling rates first gives 1.54%.
Even allowing each printed rate to move by 0.005 thousand tokens/s gives a conservative 2.42–2.62% range for the equal-weight gap.
For each row, bound the ratio with the selected rate rounded down and the maximum rounded up, then reverse the directions and cap at one.
This is a rounding bound, not a confidence interval. The calculation does not recover the authors' aggregation.
To resolve the difference, obtain unrounded per-seed rates, the exact evaluation choices and the aggregation rule.

As of December 12, 2026, arXiv lists v1. The [first author's publication page](https://selinyldrm.github.io/publication/specsearch)
links the paper. We could not verify an author code revision, software license, selector weights or raw seed logs.
The article's [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/) covers the paper; no author software is included here.

This replay uses calibration summaries from one GPU and one memory budget.
It does not train Jev, run IDW, test memory feasibility, measure seed variability or establish performance on another device.
GPU execution, token parity, dynamic scheduling and serving speed remain untested in Draftfit.
