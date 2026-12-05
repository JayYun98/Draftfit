# SpecSearch: replaying static policy choices on MI300X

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
Run this offline example with Python 3:

```sh
python3 - <<'PY'
from statistics import mean

# cap B | Table III: AR pair, default SD pair | Table XIV: k=3,7,15 pairs | Table XVI: IDW, Jev
# Each pair is fp16 then fp8 KV. Rates are integers in units of 0.01 thousand tokens/s.
# Action indices 0..7 address the AR, k=3, k=7, k=15 pairs in that order.
rows = """
256 8 188 190 426 455 349 375 432 463 426 455 5 6
256 32 515 575 718 814 815 890 835 912 718 814 5 3
256 64 821 934 845 893 1069 1130 1009 1128 845 893 5 3
256 128 1198 1391 938 1013 1315 1421 1235 1253 938 1013 3 3
1024 8 181 186 358 418 294 347 368 431 358 418 5 6
1024 32 392 484 609 689 701 815 703 813 609 689 5 3
1024 64 585 716 721 853 846 965 855 989 721 853 5 3
1024 128 832 1076 814 1013 954 1192 936 1075 814 1013 3 3
2048 8 175 181 342 403 264 319 338 401 342 403 5 7
2048 32 314 393 550 647 580 670 639 679 550 647 5 5
2048 64 462 573 639 748 688 820 686 776 639 748 5 3
2048 128 605 879 690 891 762 904 771 858 690 891 3 3
""".strip().splitlines()
cells = [list(map(int, row.split())) for row in rows]
keys = {(r[0], r[1]) for r in cells}
assert len(cells) == len(keys) == 12
assert keys == {(cap, b) for cap in (256, 1024, 2048) for b in (8, 32, 64, 128)}

def matches(reverse):
    return sum(x == y for r in cells for x, y in
               zip(r[4:6][::-1] if reverse else r[4:6], r[10:12]))

assert (matches(False), matches(True)) == (24, 0)
for name in ("IDW", "Jev", "best KV at k=15"):
    ratios = []
    for row in cells:
        rates = row[2:4] + row[6:12]
        chosen = {"IDW": rates[row[12]], "Jev": rates[row[13]],
                  "best KV at k=15": max(rates[-2:])}[name]
        ratios.append(chosen / max(rates))
    print(name, ratios.count(1), f"{100 * mean(ratios):.2f}%")
PY
```

| Choice | Rows at the printed maximum (of 12) | Mean fraction of static ceiling |
| --- | ---: | ---: |
| IDW | 8 | 99.48% |
| Jev | 8 | 97.52% |
| Best KV at k=15 | 1 | 89.64% |

At cap 1,024 and concurrency 8, Jev chooses k=15 with fp16 KV (3.58 thousand tokens/s).
IDW chooses k=7 with fp8 KV (4.31), the highest static mean. Counting wins hides the size of this miss.

## What the replay cannot recover

[Table IX](https://arxiv.org/html/2611.22296v1#S6.T9) reports a 1.80% MI300X gap.
Our mean per-workload gap is 2.48%; pooling rates first gives 1.54%.
Even allowing each printed rate to move by 0.005 thousand tokens/s gives a conservative 2.42–2.62% range for the equal-weight gap.
For each row, bound the ratio with the selected rate rounded down and the maximum rounded up, then reverse the directions and cap at one.
This is a rounding bound, not a confidence interval. The calculation does not recover the authors' aggregation.
To resolve the difference, obtain unrounded per-seed rates, the exact evaluation choices and the aggregation rule.

As of December 5, 2026, arXiv lists v1. The [first author's publication page](https://selinyldrm.github.io/publication/specsearch)
links the paper. We could not verify an author code revision, software license, selector weights or raw seed logs.
The article's [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/) covers the paper; no author software is included here.

This replay uses calibration summaries from one GPU and one memory budget.
It does not fit or run either selector, test memory feasibility, measure variability, or establish performance on another workload or device.
GPU execution, token parity, dynamic scheduling and serving speed remain untested in Draftfit.
