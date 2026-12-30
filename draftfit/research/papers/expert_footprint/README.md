# Replay draft tree choices on MoE routing traces

Use this CPU recipe to ask whether activating more experts would change the
preferred tree shape at one operating point. It independently implements
equations 3, 5 and 7–8 of [Jafari Kaleibar et al.](https://arxiv.org/html/2612.32635v1#S3)
on a supplied grid. No author code, model weights or measured timings are included.

```sh
python -m draftfit.research -c examples/configs/research/expert-footprint.yaml --plan
python -m draftfit.research -c examples/configs/research/expert-footprint.yaml
```

Supply one recorded verification batch and mean accepted length per distinct
(depth, width) pair. Each batch is indexed by MoE layer, then routed token,
then zero-based expert ID. Use the same layers, expert count and top-k throughout,
with no dropped tokens or capacity padding. The number of tokens may vary by
shape. Count each expert once per layer across all tokens in the batch. Average
these counts across layers to get E.

The shape-only cost is `base_ms + depth_ms * depth + width_ms * width`.
The full cost adds `expert_ms * E`. The supplied expert coefficient already
includes the layer factor. Use nonnegative coefficients and a positive base.
For each model, select the largest mean accepted length divided by cost,
breaking ties by input order. The control sets the expert coefficient to zero
without refitting the other coefficients.

In the synthetic recipe, widths 1 and 2 have mean footprints 2 and 5.
The shape-only costs (2 and 2.5 ms) favor width 2. Including expert costs
(4 and 7.5 ms) favors width 1. See `result.json` for the counts and both choices.

This is retrospective analysis. It uses routes observed after verification.
It does not fit costs, predict future routes, implement online greedy search
or measure serving throughput.
