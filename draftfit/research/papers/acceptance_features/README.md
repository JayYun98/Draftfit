# Acceptance features for one answer

Compare a drafter with the emitted answer, including tokens where sampling
did not select the target's most likely token. This is an independent CPU
implementation of [Vaddhiparthy et al., sections 4.1–4.2](https://arxiv.org/html/2612.35041v1#S4).
It uses no external code or weights from the paper.

```sh
python -m draftfit.research -c examples/configs/research/acceptance-features.yaml --plan
python -m draftfit.research -c examples/configs/research/acceptance-features.yaml
```

Supply aligned target and draft probability vectors for each output position
under the same prefix and vocabulary. Each row must sum to one within a
relative tolerance of 1e-8; small residuals are normalized before scoring.
The emitted token must have positive target probability. Mark special tokens
with `special: true` to validate but omit them from aggregation.

For each remaining token y, the recipe measures:

- Realized ratio: target mass at y divided by draft mass at y, capped at
  one. Zero draft mass gives one.
- Expected acceptance: sum of the smaller mass at each vocabulary index.
- Greedy agreement: whether the draft's most likely token equals y. The
  lowest index wins ties.

The output `result.json` includes the mean, minimum, linearly interpolated
10th percentile and fraction strictly below 0.5 for each signal. The paper's
three core features in the example are greedy agreement mean 2/3, agreement
p10 0.2 and expected acceptance below half 1/3 across three scored tokens.

The inputs are synthetic. These features do not establish whether an answer
is correct. There is no cross-tokenizer alignment, detector training, live
verification, GPU inference or speed measurement.
