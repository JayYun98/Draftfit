# DICE token ranking

Which draft tokens would receive the highest scores if the next position's sampling noise were already known?
Run the [example](../../../../examples/configs/research/dice-ranking.yaml) with
`python -m draftfit.research -c examples/configs/research/dice-ranking.yaml`.
Token 0 has the highest draft logit, but the supplied draw puts token 1 first.
To compare without noise, run the same command again with
`temperature=0 output_dir=outputs/research/dice-ranking-no-noise`.

Supply raw draft logits and one vector of standard Gumbel draws in the same full
vocabulary order. Use the same vector for prefixes predicting the same absolute
output position of a request. This CPU recipe takes the draw as data; it does
not generate or verify a sampler's random stream. Set the logit scale
`alpha` and uncertainty scale `sigma` explicitly; the example values are not
fitted parameters. The result contains probabilities in vocabulary order and
the top token IDs, with lower IDs first on exact ties.

This is an independent implementation of Eq. 3 in
[Zeng and Zanette, arXiv:2611.27891v2](https://arxiv.org/html/2611.27891v2#S3.E3).
No author code or weights were used. Scores estimate the target choice; they
are not target probabilities measured from a model. The recipe does not build
a tree, verify tokens, implement prefetching or measure serving performance.

## Same-draw check

On 2026-12-12 we compared SmolLM2-135M draft logits with a 360M target
on the next token after 16 tokens. Use the [CPA prefix order](../cpa/controls.py)
and the published 128 validation rows, followed by the first 512 test rows.
Use FP32 eager CPU logits, converted to binary64, α = σ = 1, T = 0.8.
For each row draw two vectors of 49,152 standard Gumbels as minus log of
unit exponentials with a single PyTorch CPU generator seeded at 23835.
The target uses the first vector. Compare the draft with that vector, the
second vector and no noise. Count matches to the noisy target token.

| Prefixes | Same draw | Independent draw | No noise | Same draw top eight | No noise top eight |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 validation | 88 | 44 | 57 | 126 | 103 |
| 512 test | 330 | 143 | 209 | 483 | 383 |

On validation, all eight ranked IDs per row matched the direct tensor formula;
the maximum absolute probability error was below 1.5e-14. The larger panel
used the tensor formula alone. This measures first-token coupling under a
known draw. An engine must still preserve the same draw across branches.
