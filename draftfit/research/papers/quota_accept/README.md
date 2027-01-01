# Audit QuotaAccept at one node

Compare the probability of accepting a draft against the overlap for a single
draw. Each proposal is an independent draw from the same histogram, with
replacement. The policy reserves target mass for later positions.

```sh
python -m draftfit.research -c examples/configs/research/quota-accept.yaml --plan
python -m draftfit.research -c examples/configs/research/quota-accept.yaml
python -m draftfit.research -c examples/configs/research/quota-accept.yaml draws=1 output_dir=outputs/quota-single
```

Supply aligned target and draft counts for 1–64 tokens and 1–8 draws.
Each count is an integer from 0 through 2147483647. Each histogram needs
positive total mass. This small CPU audit integrates over possible draws;
it does not sample a model or time a serving system.

Read `outputs/quota-accept/result.json`. Each row of
`accept_given_token_by_draw` gives acceptance probabilities conditional on
reaching that position and drawing the indexed token. Impossible proposals
have rate zero. The example accepts with probability 0.9375 versus 0.75
for one draw. If both draws fail, the fallback always emits token 1.
Both runs recover [0.5, 0.5]. When fallback is unreachable, its reported
distribution defaults to the target.

## Source and checks

Independent implementation of [Chen et al., QuotaAccept v1](https://arxiv.org/html/2612.31275v1),
Algorithm 1 and Appendix F.1. The [linked repository](https://github.com/Czzzk/QuotaAccept)
returned HTTP 404 during review. No source revision or license could be
verified. No author code or assets are included.

The audit uses rational arithmetic and checks the reconstructed distribution
before rounding results to JSON numbers. It keeps the feasible upper endpoint
after 40 bisections (acceptance shortfall at most 2⁻⁴⁰), correcting fallback
with equation 18. Tests independently enumerate ordered proposals, including
duplicates and disjoint supports. These checks do not cover dependent
proposals, tree verification or end-to-end performance.
