# CalTree: compare two allocations on a fixed tree

This CPU recipe isolates best-first allocation (Lemma 1) and the frequency
control in [Wang et al., arXiv:2612.31111v1](https://arxiv.org/html/2612.31111v1).
It is an independent implementation. It uses no author code or weights.

```sh
python -m draftfit.research -c examples/configs/research/caltree.yaml --plan
python -m draftfit.research -c examples/configs/research/caltree.yaml
```

Supply a merged tree in parent-before-child order. Root 0 is implicit.
Edge rows numbered from 1 identify child nodes. Each parent can propose a
token ID only once. Supply two scores in [0, 1] for each edge: the largest
frequency ratio across sources and a separate estimate of acceptance given
that the parent was accepted. These are individual scores, not normalized
sibling distributions. The recipe does not fit or validate a calibrator.

Each run ranks paths by the product of their edge scores, breaking ties by
shallower depth then row number. It takes up to `budget` non-root nodes,
including zero scores if needed. For each rule, `result.json` lists selected
node IDs in expansion order and the length of the longest initial segment of
`target_tokens` that follows selected edges from the root. The supplied greedy
trace is used only after selection.

In the example, the second root candidate beats the deeper path by frequency
(0.4 vs 0.3), but loses by conditional score (0.25 vs 0.6). Nodes [1, 2]
match one token and [1, 3] match two. Changing the trace to [20, 30] favors
frequency instead. This synthetic replay does not measure model acceptance
or throughput. No retrieval, CalTree-LR fitting or serving is included.
