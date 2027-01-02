# Choose MoE layers for expert offload

Compare three choices at the same whole-layer budget: the layers with the
smallest expert unions on profile prompts, the first layers and the last
layers. This CPU recipe counts distinct routed experts. It does not move
weights, measure latency or change model routing.

```sh
python -m draftfit.research -c examples/configs/research/expert-placement.yaml --plan
python -m draftfit.research -c examples/configs/research/expert-placement.yaml
python -m draftfit.research -c examples/configs/research/expert-placement.yaml offload_layers=0 output_dir=outputs/placement-control
```

Record one verification pass per row, including routes for rejected tokens.
Use disjoint prompt IDs for profiling and evaluation. Multiple passes per
prompt are allowed. Each pass has equal weight. The layer tensor is indexed
by routed layer, then token, then zero-based expert ID. Keep layer order,
expert count, top-k, token count and deployment fixed. Use equal-size
expert banks. The budget counts routed layers, not individual experts.

For each layer, count each expert once per pass. Rank layers by increasing
mean count on profile passes, breaking ties by lower layer index.
Read the choices and evaluation costs in `result.json`. The cost sums
distinct counts over offloaded layers and averages across evaluation passes.
With no offloaded layers, that sum is zero and the per-layer mean is null.
In the example, layer 1 costs 3 versus 7 for layer 0 and 5 for layer 2.

## Small CPU control

Run `python -m draftfit.research.papers.expert_placement.probe` locally.
The probe initializes a four-layer Qwen3 MoE with eight experts per layer
and top-k two. It trains on 32 synthetic sequences for 100 AdamW steps
and checks selected expert IDs against router logits. Two groups of 16
other sequences exchange profile and evaluation roles. Each sequence
contains four consecutive token IDs modulo 64. This is a routing workload,
not speculative generation.

Mean expert counts per pass across two offloaded layers on macOS CPU,
Python 3.12.8, Torch 2.11.0, Transformers 5.8.1, seed 47734:

| State | Split | Selected layers | Profile choice | First two | Last two |
| --- | --- | --- | ---: | ---: | ---: |
| Initial | Forward | 2, 1 | 9.7500 | 9.6875 | 9.4375 |
| Initial | Swapped | 3, 1 | 9.6250 | 10.0000 | 9.3750 |
| Step 100 | Forward | 2, 1 | 9.5000 | 9.9375 | 10.1250 |
| Step 100 | Swapped | 1, 2 | 10.0000 | 10.5625 | 10.3125 |

The profile choice lost to the last two layers before training. It beat
both controls after training. Counts can vary across runtimes. They do not
establish transfer volume, output quality or serving speed.

## Source

Independent implementation of the placement rule in [Li et al., section 5.2
and Table S30](https://arxiv.org/html/2612.47734v1).
The [author repository](https://github.com/lihy715/how-much-speedup-sd-moe/tree/9d8b7e65f2ee3f0302b9a9c9932537710e1dc037)
has an MIT license but no implementation at that revision. No third-party
code, weights or traces are bundled.
