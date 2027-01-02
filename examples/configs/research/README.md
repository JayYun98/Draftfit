# Research recipes

These recipes run experimental references and diagnostics.
They do not select a production training or serving backend.
Use the [research guide](../../../docs/research/README.md) for results and limits.

| Recipe | Required input |
| --- | --- |
| [SoloSpec greedy](solospec.yaml) | A local dense Qwen3 model and tokenizer; train and reload a native adapter on CPU. |
| [Answer acceptance features](acceptance-features.yaml) | Aggregate draft and target scores for one aligned answer. |
| [PA-Tree](pa-tree.yaml) | Compare sparse cumulative distributions and score candidates for one shared draw. |
| [QuotaAccept](quota-accept.yaml) | Verify a target distribution across repeated independent draft draws. |
| [SSP prefill routing](ssp-prefill.yaml) | Replay a verification band with K/V traces and causal attention weights. |
| [CalTree](caltree.yaml) | Compare frequency and conditional scores on one candidate tree and target trace. |
| [Padding allocation](padding-allocation.yaml) | Conditional acceptance estimates and a fixed row budget. |
| [NgramRL](ngramrl.yaml) | A local target model and repeated token prompts |
| [SpecMem](specmem.yaml) | A local target model, user IDs, and query embeddings |
| [ValuSpec + CAST](valuspec-cast.yaml) | A compatible target, DFlash draft, and calibration data |
| [RIFT](rift.yaml) | Independent compatible target and AR draft models |
| [ARR](arr.yaml) | A local target model and stationary revision prompts |
| [TreeWY](treewy.yaml) | The included numerical fixture |
| [MoE expert placement](expert-placement.yaml) | Select layers on profile prompts and compare distinct expert counts on separate prompts. |
| [MoE expert footprint](expert-footprint.yaml) | Layer routes and cost coefficients at one operating point. |
| [MoE-SpAc](moe-spac.yaml) | The included policy trace |
| [TableTune](tabletune.yaml) | Included synthetic cost and acceptance profiles |
| [Draft calibration](draft-calibration.yaml) | Two local causal models with matching token IDs and separate calibration and evaluation requests |
| [D-REAL training](dreal-train.yaml) | Two local causal language models with matching token IDs and unpadded anchors. [Resume a run](../../../draftfit/research/papers/dreal/README.md#train-and-resume-on-cpu). |
| [D3D corrected KL](d3d-corrected-kl.yaml) | Included teacher, student and label fixture |
| [DICE token ranking](dice-ranking.yaml) | Full draft logits and a fixed Gumbel vector for one output position |
| [DForkTree scoring](dforktree-scoring.yaml) | Included candidate probabilities and branch evidence |
| [MFD prefix tree](mfd-prefix-tree.yaml) | Included mode probabilities and token budget |
| [REAL loss](real-loss.yaml) | Included proposal logits and target-sampled token IDs |
| [Query layouts](query-layout.yaml) | The included attention fixture |
| [Session lookup](session-lookup.yaml) | One inline list of token IDs; see the lookup rules in the [paper](https://arxiv.org/abs/2611.19455v1) |

Run commands from the repository root.
Model recipes contain paths that you must replace.
Research recipes use their own schema.
Do not pass them to `draftfit train`.

```sh
python -m draftfit.research -c examples/configs/research/treewy.yaml --plan
python -m draftfit.research -c examples/configs/research/treewy.yaml
```

Use a new output directory for each run.
