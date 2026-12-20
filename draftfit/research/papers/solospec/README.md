# SoloSpec greedy self-drafting

This CPU research recipe adds rank-r residuals to the output attention projections
of the last N layers of a local dense Qwen3 checkpoint with full attention in every layer. Sliding attention is unsupported. A frozen causal prefill
supplies the first token and prefix cache. With the adapter on, the model reads
that token and mask slots with bidirectional attention and proposes the remaining
tokens in parallel. With the adapter off, it verifies the block causally.
At the first disagreement it emits the target token and discards the remaining
proposals. Each new block rebuilds its prefix. EOS is not returned as text.

Use a local Transformers Qwen3 checkpoint with its matching tokenizer:

```sh
python -m draftfit.research -c examples/configs/research/solospec.yaml --plan
python -m draftfit.research -c examples/configs/research/solospec.yaml model_path=./models/Qwen3-0.6B
python -m draftfit.research -c examples/configs/research/solospec.yaml model_path=./models/Qwen3-0.6B steps=0 adapter_path=outputs/research-solospec/adapter.pt output_dir=outputs/solospec-reload
```

The experiment cycles through training prompts, fitting one draft block per update.
The expected-length term sums prefix products of draft/teacher distribution overlaps.
A decaying cross-entropy term uses the frozen teacher's greedy tokens. Both include
reachable positions through the first disagreement. Each evaluation prompt is
decoded greedily by the base and by the verified drafter. Different token IDs fail the run.

The adapter file contains only residual weights. Reload with the same base,
tokenizer, rank and layer selection. It is not a PEFT export or an optimizer
checkpoint. ModelOpt, LiteTree, prediction carry, sampling, persistent serving
caches and GPU kernels are outside this implementation. Block counts do not
measure latency.

Source: NVIDIA's [SoloSpec report](https://nvlabs.github.io/SoloSpec/downloads/SoloSpec.pdf)
and [MIT reference code](https://github.com/NVlabs/SoloSpec/tree/da016f3991ee90392d6876de5abee8eaa7bd7219).
Draftfit implements this reduced method independently, without importing the author package.

## Qwen3-0.6B CPU run

On [revision c1899de2](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca),
the shipped four training prompts were each reused 25 times. Python 3.12.8,
Torch 2.11.0 and Transformers 5.8.1 on macOS used one seed (317), rank 8, four
output projections (98,304 trainable parameters), block width 4 and AdamW at 0.001.

| Four distinct evaluation prompts × eight output tokens | Before | After 100 updates |
| --- | ---: | ---: |
| Output tokens matching greedy target | 32 / 32 | 32 / 32 |
| Visible accepted draft tokens (excluding target anchors and corrections) | 0 | 2 |
| Visible target corrections | 16 | 14 |
| Verification blocks | 16 | 16 |

A fresh CLI process loaded the saved adapter with zero training steps and reproduced
all final token IDs and counts. The first and last training losses were 6.859 and
1.109 on different prompts. Verification work did not decrease on this small fixture.
These counts are not comparable to runtimes or block counts from NVIDIA's carry decoder.
