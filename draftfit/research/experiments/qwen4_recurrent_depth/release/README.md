---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: adapter
pipeline_tag: text-generation
tags:
- mlx
- qwen4
- recurrent-depth
- experimental
---

# Looped-Qwen4-35B-A3B-MLX

This is an experimental **untrained, two-pass text loop** for Qwen4-35B-A3B on Apple silicon. Layers 12 through 27 (zero-based) run twice using shared weights and independent attention and recurrent caches. The other layers run once. The only nonzero contribution at initialization is the carry at the start of the second pass. No fine-tuning was performed on the released adapter.

The repository contains a 22 MiB recurrence overlay and its Python runner. The runner fetches a pinned MLX text checkpoint separately. This is a custom overlay with a loop runtime; load it with `run.py` below. It does not implement vision, audio, native MTP, or serving on other runtimes.

## Run on Apple silicon

Use Python 3.12 and Git. The 4-bit base was verified on an M5 Pro with 64 GiB of unified memory. Checkpoint sizes below give download and cache sizes; generation needs additional memory for caches and activations.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'huggingface-hub==1.33.0'
hf download jayyun98/Looped-Qwen4-35B-A3B-MLX --local-dir Looped-Qwen4-35B-A3B-MLX
cd Looped-Qwen4-35B-A3B-MLX
python -m pip install -r requirements.txt
python run.py 'What is 17 × 24? Give the final number.' --quant 4 --reasoning-effort off
```

The default is `--passes 2`; use `--passes 1` for the stock path on the same base. The runner uses greedy decoding. The Hugging Face cache retains the base shards for later runs. If disk space is limited, pass `--low-disk ./staging` to stage and remove shards while loading; this still requires enough unified memory for the base and downloads the shards again on the next launch.

## Quantization

All three choices use the same FP32 overlay. The bit setting selects the underlying MLX checkpoint. Model geometry, tokenizer, and indexed tensor names match across these pinned checkpoints.

Each standalone bundle contains its base and runs without downloading another checkpoint. Use [MLX-3bit](https://huggingface.co/jayyun98/Looped-Qwen4-35B-A3B-MLX-3bit) for the smallest download, [MLX-4bit](https://huggingface.co/jayyun98/Looped-Qwen4-35B-A3B-MLX-4bit) for the setting tested in the paired benchmark, or [MLX-6bit](https://huggingface.co/jayyun98/Looped-Qwen4-35B-A3B-MLX-6bit) for the higher precision base. The shared overlay also offers temporary shard staging for low disk space.

| Option | Pinned MLX text base | Base shard size | Validation |
| --- | --- | ---: | --- |
| `--quant 3` | [3-bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-3bit-text/tree/4516e87f30a760cf71d80a71b3f36fbdd866242a) | 24.32 GB | Full model runtime preview. One prefill split exceeded the logit tolerance. |
| `--quant 4` | [4-bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text/tree/a273992c21ffb7ce7fdfd67c360a6497d5bb364f) | 31.26 GB | Full model evaluated on Apple silicon |
| `--quant 6` | [6-bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-6bit-text/tree/fecea25b27ab18ee40217e20f1e5277ec10cf472) | 45.14 GB | Full model generation, cache checks, and offline bundle run passed. |

Both the 3-bit and 6-bit runs matched the greedy next token in all six prefill split checks. The largest mean absolute logit errors were 0.442 and 0.335 respectively. The 3-bit preview matched a separate forward implementation on the same split for the prompt above the 0.35 tolerance. The 3-bit and 6-bit runs were functional checks on short prompts.

This release is specific to MLX. vLLM and SGLang can serve stock Qwen4, but they need their own implementation of the second pass, entry carry, and independent cache slots to run this overlay. Changing the weight format alone does not provide those semantics.

## Small 4-bit pilot

Paired, single-run evaluation on 16 held-out prompts per task. The elapsed times include prefill and generation.

| Setting | MBPP correct | Mean MBPP time | GSM8K correct | Mean GSM8K time |
| --- | ---: | ---: | ---: | ---: |
| Stock, one pass | 12/16 | 2.63 s | 13/16 | 7.66 s |
| Untrained, two passes | 12/16 | 5.60 s | 14/16 | 14.31 s |

The loop solved one additional math item on this subset and was slower on both tasks. The sample does not establish a general accuracy improvement.

## Provenance and license

- Base: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0); MLX conversions by `mlx-community`.
- Runtime: [Apple MLX LM Qwen4 implementation](https://github.com/ml-explore/mlx-lm/pull/2140). Loop design adapted from the approach in [LoopedQwen Next](https://github.com/jasontitus/loopedqwen-next).
- Overlay: `adapter.safetensors`, SHA-256 `81d4efc1ccb19b3ae0a81e90e5505fb15d9c0daec1ee3c028dd3942cf7354b42`. Apache 2.0 for the overlay and MIT for the accompanying runner code (see `LICENSE-code`).
