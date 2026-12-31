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

**Run Looped Qwen4 on Apple silicon with a fixed output budget.** [Short Budget](#run-short-budget-on-apple-silicon) uses Jason Titus's released three-pass adapter and leaves room for a boxed math answer or Python solution. [Cold T=2](#run-the-original-cold-t2-overlay) is a separate, untrained two-pass overlay.

## Head-to-head at the same output limits

Each scored row uses the same pinned Qwen4 MLX 4-bit base, Apple M5 Pro, prompts, greedy decoding, and graders. Each task uses 24 problems kept separate from development. A solve requires a correct answer, a closed thinking block, and natural termination within the cap.

| Looped Qwen4 release or profile | Checkpoint and decode | MATH-500 (640 tokens) | LiveCodeBench v6 (1,280 tokens) |
| --- | --- | ---: | ---: |
| **This release · Short Budget** | Titus T=3 with math or code answer reserve | **19/24** | **4/24** |
| [Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) · T=3 | Titus T=3, plain greedy decode | 17/24 | 3/24 |
| Titus T=3 + LoopCD | Same T=3 checkpoint, with LoopCD at 0.15 | 18/24 | 2/24 |
| Titus T=2 | Published default two-pass adapter | **19/24** | 3/24 |
| This release · Cold T=2 | Untrained two-pass overlay | **19/24** | 3/24 |
| [Looped-Qwen4-35B-A3B-Stage2](https://huggingface.co/jayasuryajsk/Looped-Qwen4-35B-A3B-Stage2) | Separate Stage 2 checkpoint and author evaluation | Not measured here | Not measured here |
| [Strata Qwen4 loop](https://github.com/Niko1221/Strata/releases/tag/v0.2.28) | Separate engine and optional loop | Not measured here | Not measured here |

**Short Budget leads on short code outputs: 4/24 versus 3/24 for the next best setting.** On math it ties Cold T=2 and Titus T=2 at 19/24. For numeric math alone, Cold T=2 reaches the same score with one fewer pass. These are small cohorts. [Benchmark methods and per-case results](BENCHMARKS.md) include the independent rerun and the exact score definition. [Titus's FP8 evaluation on H100](https://github.com/jasontitus/loopedqwen/blob/33bc0dacf2509f761767db10661c7701b78a5907/runs/qwen4_35b_v41/SCORECARD_QWEN4_35B.md) used a separate harness and up to 28,672 output tokens.

## Run Short Budget on Apple silicon

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git on an Apple silicon Mac. The measured run used an M5 Pro with 64 GiB of unified memory. Peak MLX allocation was 33.39 GB in the coding comparison. Use `run_short_budget.py` to apply the loop.

```sh
uvx --from 'huggingface-hub==1.33.0' hf download jayyun98/Looped-Qwen4-35B-A3B-MLX --local-dir Looped-Qwen4-35B-A3B-MLX
cd Looped-Qwen4-35B-A3B-MLX
uv run --no-project --python 3.12 --with-requirements requirements.txt python run_short_budget.py --profile math 'What is 17 × 24? Put the final number in \boxed{...}.'
```

For code, replace `--profile math` with `--profile code` and ask for a complete fenced Python 3 solution.

<details>
<summary>Use Python 3.12 and pip instead</summary>

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'huggingface-hub==1.33.0'
hf download jayyun98/Looped-Qwen4-35B-A3B-MLX --local-dir Looped-Qwen4-35B-A3B-MLX
cd Looped-Qwen4-35B-A3B-MLX
python -m pip install -r requirements.txt
python run_short_budget.py --profile math 'What is 17 × 24? Put the final number in \boxed{...}.'
python run_short_budget.py --profile code 'Return a complete fenced Python 3 solution that reads two integers and prints their sum.'
```

</details>

The runner fetches the 31.26 GB pinned MLX 4-bit base and the 24.5 MB published Titus T=3 sidecar. If you have the [standalone MLX-4bit bundle](https://huggingface.co/jayyun98/Looped-Qwen4-35B-A3B-MLX-4bit), add `--bundle /path/to/Looped-Qwen4-35B-A3B-MLX-4bit` to reuse its base files. Only the 4-bit base is supported by these profiles. Use `HF_HUB_OFFLINE=1` after the required files are cached.

Math leaves 128 tokens for its answer. Code leaves 384. If thought is still open at the cutoff, the runner closes it and starts a boxed answer or a fenced Python block. Earlier output stays the same. Run any scored control via `--policy titus-t3`, `titus-t3-cd`, `titus-t2`, or `cold-t2`. Use `--json` to inspect token IDs and stop status.

## Run the original Cold T=2 overlay

```sh
uv run --no-project --python 3.12 --with-requirements requirements.txt python run.py 'What is 17 × 24? Give the final number.' --quant 4 --reasoning-effort off
```

If you installed with pip, run the same command starting at `python run.py` from the activated environment.

The 22 MiB untrained overlay runs layers 12 through 27 twice with shared weights and independent caches. Only the carry at the start of the second pass is nonzero at initialization. This overlay is independent of Short Budget.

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

Use the runners above to apply the overlays. A stock `mlx_lm.load` call does not install the loop. Short Budget is tested on Apple silicon with MLX. vLLM and SGLang need a separate runtime implementation of the shared layers, entry carry, and independent cache slots.

## Original 4-bit Cold T=2 pilot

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
- Short Budget downloads [Jason Titus's published T=3 sidecar](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/tree/7b08957d6bf36562a825e3c248285c37f6c361b6/mlx/default_t3). The Titus T=2 control downloads the separate [published T=2 sidecar](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/tree/7b08957d6bf36562a825e3c248285c37f6c361b6/mlx/default_t2). The [vendored MLX helper](https://github.com/jasontitus/loopedqwen-next/blob/8288d80a2ae6c81ce73a7fc45cfa6f6723b5f2fe/src/looped_qwen_next/mlx_sidecar.py) retains the MIT copyright and terms in [`LICENSE-titus`](LICENSE-titus).
