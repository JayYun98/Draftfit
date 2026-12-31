# Qwen4-35B-A3B pilot run on December 4, 2026

## Execution and artifacts

- Apple M5 Pro, 64 GiB unified memory; MLX 0.32.5 and MLX LM `7b35ab57159442082a64f0a8282ea61b4940cd17` (PR 2140). Tokenizer: Transformers 5.14.1. Base, adapter geometry, objectives, and the promotion rule are pinned in [the experiment plan](README.md).
- The cohort SHA-256 over sorted JSON is `baaaa0269aba157748b86e635066a3a26fa0256928536a9cde5e970b95b29f65`; each training, retention, and test partition has distinct IDs and prompts.
- All seven checkpoint shards passed their published LFS SHA-256. The loader retained 31.26 GB of tensors and released the staged files. A slow connection was recovered by fetching missing byte ranges and checking the complete shard against the same manifest. No GPU rental or remote transfer was purchased. CUDA was not tested.
- On three real training prompts, cached and full-prefix greedy next tokens matched for both T=1 and T=2 (6/6); the maximum across the six mean absolute logit errors was 0.182. T=1 incremental logits matched the native model bitwise. The primary attention KV caches reached the expected offsets and each Gated DeltaNet execution had its own recurrent state.
- The two training stages completed with finite updates. The scaffold trained for 289.96 s on 2,891 input tokens and 1,331 loss positions. The merge trained for 132.13 s on 3,590 input tokens and 1,471 loss positions. These times exclude teacher capture, startup, and evaluation. Peak MLX process allocation was 34.46 GB. The merge updated all 40 LoRA tensors and left the 68 recurrence tensors unchanged; a stock logits probe was identical before and after training.
- The reference preflight passed on all 16 MBPP test items using judge image `sha256:e9ac50f3918976218394c060a4c582de514f3688e3be6c09c76d53d6dda087b5`. The assertions that use `math` receive it in the test namespace; the candidate solution remains in a separate namespace.

| Adapter | SHA-256 |
| --- | --- |
| Cold | `81d4efc1ccb19b3ae0a81e90e5505fb15d9c0daec1ee3c028dd3942cf7354b42` |
| Scaffold | `f3690148b0b27ee6ab15f707cbac77ba7e0cafd8202252aebdb842be9ea96f34` |
| Merge | `86a05ccdb3009c0567521e5260c08269aa7b88bd4bc65482f99d8598dc11fe4c` |

Each adapter has 5,849,088 FP32 parameters and occupies about 22 MiB. No copy of the base is included in the adapters.

## Public release

The untrained T=2 overlay and its MLX runner are available as [Looped-Qwen4-35B-A3B-MLX](https://huggingface.co/jayyun98/Looped-Qwen4-35B-A3B-MLX/tree/04501b168888489bb69f8e848f8a1c7539e272ff). All eight initial release files matched the local staging copies when downloaded without authentication. The repository move preserved the weights and history, and the prior model link redirects to the renamed repository. The public adapter matches the cold SHA-256 above.

The pinned 3-, 4-, and 6-bit text bases have the same geometry, tokenizer, and 2,271 indexed tensor names. A fresh Python 3.12 environment installed the public requirements, and the runner passed strict shard loading, one-pass parity, and independent two-pass cache checks on small Qwen4 models at all three precisions. The initial release evaluated the full 35B 4-bit base only. No additional GPU rental was used for that release.

The [standalone 4-bit package](https://huggingface.co/jayyun98/Looped-Qwen4-35B-A3B-MLX-4bit/tree/837061a150686a5e3920b324310dac62b052725c) includes all seven original shards and the cold overlay. Anonymous checks confirmed the shard SHA-256s, availability of each download, and identity of the overlay. Its local bundle path produced the same two tokens as the shared overlay path on the tiny 4-bit fixture, without a network request.

### December 5 full model quantization checks

The same M5 Pro ran the released cold overlay on the real 35B text weights. This check used three short prompts (39, 46, and 47 input tokens), compared cached and full-prefix next-token logits in stock T=1 and cold T=2, and ran three T=2 generations. The check establishes the runtime behavior for these prompts only. The full paired benchmark below is specific to 4-bit.

The 3-bit run passed all five checkpoint SHA-256 checks and all six greedy-token comparisons. Its largest mean absolute logit difference was `0.442496` at T=2 for the 46-token Korean prompt, above the original `0.35` prefill split threshold. The stock T=1 path also exhibited prefill split differences, with a maximum MAE of `0.331381`. A separate forward implementation on the same 46-token input and same 45+1 split matched the release logits and all 14 QSA and 42 GDN cache states bit for bit. The release runner reproduced the Korean response. Peak MLX allocation was 24.79 GB. The [standalone 3-bit preview](https://huggingface.co/jayyun98/Looped-Qwen4-35B-A3B-MLX-3bit/tree/d3a9d15a5d20620b47eea40cfab0b84cefa5eff4) documents the original prefill split result. Its overlay and all five base shard digests matched the verified inputs, and the downloads worked anonymously.

The 6-bit run passed all nine checkpoint SHA-256 checks, all six greedy-token comparisons, and the logit threshold. The largest MAE was `0.334676` across both settings and `0.305647` for T=2. The packaged `run.py` generated `408` in an offline launch from the local bundle. Peak MLX allocation was 45.55 GB. The [standalone 6-bit package](https://huggingface.co/jayyun98/Looped-Qwen4-35B-A3B-MLX-6bit/tree/edafdc76d19fda4734541b27c3c522b6984cf095) passed anonymous checks of every original shard and the cold adapter.

## Paired evaluation

All 128 planned requests produced scored responses. Counts are per 16 held-out prompts in each task. Time includes prefill and generation. Each condition was run once on this Mac; the timings are descriptive.

| Arm | MBPP correct | Mean code tokens | Mean code time | GSM8K correct | Mean Think tokens | Mean Think time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock T=1 | 12/16 | 68.9 | 2.63 s | 13/16 | 205.3 | 7.66 s |
| Cold T=2 | 12/16 | 85.2 | 5.60 s | 14/16 | 186.2 | 14.31 s |
| Scaffold T=2 | 7/16 | 35.4 | 4.23 s | 5/16 | 91.2 | 10.66 s |
| Merge T=2 | 9/16 | 24.5 | 3.17 s | 4/16 | 88.9 | 11.39 s |

Code caps hit in arm order were 0, 1, 0, and 0; Think caps were 2, 1, 0, and 0. All 11 scaffold Think failures and all 12 merge Think failures had a boxed answer after reasoning; the answer was wrong. The trained arms generated fewer tokens and solved fewer problems than stock. The merge's mean model time against stock rose by 20% for code and 49% for Think despite generating 64% and 57% fewer tokens respectively.

The merge repaired two net Direct cases relative to the scaffold (four paired wins and two losses), yet lost three stock code cases and won none. It lost one net Think case relative to the scaffold (two wins and three losses). Against stock, it lost nine Think cases and won none (exact paired two-sided p = 0.0039 on this cohort). Held-out Think top-128 KL against the scaffold was 0.0913, above the predeclared limit of 0.035. The pooled, sampled-position Direct NLL fell from 0.992 to 0.732 after merge, so lower teacher-forced loss did not establish a benefit over stock in generated code. The post-reload merge smoke again matched the cached and full-prefix greedy token; T=2 mean absolute logit error was 0.0662 on that prompt.

**Decision: stop this recipe.** It met the net Direct gain over its scaffold and the one-case Think allowance, and failed the retention KL gate. It also lost to stock on both task scores and mean response time. The first substantial loss of accuracy was already present after the short reasoning SFT. The cold loop gained one GSM8K case with an 87% increase in mean time. This result applies to the 4-bit, two-pass, text-only pilot at the stated caps. It does not test a Qwen4 scaffold prepared with RLVR. A future trial would first require a reasoning scaffold that holds up against stock on separate problems before applying continual merge.
