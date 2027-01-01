# Draftfit research

Choose an experiment below. Each guide reports what was tested. Blocked investigations list the checks needed before implementation. The verification column describes **what was exercised**; the last column states what that evidence does not establish. Historical model and hardware results apply to the revisions and workloads in their reports.

Run the [research CPU suite](tests/cpu.py) from a source checkout with `python -m draftfit.research.tests.cpu`. For a runnable example, pick a [recipe](../../examples/configs/research/README.md) and run `python -m draftfit.research -c <recipe.yaml> --plan`. Platform experiments use the commands in their own guides.

## Paper methods and measurements

[201 CPU exercises by revision](papers/reference_studies/README.md) · [Training](papers/training_studies/README.md) · [Modalities](papers/modality_studies/README.md) · [Three-seed text comparison and hardware queue](../../docs/research/results/paper-studies-20261212.md). These are component checks, including two historical calculations from withdrawn papers.

| Research | Verification evidence | Limit or open question |
| --- | --- | --- |
| [SoloSpec greedy self-drafting](papers/solospec/README.md) | CPU: adapter training, frozen greedy verification and adapter reload. | Dense Qwen3 only; no GPU serving or speed claim. |
| [QuotaAccept](papers/quota_accept/README.md) | CPU: enumerate ordered draws and check fallback and output probabilities. | One node with independent draws from one distribution; no serving timings. |
| [SSP prefill routing](papers/ssp_prefill/README.md) | CPU: attention-weighted scores and token routes compared with a vectorized reference. | Supplied traces; no cache construction, model quality or timing. |
| [CalTree allocation](papers/caltree/README.md) | CPU: exhaustive small-tree comparison and greedy trace replay. | Supplied edge estimates; no calibration fit or serving. |
| [Padding allocation](papers/padding_allocation/README.md) | CPU allocator compared with exhaustive prefix choices. | Fixed draft depth and supplied probabilities; no serving or timing. |
| [Answer acceptance features](papers/acceptance_features/README.md) | CPU: 12 aggregates checked against numerical references. | Aligned probabilities only; no detector or serving validation. |
| [Acceptance by output position](papers/acceptance_position/README.md) | CPU tests check position bins and proposal counts. | A diagnostic; it does not measure throughput. |
| [ALR/IRA](papers/alr_ira/README.md) | Regression fixtures exercise rollout preparation and cache reuse. | Full-scale distillation quality is unverified. |
| [Paired reference timing](papers/apple_silicon_measurement/README.md) | Reference tests check token equality before pairing timings. | These checks do not measure native Apple Silicon serving. |
| [ARR](papers/arr/README.md) | Replay and budget tests; the recorded math workload showed no quality gain. | Results do not establish a general improvement. |
| [CAST](papers/cast/README.md) | Reference tree and verifier tests cover temperature and end-of-sequence handling. | No production serving parity claim. |
| [Corrective Prefix Attention](papers/cpa/README.md) | CPU: Qwen3 block parity and locally trained SmolLM2 selector controls. | No released trained CPA head or throughput measurement. |
| [D3D](papers/d3d/README.md) | CPU/CUDA numerics checked. In [three recovery runs](../../docs/research/results/causal-losses-20261212.md), corrected KL accepted 267 proposals versus 274 for uncorrected KL. | Full recovery training and asynchronous serving are unverified. |
| [D-REAL](papers/dreal/README.md) | CPU: exact tree gradients, EOS masks and [on-policy training with checkpoint replay](papers/dreal/README.md#train-and-resume-on-cpu). | [Tied REAL on accepted counts](../../docs/research/results/causal-losses-20261212.md) in two causal comparisons. No packed offline trainer, native DFlash2 or serving result. |
| [DICE token ranking](papers/dice/README.md#same-draw-check) | On 512 test prefixes the same draw predicted 330 target choices, versus 143 with independent draws. | First token only; no tree verifier or speed measurement. |
| [Draft calibration](papers/draft_calibration/README.md) | Sampled and verified full-vocabulary proposals on disjoint SmolLM2 requests; stale proposal probabilities biased the output. | Baseline temperature won calibration; no native DSpark or serving result. |
| [DFly2](papers/training_studies/README.md#dfly2) | Two eager CPU target layers matched an independent masked read. Swapping indices or ignoring page order failed. | Random target weights and synthetic pages; no serving cache or acceptance measurement. |
| [DForkTree](papers/dforktree/README.md#trained-scoring-checks) | At budget 16 a local CPU tree accepted 317 proposals versus 299 without correction on 512 test prefixes. | One trained seed, local smoothing; no GPU builder or speed measurement. |
| [Exstill co-processor investigation](papers/exstill/README.md) | Eight demo episodes matched Table 20. In a separate SmolLM2 control, 1,024 greedy tokens took 323 simulated passes at K=6. | Decode times use 1.7B rates for 4B outputs; no device or serving measurement. |
| [Hidden state mixing](papers/hidden_state_mixing/README.md) | Whole-vector history sampling, document boundaries and gradient routing tested. [Two cohorts](papers/hidden_state_mixing/README.md#two-evaluation-cohorts) compared 27 training runs. | The advantage of stopping recurrent gradients reversed on the second cohort. No serving result. |
| [Multi-Future Drafting](papers/mfd/README.md#author-replay) | Matched 4,224 ordered nodes from the author's Python builder on continuous CPU inputs. | No mode training, GPU tree construction or target verification. |
| [MoE expert footprint](papers/expert_footprint/README.md) | CPU: distinct counts and shape choices on synthetic routing traces. | Supplied costs and lengths; no measured serving speed. |
| [MoE-SpAc](papers/moe_spac/README.md) | CPU tests check policy decisions on traces. | Expert execution and offload are unverified. |
| [NgramRL](papers/ngramrl/README.md) | Memory tests and an A100 reference run found fewer target calls on repeated text. | Cold and changed inputs did not show the same benefit. |
| [Beam DFlash2](papers/beam/README.md) | All 81 draft tensor names and shapes matched. Tiny CPU forwards agreed on nine greedy proposal positions across the 4,096-token window boundary. | Ordinary Beam loader rejected; no native runtime or target acceptance measurement. |
| [NarrowSpec](papers/narrowspec/README.md) | CPU: strict reload and folding checked across 18 trained DFlash drafts; all greedy IDs matched. | Acceptance varied by seed and schedule. No trained author artifact or serving measurement. |
| [DynaDFlash token gate](papers/dynadflash/README.md) | FP32 and BF16 CPU projection checks passed. The trained SmolLM2 gate gave mixed prefix counts. | No Qwen target capture or serving measurement. |
| [DNeo shared MoFA router](papers/dneo/README.md) | Released router matched on FP32 and BF16 CPU fixtures. The trained small-model control trailed uniform mixing on 512 test prefixes. | Shared routing only; no full DNeo generation or speed result. |
| [Olifant](papers/olifant/README.md) | Published EurLex base: stock loader, file classifier and native GGUF reader matched on 24/24 distinct windows. Three constructed verifier cases matched target-only greedy output. | CPU investigation only. No Draftfit serving adapter, held-out acceptance or speed measurement. |
| [Osprey](papers/osprey/README.md) | Tests cover conversion, tokenizer alignment and training fixtures. | No general model-quality or serving result. |
| [Query layouts](papers/query_layout/README.md) | CPU/CUDA tensor attention comparisons passed. | Native GGML execution is unverified. |
| [REAL loss](papers/real/README.md) | CPU/CUDA numerics checked. The [three-seed comparison](../../docs/research/results/causal-losses-20261212.md) found mixed changes in estimated acceptance versus CE. | No consistent acceptance gain. |
| [Redline](papers/redline/README.md) | CPU tests exercise selection from supplied measurements and recipe output. | Selection does not benchmark the chosen configuration. |
| [RIFT](papers/rift/README.md) | The A100 reference run reduced active cache size but ran slower. | Peak allocation did not fall; no serving speed gain established. |
| [Session lookup](papers/session_lookup/README.md) | CPU tests compare 9,180 small cases with an independent oracle; the installed recipe checks the proposal. | No target verifier, energy or throughput measurement. |
| [SpecSearch](papers/specsearch/README.md) | On 12 published MI300X workloads the compact model retained 98.04% of the static maximum by held-out output cap and 96.81% by held-out concurrency. | Single GPU table; no cross-device training or new GPU timings. The reported Jev gap remains unresolved. |
| [SpecMem](papers/specmem/README.md) | Memory isolation and reload tests; an A100 reference run reduced calls on a repeat case. | Lexical embeddings and a small workload limit the result. |
| [TableTune](papers/tabletune/README.md) | CPU recipe checks table selection; recorded CUDA forward profiles exercised raw draft-length selection. | Predicted goodput is not measured serving throughput. |
| [TreeWY](papers/treewy/README.md) | CPU/CUDA comparisons checked Gated DeltaNet state. | Full cache rollback and serving speed are unverified. |
| [ValuSpec](papers/valuspec/README.md#trained-cast-comparison) | On 128 prompts per trained draft, filtering reduced accepted tokens from 57 to 31 and 23 to 14. All packed checks matched greedy decoding. | Extra scorer calls; no speed measurement. |

See the [reference-run measurements](../../docs/research/results/latest-methods-effects-20261028.json) and the [100-step comparison](../../docs/research/results/paper-components-small100-20261113.md) for workloads, revisions and controls. The [source catalog](catalog.py) also lists papers with no executable integration.

## Platform experiments

| Research | Verification evidence | Limit or open question |
| --- | --- | --- |
| [Asynchronous joint capture](experiments/async_joint_capture/README.md) | Tiny CPU training, queue credit, producer failures and checkpoint resume tested. | CUDA overlap, peak memory and speed are unverified. |
| [Prism GGUF capture](experiments/prism_gguf/README.md) | Fake native API and prefix replay tests cover the bridge contract. | These tests do not exercise the pinned Bonsai target. |
| [MLX offline capture](experiments/mlx_capture/README.md) | Portable tests cover artifact identity and persistence. | Real capture needs the matching Metal runtime and model pack. |
| [MLX evaluation](experiments/mlx_evaluation/README.md) | Report tests reject missing trials and token mismatches. | Aggregation does not run an MLX engine. |
| [Native vLLM teacher](experiments/vllm_teacher/README.md) | Recorded FP32 parity passed; Qwen3-0.6B BF16 parity failed. | No general precision or serving parity. |
| [Quantized-target adaptation](experiments/quantized_target/README.md) | CPU cache isolation and export metadata tested. | The GPU gate did not reach model construction. |
| [Spark prefix verification](experiments/spark_verification/README.md) | Reference fixtures check target routing and prefix stability. | Native parity and serving speed are unverified. |
| [Resident target generation](experiments/resident_generation/README.md) | CPU generation and batch-policy tests include simulated out-of-memory handling. | Actual CUDA tuning performance is unverified. |
| [SGLang milestone verification](experiments/sglang_milestone/README.md) | Controller and gate tests; recorded long-output token parity failures. | The single-device dense-target gate does not certify other targets. |
| [Ling on Ampere](experiments/ling_ampere/README.md) | Profile resolution and a basic SM80 Torch probe. | Fused top-k failed; no SM80 training or replay pass. |
| [EAGLE4](experiments/eagle4/README.md) | The MiniCPM5 extension passed FP32 reference checks but failed strict BF16 parity. | Native EAGLE4 matched 7/8 cases in the recorded gate. |
| [DFlash-family ablations](experiments/family_ablation/README.md) | Family tests cover held-out features, plan overrides and sequential handoff. | Transfer and proxy losses do not establish acceptance. |
| [Raw-text initialization](experiments/raw_text_pretraining/README.md) | Tiny models exercise pretraining and projection widening. | No GPU acceptance or serving comparison against scratch. |
| [Optuna screening](experiments/training_search/README.md) | Controller and SQLite tests exercise study validation and persistence. | The score compares one family; it does not measure speed. |
| [MiniCPM5-2B family](experiments/minicpm5_family/README.md) | Warm-start and family tests; measured exports had token mismatches. | No compatible DFlash2 serving path on the tested A100. |
| [Qwen3.5 hybrid text](experiments/qwen35_text/README.md) | Tiny hybrid text capture through DSpark and DFlash2 updates. | Vision, hybrid rollback and equivalent vLLM features remain open. |
| [Xing4.0](experiments/xing4/README.md) | Capture reduction and YaRN rotary fixtures tested. | Original-weight capture and serving parity are unverified. |
| [ZDTaichu5.0](experiments/taichu5/README.md) | Fixtures check embedding/head transfer and text-decoder selection. | No full-weight, multimodal or serving parity result. |
| [Hemmingway-1](experiments/hemmingway1/README.md) | Recipe metadata and package architecture checked. | Original-weight training and exact serving are unverified. |
| [Agnes-3.0-Flash](experiments/agnes3/README.md) | Text-decoder selection tested on a fixture. | Original weights, hybrid replay and serving remain unverified. |
| [LFM2.5 warm starts](experiments/lfm25/README.md) | Official draft tensors loaded; tiny dense and MoE capture tested. | Original-target capture and served token equality remain open. |
| [Humanizer](experiments/humanizer/README.md) | Input preparation and tiny joint-training tests cover the text path. | No 12B capture, export parity or serving-speed result. |
