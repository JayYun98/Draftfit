# Draftfit training capability reference

Use the registry (`draftfit algorithms`), [config schema](../draftfit/config/schema.py)
and [support guide](PUBLIC_SUPPORT.md) in the checkout that will run the job.
Record the exact checkout, package and runtime with results.

## Dataset and capture inputs

| Input | Route | First check |
| --- | --- | --- |
| Conversation JSONL | `data.train_data_path`. `draftfit target prepare --train-data` scaffolds this online input. | Check the actual renderer and assistant spans. The native `hf` parser requires generation spans and rejects `train_only_last_turn=true`. |
| Selected exact tokens | Online `data.prompts_path`; edit the typed config and clear the other training inputs. | Match the teacher profile target/tokenizer identities and revisions. The [prompt reader](../draftfit/data/prompt_builder.py) reads `input_ids` and `loss_mask` directly and can clip or drop rows. Verify retained IDs, masks and counts. |
| Existing offline features | `data.hidden_states_path`; `target prepare --hidden-states` scaffolds the consumer. | Check the actual files, input identity, target/tokenizer revisions, required taps/tensors, dtype and capture runtime. |

The [project validator](../draftfit/application/project_validation.py) expects
conversations for `target prepare --train-data`. For offline capture see
[`draftfit capture`](basic_usage/data_preparation.md#-prepare-offline-target-features).
Verify reused feature files against the original capture and its file inventory.
The [offline writer](../draftfit/offline_capture/prepare.py) can create a missing
manifest and skip existing indexed files. Start with an empty output directory
when provenance is missing. For exact v2 files use a verified offline adapter or
prove text renderer parity. See the [dataset recipes](../scripts/datasets/README.md).

## Setup decisions

| Decision | What to resolve |
| --- | --- |
| Target and method | Inspect the target and run `draftfit algorithms` and `target prepare --help`. Check method, architecture, feature taps and vocab/head contracts. The prepared `manifest.json` records resolved layers and required tensors. |
| Initialization | Fresh, weights-only with `model.draft_checkpoint_path`, or full state with `training.resume_from`. Use a new run ID/output for weights-only. See [resume](basic_usage/training.md#checkpoints-and-resume). |
| Runtime and topology | Match the backend to target, method and device. Use the [disaggregated guide](basic_usage/disaggregated_training.md) for managed or external services. Managed SGLang needs a capture build; Transformers, vLLM and colocated modes have different contracts. |
| Sequence length | For managed SGLang and the v2 12,288-token cap, set `data.max_length=12288` and allow at least 12,295 context tokens in this build. [Scaffold defaults](../draftfit/target_project.py) also set the token pool to 1,031; size `model.sglang_max_total_tokens` and concurrency separately. For external services verify the actual server flags; trainer config does not reconfigure them. Probe the longest sequence. |
| Training options | Derive effective batch from microbatch, accumulation and data parallelism. Treat `training.max_steps` as stop and `training.total_steps` as schedule. Match objective/anchors and optimizer settings to the selected [config catalog](../examples/configs/README.md#writing-a-recipe). |
| Bottlenecks and outputs | Tune the limiting stage and preserve run identity. Choose [runtime backpressure](../examples/configs/README.md#runtime-streaming-backpressure) only for applicable workloads. Use offline eval features with their interval, and consult the joint guide for colocated verification. |

`draftfit train -c CONFIG --plan` resolves config and process topology.
Check referenced files, feature contract, service startup, kernels and memory
separately. An offline plan can resolve before the features exist.

## Validation gates

| Claim | Evidence |
| --- | --- |
| Config and capture | Effective plan and exact config; real tensor parity for matching IDs, taps, target revision and dtype. Transport success alone does not check values. |
| Updates and resume | Actual optimizer updates and complete checkpoint. Reconcile stored state and step. Managed-local rejects full resume; external online resume requires the same consumer world size, retained DB/channel/store and a matching durable optimizer marker. |
| Export and verification | Reload [the exact export](PUBLIC_WORKFLOW.md#export-and-verify-the-actual-exported-artifact). Check deterministic token parity and hybrid state where applicable. |
| Runtime improvement | Use [the benchmark input contract](benchmarks/benchmark.md#general-sglang-benchmark) and [performance gate](PERFORMANCE_GATE.md) with repeated matched runs. Benchmark each candidate arm separately. Use a compatible harness for tool history and request-only inputs. |

## Branch-specific and experimental paths

Check for the implementation and record the version that runs it. A PR result
applies to its recorded workload and runtime.

| Entry | Use and limit |
| --- | --- |
| [#2 joint training](https://github.com/JayYun98/Draftfit/pull/2), [joint online](JOINT_ONLINE.md), [feature queues](SHARED_TARGET_FEATURE_QUEUE.md) | Share bounded capture for compatible drafts and prove milestone, cursor and resume behavior independently. Check MLX and Prism GGUF support separately. |
| [#4 source draft contracts and bounded TPE](https://github.com/JayYun98/Draftfit/pull/4), [training search](TRAINING_SEARCH.md) | Preserve source draft alignment. Screen one immutable objective and cohort per study, with durable SQLite reservations and receipts. |
| [#7 quantized targets](https://github.com/JayYun98/Draftfit/pull/7), [quantized targets](QUANTIZED_TARGETS.md) | Keep precision-specific provenance and feature caches. Transformers NF4/INT8 is a distinct lane from MLX and GGUF. Verify the selected device. |
| [#8 EAGLE4](https://github.com/JayYun98/Draftfit/pull/8), [official checkpoint guide](EAGLE4.md) | Use the native-logit suffix and source draft candidate contracts where applicable. A compatible serving engine is a separate gate. |
| [#9 Spark evaluation and batching](https://github.com/JayYun98/Draftfit/pull/9), [resident generation](basic_usage/data_preparation.md#resident-local-generation) | Control evaluation randomness and measure resident batch selection on the actual device. |
| [#12 research routes](https://github.com/JayYun98/Draftfit/pull/12), [research index](../draftfit/research/README.md) | Reuse research evidence within its supported scope. A research fixture is not production certification. |
| [#19 agent text traces](https://github.com/JayYun98/Draftfit/pull/19) | Check that the causal trace implementation exists in the selected revision. Text labels and earlier tool context are a separate contract from the v2 tool-aware recipe. |
