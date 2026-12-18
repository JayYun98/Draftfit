# Agent calls and replay data

This package supplies calls, loss masks, session assignments, client profiles
and transport adapters. The application chooses the recipe and injects the
model session into the HTTP adapter. Training, inference and model export
are implemented by the shared Draftfit modules. See the
[runtime boundaries](../../docs/reports/agent-trace-local-serving.md#shared-runtime-and-compatibility).

## Training and evaluation contract

```python
from draftfit.application.trace_training import train_batch
```

The original `draftfit.agent_traces.trainer` import still forwards to this function.

Call `train_batch(calls, "tiny-cpu", output)` for the offline CPU acceptance
run. For Qwen3-4B use a JSON recipe path with the following contents; resolve
the base draft relative to the recipe. The base must be a compatible DSpark
checkpoint, and this recipe requires BF16 CUDA or Apple MPS (macOS 14+).

```json
{"recipe": "qwen3-4b-dspark", "base_draft": "/models/qwen3-4b-dspark"}
```

For optional [batch settings](../../docs/AGENT_TRACE_QUICKSTART.md#batch-settings)
use the corresponding JSON keys with underscores (such as `max_steps` and
`accumulation_steps`). Use the application CLI for named presets, selection,
native verification and batch reuse. Map other [per-call JSON exports](../../docs/AGENT_TRACE_SOURCES.md#map-your-own-model-calls)
at the data boundary.

The returned dict contains JSON values. `checkpoint` is the absolute path of
the candidate HF DSpark directory (`config.json` and safetensors). Use
`DSparkDraftModel.from_pretrained(result["checkpoint"])` to reload.
`baseline` points to the unmodified DSpark weights (a seeded initial checkpoint
on tiny CPU). `split.train` and `split.eval` are disjoint lists of session IDs.
The saved tiny evaluation teacher and tokenizer are available at `target`.
The production target and tokenizer share the revision recorded
in the result. `metrics` includes mean per-call train/eval losses, call counts
and completed optimizer steps. Training loss does not measure serving speed.

With at least three independent sessions, the trainer reserves a third
partition, `split.test`, before any optimizer step. It neither trains on nor
scores those calls. Use `split.test` for final comparisons. A two-session batch
has only validation, and cannot support an independent final comparison.
Scheduled batches carry forward the previous output's `session-split.json`.
Removed and re-added sessions keep their assignment. Previously trained or
validated sessions are never relabeled as unseen test data. A legacy batch
may therefore need another independent session before final evaluation.
Restore the original ledger if a batch recorded it but it is missing or
invalid. An unchanged job checks the snapshots and both exports before it
discards a duplicate snapshot. The tiny job also checks the local target.

`prompt_ids(call, tokenizer)` renders a generation prompt without reading
the response. Replay uses the target template, the recorded tools and template
variables; developer messages become system messages and custom tools become
function calls. Source templates are compared, not executed. Token IDs are
compared before cropping when the source supplies them. The strict native
recipes reject oversized or unverified pairs and keep the complete original
IDs. In text replay, oversized prompts lose their oldest context.
Oversized text responses span successive windows, with
one previous response token as the next clean DSpark anchor. Per-call replay
diagnostics report the original lengths, first-window prompt loss, window
count and token comparison. No raw trace content is included in those metrics.

## Bounded pretrained smoke

Copy `examples/configs/agent_traces/qwen3-4b-dspark-mps-smoke.json` and set
`base_draft` to the local snapshot of
`deepseek-ai/dspark_qwen3_4b_block7@3457dff1417cb84927f6098a5fcb7cee85c934b7`.
Pass the edited JSON path as `recipe`. The target remains the pinned Qwen3-4B.
`device` accepts `mps`, `cuda`, or `auto` (BF16 CUDA first, then MPS).
The fixture runs one optimizer step and one validation window of up to 128
tokens each. Two anchors limit the number of positions projected over the
vocabulary. Only the Markov and confidence heads receive updates; the teacher
and draft backbone stay frozen. Trainable parameters use FP32 optimizer
state and BF16 autocast. The complete baseline and candidate are exported,
including frozen weights. Set `trainable` to `all` for full adaptation.

With a step cap, the run can stop inside a response or before visiting every
call. Check `processed_response_tokens` against `response_tokens` in the
replay rows. The receipt also records effective device, dtype, context limit,
anchor count, parameter scope and count, window limits and completed windows.
Without a cap the trainer visits every window in the training and validation
partitions. Test calls are reserved for the separate evaluator.
