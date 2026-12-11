---
name: draftfit-train
description: Execute or recover one prepared Draftfit run. Use for real hidden-state capture, launching and monitoring offline or online training, inspecting run progress, checkpointing, and continuing a supported run.
---

# Run Draftfit training

1. Check the resolved config, run ID and output path, authorized execution
   budget, actual input manifest/digest, target/tokenizer/draft revisions,
   capture taps and tensors, runtime build and devices. Start with
   [setup](../draftfit-setup/SKILL.md) if these are unresolved. Use a distinct
   run directory for a fresh run or weights-only adaptation.
2. Choose the [capture path](../../../docs/DRAFTFIT_TRAINING_CAPABILITIES.md#dataset-and-capture-inputs).
   Offline training consumes existing features; verify their provenance or
   capture and validate them first. Online training uses the resolved producer,
   trainer, capture backend and transport. Check live prerequisites in the
   [disaggregated guide](../../../docs/basic_usage/disaggregated_training.md)
   when using that topology. Reuse only matching caches.
3. For an interruption, check the [resume contract](../../../docs/basic_usage/training.md#checkpoints-and-resume)
   before launching. Managed-local rejects full resume. For an external
   online consumer, verify the original channel and store objects are still
   available and the durable optimizer marker matches the checkpoint. A
   terminal failure can remove pending features. If only compatible weights
   survived, a fresh weights-only run is a separate recovery choice.
   For a local offline rollback, use the exact step directory and a new
   `output_dir` to preserve later checkpoints; the
   [checkpoint writer](../../../draftfit/training/checkpoint.py) removes
   later steps in the original output.
4. Smoke-test a new or changed path before scaling. For a resume, verify the
   first continued update. Record capture counts, worker/device health, loss,
   finite gradients, a completed optimizer update, and a reloadable checkpoint
   as applicable. Monitor throughput, memory, backlog and remaining budget.
   Retain the last known good checkpoint, logs, and failure location.

Leave a run record with the effective config, input and feature digests,
runtime/revisions, command, update count, immutable checkpoint identity,
outcome (completed, stopped, failed, or resumable), and next action. Save the
evidence before teardown. Use [GPU operations](../../../.skill/dspark-rent/SKILL.md)
when managing rental resources and the [export guide](../../../docs/PUBLIC_WORKFLOW.md#export-and-verify-the-actual-exported-artifact)
when delivering an export. Hand identified artifacts to [validation](../draftfit-validate/SKILL.md).
