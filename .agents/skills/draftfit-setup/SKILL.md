---
name: draftfit-setup
description: Write or review a Draftfit training config or launch script, choose an algorithm and target backend, or resolve training options and devices. Use for offline versus online training, capture limits, and fresh, weights-only, or full resume setup before launch.
---

# Resolve a Draftfit training setup

1. For a new target or backend, use `draftfit target inspect` and `draftfit algorithms`
   in the chosen [environment](../../../docs/ENVIRONMENT.md).
   Pin model, tokenizer and runtime revisions, inspect architecture, weight
   keys, template, feature taps, and any recurrent state. Verify which backend
   can execute and capture this target. A metadata recommendation is a starting
   value. Review custom model code before enabling it at runtime. Reuse verified
   inspection for narrow recipe edits. Keep an unavailable target or format
   explicit when suggesting an alternative.
2. Choose the [input and initialization](../../../docs/DRAFTFIT_TRAINING_CAPABILITIES.md#setup-decisions)
   before editing optimization options. Start from a matching example in the
   [config catalog](../../../examples/configs/README.md#writing-a-recipe) or use
   `target prepare --help` and a new output directory. See
   [target extension](../../../docs/TARGET_EXTENSION.md) for model metadata.
   Use the exact-token route for a selected v2 corpus; carry an absent selection
   or incompatible cache as an unmet input.
   For a changed target with an existing draft, check the
   [target shift recipe](../../../scripts/datasets/target_shift/README.md)
   before choosing warm start. Identify the trainable checkpoint behind a
   serving export.
3. Resolve the coupled limits in the capability reference. Record data and
   capture context limits, capture token pool and concurrency, runtime and
   device roles, batch/accumulation and data parallelism, stop versus schedule,
   and output/checkpoint paths. Use
   [runtime profiles](../../../docs/RUNTIME_PROFILES.md) where applicable.
   Spell out any override that changes the planned evidence or budget.
4. Run `draftfit train -c CONFIG --plan` with the same overrides the launch would
   use. Compare the effective config, project manifest or algorithm contract,
   and process plan. For a shell script, check its syntax, pass through the
   planned overrides, and keep execution a separate action. Inspect the data
   or cache independently; a printed plan does not validate it or execute
   a target kernel.

Return the config or script and exact plan command, input paths and identity,
resolved limits and topology, why nondefault options changed, and checks still
needed. Hand off execution to [training](../draftfit-train/SKILL.md).
