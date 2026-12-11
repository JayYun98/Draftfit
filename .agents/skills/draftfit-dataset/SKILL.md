---
name: draftfit-dataset
description: Inventory, build, audit, or reuse Draftfit training and evaluation data. Use for source mixes, ready counts, grouped splits, dataset v2, changed-target replay, teacher regeneration, tool histories, exact token IDs, and current response masks.
---

# Prepare Draftfit data

1. Identify the recipe, requested split, and manifest path and digest. For a
   count, report source rows, distinct task groups, candidate teacher requests,
   selected training events, and evaluation requests separately. Give observed
   counts and gaps. A requested quota does not establish a usable corpus.
2. Use the [v2 instructions](../../../scripts/datasets/draft_dataset_v2/README.md)
   for v2 inventory, artifacts, and commands. Treat `draft_dataset_v2_stage` as
   candidate data. Require a matching teacher ledger and
   `draft_dataset_v2_selection` with verified files before handing v2 to capture.
   For older row mixes use [data preparation](../../../docs/basic_usage/data_preparation.md);
   `agent-aware` weights conversation rows. For agent text traces, identify
   the separate label policy in the [capability reference](../../../docs/DRAFTFIT_TRAINING_CAPABILITIES.md#branch-specific-and-experimental-paths).
   For a changed target, use the separate
   [target shift recipe](../../../scripts/datasets/target_shift/README.md).
   Replay reuses requests; obtain new labels and features from that target.
3. Freeze splits by source task and known duplicate or document group before
   event expansion; preserve them when extending supply. Preserve tool
   definitions, history, and call/result IDs. Regenerate the next assistant
   response with the pinned serving profile. Continuing from a changed call
   requires its actual result or a validated simulator.
4. Measure prefix, output, and total length with the pinned serving tokenizer
   and template. Check quota cells, split overlap, finish status, and the loss
   mask. For v2, use the selected exact IDs and current response mask. Check
   representative long and tool records; compare lengths and mask boundaries
   after the chosen input reader. Follow the [input paths](../../../docs/DRAFTFIT_TRAINING_CAPABILITIES.md#dataset-and-capture-inputs).
5. Hand off source and split lineage, teacher and selection receipts, paths
   and digests, counts with units, and missing supplies or validation. Keep
   evaluation inputs separate. Start capture through
   [training](../draftfit-train/SKILL.md) after the input route is configured.
