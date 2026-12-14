---
name: draftfit-experiments
description: Design and track controlled Draftfit comparisons, ablations, sweeps, or research campaigns. Use when selecting the next hypothesis, comparing training recipes, promoting a checkpoint, or deciding whether to continue after a result.
---

# Compare Draftfit experiments

1. Continue the relevant [research record](../../../draftfit/research/README.md).
   For research setup, launch/resume, selecting the next experiment, or
   judging a result, use the `auto-research-navigation` skill when installed.
   Record the goal, the candidate mechanism, and a specific result that would
   refute it. Retain prior failures and the next discriminating check.
2. Name the baseline, arms, single intended change or explicit interaction,
   fixed data and validation cohort digests, initialization, runtime, seeds,
   metrics, budget, promotion rule, and stop condition. Compare on the same
   evaluation cohort and criteria. If the training objective changes, use a
   common outcome metric. Keep locked test out of screening and checkpoint choice.
   For target shift, follow the
   [three-arm comparison](../../../scripts/datasets/target_shift/README.md#measure-before-training)
   before spending training budget.
3. Use [dataset](../draftfit-dataset/SKILL.md), [setup](../draftfit-setup/SKILL.md),
   [training](../draftfit-train/SKILL.md), and [validation](../draftfit-validate/SKILL.md)
   for the artifacts and gates of each arm. Record the input and output IDs,
   failed or interrupted arms and spend, and all evidence needed to repeat
   the comparison.
4. Check the current checkout before using a campaign controller. For the
   [TPE route](../../../docs/DRAFTFIT_TRAINING_CAPABILITIES.md#branch-specific-and-experimental-paths),
   use the compatible revision, existing study contract, receipts and storage.
   Preserve reservations and keep incompatible objectives or cohorts in separate studies.

Finish with a keep, revise, or stop decision tied to observed results and the
next bounded action. A validation ranking or an experimental recipe alone
does not establish a serving improvement.
