---
name: draftfit-plan
description: Scope a Draftfit training or adaptation project before choosing a run. Use for feasibility, target or runtime tradeoffs, GPU cost and time estimates, milestones, or deciding whether to train, adapt, or benchmark an existing draft.
---

# Plan a Draftfit project

1. State the target serving behavior, the existing baseline, and the change
   that would justify work. Inventory the exact target, runtime, draft,
   data or features, hardware, and prior results already available.
2. Check the relevant row in the [capability reference](../../../docs/DRAFTFIT_TRAINING_CAPABILITIES.md).
   Compare running an existing draft, adapting compatible weights, and fresh
   training when each is plausible. Identify the smallest missing proof for
   this combination: serving compatibility, capture, one optimizer update,
   or a matched benchmark.
3. Estimate the separate costs of regeneration, capture/storage, training,
   and validation that apply. Use measured rates and their conditions if
   available. State the assumptions, borrowed measurements, upper bound,
   and what would change the estimate. Keep tasks, events, tokens, and
   optimizer updates as separate units.
4. Return a decision memo: objective and baseline, relevant artifact paths and
   revisions, recommended route, open prerequisite, next check and acceptance
   criterion, budget, and stop condition.

Hand off corpus work to [dataset](../draftfit-dataset/SKILL.md), a concrete
config or script to [setup](../draftfit-setup/SKILL.md), and a controlled
comparison with multiple arms to [experiments](../draftfit-experiments/SKILL.md).
