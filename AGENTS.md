# Repository workflow

- English is the repository's primary language. Write documentation, README files,
  code comments, docstrings, user-facing messages, PR titles and descriptions,
  review comments, and commit messages in English. Preserve intentional
  multilingual test fixtures, datasets, and quoted source material.
- Reply to the user in their preferred language; repository content remains English.
- For algorithm and target changes, follow [support boundaries](docs/PUBLIC_SUPPORT.md)
  and [source verification](tests/VALIDATION.md). Prose-only changes do not
  require full training or end-to-end verification.
- Preserve existing work and user changes. Continue the relevant specification or
  experiment record; keep dated results and task status out of this file.
- Follow `docs/ENVIRONMENT.md`. Reuse validation only after checking its revision
  and relevance. Report skipped, failed, and unrun GPU checks explicitly; CPU
  checks do not establish GPU correctness.

## Draftfit training tasks

Read the skill for the requested deliverable. Pass identified artifacts and
unmet prerequisites between stages.

| Task | Project skill |
| --- | --- |
| Feasibility, budget, or what to train | [draftfit-plan](.agents/skills/draftfit-plan/SKILL.md) |
| Dataset inventory, generation, or reuse | [draftfit-dataset](.agents/skills/draftfit-dataset/SKILL.md) |
| Config, launch script, runtime, or topology | [draftfit-setup](.agents/skills/draftfit-setup/SKILL.md) |
| Feature capture, training, monitoring, or recovery | [draftfit-train](.agents/skills/draftfit-train/SKILL.md) |
| Verify an artifact, parity, or benchmark | [draftfit-validate](.agents/skills/draftfit-validate/SKILL.md) |
| Compare arms, run a sweep, or select an experiment | [draftfit-experiments](.agents/skills/draftfit-experiments/SKILL.md) |

Use the [capability reference](docs/DRAFTFIT_TRAINING_CAPABILITIES.md) and
[dataset recipes](scripts/datasets/README.md). Commit the skill source and data
preparation settings. Write downloaded and generated data to `.dataset-work/`.
Use [the workflow guide](docs/PUBLIC_WORKFLOW.md#export-and-verify-the-actual-exported-artifact)
for export and serving.
