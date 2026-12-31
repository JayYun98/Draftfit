# Repository workflow

- English is the repository's primary language. Write documentation, README files,
  code comments, docstrings, user-facing messages, PR titles and descriptions,
  review comments, and commit messages in English. Preserve intentional
  multilingual test fixtures, datasets, and quoted source material.
- Reply to the user in their preferred language; repository content remains English.
- For features and behavior changes, record the intended behavior and
  verification requirements in the relevant specification under [docs/specs](docs/specs).
  For target or configuration changes, use the [setup skill](.skill/dspark-config/SKILL.md).
  For training and export validation, use the [training skill](.skill/dspark-train-validate/SKILL.md).
  Choose affected checks from [source verification](tests/VALIDATION.md);
  prose-only changes do not require training or end-to-end runs.
- Preserve existing work and user changes. Continue the relevant specification or
  experiment record; keep dated results and task status out of this file.
- Follow `docs/ENVIRONMENT.md`. Reuse validation only after checking its revision
  and relevance. Report skipped, failed, and unrun GPU checks explicitly; CPU
  checks do not establish GPU correctness.
