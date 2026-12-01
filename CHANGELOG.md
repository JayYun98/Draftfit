# Changelog

User-visible changes are recorded here. Package publication is a separate,
explicitly approved operation; a Git version tag does not imply a PyPI release.

## [0.3.0] — 2026-12-01

- Train compatible DSpark, DFlash and DFlash2 drafts together and export each method separately.
  The [unattended controller](docs/UNATTENDED_NATIVE.md) runs within user-defined phases and limits.
- Browse [speculative decoding paper experiments](draftfit/research/papers/README.md) by task.
  New examples include DICE token ranking and session lookup.
- Serving and GPU evidence applies only to the recorded configurations.
  Native vLLM BF16 feature parity failed; full DFlash2 serving correctness remains open.
  See the [support matrix](docs/PUBLIC_SUPPORT.md) before selecting a runtime.

- Add five opt-in research recipes: TableTune, D3D corrected KL, DForkTree scoring,
  MFD prefix selection, and REAL loss. The research test suite runs separately
  from the public CPU gate. See the [research guide](docs/research/README.md).
- Add an opt-in [asynchronous capture queue](docs/specs/async-joint-capture.md) for joint training.
  Synchronous capture remains the default. Retain the original [EAGLE4 follow-up receipt](docs/research/results/eagle4-minicpm-gpu-followup-20261030.json).

- Preserve stable evaluation anchors, exclude committed anchors from DSpark tau
  diagnostics and accept FP32 residual features in BF16 family drafts. Add
  opt-in joint-only checkpoint storage and bounded local generation batch tuning
  with CUDA OOM reduction and completed-row resume.

- Support official EAGLE4 checkpoint aliases and restore nonpersistent rotary buffers after loading.
  Preserve learned candidate factors, add native-logit feature ingestion and optional vLLM arithmetic,
  and expose resumable warmup-stable-decay scheduling. Add CPU regression coverage and an EAGLE4 guide.

- Train fresh drafts or adapt existing drafts from quantized-target features.
  Add optional Transformers NF4/INT8 target loading, cache identity checks,
  and quantization provenance. Draft weights remain floating point.
  GPU execution, serving quality, and speed remain unverified.

- Keep maintained data/capture/validation tools in `scripts/`, with a purpose
  index; archive the private Ling 1K campaign and unused shell gate helper.

### Breaking cleanup

- Remove `specforge`, `dspark` and `speculative_train_platform` import bridges
  and their legacy CLI aliases. Use `draftfit` instead. Old Python-object
  pickles naming these modules are no longer supported; tensor checkpoint keys,
  draft configs and algorithm identifiers are unchanged.
- Correct the Ling image recipe to copy/install the canonical Draftfit package.
- Move maintainer editorial drafts, branding notes and internal migration history
  out of the tracked source tree. Public usage, support and attribution remain.

## [0.2.0] — 2026-09-30

- Public Draftfit identity, refreshed developer-first README and renamed repository.
- Explicit roadmap for recent-model experiments and personalized inference;
  these experimental adapters/configurations are not included in this release.
- Producer backpressure release hardening carried forward from main.
- Updated installation links and package version; existing runtime support
  boundaries and attribution remain unchanged. No new GPU certification or
  inference-speedup result is claimed.

## [0.1.0] — 2026-09-19

Initial Draftfit source release. **Your workload. Your draft.**

### Included

- Conversation preparation with deterministic train/holdout separation,
  target inspection and editable training configurations.
- Integrated DSpark, DFlash, DFlash2, EAGLE3, PEagle and Domino training paths,
  subject to their documented feature and backend constraints.
- Offline features and live teacher capture through a shared training pipeline;
  bounded SGLang support and experimental native Transformers/vLLM teachers.
- Weights-only fine-tuning, same-world-size checkpoint resume, restricted
  tensor/primitive checkpoint loading, and method-specific export.
- Held-out workload benchmarking, provenance checks and validation commands.
- Canonical `draftfit` package and CLI, with compatibility aliases for previous
  platform names. A fresh environment is required when migrating distributions.
- uv environment profiles, hashed CPU dependencies, wheel/sdist checks and
  installed-package onboarding checks.

### Validation and limits

See [model validation](docs/MODEL_VALIDATION.md) for exact historical GPU revisions
and [release gates](docs/RELEASE_GATES.md) for supported boundaries. vLLM BF16
feature parity and the documented RTX5090 native replay path remain failed.
Renaming and versioning do not constitute a new GPU validation campaign.

No universal architecture certification, guaranteed speedup, cross-world optimizer
resharding, automatic trace ingestion or continual deployment is claimed.
Blog and LinkedIn materials remain unpublished drafts.

### Provenance

This release includes a SpecForge-derived engine and attributed adaptations.
Original notices remain intact; see [third-party notices](THIRDPARTY_NOTICES.md).
The main branch starts with one consolidated release commit. Pre-release history
was preserved separately during the consolidation.

### Version policy

`version.txt` is the package version source of truth. Tag releases as `vMAJOR.MINOR.PATCH`
only after the documented checks pass for the stated scope. During `0.x`, document
breaking interface changes in a minor release and compatible fixes in a patch release.
