---
name: draftfit-validate
description: Verify a specific Draftfit config, capture, training checkpoint, resume, export, or serving result. Use for feature or token parity, hybrid state rollback, regression tests, acceptance rate, latency, speed, and release evidence.
---

# Validate Draftfit evidence

1. Name the claim and exact artifact, input, code and runtime revisions.
   Use the [gate reference](../../../docs/DRAFTFIT_TRAINING_CAPABILITIES.md#validation-gates)
   and the [prior validation record](../../../docs/MODEL_VALIDATION.md)
   to pick the affected gate. Reuse prior results only for matching scope.
2. For feature parity, compare tensors from the same IDs, taps, model
   revision, and dtype. For training or recovery, prove the optimizer update
   or state continuity. For serving, load the actual export and verify
   target-only token parity under a matched deterministic workload; compare
   committed state and rollback/replay for hybrid targets where applicable.
3. For a performance claim use the [benchmark guide](../../../docs/benchmarks/benchmark.md)
   and [performance gate](../../../docs/PERFORMANCE_GATE.md).
   Check correctness, freeze target, serving settings, hardware and held-out
   inputs, then take independent repeated measurements. Include target-only
   and any comparison draft. Measure latency and decode throughput separately.
   State the acceptance denominator and which metrics the runtime returned.
   For tool histories use a compatible serving harness.
4. Report the command and result per requested gate, artifact and workload
   ID, and failure or unrun checks. Separate static, synthetic, and real
   device evidence. A successful JSON comparison establishes comparability
   for recorded fields; use correctness and the stated thresholds for any
   deployment decision.

Use [experiments](../draftfit-experiments/SKILL.md) if the remaining question
is which training change to try or keep.
