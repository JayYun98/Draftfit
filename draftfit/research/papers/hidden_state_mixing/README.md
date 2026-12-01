# Hidden state mixing: alignment investigation

**Blocked:** the EAGLE3 training loop advances the target position at each step.
Mixing states from different steps at the same column can select states for different targets.
A circular shift can also carry the last token into the first position.
These are risks in porting the method to Draftfit.

The [prototype](alignment.py) tests one replacement step on a fixed token grid.
It accepts the previous draft state only when both adjacent tokens belong to the same document.
It keeps the teacher state at document starts, padding and unselected positions.
Callers supply the selection mask; this does not implement uniform history sampling.

Run the CPU reproducer from the checkout:

    python -m unittest -v draftfit.research.tests.test_hsm_alignment

The tests compare outputs and input gradients against explicit token replacements on packed and padded rows.
A tiny causal decoder exposes the circular-shift failure when its final input changes.
The candidate must preserve the earlier readouts exactly.

**Next experiment:** run three cache-free steps on a tiny EAGLE3 draft model.
Compare logits and gradients from packed and padded batches against separately evaluated documents at each step.
Require FP32 agreement (atol 1e-5, rtol 1e-4) and unchanged earlier logits under suffix perturbation.
Then check CUDA parity and compare held-out acceptance with unchanged training. Trainer integration, CUDA and acceptance remain unverified.

## Sources

- [Paper, section 4.4](https://arxiv.org/html/2611.34092v1)
- [ModelOpt EAGLE implementation](https://github.com/NVIDIA/Model-Optimizer/blob/27a504479bc0a615fadade6e8a9759041d778f0b/modelopt/torch/speculative/plugins/hf_eagle.py#L819), Apache-2.0.
- [Megatron-LM implementation](https://github.com/NVIDIA/Megatron-LM/blob/af8eef5e3e3fc3698b062162ca7356f825c99c8f/megatron/core/transformer/multi_token_prediction.py#L107), BSD three-clause terms for this file.

The prototype is independently written and uses no external weights.
