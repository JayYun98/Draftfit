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

## Three-step draft alignment

Run the opt-in experiment with a tiny random Draftfit EAGLE3 backbone and supplied teacher features:

    python -m unittest -v draftfit.research.tests.test_hsm_recurrence
    DRAFTFIT_HSM_CUDA=1 python -m unittest -v draftfit.research.tests.test_hsm_recurrence

Each replacement uses the previous step at the preceding token. Each attention call starts without a cache.
For a packed row, the mask admits only earlier tokens and the current token in the same contiguous document.
Rotary positions restart at each document. Padding has no supervised outputs.

At each of three steps, the test compares valid logits, teacher-feature gradients and model parameter gradients
with four separate CPU document runs. The oracle uses explicit token replacements and the backbone's native causal mask.
FP32 tolerances are atol 1e-5 and rtol 1e-4. Changing the final valid teacher feature must leave earlier logits exactly unchanged.
This check passed on CPU and an RTX 3080 (Torch 2.11.0+cu128, Transformers 5.12.1, eager execution).

**Next experiment:** pair the draft with real target features and next-token labels. Check that every mixed source predicts
the same token as its destination. Then compare held-out acceptance by position against unchanged EAGLE3 training.
The fixture exercises the actual draft backbone, not the training loop, target capture or verifier.
It establishes neither acceptance nor throughput.

## Sources

- [Paper, section 4.4](https://arxiv.org/html/2611.34092v1)
- [ModelOpt EAGLE implementation](https://github.com/NVIDIA/Model-Optimizer/blob/27a504479bc0a615fadade6e8a9759041d778f0b/modelopt/torch/speculative/plugins/hf_eagle.py#L819), Apache-2.0.
- [Megatron-LM implementation](https://github.com/NVIDIA/Megatron-LM/blob/af8eef5e3e3fc3698b062162ca7356f825c99c8f/megatron/core/transformer/multi_token_prediction.py#L107), BSD three-clause terms for this file.

The prototype is independently written and uses no external weights.
