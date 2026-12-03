# Hidden state mixing: alignment investigation

**Research only.** The EAGLE3 training loop advances the target position at each step.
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

## Which token does the offline trainer supervise?

The [label probe](../../tests/test_hsm_trainer_labels.py) captures three layers with
`OfflineTransformersCapture`, normalizes and collates one document per row, and calls
`Eagle3TrainStrategy.forward_loss` with the real target output head and dense SDPA trainer.
It records the actual step views, recurrent readouts and inputs to the cache-free backbone.
Run from the checkout:

    python -m unittest -v draftfit.research.tests.test_hsm_trainer_labels
    TORCH_COMPILE_DISABLE=1 python -m draftfit.research.tests.test_hsm_trainer_labels /path/to/local/SmolLM2-135M

Number steps from 1 and tokens from 0. At trainer anchor `c` and step `d`, the destination
input state represents teacher column `j = c+d-1`: it predicts the token embedded at `j+1`.
A depth-`r` trainer source for that token has anchor `j-r` in the same document.
On the [fixed grid](probe.py), choose teacher column `j` or the previous output at `j-1`.
After consuming the embedding, the draft is supervised by the **distribution** at teacher
column `j+1`; its observed next-token ID, when present, is at `j+2`. Teacher argmax is a
prediction and can repeat even when the observed IDs differ.

Example from SmolLM2, first document (IDs 5 through 12), trainer anchor 0:

| Step | Selected source (depth, fixed-grid column) | Destination column | Source predicts / destination consumes | Observed next ID | Teacher argmax |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | teacher, 0 | 0 | 6 | 7 | 30 |
| 2 | 1, 0 | 1 | 7 | 8 | 28 |
| 3 | 2, 1 | 2 | 8 | 9 | 28 |

The FP32 CPU trace used [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2),
taps 0/15/29, documents of lengths 8 and 6, full vocabulary, and alternating selections.
All 12/10/8 active distributions at steps 1/2/3 matched independent causal LM forwards
(atol 1e-5, rtol 1e-4); selected states and embedding IDs matched exactly.
Only 10/8/6 positions had observed successors. Each document's last teacher distribution
is valid for distillation but predicts beyond the supplied IDs. The research mask excludes
these two positions per depth for observed-token comparisons. Padding is never supervised.
The separate packed fixture checks adjacent boundaries, repeated span labels and padding;
the production collator itself does not pack these documents.

## Matched acceptance check

The predeclared promotion criterion was a strictly higher mean accepted length with no
first-position regression. **Neither arm won.** Both accepted one first proposal across
32 prefixes, and no second or third proposals (mean 0.03125, excluding the target bonus).
All 32 paired lengths were identical. This workload has too few accepted tails to distinguish
the methods at later positions.

Both arms started from the same 32-wide one-layer draft, frozen random token embeddings
and full vocabulary. Each took 16 finite AdamW updates (lr 0.001, batch 2, seed 29) on
the same first 32 archived WikiText-2 train rows, 24 tokens per row. The reference used
unchanged cached SDPA TTT. The candidate used cache-free teacher/previous-step mixing
with replacement probability 0.5. Both supervised the same observed anchors with depth
weights 1/0.8/0.64. This compares two training recipes, not the isolated effect of mixing
or the paper's uniform sampler over all depths.

The private CPU evaluator used the first 32 disjoint natural-validation rows of the
[archived split](../../../../docs/research/results/paper-components-small100-20261113.md),
12-token prefixes and a target-greedy bonus. Each draft proposed greedily with its own
accepted tail; scoring stopped at the first mismatch or EOS, up to three proposals.
Single seed, Python 3.12.8, Torch 2.11.0, Transformers 5.12.1, eager FP32.
Default training, capture storage, export and serving were unchanged. No GPU run for
this label or acceptance check, no timing comparison and no deployment claim.

**Next gate:** establish a TTT control with measurable second-position acceptance on a
training-only calibration split, then freeze the training budget and repeat the paired
comparison on fresh prefixes. Do not select hyperparameters on these 32 evaluation rows.

## Sources

- [Paper, section 4.4](https://arxiv.org/html/2611.34092v1)
- [ModelOpt EAGLE implementation](https://github.com/NVIDIA/Model-Optimizer/blob/27a504479bc0a615fadade6e8a9759041d778f0b/modelopt/torch/speculative/plugins/hf_eagle.py#L819), Apache-2.0.
- [Megatron-LM implementation](https://github.com/NVIDIA/Megatron-LM/blob/af8eef5e3e3fc3698b062162ca7356f825c99c8f/megatron/core/transformer/multi_token_prediction.py#L107), BSD three-clause terms for this file.

The core prototype and default unit tests use no external weights. The optional local-target trace and matched check used the pinned pretrained target above. The arXiv submission history was rechecked on December 3, 2026: v1 (November 25) was still the latest version.
