# Training and adaptation studies on CPU

These are independent PyTorch implementations of bounded mechanisms. The linked
arXiv revisions define the equations. Repository links point to the README revisions
checked for release context. NeMo RL and AngelSpec are larger frameworks; HiDraft's
README announces code to come. An absent repository link means the saved source
and title searches did not establish a method release. No author code, checkpoints,
datasets or reported measurements are bundled or required.

## Run from the checkout

Use the installed trainer Python in place of `python` if needed.

```sh
nice -n 15 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -B -m unittest draftfit.research.tests.test_training_studies
nice -n 15 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -B - <<'PY'
import json
import torch
torch.set_num_threads(1)
from draftfit.research.papers.training_studies import STUDIES

for version, run in STUDIES.items():
    print(version, json.dumps(run(), allow_nan=False, sort_keys=True))
PY
```

For one exercise call `STUDIES["2603.09527v2"]()`. For direct tensor use, import
the linked submodule, e.g. `from draftfit.research.papers.training_studies import objectives`.
Use CPU tensors, matching floating dtypes, integer token IDs and normalized probability
rows. Vocabulary is last. Provide positive softmax probabilities for logarithmic
mixing, and unique valid token indices for candidate sets. Readouts and target
weights supplied as frozen should have gradients disabled by the caller.

## Reading the outputs

Each exercise uses local seeds or fixed data and returns JSON values. Fits use
120 Adam updates per trained arm, fresh moments and matched initialization.
Some comparisons use the initial model as a frozen control. A fit establishes
that the mechanism can train on its small fixture. Single-seed differences
can go either way. No real-model acceptance, speedup, device latency, memory
savings, or author implementation parity is established.

Overlap is the sum of elementwise minima. EAL excludes the bonus token.
The shared three-slot fits use 32 training anchors and 16 held-out anchors
and report sums of prefix products on fixed histories. MDraft and FReDraft
sample 16 blocks per update and evaluate exact two-slot acceptance by summing
over the first token and its conditional teacher. SpecOPD scores greedy
branches of its training anchors. HeadStart reports in-sample mass, Arbora
reports a best-expert oracle, and control studies replay synthetic profiles.

## Paper and API guide

### Efficient Draft Adaptation

[2603.09527v2](https://arxiv.org/pdf/2603.09527v2) · [Lyn-Lucy/Efficient-Draft-Adaptation](https://github.com/Lyn-Lucy/Efficient-Draft-Adaptation/blob/a29f0381479a92d0f3114fd264cd790bab3a208b/README.md)

[adaptation.py](adaptation.py) · `eda_scores`, `eda_mix`

§4.1–4.2. Fit PCA on reference tokens, rank answers by a quantile of squared Mahalanobis
distance, then mix frozen shared and learned private outputs with a two-way softmax. The
fit compares tail selection with equal-size random selection.

Outside scope: General draft pretraining, transformer FFNs and domain capture.

### Online draft co-training

[2609.07108v3](https://arxiv.org/pdf/2609.07108v3) · [NVIDIA-NeMo/RL](https://github.com/NVIDIA-NeMo/RL/blob/539ee2ae308b230b33e3c9b7f76acb4d7eb122bc/README.md)

[adaptation.py](adaptation.py) · `cotrain`, `merge_attention`

Eqs. 1–2. Add draft loss on detached policy taps to the policy objective. Merge
independent main and branch attention outputs with log-partition weights. The fit uses
sampled policy-gradient updates with and without a draft update.

Outside scope: Distributed ring, pipeline TapChannel, speculative rollout engine and RL
task.

### Acceptance-aware training

[2609.24150v2](https://arxiv.org/pdf/2609.24150v2)

[objectives.py](objectives.py) · `acceptance_loss`

Eqs. 12 and 29. Average negative sums of prefix products over full sliding windows. Each
factor is draft mass at the target argmax or distribution overlap. Compare sampling loss
with soft CE.

Outside scope: Tree, start weighting, GRPO and temperature calibration.

### T2D

[2610.34103v3](https://arxiv.org/pdf/2610.34103v3)

[adaptation.py](adaptation.py) · `hard_concrete`, `t2d_shape`, `t2d_objective`

Algorithm 1 and Eqs. 3–4. Sample stretched logistic gates, estimate active layer count,
grouped head count and active-layer mean FFN width. Penalize relative latency and positive
smoothed CE violation g with linear and quadratic dual terms. Compare channel pruning with
and without a synthetic exponential cost.

Outside scope: Hardware-trained latency MLP, transformer surgery, dense recovery and
retuning.

### MDraft

[2610.37778v1](https://arxiv.org/pdf/2610.37778v1)

[objectives.py](objectives.py) · `mdraft`

Eqs. 1–2 and Appendix D. Minimize reverse KL to the normalized geometric blend of branch
teacher and arithmetic teacher mean. Normalize detached sampled prefix survival within
each proposal. Compare alpha 0.9 with 0.

Outside scope: Large diffusion backbone, clipped KL variants and batched verifier
execution.

### Soft-MTP

[2610.38331v2](https://arxiv.org/pdf/2610.38331v2) · [JaydenTeoh/Soft-MTP](https://github.com/JaydenTeoh/Soft-MTP/blob/44c48b9693da70c47b27dad632d2ac2984ebb0eb/README.md)

[objectives.py](objectives.py) · `soft_mtp`

Eqs. 4–7. Route the aligned NTP hidden through h + stop(f) − f for future hidden f. Shared
head gets both hard CE gradients; f gets the KL gradient. Compare with hard labels on a
frozen linear readout.

Outside scope: Multi-head temporal shifting, fused CE and language model pretraining.

### TVP

[2611.00588v1](https://arxiv.org/pdf/2611.00588v1)

[objectives.py](objectives.py) · `tvp`

Eqs. 10–13. For d = positive part of log(p/q), sum p·(1−exp(−βd))/β with limit p·d at
zero. Ramp β over 80% of steps with exponential position weights; compare fixed β = 1.

Outside scope: Confidence head, live capture and block verification.

### SpecOPD

[2611.02846v1](https://arxiv.org/pdf/2611.02846v1)

[objectives.py](objectives.py) · `specopd_tree`, `specopd_loss`

Branch-parallel supervision and Appendix E2E-TV derivation. Pack siblings behind reference
anchors, read preceding rows and average one minus cumulative overlaps. Gather the draft
vocabulary without renormalizing teacher mass. Compare live branches with fixed branches
on a dense attention fixture.

Outside scope: Sparse attention, distributed packing, confidence head and production
teacher.

### CoRD

[2611.07959v1](https://arxiv.org/pdf/2611.07959v1)

[objectives.py](objectives.py) · `cord_joint`

Eq. 2 and maximal coupling. Set diagonal mass to min(student, geometric bridge), route
rejected mass to positive residuals. Sample the joint to visit second-step states for
reverse KL. Compare alpha 0.6 with student-only visitation.

Outside scope: Long trajectories, large-vocabulary sampler and task rewards.

### FACT

[2611.23463v1](https://arxiv.org/pdf/2611.23463v1) · [mrfares11/specdec](https://github.com/mrfares11/specdec/blob/537f6c9c7877d9b80cc18c15a873d2af9c1bdfbb/README.md)

[adaptation.py](adaptation.py) · `fact_loss`

Eq. 2. Recursively feed predicted features with recorded tokens. Normalize geometric
weights over SmoothL1 plus 0.1 times proxy CE under a frozen readout. Compare three-step
and single-step training on final-step MSE.

Outside scope: Fixed-budget candidate trees, host performance and real decoder features.

### G-MTP

[2611.25813v1](https://arxiv.org/pdf/2611.25813v1) · [google-research/gemma4-mtp-drafter-domain-adaptation](https://github.com/google-research/gemma4-mtp-drafter-domain-adaptation/blob/a7eebd859f7de709e38831e18d628fced5cca5d1/README.md)

[adaptation.py](adaptation.py) · `clustered_logits`, `gemma_mtp_loss`

§3.3 and Appendix A.3.2. Select clusters by centroid score, project only their rows and
teacher-force one recurrent head. Sum full-vocabulary TV with weight 0.4. Compare initial
and adapted head using fixed example clusters.

Outside scope: Balanced k-means, target KV cross-attention, LoRA and backbone updates.

### FReDraft

[2611.31256v1](https://arxiv.org/pdf/2611.31256v1)

[objectives.py](objectives.py) · `fredraft`

Eqs. 5–7. Use detached survival times dense TV, transfer fraction β to over-proposal log
scores and credit under-proposals for subsequent marginalized acceptance. The returned
scalar is a gradient surrogate. Compare with sampled-prefix soft CE.

Outside scope: Top-support approximation, long replay and distributed rollout collection.

### Wavefront

[2611.31638v1](https://arxiv.org/pdf/2611.31638v1)

[blocks.py](blocks.py) · `wavefront`

Eqs. 3–10. Cache a low-rank base readout. Each Jacobi pass combines preceding token codes
from the old block with fixed latents, strict causal attention and a residual MLP. Count
greedy changes through convergence.

Outside scope: Multi-head RoPE, full head training, fused kernels and sampling.

### LEGOSpec / DFlux

[2611.33004v2](https://arxiv.org/pdf/2611.33004v2) · [SJTU-DAI-Sys/LEGOSpec](https://github.com/SJTU-DAI-Sys/LEGOSpec/blob/1df69dd44d6e4298224f9f834c7d995d1e4627d5/README.md)

[blocks.py](blocks.py) · `lego_tables`, `lego_logits`

Eq. 3. Precompute adjacent top-k residuals from predecessor code times projected hidden,
dotted with successor code. Add the selected row only for supported pairs after slot zero.

Outside scope: Anchor correction, convolutional backbone, hierarchical D-PAL training and
scheduling.

### DFly2

[2611.34776v1](https://arxiv.org/pdf/2611.34776v1) · [Tencent/AngelSpec](https://github.com/Tencent/AngelSpec/blob/9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee/README.md)

[memory.py](memory.py) · `dfly2`

Eqs. 6–9. Union a paired target layer’s committed indices with near positions. Append
compressed block latents and share key/value expansion across both sources. Compare
outputs with full and local reads. The example replays four positions selected by
layer zero of a randomly initialized GLM-MoE-DSA target on 24 tokens. The latent
values and draft projections in the example are separate random fixtures. See the
[paired-layer CPU probe](https://github.com/JayYun98/Draftfit/pull/41#issuecomment-7672634164)
for the experiment using the corresponding target latents.

Outside scope: DSA indexer, grouped latent layouts, MoE initialization and full training.

### SpecZip

[2611.35534v1](https://arxiv.org/pdf/2611.35534v1)

[memory.py](memory.py) · `SpecZip`

§3 and codec appendix. Fit centered PCA, assign 0–8 bits by discrete Gaussian marginal
distortion reduction, uniformly quantize within three standard deviations. Fold active
coordinates into the first projection and optionally project at serving with a mean bias.
Compare compressed and full training on exact held-out features.

Outside scope: Sink escape rows, bit packing, storage I/O and fused GPU decoding.

### DMTP

[2611.37561v2](https://arxiv.org/pdf/2611.37561v2) · [Sylvan820/sglang-dmtp](https://github.com/Sylvan820/sglang-dmtp/blob/b67bb9cbfb63d02d78be69e51f117c8c04390779/README.md)

[adaptation.py](adaptation.py) · `dmtp_block`

v2 Eq. 4. Add RMS-normalized detached MTP state through down and zero-initialized up
matrices to T1 alone. Fit a rank-two bridge to synthetic suffix distributions and compare
with initialization.

Outside scope: Native MTP sampling, DFlash2 backbone and verification runtime.

### Arbora

[2611.38735v1](https://arxiv.org/pdf/2611.38735v1) · [FutureMLS-Lab/Arbora](https://github.com/FutureMLS-Lab/Arbora/blob/54018897a08a3c6b39388271f75bbf6c9554cc4a/README.md)

[blocks.py](blocks.py) · `arbora_tree`, `arbora_loss`

Eqs. 1, 6–7. Multiply adjacent conditional probabilities, sum duplicate prefix masses and
rank under a node budget. Train only the longest-prefix expert with exponential CE
weights. Compare oracle prefixes with all-expert CE.

Outside scope: Learned tree scorer, scalable beam pruning, full expert modules and tree
verification.

### Workload-aware control

[2612.00081v1](https://arxiv.org/pdf/2612.00081v1)

[control.py](control.py) · `workload_control`

Eqs. 3–7. Use a linear throughput frontier and close 80% of the acceptance gap. Under
contention, subtract displaced tokens from projected gains over the remaining horizon.
Choose the best profitable duty including idle.

Outside scope: Frontier fitting, learning-curve inversion, slack policy, hysteresis and
hot swaps.

### RIVET

[2612.01990v1](https://arxiv.org/pdf/2612.01990v1)

[control.py](control.py) · `rivet_bypass`, `rivet_route`

Eqs. 1–9. Replay valid verification prefixes, smooth relative FFN contribution and
penalize yield variation. Adjust the bypass budget by one with two thresholds. Retain the
smallest entropy-adjusted native router mass prefix without renormalizing.

Outside scope: Adaptive length utility, live MoE execution and calibrated request
thresholds.

### LinearSpec

[2612.02985v1](https://arxiv.org/pdf/2612.02985v1)

[blocks.py](blocks.py) · `linear_spec`

Eq. 3. Seed scratch memory from the committed target. Decay it, add a gated key times
value residual and read a vocabulary bias. Feed each greedy token to the next update.

Outside scope: Inherited backbone and convolution, full KV attention, exact lookups and
feature training.

### HeadStart

[2612.06227v1](https://arxiv.org/pdf/2612.06227v1)

[blocks.py](blocks.py) · `headstart`, `headstart_loss`

Eqs. 2–5 and 14. Combine bilinear correction scores and log draft probabilities with an
acceptance probe. Multiply conditional correction by first-rejection mass. Fit one cycle
using summed agreement BCE, reachable correction CE and an eighth-competitor margin.

Outside scope: Bonus token selector, late tap reconstruction, packed reuse and held-out
calibration.

### SPIRIT

[2612.08211v1](https://arxiv.org/pdf/2612.08211v1)

[control.py](control.py) · `spirit_zoom`

Eqs. 5, 8–11. Smooth length-corrected committed throughput, compare ratio confidence
intervals and probe the wider unresolved half around the incumbent. Inputs supply
correction factors and confidence radii.

Outside scope: Online factor and interval estimation, edge stopping, Bayesian pattern
search and profile transfer.

### HiDraft

[2612.14420v1](https://arxiv.org/pdf/2612.14420v1) · [sharar-project/HiDraft](https://github.com/sharar-project/HiDraft/blob/da801a4191a9f573b76f27af353c67bb12a3b848/README.md)

[memory.py](memory.py) · `hidraft`

Eq. 1 and §3.1. Causally score far pages by summed target attention across recent queries
and heads. Keep selected pages in source order before the local tail; return compact
rotary slots.

Outside scope: Rotary kernel, pinned host cache, asynchronous prefetch and overlap.

### OPQSpec

[2612.16478v1](https://arxiv.org/pdf/2612.16478v1) · [whucs21Mzy/OPQSpec](https://github.com/whucs21Mzy/OPQSpec/blob/b517aab942e235ec54c176d4bb3b8a23766ab922/README.md)

[memory.py](memory.py) · `opq_score`, `opq_allocate`

Eqs. 4–8. Combine normalized saliency-weighted reconstruction, channel KL at temperature
10 and cosine similarity with weights 0.6/0.1/0.3. Solve the discrete budget exactly on
small tables instead of annealing.

Outside scope: Hessian reconstruction, production candidate encodings, scale distillation
and parallel verification.
