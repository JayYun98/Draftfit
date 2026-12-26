# Modality and task studies

Run one component by versioned paper ID from the repository root (Python 3.10+).
These exercises use the standard library, synthetic fixtures and no checkpoint.
The second example changes the frontier budget on a tiny recommendation catalog.

```python
import json
from draftfit.research.papers.modality_studies import STUDIES, sequence

print(json.dumps(STUDIES["2611.32855v1"](), allow_nan=False))
rows = {"": {"a": .6, "b": .4}, "a": {"0": .5, "1": .5}, "b": {"0": .9, "1": .1}}
for budget in (0, 1):
    print(sequence.certify(["a0", "a1", "b0", "b1"], ["a0"], rows.__getitem__, 1, budget))
```

Without an extra expansion, the unexamined `b` subtree can contain a better
item than the draft. Expanding it finds `b0` with probability 0.36, above
the best `a` item at 0.30. The certificate concerns item ranking only.

## Verification

```sh
python -B -m unittest discover -s draftfit/research/tests -p 'test_modality_studies*.py' -v
```

Mac arm64, Python 3.12.8, CPU only, base `721a6f8`: 33 tests passed.
All 44 zero-argument exercises returned nonempty dictionaries twice with
identical strict JSON results. Tests include interrupted merges, stale
prefix recovery, cache lifetime, field revisions, branch isolation,
controller thresholds and analytic gradients.

### Tiny fitting controls

Each run starts at zero and updates two affine parameters in memory for
128 full-batch steps at learning rate 0.08 on fixed synthetic rows. The
control is the same head with zero updates. Numbers are training losses
on those rows. Losses use different reductions; compare only within rows.

| Study and fitted quantity | Initial | Final |
| --- | ---: | ---: |
| NextLat auxiliary projection | 0.3838758 | 0.0003949939 |
| Next Forcing valid-frame velocity | 19.75 | 1.651529 |
| MMFlash binary draft | 1.728747 | 0.3196469 |
| Draft Forcing synthetic verifier | 0.203125 | 1.549605e-07 |
| RA-RT rollout projection | 0.5016401 | 0.007592411 |
| MSMTP binary offset head | 4.158883 | 0.4339676 |
| VistaSpec rank-one response correction (fixed gates) | 0.6212678 | 0.2027031 |

## Component index

Each study links to its versioned paper. Call `STUDIES[id]()` to replay the listed case,
or import the module and call the named component with your own inputs.
The number is the original zero-based inventory index. The optional
source link points to inspected repository material, pinned to the
revision checked. That material can cover a related part of the system;
a link does not imply author verification, parity or execution of that
repository. The implementations here are independent. The Speculative
Listening repository is a title match. For SpecWM and SAG only project
material was available in the inspected snapshots. The VenusOCR client
does not implement the PTPv2 training algorithm.

Inputs such as model callbacks, aligned key/value probes, valid probability
rows, codebook vectors, target draws and readiness estimates are supplied.
A trace can replay data dependencies without running a parallel kernel.
Approximate gates, tool candidates, video continuations and simulated
actions make no distribution, real-world safety or latency guarantee.
These are component checks. No paper-scale model training, downloaded
weights, real audio, image generation, device control, serving, CUDA
or NVIDIA experiments ran. The last column lists follow-up work.

| # | Study and paper | Component | Scope | CPU check | Remaining |
| ---: | --- | --- | --- | --- | --- |
| 1 | [MSD (2505.14260v2)](https://arxiv.org/abs/2505.14260v2) ([source](https://github.com/Lyn-Lucy/MSD/blob/fa0fe926d1c981c8b27f46dd5bdb4ed1725ce5d4/EAGLE/eagle/model/visual_compression.py)) | [`vision.compress`](vision.py) | Single Lloyd assignment with fixed seed indices and uncompressed text positions | Two cluster means and true offset 4 | Train the multimodal draft and compare LLaVA full vs compressed KV on NVIDIA |
| 2 | [SpecPrune-VLA (2509.05614v4)](https://arxiv.org/abs/2509.05614v4) ([source](https://github.com/alexwhz-sjtu/SpecPrune-VLA/blob/be7cf27f0fa7c00df99147dbeeb9b047ca2688e9/openvla-oft/experiments/robot/spec_prune_vla.py)) | [`vision.prune`](vision.py) | Single-head inverse entropy, sigmoid rank EMA and motion budgets (5–11) | Ascending vs descending displacement changes retained count | Run static and layerwise pruning with OpenVLA-OFT on LIBERO on NVIDIA |
| 3 | [FreeDave (2510.00294v4)](https://arxiv.org/abs/2510.00294v4) ([source](https://github.com/cychomatica/FreeDave/blob/806883355c5db3de22310fc8abad039a6e47be1f/generation/core.py)) | [`sequence.unmask_round`](sequence.py) | Static confidence-ordered diffusion states and one-step merge checks | Changed unmask order stops the merge despite matching labels | Check LLaDA static path equality and block-tree attention latency on NVIDIA |
| 5 | [NextLat (2511.05963v7)](https://arxiv.org/abs/2511.05963v7) ([source](https://github.com/JaydenTeoh/NextLat/blob/a9dbf19c612f01b0776ead426e85014ceb2922a1/models/model_nextlat.py)) | [`learning.latent_objective`](learning.py) | Scalar next-hidden SmoothL1 and forward KL with a frozen binary projection | Analytic gradient against central difference | Train the Transformer with next-token and auxiliary losses and evaluate world-state probes on NVIDIA |
| 6 | [TS-DP (2512.15773v2)](https://arxiv.org/abs/2512.15773v2) ([source](https://github.com/ChildTang/TS-DP/blob/d26d8c8e2dc78e864dec42b0e795ea7d7c656c1c/diffusion_policy/policy/speculative_decoding.py)) | [`world.couple`](world.py) | Isotropic Gaussian ratio with fixed cutoff and reflection at a supplied scale | Orthogonal noise survives rejection | Fit the PPO horizon controller and run diffusion policy rollouts on NVIDIA |
| 16 | [Murmur (2606.01483v2)](https://arxiv.org/abs/2606.01483v2) ([source](https://github.com/uw-syfi/Murmur/blob/c9a1ee5fec49995d7c606273f6370e237c436918/murmur/drafting/vllm_proposer.py)) | [`sequence.transcript_draft`](sequence.py) | Timestamped one-token words, suffix lookup and small exact speaker assignment | Repeated phrase and overlapping speaker assignment | Run Whisper plus long-context ASR with VAD, format drafts and WER on NVIDIA H100 |
| 18 | [Next Forcing (2606.11187v2)](https://arxiv.org/abs/2606.11187v2) ([source](https://github.com/gangweix/next-forcing/blob/36c60d49fbbea429453762754adde1095fcc87e4/wan_va/mcp.py)) | [`world.chunk_targets`](world.py) | Shifted scalar frames, masked terminal padding and time-shifted flow targets | Invalid future frames excluded from fitting | Train chained video MCP heads and evaluate RoboTwin rollouts on NVIDIA |
| 37 | [Interactive video sampling (2610.20556v2)](https://arxiv.org/abs/2610.20556v2) ([source](https://github.com/Yubo-Shankui/SpeculativeSampling/blob/f2bf3824272d80a555208c49e38e0970f647049e/speculative_sampling/core/controller.py)) | [`world.splice`](world.py) | Earliest feasible condition switch with supplied readiness and full replacement chunk | Missed deadline defers replacement | Measure DiT and VAE readiness, display deadlines and update quality on NVIDIA |
| 50 | [GUIFlow (2610.34959v1)](https://arxiv.org/abs/2610.34959v1) | [`vision.token_lease`](vision.py) | Position-aligned source probes and TokenLease residual-mass budget (4–5) | Age, pixel changes and zero budget force refresh | Implement RoPE injection and sparse vision refresh; replay GUI traces on NVIDIA |
| 51 | [LOCUS (2610.35053v1)](https://arxiv.org/abs/2610.35053v1) ([source](https://github.com/muhammad-talha-ad/LOCUS/blob/e8687aa012aed3006ad351d5f8c2a0e8ce4b957c/locus/models/draft_verify.py)) | [`sequence.settle_box`](sequence.py) | Fixed four-coordinate grammar, Jacobi repair and capped greedy completion | Fallback regenerates a stale suffix | Train the box head and test tokenized RefCOCO grounding and fallback on NVIDIA |
| 66 | [Load-adaptive VLM decoding (2611.01617v2)](https://arxiv.org/abs/2611.01617v2) | [`vision.evidence`](vision.py) | Single-head per-key int8 scoring and cross-layer vote with score tie break (9–11) | Repeated nominations beat a single large score | Train confidence heads and benchmark load-dependent tree and chain allocation on NVIDIA |
| 77 | [RECAP (2611.05894v1)](https://arxiv.org/abs/2611.05894v1) ([source](https://github.com/Senmo996/RECAP-official-code/blob/42417fb9c45026d7cc76d6a2e9efc4962c9a8148/src/recap/memory.py)) | [`vision.PredictionMemory`](vision.py) | Top-k U/C/G updates, entropy fusion and request reset | First duplicate wins; reset retains unigram only | Integrate suffix and tree verification with a VLM and measure stream reuse on NVIDIA |
| 80 | [Speculative Listening (2611.06982v1)](https://arxiv.org/abs/2611.06982v1) ([source](https://github.com/petrichor20211/Speculative-Listening/blob/c8b562d6a043fe3fbda4d1b7bdfea7ce87b19c01/src/speculator.py)) | [`sequence.pool_draft`](sequence.py) | Session hypothesis lookup, longest suffix before recency and stop clipping | Older longer match wins and stops at boundary | Verify silence and runner-up branches against real duplex audio on NVIDIA |
| 89 | [M5-TTS (2611.10162v1)](https://arxiv.org/abs/2611.10162v1) ([source](https://github.com/ASLP-lab/M5-TTS/blob/7b82cece14214243c444ae857260b60f41c169b7/m5/model/model.py)) | [`sequence.codec_frames`](sequence.py) | Temporal and within-frame callback schedule for 16 codebooks | Local history resets while temporal history persists | Train the speech LM with a real codec; measure multilingual speech quality and Xeon four-core streaming |
| 90 | [Zora (2611.11098v2)](https://arxiv.org/abs/2611.11098v2) | [`actions.retrieval_gate`](actions.py) | Seven-axis extrapolation, dynamic roughness and weighted consensus (2–9) | Conflict requires verification; smooth motion bypasses it | Replay retrieved LIBERO candidates on NVIDIA Thor and evaluate the proposed hardware simulator |
| 97 | [MMFlash (2611.18482v1)](https://arxiv.org/abs/2611.18482v1) ([source](https://github.com/fscdc/MMFlash/blob/5b3fa3fe28f5bc6d7dfe75934a156c52b865dc8c/specforge/algorithms/common/mmflash_model.py)) | [`learning.mm_objective`](learning.py) | Paired visual KL quantile, entropy and detached survival-weighted token loss (1–4) | Closed-form two-position gradient and zero visual bonus | Regenerate VLM responses and test dense vs sparse video context on NVIDIA |
| 103 | [VisHead-Spec (2611.21839v1)](https://arxiv.org/abs/2611.21839v1) | [`vision.routed_heads`](vision.py) | Within-layer conditional add-one and remove-one acceptance-length rankings | Opposite rankings for the two layers | Profile holdout head masks and fine-tune routed Qwen3-VL draft on NVIDIA |
| 105 | [VSpark (2611.22666v1)](https://arxiv.org/abs/2611.22666v1) | [`actions.error_moment`](actions.py) | Uncentered 6D block-substitution error second moment | Constant nonzero shift retains nonzero variance about zero | Collect perturbed simulator labels and test correction-tree recycling on NVIDIA RTX 4090 |
| 107 | [Sightline (2611.23807v1)](https://arxiv.org/abs/2611.23807v1) ([source](https://github.com/LiZaiyuan0619/Sightline/blob/f93c2fb55cabf3ec9276c7ab1d2424c891a217f8/sightline/verify.py)) | [`image.prefix_tree`](image.py) | Best-first SVG prefix allocation under independent position distributions | High-probability descendant precedes low-probability sibling | Train long-window SVG heads and verify greedy and sampled rendering on NVIDIA |
| 108 | [Vanguard (2611.23917v1)](https://arxiv.org/abs/2611.23917v1) | [`agents.cascade`](agents.py) | Deduplicated action scoring with threshold and lazy fallback | Duplicate scored once; low score invokes target | Run screenshot judge and target fallback on Mind2Web and AndroidControl with NVIDIA A6000s |
| 111 | [WAMotor (2611.25413v1)](https://arxiv.org/abs/2611.25413v1) ([source](https://github.com/Overdue-Lin/WAMotor/blob/398fe7b1fa869705f75e33e443bb70705fa42599/README.md)) | [`world.weighted_reuse`](world.py) | Median-step scaled maximum per-token velocity MSE (6) | Doubling interval quadruples local score and stops reuse | Compare warm-up and full adaptive denoising on LIBERO and RoboTwin on NVIDIA |
| 114 | [SpecWM (2611.26211v1)](https://arxiv.org/abs/2611.26211v1) ([source](https://github.com/MAIR-Lab-HUST/SpecWM/blob/4d2fbf64c07f8f8bbac4840d68418af20fcc09aa/README.md)) | [`world.probe`](world.py) | Aligned last-stage clean probe, normalized L1 and one-step refine (4–6) | Refine avoids regeneration; high error replays sampler | Run LingBot interpolation, burst fallback and multistep camera-change refinement on NVIDIA |
| 122 | [T2ISpec (2611.29029v1)](https://arxiv.org/abs/2611.29029v1) ([source](https://github.com/zyfzs0/T2ISPEC/blob/e3e6434c1c77ed73621d7f1acf47e66231990a7d/TopicRoute/src/topicroute/policies/janus.py)) | [`image.janus_window`](image.py) | Frozen Janus topic policy with supplied classifier result and hash byte | Bucket 159 vs 160 changes routing | Run seven-topic prompt set with native Janus and diffusion policies on NVIDIA; compare quality and latency |
| 123 | [Fill in the Blanks (2611.29460v1)](https://arxiv.org/abs/2611.29460v1) | [`sequence.schema_values`](sequence.py) | Parallel-field CTC collapse on supplied full revisions with quote-aware continuation | Repeats, revised prefix and independent field closure | Train count and extraction adapters; test real document F1 and AR fallback on NVIDIA |
| 126 | [Draft Forcing (2611.30328v2)](https://arxiv.org/abs/2611.30328v2) ([source](https://github.com/SJTU-DENG-Lab/DraftForcing/blob/e222fdb4c6600cefa6caa504340dc3a6a6f53c33/14B/src/scorer_training.py)) | [`learning.verifier_labels`](learning.py) | Per-frame relative RMSE, complementary empirical CDF and SmoothL1 verifier (3.6–3.8) | Low and high errors map to opposite score extremes | Train video adapters and on-policy verifier; measure accumulated error on NVIDIA |
| 127 | [CGSpec (2611.30455v1)](https://arxiv.org/abs/2611.30455v1) | [`agents.control`](agents.py) | Union-aligned JS mismatch, nonlinear scale, EMA and recovery (6–11) | Disjoint supports hit floor and success recovers gradually | Exercise nomination tree and multi-client return scheduling on networked NVIDIA edge and server hardware |
| 128 | [SAO (2611.30704v1)](https://arxiv.org/abs/2611.30704v1) | [`image.ordering_cost`](image.py) | All sliding-window conditional-TV rejection cost (15–17); exact tiny permutation search | Later overlapping start contributes to cost | Estimate influence on image rollouts and compare scalable order search and sampling on NVIDIA |
| 133 | [VenusOCR2.0 (2611.32617v1)](https://arxiv.org/abs/2611.32617v1) ([source](https://github.com/flow3rdown/VenusOCR/blob/08ee8bcd18c0956b8e152543a3388957908da758/venusocr/models/vlm.py)) | [`sequence.ptp_visibility`](sequence.py) | PTPv2 document-bounded verifier prefix and causal anchor/mask positions | No cross-document or future query visibility | Train PTPv2 and test mixed-resolution OCR, rejected KV rollback and table parsing on NVIDIA |
| 134 | [SIDECAR (2611.32855v1)](https://arxiv.org/abs/2611.32855v1) | [`sequence.certify`](sequence.py) | Fixed-length constrained catalog trie, free singletons, frontier bound and limited expansion | Unseen winner prevents premature certification | Compare catalog-scale batched tree passes with constrained beam and exhaustive rankings on NVIDIA |
| 138 | [Joint supervision (2611.34091v1)](https://arxiv.org/abs/2611.34091v1) | [`vision.joint_risks`](vision.py) | Signed paired distribution differences and text, response and total TV risks | Equal joint outputs conceal two large risks | Rank normalized multimodal and text pools, retrain EAGLE and evaluate mixture controls on NVIDIA |
| 140 | [ShowNow (2611.34693v1)](https://arxiv.org/abs/2611.34693v1) ([source](https://github.com/showlab/ShowNow/blob/132e1780069c90a3be12c566336506ab757e0d9e/shownow/tree/tree_samplers.py)) | [`world.branch_attention`](world.py) | Stable split softmax for shared history and branch-local scalar values | Large sibling logit cannot leak to another branch | Distill video student and measure actual action-to-display latency on NVIDIA H100 |
| 144 | [SAG (2611.36009v1)](https://arxiv.org/abs/2611.36009v1) ([source](https://github.com/Griseo-Kaslana/SAG/blob/46b3877bbd92fa9b36c0ad0c53b19092e45b35c7/README.md)) | [`actions.sag_window`](actions.py) | Fixed velocity Euler drafts, step-scaled L2 gate and first correction (6) | Corrected state discards later speculative steps | Run residual and stochastic coupling variants on NVIDIA with LIBERO and compare task success |
| 145 | [TrailBlazer-R (2611.36064v1)](https://arxiv.org/abs/2611.36064v1) ([source](https://github.com/DanileHaibo/Trailblazer-R/blob/36562870753a1ac6bd4a8509a6aaa3f7976e6ee2/rynnvla/gate.py)) | [`actions.robot_prefix`](actions.py) | Atomic decoded action prefix with component tolerances and gripper sign | Gripper mismatch alone terminates prefix | Train three action heads and compare native serialization and fallback in robotic simulation on NVIDIA |
| 146 | [SpecGUI (2611.36290v1)](https://arxiv.org/abs/2611.36290v1) | [`agents.allocate`](agents.py) | Survival-optimal remaining budget after shared prefix, smoothed retrieval counts (2) | Budget shifts to retrieval after weak draft confidence | Integrate schema traversal, screenshot pruning and target tree verification on NVIDIA |
| 147 | [SAVE-WAM (2611.36361v1)](https://arxiv.org/abs/2611.36361v1) | [`actions.feedback`](actions.py) | Offset-aligned segment noise and one-step field residual under updated observation (9–11) | Offset changes replanning decision | Run ahead verification on asynchronous NVIDIA policy server with simulator feedback |
| 158 | [ReCue (2611.40301v1)](https://arxiv.org/abs/2611.40301v1) ([source](https://github.com/whucs21Mzy/ReCue/blob/41f762e5d03058cef5ec3981f0f55421dcaab91e/recue/ranking.py)) | [`vision.rerank`](vision.py) | Root residual transport and reciprocal-rank fusion over unique candidates | Current image changes hidden winner | Train missing-root head and benchmark recycled trees and kernel costs on NVIDIA |
| 159 | [RA-RT (2611.40946v1)](https://arxiv.org/abs/2611.40946v1) | [`learning.mtp_objective`](learning.py) | Four-position forward KL on supplied binary rollout targets with geometric decay (11) | Fourth gradient scaled by 0.7 cubed | Train merged-student MTP head, test six-step rejection and asynchronous skill dispatch on NVIDIA |
| 165 | [Trailblazer-AD (2612.01806v1)](https://arxiv.org/abs/2612.01806v1) ([source](https://github.com/DanileHaibo/Trailblazer-AD/blob/4aaa5d00ee7f8cbc0a1e6f854b9afb110093003a/trajspec/accept.py)) | [`actions.trajectory_prefix`](actions.py) | Per-axis waypoint prefix with optional wrapped heading | Angle wrap allowed; longitudinal violation halts path | Train motion head and verify trajectories and AR completion on driving data on NVIDIA |
| 175 | [SpecWAM (2612.05210v1)](https://arxiv.org/abs/2612.05210v1) | [`actions.check_redraw`](actions.py) | Shared-noise two-level correction with early motion-only maximum RMS gate (7) | Grip-only discrepancy ignored; large motion selects redraw | Train video-conditioned LoRA and execute both rows in one teacher batch on NVIDIA |
| 180 | [MSMTP (2612.06192v1)](https://arxiv.org/abs/2612.06192v1) ([source](https://github.com/hanyxu/MSMTP/blob/065babc3c78638014dea1ae44878351d6b88ec41/CosyVoice2-MSMTP/cosyvoice/llm/llm_cosy2_mtp.py)) | [`sequence.speech_spans`](sequence.py) | In-place speech masking and binary anchor plus offset prediction supervision | Missing successor rejected and clean labels retained | Train speech backbone and split heads; measure direct commit quality and KV cleanup on NVIDIA |
| 182 | [FlexJacobi (2612.08149v2)](https://arxiv.org/abs/2612.08149v2) | [`image.topology`](image.py) | VTS log prefix priority and truncated auxiliary budget (1) | Deeper branch wins; last continuation shortened | Add history-guided entry selection and benchmark Jacobi image generation on NVIDIA |
| 186 | [EAAR (2612.09566v1)](https://arxiv.org/abs/2612.09566v1) | [`image.quality_gate`](image.py) | Quality-mode entropy schedule, cosine neighborhood and probability mass gate (10–13) | Mass and geometry independently veto substitution | Compare quality and fast modes on real visual codebooks and generated images on NVIDIA |
| 196 | [VistaSpec (2612.14598v1)](https://arxiv.org/abs/2612.14598v1) ([source](https://github.com/Senmo996/VistaSpec-official-code/blob/7aeb627494b640613cc74694359e65feb64d1121/scripts/method/train_visual_rectifier.py)) | [`vision.compact`](vision.py) | Whole-turn draft gather and dense positions; rank-one gated reply rectification (2–4) | System prefix retained and old turn removed | Train full visual rectifier, physically compact draft KV and measure long agent rollouts on NVIDIA |
| 199 | [RRSD (2612.16102v1)](https://arxiv.org/abs/2612.16102v1) | [`image.replace_rejected`](image.py) | Pre-sampled target first hits, corrected prefix replay boundary and stale suffix deferral | First miss corrects; later miss after replacement defers | Run stochastic resampling, actual KV repair and image quality ablations on NVIDIA |
