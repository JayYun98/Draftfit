# CPU paper checks and hardware queue — 2026-12-12

**199 current components and two historical calculations** ran on the Mac. The
[raw results](paper-studies-20261212.json) include every example keyed by exact arXiv
revision. A component may be a loss, a conditional probability law, an oracle with
supplied predictions, a trace decision, or a measurement protocol. None establishes
end-to-end reproduction, author-code parity, real accelerator speed or model quality.
CASCADE and LPAVR were withdrawn at v2; only v1 calculations are retained, separately flagged.

Run the [recipe](../../../examples/configs/research/paper-study.yaml) with the ID in
the table. Source guides: [numerical and trace](https://github.com/JayYun98/Draftfit/blob/dev/draftfit/research/papers/reference_studies/README.md),
[training](https://github.com/JayYun98/Draftfit/blob/dev/draftfit/research/papers/training_studies/README.md),
[modality](https://github.com/JayYun98/Draftfit/blob/dev/draftfit/research/papers/modality_studies/README.md).
Sixteen training comparisons used 120 updates. Seven modality exercises used 128.
Those fits check small constructed problems; each uses its own metric. Other exercises
include arithmetic and trace replays that do not train a model.

**DFly2 correction (December 13):** The archived DFly2 JSON labeled positions
selected by the draft query as target indices. Its shared-read error does not
validate target index sharing. The current recipe replays a fixed target selection.
The [two-layer comparison](https://github.com/JayYun98/Draftfit/pull/41#issuecomment-7672634164)
checks the layer pairing on a reduced CPU target and synthetic pages.

**AdaTree correction (December 13):** The archived example returned the previous
depth on a cost increase. The [reference loop](https://github.com/snu-comparch/AdaTree/blob/dba22c6cd08560e2de5f10d701963216eac7ff73/model/cnets.py#L1344-L1371)
uses the budget at the stopping depth. With one full-tree budget per depth, the
example now returns two nodes and 1.75 / 2 = 0.875 expected tokens per time unit.
This checks stopping only, without fitting a cost model or searching a budget grid.

## Controlled text check

With three seeds, the greedy multi-draft proposal increased the theoretical
single-position acceptance from 0.730 to 0.866 (two slots) and 0.945 (four).
Verification work also grows. Raising proposal probabilities to power 1.25 before
normalizing reduced single-slot overlap in every seed. Relaxing verification increased
mean committed bytes from 2.42 to 3.21 but changed the strict output on **261/768**
blocks. The 768 observations reuse 256 validation prefixes across seeds.

| Seed | Target / draft NLL | One / two / four slots | Power 1.25 | Strict / relaxed committed | Changed blocks |
| --- | --- | --- | --- | --- | --- |
| 17 | 2.140 / 2.294 | .733 / .868 / .945 | .724 | 2.555 / 3.305 | 84 |
| 29 | 2.080 / 2.233 | .739 / .875 / .950 | .735 | 2.406 / 3.320 | 92 |
| 43 | 2.112 / 2.232 | .718 / .856 / .941 | .717 | 2.297 / 3.020 | 85 |

Use the train and validation parquet files from
[WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1).
The probe verifies both file hashes and runs entirely in memory.

```sh
OMP_NUM_THREADS=1 python -m draftfit.research.papers.reference_studies.byte_probe /path/to/wikitext-2-raw-v1
```

Each MLP sees the previous 8 or 2 bytes, a 12-dimensional embedding per byte and a tanh
hidden layer of width 96 or 32. Fresh AdamW fits use 512 steps, batch 256, identical
sample indices, learning rate .006 and unit gradient clipping. Take the first 1,024
training and 256 validation rows with at least 128 stripped UTF-8 bytes, dropping
duplicate 32-byte prefixes across both splits. NLL and acceptance use byte 33.
Multi-draft acceptance is the exact greedy proposal formula, not measured tree yield.
For the separate greedy block comparison, use four draft bytes and five target rows,
including the correction or bonus. ASD uses .5 regret per block, .25 gate and one
exception. Compare up to the strict output length. No time or task score is inferred.

## Direct reference comparisons

We ran isolated upstream functions on the same constructed inputs as the Mac
references. No upstream source was copied into the package. These comparisons
cover individual functions, not the original engines.

| Reference | Cases | Before correction | Final |
| --- | ---: | ---: | ---: |
| [ASD choose_prefix](https://github.com/Kissmetothemoon/ASD/blob/e00fd75eff9209969d3b23ac364bb320003b962a/src/asd/budget.py) | 512 | 14 mismatches | 0 |
| [CurveK throughput argmax](https://github.com/Alibaba-VELLDEPTH/CurveK/blob/cbe39e345e1dd1142846306a450c63d7f56e68b8/curvek_patches/vllm/v1/spec_decode/curvek_controller.py) | 512 | 0 | 0 |
| [KV Reduce symmetric vector and grouped channel](https://github.com/sgdescent/KV_Reduce/blob/e242bbcd7b382ad8e9d73fe46f560b252a8cf9b7/kv_reduce/kv_cache_quantization.py) | 1,024 | 214 mismatches | 0 |

Python Random seed 117, 512 trials. ASD used one to ten draft tokens, three logits
per position on the 0.0–0.5 grid (step 0.1), budgets 0/0.1/0.2/0.4/1 and caps 0/1/3.
We checked prefix length and budget spent (absolute tolerance 1e-8). A zero gate
requires strict identity even on ties; the upstream budget check allows 1e-9 rounding.
CurveK used eight depth estimates in quarter-token increments and costs 0.1/0.25/0.5.
Each trial also compared both quantization axes on a 4 × 8 matrix with 2/3/4/8/16
bits (absolute tolerance 1e-6). The 16-bit path must bypass quantization.

## Follow-up inventory

These are proposed validation environments, not a list of hardware prerequisites for
the CPU examples. **178** are collected for NVIDIA model, kernel, modality, training
or distributed evaluation. Ten need CPU or application work first; eleven have
different hardware targets. The last two are excluded from the queue.
No GPU job was launched. Many rows require implementation beyond the component,
access to weights, training data, or instrumentation before benchmarking.

Start with one small compatible model, batch one and 32 paired prefixes on a single
device. Pin model, tokenizer, draft, precision, kernel and driver revisions. Require
token equality for greedy lossless paths or distribution checks for stochastic ones,
then vary batch and context. For approximate methods pair quality with speed.
Record warm-up, three timed repetitions, peak memory, committed tokens/s and p95.
Do not infer multi-device scaling from a single GPU; provision only after measuring
memory and confirming transport, device count and deployment budget. For training,
match initialization, samples and step budget, and hold out the evaluation split.

### NVIDIA model replay (67)

| Revision | Component | Outstanding work |
| --- | --- | --- |
| [2502.18779v2](https://arxiv.org/abs/2502.18779v2) | greedy_optimum | Run greedy-tail verifier against equal-width independent sampling; count target calls. |
| [2601.21744v2](https://arxiv.org/abs/2601.21744v2) | temporal | Calibrate the expert cutoff and measure token accuracy. |
| [2601.23180v2](https://arxiv.org/abs/2601.23180v2) | trispec | Train proxy adapter and measure fallback rate, latency and quality. |
| [2605.04543v2](https://arxiv.org/abs/2605.04543v2) | univer | Validate postorder traversal and Triton tree allocation against exhaustive paths. |
| [2605.09329v3](https://arxiv.org/abs/2605.09329v3) | tts | Fit request-local draft parameters on long rollouts; track rollback. |
| [2605.30580v3](https://arxiv.org/abs/2605.30580v3) | multilingual | Match language strata and compare draft TV with actual rejection. |
| [2606.10820v3](https://arxiv.org/abs/2606.10820v3) | forcing | Distill progressive blocks and test verifier-free decoding quality. |
| [2606.11552v3](https://arxiv.org/abs/2606.11552v3) | chain_reward | Fit decay, first-error and chain objectives against the same DFlash initialization. |
| [2608.02438v2](https://arxiv.org/abs/2608.02438v2) | xpress | Run trained refiner on vLLM with matched EOS and Jacobi iterations. |
| [2608.03447v4](https://arxiv.org/abs/2608.03447v4) | asd | Sweep regret caps with paired quality and strict controls. |
| [2608.22788v3](https://arxiv.org/abs/2608.22788v3) | tail_sieve | Fit remaining-length predictions and measure synchronized rollout tail. |
| [2608.30427v2](https://arxiv.org/abs/2608.30427v2) | ceiling | Compare longer blocks at matched cost; measure uncensored acceptance. |
| [2609.21827v2](https://arxiv.org/abs/2609.21827v2) | rheo | Compare proxy-pruned trees with exact target sampling and shared budgets. |
| [2609.37029v2](https://arxiv.org/abs/2609.37029v2) | longspark | Train summary queries, window and Markov head on long contexts. |
| [2610.02665v2](https://arxiv.org/abs/2610.02665v2) | continuous | Fit the continuous denoiser and evaluate sampling steps versus quality. |
| [2610.21594v2](https://arxiv.org/abs/2610.21594v2) | pause | Fit the lookahead drafter; test pause and recovery against full-depth tokens. |
| [2610.22543v2](https://arxiv.org/abs/2610.22543v2) | spot | Replay shared-noise reveal sets on a diffusion target. |
| [2610.24993v3](https://arxiv.org/abs/2610.24993v3) | break_even | Train context mixer with matched data and measure all step costs. |
| [2610.25004v2](https://arxiv.org/abs/2610.25004v2) | uploop | Check shallow confidence stop and full-depth generation on UpLoop. |
| [2610.31439v1](https://arxiv.org/abs/2610.31439v1) | stan | Train on disjoint graph families; measure shortest path validity. |
| [2610.31819v1](https://arxiv.org/abs/2610.31819v1) | lenient | Jointly sweep denoising effort and leniency with measured quality. |
| [2610.33368v1](https://arxiv.org/abs/2610.33368v1) | guided_mis | Evaluate step rewards and effective sample size with multiple draft models. |
| [2610.33379v1](https://arxiv.org/abs/2610.33379v1) | packed | Compare one-call packed masks, cache positions and emitted tokens. |
| [2610.34436v2](https://arxiv.org/abs/2610.34436v2) | ripe | Compare physical KV retention and tail errors across looped targets. |
| [2610.35804v1](https://arxiv.org/abs/2610.35804v1) | reveal | Distill reveal order and measure quality at fixed denoising calls. |
| [2610.38095v1](https://arxiv.org/abs/2610.38095v1) | boost | Fit a frozen-backbone boosting head and test native recurrent rollback. |
| [2610.40847v1](https://arxiv.org/abs/2610.40847v1) | markov_gap | Estimate conditional gap versus recurrent latent heads on held-out text. |
| [2610.41177v2](https://arxiv.org/abs/2610.41177v2) | trace_spec | Match segment budgets, replay identical histories and run dynamic episodes. |
| [2611.02297v1](https://arxiv.org/abs/2611.02297v1) | factorspec | Compile live schemas; check global completion and CPU worker throughput. |
| [2611.05345v1](https://arxiv.org/abs/2611.05345v1) | adversarial | Train critical-window preferences and test decisions under matched precision. |
| [2611.05724v1](https://arxiv.org/abs/2611.05724v1) | reconsider | Train halted heads, test batched reconsideration under fixed node budgets. |
| [2611.07263v1](https://arxiv.org/abs/2611.07263v1) | hyflash | Test persistent writes, fused attention and memory scaling on a hybrid drafter. |
| [2611.08362v1](https://arxiv.org/abs/2611.08362v1) | ctmc | Check exact marked trajectories and wall time with real denoisers. |
| [2611.08669v1](https://arxiv.org/abs/2611.08669v1) | chain_flow | Fit latent encoder and transport; compare one versus two inference steps. |
| [2611.12464v1](https://arxiv.org/abs/2611.12464v1) | phrase_tree | Train the phrase head and verify expanded trie paths on a frozen target. |
| [2611.19649v1](https://arxiv.org/abs/2611.19649v1) | fill | Time mixed-depth admission and verify copy candidates on full loops. |
| [2611.19896v1](https://arxiv.org/abs/2611.19896v1) | skim | Exercise intermediate repair and shared-noise final token equality. |
| [2611.20771v1](https://arxiv.org/abs/2611.20771v1) | bolt | Run both reasoning modes with DFlash on and off at identical precision. |
| [2611.24301v1](https://arxiv.org/abs/2611.24301v1) | loop_cache | Compare rotating speculative KV with canonical recompute across steps. |
| [2611.24636v1](https://arxiv.org/abs/2611.24636v1) | clover | Train or load the dual-mode backbone and test self-verification. |
| [2611.25436v1](https://arxiv.org/abs/2611.25436v1) | raptor | Close the rejection feedback loop and measure depth and width response. |
| [2611.27217v1](https://arxiv.org/abs/2611.27217v1) | copyro | Inject hints, fit reliability features and compare with direct copy. |
| [2611.28227v1](https://arxiv.org/abs/2611.28227v1) | feedback | Train the feedback projection and check iterative verification convergence. |
| [2611.28349v2](https://arxiv.org/abs/2611.28349v2) | grammar_draft | Exercise tokenizer boundaries and rollback on mixed structured batches. |
| [2611.31966v1](https://arxiv.org/abs/2611.31966v1) | dual_mtp | Train with masked prefixes and score later blocks after generated histories. |
| [2611.32269v1](https://arxiv.org/abs/2611.32269v1) | pando | Replay coupled Gumbels through full trees; test target distribution and cost. |
| [2611.33896v1](https://arxiv.org/abs/2611.33896v1) | floodgates | Train single-loop adapters and test elastic refinement at multiple depths. |
| [2611.34010v2](https://arxiv.org/abs/2611.34010v2) | asym_example | Run unequal prompts with independent KV caches and exact residual sampling. |
| [2611.34492v1](https://arxiv.org/abs/2611.34492v1) | flying_start | Fit multidimensional warm starts; measure convergence versus a cold start. |
| [2611.38571v1](https://arxiv.org/abs/2611.38571v1) | trex | Fit private native MTP heads and audit solver correctness. |
| [2611.38572v1](https://arxiv.org/abs/2611.38572v1) | adatree | Fit latency model and compare depth stopping under online load. |
| [2611.40037v1](https://arxiv.org/abs/2611.40037v1) | automaton | Test branch-local online automaton and full-depth lookahead recovery. |
| [2612.00644v1](https://arxiv.org/abs/2612.00644v1) | spec_router | Train payoff predictors and calibrate costs per deployment. |
| [2612.00989v1](https://arxiv.org/abs/2612.00989v1) | speculative_loop | Compare residual state reuse and full verification against matched AR. |
| [2612.01575v1](https://arxiv.org/abs/2612.01575v1) | domino | Train GRU and parallel ASR head; compare transcripts and latency. |
| [2612.01605v1](https://arxiv.org/abs/2612.01605v1) | pan | Benchmark offset-based proposals on held-out corrections. |
| [2612.03418v1](https://arxiv.org/abs/2612.03418v1) | loop_d | Train mask-only adapters and test the integrated LoopAhead schedule. |
| [2612.03576v1](https://arxiv.org/abs/2612.03576v1) | far_context | Capture retrieval heads; evaluate evidence distance at fixed input length. |
| [2612.04814v1](https://arxiv.org/abs/2612.04814v1) | dstreamer | Train the in-model adapter and measure synchronized rollout throughput. |
| [2612.04869v1](https://arxiv.org/abs/2612.04869v1) | budget_law | Compare cross-entropy and TV predictions with realized tree depths. |
| [2612.05048v1](https://arxiv.org/abs/2612.05048v1) | span_null | Fit grouped-state native span drafter; compare null-key ablation. |
| [2612.05507v1](https://arxiv.org/abs/2612.05507v1) | vai | Refresh shared heads using policy rollouts and verify domain retention. |
| [2612.05672v1](https://arxiv.org/abs/2612.05672v1) | subnet | Materialize pruned subnetworks and measure adaptive routing costs. |
| [2612.09298v1](https://arxiv.org/abs/2612.09298v1) | reuse_router | Train the copy predictor; test approximate prefill separately. |
| [2612.10513v1](https://arxiv.org/abs/2612.10513v1) | loop_seer | Remap hidden taps and measure batch-level expert union and speed. |
| [2612.11533v1](https://arxiv.org/abs/2612.11533v1) | loop_max | Train shared-KV block heads; test layerwise cache equality. |
| [2612.14213v1](https://arxiv.org/abs/2612.14213v1) | tess | Measure template fallback and tokenizer boundaries with mixed tool output. |

### NVIDIA kernels (36)

| Revision | Component | Outstanding work |
| --- | --- | --- |
| [2510.10302v3](https://arxiv.org/abs/2510.10302v3) | sp_moe | Replay prefetch misses, transfer overlap and suffix eviction. |
| [2605.19049v3](https://arxiv.org/abs/2605.19049v3) | kvbuffer | Integrate fold into Pie or SGLang and measure buffer traffic. |
| [2607.21535v2](https://arxiv.org/abs/2607.21535v2) | window_mtp | Replay native and ring MTP on B200, including online load. |
| [2608.01651v2](https://arxiv.org/abs/2608.01651v2) | twig | Implement parallel factorization and verify state restoration on hybrid recurrent layers. |
| [2608.08097v2](https://arxiv.org/abs/2608.08097v2) | oasiskv | Profile lookahead retrieval, host transfer and sparse attention quality. |
| [2609.33184v2](https://arxiv.org/abs/2609.33184v2) | merge_attention | Measure CPU attention overlap and target-priority transfers. |
| [2609.39972v2](https://arxiv.org/abs/2609.39972v2) | ubtree | Train selector and compare tree recall with unigram-only control. |
| [2610.09025v3](https://arxiv.org/abs/2610.09025v3) | spin | Maintain both EMA banks and test refresh against full indexing. |
| [2610.34440v1](https://arxiv.org/abs/2610.34440v1) | kernel_cost | Profile requested bytes and effective bandwidth by kernel and batch. |
| [2610.34721v1](https://arxiv.org/abs/2610.34721v1) | psr | Replay logical cache routing with varied transfer delays and quality checks. |
| [2610.38981v1](https://arxiv.org/abs/2610.38981v1) | ipf | Capture routing overlaps and compare predicted expert count and HBM reads. |
| [2610.40287v1](https://arxiv.org/abs/2610.40287v1) | energy | Integrate synchronized device power on matched completed requests. |
| [2611.00506v1](https://arxiv.org/abs/2611.00506v1) | resident_head | Implement on-chip resident projection and measure occupancy and external reads. |
| [2611.02501v1](https://arxiv.org/abs/2611.02501v1) | specpilot | Measure calibrated search ceiling and validate selected kernels on unseen workloads. |
| [2611.04055v1](https://arxiv.org/abs/2611.04055v1) | hybrid_fold | Couple GDN reconstruction to real router and length selection. |
| [2611.05611v1](https://arxiv.org/abs/2611.05611v1) | hybrid_spark | Measure GPU lookup and shared-price competition in mixed batches. |
| [2611.11371v1](https://arxiv.org/abs/2611.11371v1) | d3tree | Fit the factorized head and test tiled pruning under concurrency. |
| [2611.12737v2](https://arxiv.org/abs/2611.12737v2) | runway | Match AIPerf cells and validate audit fingerprints and SLA decisions. |
| [2611.13442v2](https://arxiv.org/abs/2611.13442v2) | forespark | Calibrate both estimators and compare live goodput against the oracle. |
| [2611.20565v1](https://arxiv.org/abs/2611.20565v1) | draft_quant | Compare packed K/V geometries and real attention traffic at equal memory. |
| [2611.27477v1](https://arxiv.org/abs/2611.27477v1) | ald | Test proxy layer execution and KV correction in an actual transformer. |
| [2611.27554v1](https://arxiv.org/abs/2611.27554v1) | fafnir | Separate width and cache rounding with teacher forcing on real kernels. |
| [2611.28550v1](https://arxiv.org/abs/2611.28550v1) | cca_moe | Restore original routing; measure CPU compute and PCIe overlap. |
| [2611.29663v2](https://arxiv.org/abs/2611.29663v2) | flips | Repeat matched engine restarts and request permutations with precision controls. |
| [2611.30205v1](https://arxiv.org/abs/2611.30205v1) | packloop | Estimate wait cost and measure packed rows versus a wavefront. |
| [2611.34776v1](https://arxiv.org/abs/2611.34776v1) | DFly2 | DSA indexer, grouped latent layouts, MoE initialization and full training |
| [2611.35534v1](https://arxiv.org/abs/2611.35534v1) | SpecZip | Sink escape rows, bit packing, storage I/O and fused GPU decoding |
| [2612.01990v1](https://arxiv.org/abs/2612.01990v1) | RIVET | Adaptive length utility, live MoE execution and calibrated request thresholds |
| [2612.04294v1](https://arxiv.org/abs/2612.04294v1) | cadence | Measure per-request slowdown and infeasible plan recovery under traffic. |
| [2612.05252v1](https://arxiv.org/abs/2612.05252v1) | curve_k | Reprofile cost curves and compare depth estimates to measured goodput. |
| [2612.05572v1](https://arxiv.org/abs/2612.05572v1) | tile_check | Fuse round packing, native cache layout and spare readouts. |
| [2612.10981v1](https://arxiv.org/abs/2612.10981v1) | rollback | Validate real bank eviction and convolution state after each rollback. |
| [2612.11575v1](https://arxiv.org/abs/2612.11575v1) | same_path | Verify seeded sampler and bitwise logits across GPU architectures. |
| [2612.13627v1](https://arxiv.org/abs/2612.13627v1) | between_requests | Compile fused optimizer and measure request interleaving on real backends. |
| [2612.14420v1](https://arxiv.org/abs/2612.14420v1) | HiDraft | Rotary kernel, pinned host cache, asynchronous prefetch and overlap |
| [2612.16478v1](https://arxiv.org/abs/2612.16478v1) | OPQSpec | Hessian reconstruction, production candidate encodings, scale distillation and parallel verification |

### NVIDIA training (18)

| Revision | Component | Outstanding work |
| --- | --- | --- |
| [2603.09527v2](https://arxiv.org/abs/2603.09527v2) | Efficient Draft Adaptation | General draft pretraining, transformer FFNs and domain capture |
| [2609.24150v2](https://arxiv.org/abs/2609.24150v2) | Acceptance-aware training | Tree, start weighting, GRPO and temperature calibration |
| [2610.34103v3](https://arxiv.org/abs/2610.34103v3) | T2D | Hardware-trained latency MLP, transformer surgery, dense recovery and retuning |
| [2610.37778v1](https://arxiv.org/abs/2610.37778v1) | MDraft | Large diffusion backbone, clipped KL variants and batched verifier execution |
| [2610.38331v2](https://arxiv.org/abs/2610.38331v2) | Soft-MTP | Multi-head temporal shifting, fused CE and language model pretraining |
| [2611.00588v1](https://arxiv.org/abs/2611.00588v1) | TVP | Confidence head, live capture and block verification |
| [2611.07959v1](https://arxiv.org/abs/2611.07959v1) | CoRD | Long trajectories, large-vocabulary sampler and task rewards |
| [2611.23463v1](https://arxiv.org/abs/2611.23463v1) | FACT | Fixed-budget candidate trees, host performance and real decoder features |
| [2611.25813v1](https://arxiv.org/abs/2611.25813v1) | G-MTP | Balanced k-means, target KV cross-attention, LoRA and backbone updates |
| [2611.31256v1](https://arxiv.org/abs/2611.31256v1) | FReDraft | Top-support approximation, long replay and distributed rollout collection |
| [2611.31638v1](https://arxiv.org/abs/2611.31638v1) | Wavefront | Multi-head RoPE, full head training, fused kernels and sampling |
| [2611.33004v2](https://arxiv.org/abs/2611.33004v2) | LEGOSpec / DFlux | Anchor correction, convolutional backbone, hierarchical D-PAL training and scheduling |
| [2611.37561v2](https://arxiv.org/abs/2611.37561v2) | DMTP | Native MTP sampling, DFlash2 backbone and verification runtime |
| [2611.38735v1](https://arxiv.org/abs/2611.38735v1) | Arbora | Learned tree scorer, scalable beam pruning, full expert modules and tree verification |
| [2612.00081v1](https://arxiv.org/abs/2612.00081v1) | Workload-aware control | Frontier fitting, learning-curve inversion, slack policy, hysteresis and hot swaps |
| [2612.02985v1](https://arxiv.org/abs/2612.02985v1) | LinearSpec | Inherited backbone and convolution, full KV attention, exact lookups and feature training |
| [2612.06227v1](https://arxiv.org/abs/2612.06227v1) | HeadStart | Bonus token selector, late tap reconstruction, packed reuse and held-out calibration |
| [2612.08211v1](https://arxiv.org/abs/2612.08211v1) | SPIRIT | Online factor and interval estimation, edge stopping, Bayesian pattern search and profile transfer |

### NVIDIA modality (44)

| Revision | Component | Outstanding work |
| --- | --- | --- |
| [2505.14260v2](https://arxiv.org/abs/2505.14260v2) | MSD | Train the multimodal draft and compare LLaVA full vs compressed KV on NVIDIA |
| [2509.05614v4](https://arxiv.org/abs/2509.05614v4) | SpecPrune-VLA | Run static and layerwise pruning with OpenVLA-OFT on LIBERO on NVIDIA |
| [2510.00294v4](https://arxiv.org/abs/2510.00294v4) | FreeDave | Check LLaDA static path equality and block-tree attention latency on NVIDIA |
| [2511.05963v7](https://arxiv.org/abs/2511.05963v7) | NextLat | Train the Transformer with next-token and auxiliary losses and evaluate world-state probes on NVIDIA |
| [2512.15773v2](https://arxiv.org/abs/2512.15773v2) | TS-DP | Fit the PPO horizon controller and run diffusion policy rollouts on NVIDIA |
| [2606.01483v2](https://arxiv.org/abs/2606.01483v2) | Murmur | Run Whisper plus long-context ASR with VAD, format drafts and WER on NVIDIA H100 |
| [2606.11187v2](https://arxiv.org/abs/2606.11187v2) | Next Forcing | Train chained video MCP heads and evaluate RoboTwin rollouts on NVIDIA |
| [2610.20556v2](https://arxiv.org/abs/2610.20556v2) | Interactive video sampling | Measure DiT and VAE readiness, display deadlines and update quality on NVIDIA |
| [2610.34959v1](https://arxiv.org/abs/2610.34959v1) | GUIFlow | Implement RoPE injection and sparse vision refresh; replay GUI traces on NVIDIA |
| [2610.35053v1](https://arxiv.org/abs/2610.35053v1) | LOCUS | Train the box head and test tokenized RefCOCO grounding and fallback on NVIDIA |
| [2611.01617v2](https://arxiv.org/abs/2611.01617v2) | Load-adaptive VLM decoding | Train confidence heads and benchmark load-dependent tree and chain allocation on NVIDIA |
| [2611.05894v1](https://arxiv.org/abs/2611.05894v1) | RECAP | Integrate suffix and tree verification with a VLM and measure stream reuse on NVIDIA |
| [2611.06982v1](https://arxiv.org/abs/2611.06982v1) | Speculative Listening | Verify silence and runner-up branches against real duplex audio on NVIDIA |
| [2611.10162v1](https://arxiv.org/abs/2611.10162v1) | M5-TTS | Train the speech LM with a real codec; measure multilingual speech quality and Xeon four-core streaming |
| [2611.11098v2](https://arxiv.org/abs/2611.11098v2) | Zora | Replay retrieved LIBERO candidates on NVIDIA Thor and evaluate the proposed hardware simulator |
| [2611.18482v1](https://arxiv.org/abs/2611.18482v1) | MMFlash | Regenerate VLM responses and test dense vs sparse video context on NVIDIA |
| [2611.21839v1](https://arxiv.org/abs/2611.21839v1) | VisHead-Spec | Profile holdout head masks and fine-tune routed Qwen3-VL draft on NVIDIA |
| [2611.22666v1](https://arxiv.org/abs/2611.22666v1) | VSpark | Collect perturbed simulator labels and test correction-tree recycling on NVIDIA RTX 4090 |
| [2611.23807v1](https://arxiv.org/abs/2611.23807v1) | Sightline | Train long-window SVG heads and verify greedy and sampled rendering on NVIDIA |
| [2611.23917v1](https://arxiv.org/abs/2611.23917v1) | Vanguard | Run screenshot judge and target fallback on Mind2Web and AndroidControl with NVIDIA A6000s |
| [2611.25413v1](https://arxiv.org/abs/2611.25413v1) | WAMotor | Compare warm-up and full adaptive denoising on LIBERO and RoboTwin on NVIDIA |
| [2611.26211v1](https://arxiv.org/abs/2611.26211v1) | SpecWM | Run LingBot interpolation, burst fallback and multistep camera-change refinement on NVIDIA |
| [2611.29029v1](https://arxiv.org/abs/2611.29029v1) | T2ISpec | Run seven-topic prompt set with native Janus and diffusion policies on NVIDIA; compare quality and latency |
| [2611.29460v1](https://arxiv.org/abs/2611.29460v1) | Fill in the Blanks | Train count and extraction adapters; test real document F1 and AR fallback on NVIDIA |
| [2611.30328v2](https://arxiv.org/abs/2611.30328v2) | Draft Forcing | Train video adapters and on-policy verifier; measure accumulated error on NVIDIA |
| [2611.30455v1](https://arxiv.org/abs/2611.30455v1) | CGSpec | Exercise nomination tree and multi-client return scheduling on networked NVIDIA edge and server hardware |
| [2611.30704v1](https://arxiv.org/abs/2611.30704v1) | SAO | Estimate influence on image rollouts and compare scalable order search and sampling on NVIDIA |
| [2611.32617v1](https://arxiv.org/abs/2611.32617v1) | VenusOCR2.0 | Train PTPv2 and test mixed-resolution OCR, rejected KV rollback and table parsing on NVIDIA |
| [2611.32855v1](https://arxiv.org/abs/2611.32855v1) | SIDECAR | Compare catalog-scale batched tree passes with constrained beam and exhaustive rankings on NVIDIA |
| [2611.34091v1](https://arxiv.org/abs/2611.34091v1) | Joint supervision | Rank normalized multimodal and text pools, retrain EAGLE and evaluate mixture controls on NVIDIA |
| [2611.34693v1](https://arxiv.org/abs/2611.34693v1) | ShowNow | Distill video student and measure actual action-to-display latency on NVIDIA H100 |
| [2611.36009v1](https://arxiv.org/abs/2611.36009v1) | SAG | Run residual and stochastic coupling variants on NVIDIA with LIBERO and compare task success |
| [2611.36064v1](https://arxiv.org/abs/2611.36064v1) | TrailBlazer-R | Train three action heads and compare native serialization and fallback in robotic simulation on NVIDIA |
| [2611.36290v1](https://arxiv.org/abs/2611.36290v1) | SpecGUI | Integrate schema traversal, screenshot pruning and target tree verification on NVIDIA |
| [2611.36361v1](https://arxiv.org/abs/2611.36361v1) | SAVE-WAM | Run ahead verification on asynchronous NVIDIA policy server with simulator feedback |
| [2611.40301v1](https://arxiv.org/abs/2611.40301v1) | ReCue | Train missing-root head and benchmark recycled trees and kernel costs on NVIDIA |
| [2611.40946v1](https://arxiv.org/abs/2611.40946v1) | RA-RT | Train merged-student MTP head, test six-step rejection and asynchronous skill dispatch on NVIDIA |
| [2612.01806v1](https://arxiv.org/abs/2612.01806v1) | Trailblazer-AD | Train motion head and verify trajectories and AR completion on driving data on NVIDIA |
| [2612.05210v1](https://arxiv.org/abs/2612.05210v1) | SpecWAM | Train video-conditioned LoRA and execute both rows in one teacher batch on NVIDIA |
| [2612.06192v1](https://arxiv.org/abs/2612.06192v1) | MSMTP | Train speech backbone and split heads; measure direct commit quality and KV cleanup on NVIDIA |
| [2612.08149v2](https://arxiv.org/abs/2612.08149v2) | FlexJacobi | Add history-guided entry selection and benchmark Jacobi image generation on NVIDIA |
| [2612.09566v1](https://arxiv.org/abs/2612.09566v1) | EAAR | Compare quality and fast modes on real visual codebooks and generated images on NVIDIA |
| [2612.14598v1](https://arxiv.org/abs/2612.14598v1) | VistaSpec | Train full visual rectifier, physically compact draft KV and measure long agent rollouts on NVIDIA |
| [2612.16102v1](https://arxiv.org/abs/2612.16102v1) | RRSD | Run stochastic resampling, actual KV repair and image quality ablations on NVIDIA |

### NVIDIA distributed (13)

| Revision | Component | Outstanding work |
| --- | --- | --- |
| [2609.07108v3](https://arxiv.org/abs/2609.07108v3) | Online draft co-training | Distributed ring, pipeline TapChannel, speculative rollout engine and RL task |
| [2610.35957v1](https://arxiv.org/abs/2610.35957v1) | disco | Check actual edge/server replay, transfer bytes and sampling parity. |
| [2611.02846v1](https://arxiv.org/abs/2611.02846v1) | SpecOPD | Sparse attention, distributed packing, confidence head and production teacher |
| [2611.05926v1](https://arxiv.org/abs/2611.05926v1) | split_kv | Compare distributed attention outputs and gradients under load imbalance. |
| [2611.07149v1](https://arxiv.org/abs/2611.07149v1) | fastafd | Sweep attention/FFN server ratio against tuned expert parallelism. |
| [2611.18459v1](https://arxiv.org/abs/2611.18459v1) | callo | Overlap cache recomputation; test that stale outputs never escape. |
| [2611.18963v1](https://arxiv.org/abs/2611.18963v1) | relay | Profile pipeline fill, reconciliation and latency at multiple RTTs. |
| [2611.36722v2](https://arxiv.org/abs/2611.36722v2) | pipe_lilt | Profile layer splits and jointly tune chunk and horizon on pipeline stages. |
| [2611.37439v1](https://arxiv.org/abs/2611.37439v1) | papa | Overlap real feature transfers and draft stages across devices. |
| [2611.38629v2](https://arxiv.org/abs/2611.38629v2) | js2 | Validate graph switching at iteration boundaries under tool returns. |
| [2611.39543v1](https://arxiv.org/abs/2611.39543v1) | split_verify | Profile affine splits and measure CPU/PCIe contention and attention equality. |
| [2612.13901v1](https://arxiv.org/abs/2612.13901v1) | elias | Fit acceptance model and measure cloud queue stability with RTT variation. |
| [2612.15798v1](https://arxiv.org/abs/2612.15798v1) | closed_loop | Compare simulated event order with hardware-calibrated live traces. |

### Other hardware (11)

| Revision | Component | Outstanding work |
| --- | --- | --- |
| [2604.14626v3](https://arxiv.org/abs/2604.14626v3) | elastic_sd | Model hybrid-bonded xPU memory and pool refresh costs. |
| [2609.37538v2](https://arxiv.org/abs/2609.37538v2) | avsg | Test selected-set equality and gather throughput on Ascend. |
| [2610.39761v1](https://arxiv.org/abs/2610.39761v1) | webgpu | Validate actual WebGPU command windows, compaction and readback cost. |
| [2611.04032v1](https://arxiv.org/abs/2611.04032v1) | infera | Calibrate ROCm step profiles on AMD hardware and measure prediction error. |
| [2611.07542v1](https://arxiv.org/abs/2611.07542v1) | flash_offload | Validate rotating buffers and fused sparse misses on Ascend. |
| [2611.22115v3](https://arxiv.org/abs/2611.22115v3) | index_share | Verify v3 index reuse on Ascend; no v3 draft architecture is disclosed. |
| [2611.27701v2](https://arxiv.org/abs/2611.27701v2) | forest | Simulate HBF, RRAM and KV placement with calibrated device costs. |
| [2611.35587v1](https://arxiv.org/abs/2611.35587v1) | repair | Run compiled fixed-width repair and canonical KV checks on the static NPU. |
| [2611.39994v1](https://arxiv.org/abs/2611.39994v1) | glimpse | Validate mobile bandwidth and full-context rollback after sparse screening. |
| [2612.03838v2](https://arxiv.org/abs/2612.03838v2) | mesh | Verify physical ring, keep-warm and rollback on the Mac mini cluster. |
| [2612.08874v1](https://arxiv.org/abs/2612.08874v1) | transx | Time confidence-based loop deferral and NPU projection reuse. |

### CPU or application (10)

| Revision | Component | Outstanding work |
| --- | --- | --- |
| [2610.16491v2](https://arxiv.org/abs/2610.16491v2) | spec_rsi | Run candidate evaluation under equal budgets and check adoption lineage. |
| [2610.38126v1](https://arxiv.org/abs/2610.38126v1) | adler | Evaluate full disclosure ledger, utility and communication per answer. |
| [2610.40613v1](https://arxiv.org/abs/2610.40613v1) | textseal | Validate keyed copula, residual plans and detection at fixed false positives. |
| [2611.04042v1](https://arxiv.org/abs/2611.04042v1) | badc | Instrument stateful processors on real speculative branches and rollback. |
| [2611.06876v1](https://arxiv.org/abs/2611.06876v1) | compact | Evaluate six-slot compaction against downstream agent success. |
| [2611.07634v1](https://arxiv.org/abs/2611.07634v1) | apply_reward | Train full-file application; measure patch correctness and unrelated edits. |
| [2611.08804v2](https://arxiv.org/abs/2611.08804v2) | catalog_topk | Evaluate semantic IDs against retrieval recall with a live catalog. |
| [2611.14844v1](https://arxiv.org/abs/2611.14844v1) | assumption | Recheck affected Lean declarations and re-evaluate changed assumptions. |
| [2612.12290v1](https://arxiv.org/abs/2612.12290v1) | textgrain | Calibrate entropy budget and evaluate keyed detection on generated text. |
| [2612.16051v1](https://arxiv.org/abs/2612.16051v1) | guide | Evaluate first-error judge and masked suffix editing on held-out answers. |

### Historical (2)

| Revision | Component | Outstanding work |
| --- | --- | --- |
| [2605.07230v1](https://arxiv.org/abs/2605.07230v1) | cascade | Historical only; exclude from performance comparisons. |
| [2611.02780v1](https://arxiv.org/abs/2611.02780v1) | lpavr | Historical only; exclude from performance comparisons. |
