# Speculative decoding paper experiments in Draftfit

Use the [research CLI](../../../docs/research/README.md#run-a-recipe) to select a runnable method.
Find a paper by task below. Blocked investigations have a guide but no runnable recipe.
See the [verification index](../README.md) for results and remaining limits.

| Task | Methods |
| --- | --- |
| Run a paper by revision | [Verification, loop, diffusion, trace and system references](reference_studies/README.md), [training and adaptation](training_studies/README.md), [modality and task studies](modality_studies/README.md) |
| Prepare or convert a draft for training | [ALR/IRA](alr_ira/README.md), [hidden state mixing](hidden_state_mixing/README.md), [Osprey](osprey/README.md) |
| Draft and verify with one frozen base | [SoloSpec greedy reference](solospec/README.md) |
| Propose tokens from verified history | [NgramRL](ngramrl/README.md), [SpecMem](specmem/README.md), [session lookup](session_lookup/README.md) |
| Check windowed draft attention and conditional token selection | [Beam DFlash2 checkpoint and CPU parity](beam/README.md) |
| Check narrow draft widths and vocabulary head folding | [NarrowSpec training and serialization](narrowspec/README.md) |
| Check how a drafter combines target features | [DNeo shared MoFA router (CPU investigation)](dneo/README.md), [DynaDFlash token gate (CPU investigation)](dynadflash/README.md) |
| Propose tokens from a corpus-trained memory | [Olifant (published-base CPU check)](olifant/README.md) |
| Audit sequential acceptance and fallback | [QuotaAccept](quota_accept/README.md) |
| Replay token exits during prefill | [SSP prefill routing](ssp_prefill/README.md) |
| Generate and filter draft trees | [CalTree allocation](caltree/README.md), [CAST](cast/README.md), [ValuSpec](valuspec/README.md) |
| Refine a response or select draft cache positions | [ARR](arr/README.md), [RIFT](rift/README.md) |
| Compare draft tree shapes on recorded MoE routes | [Expert footprint](expert_footprint/README.md) |
| Evaluate a numerical kernel, layout, or trace policy | [TreeWY](treewy/README.md), [query layouts](query_layout/README.md), [MoE-SpAc](moe_spac/README.md) |
| Sample a calibrated proposal and check the target marginal | [Draft calibration](draft_calibration/README.md) |
| Compare target and proposal distributions | [D3D corrected KL](d3d/README.md), [REAL loss](real/README.md), [D-REAL draft-sampled training](dreal/README.md) |
| Rank speculative candidates or prefixes | [CPA compiled prefix scoring](cpa/README.md), [DICE token ranking](dice/README.md), [DForkTree scoring](dforktree/README.md), [MFD prefix selection](mfd/README.md) |
| Choose a draft length from cost and acceptance profiles | [TableTune](tabletune/README.md) |
| Audit a pre-silicon decode projection | [Exstill greedy pass replay and measurement limits](exstill/README.md) |
| Compare static decoding choices on published GPU workloads | [SpecSearch replay and compact selector](specsearch/README.md) |
| Select configurations from observed costs and correctness | [Redline](redline/README.md) |
| Summarize uncertainty signals for an answer | [Acceptance features](acceptance_features/README.md) |
| Measure attempted proposals and compare reference timings | [Acceptance position](acceptance_position/README.md), [paired timing](apple_silicon_measurement/README.md) |

The [source catalog](../catalog.py) also records papers with no executable implementation.
For experimental backends and target integrations, use the [platform index](../../../docs/research/experimental-platform.md).
