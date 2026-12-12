# Exstill: what the published replay can verify

The token counts behind Exstill's agent replay can be recovered from the authors' demo.
They reproduce Table 20's decode-time arithmetic. Neither the agent replay nor the speculative decoding simulation measures performance on an Exstill device.

## Source and artifact status

Valavan Manohararajah and Vithursan Thangarasa published [arXiv:2611.18859v1](https://arxiv.org/abs/2611.18859v1) on November 13, 2026.
On December 12, the [submission history](https://arxiv.org/abs/2611.18859) listed only v1 and no withdrawal.
The article carries [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [paper](https://arxiv.org/pdf/2611.18859v1), [co-processor demo](https://exstill.ai/co-processor) and [authors' drafting report](https://exstill.ai/posts/06-drafting-on-its-own-silicon) describe a pre-silicon design.
We found no release of the Polyglot drafts or runnable device simulator with a verifiable revision and reuse license on those sources.
The article license does not establish rights to weights, simulator code or the website data.

## Recovering the Table 20 denominator

Section 7.4 selects eight successful episodes from four domains for their reasoning content.
Polyglot-DC2-Agent (4B) produced the turns. Both replay rates describe **1.7B** models.
In the [agent demo](https://exstill.ai/co-processor#agentic), select entries with a nonzero context in each episode's turn list.
Count each such turn once. Sum its reasoning and other output tokens (`think_tok + out_tok`); exclude prompt and tool input.
The following counts were computed from the demo and compared with [Table 20, p. 56](https://arxiv.org/pdf/2611.18859v1#page=56).
Within each domain, the first and second entries follow the paper's row order.

| Domain | Agent turns (first / second) | Written tokens (first / second) |
| --- | ---: | ---: |
| Banking | 11 / 10 | 21,081 / 17,810 |
| Telecom | 18 / 18 | 26,550 / 12,296 |
| Airline | 13 / 14 | 17,674 / 14,889 |
| Retail | 11 / 13 | 8,753 / 4,624 |

All eight rows match both denominators and the printed reasoning shares.
Of 123,677 written tokens across 108 turns, 106,203 are reasoning tokens.
**Negative control:** counting only other output leaves 17,474 tokens; zero of eight rows match.
The decode-rate ratio stays the same even with this wrong denominator. Matching the headline ratio alone cannot validate a trace.

Using the paper's B300 reference (2.15 ms/token) gives 265.906 s; using its DC1 projection (19,921 tokens/s) gives 6.208 s.
All eight pairs match the table at its displayed precision. Dividing by 108 gives 2.462 s and 57.485 ms per turn.
The 42.83× ratio follows from the two assumed rates. These times exclude prefill, tools and customer time.

**Consistency bound:** let H be total non-decode seconds, identical in both arms and additive on the critical path.
For even a 10× whole-episode ratio, (265.906 + H) / (6.208 + H) must be at least 10.
That requires H ≤ 22.65 s across the sample, or about 210 ms per turn on average.
The table does not measure H. A test needs paired wall-clock spans and a matched model on both systems, including failures.

## Reproduce the greedy pass count on CPU

Section 5.6 counts **all tokens committed per verification pass**. This includes the target correction after a mismatch or the target bonus after K matches, unless the output already ended. The [counter](method.py) scores a draft against cached target answers. The draft reads the true answer prefix at each position. This is valid until its first mismatch: the target corrects that token before the next pass. It does not simulate rejected suffix work or time.

Use the [pinned SmolLM2 snapshots](../draft_calibration/README.md#run-the-experiment) and the [WikiText2 raw validation file](../../../../docs/research/results/causal-losses-20261212.md#controlled-inputs-and-updates). From the project root:

```sh
python -m draftfit.research.papers.exstill.replay \
    /path/to/SmolLM2-135M /path/to/SmolLM2-360M \
    /path/to/validation-00000-of-00001.parquet \
    docs/research/results/causal-losses-20261212-rows.json
```

The [command](replay.py) selects the first 32 distinct 16-token prefixes from the draft validation cohort. Generate greedily for up to 32 tokens with the frozen 360M target. Compare a frozen 135M draft with repeating the last token. Divide the **total** number of target tokens (1,024 here) by the **total** pass count. Every K uses the same answers.

| K | Draft passes | Tokens per pass | Repeat-last passes | Tokens per pass |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 598 | 1.712 | 978 | 1.047 |
| 3 | 394 | 2.599 | 965 | 1.061 |
| 6 | 323 | 3.170 | 962 | 1.064 |
| 12 | 293 | 3.495 | 960 | 1.067 |
| 15 | 289 | 3.543 | 959 | 1.068 |

At K=6, fresh serial draft rollouts reproduced the cached pass boundaries for the first four answers. The [tests](../../tests/test_exstill.py) also compare short sequences against a separate serial verifier. This CPU control uses different models and data from the paper. It measures neither device performance nor the relative cost of longer proposals.

## What a speculative decoding test still needs

The agent turns contain no verifier timings. Section 5 uses a different experiment:
a standalone 1.7B draft aligned to each target replays cached target answers.
[Table 10](https://arxiv.org/pdf/2611.18859v1#page=40) reports 4.18 committed tokens per pass for Polyglot versus 3.32 for Qwen3-1.7B on the nine datasets pooled.
Both use Qwen3-Next-80B-A3B-Thinking and six proposals; the count includes the target token.
At those means, Polyglot can win on decode time per token only if its mean round costs less than 4.18 / 3.32 ≈ 1.26 times the comparison round.
This bound assumes matched work and excludes request overhead.

[Table 11](https://arxiv.org/pdf/2611.18859v1#page=41) instead projects 4.37× and 3.13× over target-only decoding at 15 and 12 proposals, respectively.
The six-proposal counts cannot supply the denominators for those projections.
To test them, pin licensed draft and target revisions and compare identical requests with and without the device.
Record committed tokens and attempts at each chain length, target-only cost, draft and transfer spans, verification spans and their actual overlap.
Keep failed requests and check output correctness before comparing wall time. No hardware, serving or energy measurement was made in this investigation.

**Source fingerprints (SHA-256):** v1 PDF `f8ab27d083a6dde70872c186366678e1e222dd175453b83c446938c58e20cb56`;
co-processor page bytes `b9f337cae641bcbd37a11263824efaba2c8e3925f36635f9af0e7440d10af47a`.
The page hash identifies the inspected demo snapshot, not a simulator revision.
