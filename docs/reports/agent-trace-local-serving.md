# Local agent capture, adaptation and serving

This is a functional test on one Mac, with synthetic questions and files.
It demonstrated collection, training and use from five CLIs. **Target-only
decoding was faster** than either draft in this test. Do not switch a
latency-sensitive workload on the strength of this run.

## Scope and procedure

- Apple M5 Pro, 64 GiB unified memory, macOS 26.4, PyTorch 2.11, Transformers 5.12.1.
  BF16 on MPS, one local request at a time. No remote inference.
- Frozen `Qwen/Qwen3-4B` at `1cfa9a7208912126459214e8b04321603b3df60c`.
  Base `deepseek-ai/dspark_qwen3_4b_block7` at
  `3457dff1417cb84927f6098a5fcb7cee85c934b7`. Native 8K recipe,
  Markov and confidence heads only. Use the [quickstart](../AGENT_TRACE_QUICKSTART.md)
  for the commands and [collector guide](../AGENT_TRACE_COLLECTOR.md) for forwarding.
- Two independently authenticated Collector 0.167.0 exporters forwarded
  two synthetic contributor streams to the same local inbox, twice each.
  The streams contained 12 calls with tools and seven regular calls.
  The receiver kept 19 unique calls from ten sessions. All pairs passed
  the native checks: 31,767 prompt tokens and 208 completion tokens,
  longest call 4,869. No truncation. The contributor labels represent
  two different sources, not two independent human participants.
- Eight sessions trained (14 calls), one validated (two) and one was held
  out (three OpenCode calls). The target regenerated features; only the
  current assistant continuation was supervised. On the initial team run
  training took 73.58 s wall clock with peak **process** memory
  34,248,432,312 bytes, not a device memory estimate. Training / validation
  loss was 2.504 / 1.864. Four of 62 draft tensors changed. An unchanged
  replay resolved the same export. No checkpoint was selected on the test set.

## Results

The initial team trial preceded the restricted file questions on
`8ebdf5b`.
After warmup, rotate the three arms for five trials. Each trial requests
32 greedy tokens per full prompt without early stop. Decode rates exclude
prefill and token one; report the median of trial rates. Parity means
all generated IDs match target-only greedy decoding. See the
[evaluator contract](../benchmarks/agent-trace-evaluation.md).

| Arm | Parity | Median decode tokens/s | Mean accepted draft prefix |
| --- | ---: | ---: | ---: |
| Target | 15/15 | 11.93 | — |
| Original DSpark | 15/15 | 10.68 | 1.462 |
| Adapted DSpark | 15/15 | 11.04 | 1.462 |

These are three prompts from **one** held-out session repeated five times.
The verifier checks one target token at a time. Another BF16 MPS probe
using parallel verification disagreed on one of three 128-token cases,
first at offset 92. That mode was not used to claim parity or a speedup.

The exported draft then served five new file questions, one each from
Pi, Hermes, Codex, Claude Code and OpenCode. Each client received a different
generated key through a read tool. All five returned the expected key.
The run recorded 12 new calls, including auxiliary requests, with 23,805
prompt tokens and 163 completion tokens. These were real client processes
in isolated test directories; Codex used a scoped MCP server. The test
does not cover normal interactive coding sessions, answer quality on
other tasks, networked team deployments, CUDA, or vLLM serving.

## Correctness and structure

One early head update on MPS produced a large but finite confidence
projection. The artifact was rejected. A two-dimensional projection
during training kept updates within 7.5e-9 of an eight-step CPU optimizer
shadow check on the same gradients. The trainer and loader check the
confidence update before publishing or using an adapted MPS draft.
This bound checks the observed failure, not overall model quality.

The trace package separates ingestion, assignment history, replay,
optimization, decoding, serving and client launch. In the spirit of the
small functions and single responsibility guidance in Robert C. Martin's
*Clean Code*, chapter 3, we tracked the largest functions and their
branching. The two thresholds are **local review flags**, not rules from
the book or a quality score.

| Trace Python package | Before the refactor | After the fixes |
| --- | ---: | ---: |
| Modules / lines | 15 / 3,614 | 42 / 6,563 |
| Functions | 121 | 284 |
| Longest function (lines) | 228 | 69 |
| Functions over 80 lines | 9 | 0 |
| Most decision sites in one function | 39 | 14 |
| Functions over 15 decision sites | 10 | 0 |

The feature increased total size. The counter includes control statements,
conditional expressions, comprehensions, match cases and exception handlers;
it excludes nested definitions and short-circuit operands. It does not
calculate cyclomatic complexity. Compare the integrated trace baseline
with the updated package in a checkout containing both revisions:

```sh
python scripts/trace_structure.py e295a9a
python scripts/trace_structure.py 9c48905
python -m unittest tests.test_trace_layering
```

The import test also checks transitive dependencies, including the rule
that dataset handling cannot depend on the trainer or server. An independent
package scan found no new cyclic edges or violations of the selected
trace boundaries. These checks do not prove semantic independence.
