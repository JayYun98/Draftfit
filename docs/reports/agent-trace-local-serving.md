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

## Reproduction and handoff

We repeated the team run with the same input and assignments at `bd58e7e`.
The 14 updates took 79.01 s and peaked at 34,386,106,776 bytes of process
memory. Four of 62 tensors changed. Training and validation loss were
2.504 and 1.864. In a separate personal walkthrough at `161bad3`, three
Pi sessions yielded four calls, including a file question. All 2,236
prompt and 63 completion tokens passed the native checks. One training
update took 22.40 s including setup and export; peak process memory was
20,234,573,656 bytes. Repeating the personal batch reused the checkpoint.

| Input | Test requests per arm | Target | Original | Adapted | Mean prefix, original / adapted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Team repeat | 15 | 11.56 | 10.77 | 10.05 | 1.462 / 1.462 |
| Personal walkthrough | 5 | 19.98 | 17.38 | 17.53 | 1.385 / 1.385 |

Rates are median decode tokens/s. Both cases used the same five-trial
procedure as above. Every greedy output matched the target. The direction
of the change relative to the base varied, even for the same team input.
The reference verifier runs the target for each token. These tests do
not establish a decode speed gain, task quality or agent latency.

We transferred only the config, safetensors file and target descriptor
into a separate installation on the same Mac. The installer received the
draft digest separately. The five clients answered five more file questions
correctly (12 verified calls). The file keys appeared only in the input files.
In a separate conversation test each client saw a different synthetic code
in turn one. The next question omitted that code. All five returned their
own code. The 13 captured requests included three OpenCode auxiliary calls.
All 15,949 prompt and 71 completion tokens passed the native checks.
A second run with capture off completed 13 requests with zero recorded.
We also checked `launch-capture` at `62ba6eb` with the five actual clients.
Each run exited after two turns, leaving no model service running.

The workspace also trained on the 13-call sample with the native 8K
recipe. Three sessions trained (six updates), one validated (two calls)
and one was reserved for testing (five calls). We opened the completed
run at 390 and 1,280 CSS pixels and ran its digest-pinned evaluation
command with the installed `e828ec9` build. All three arms matched on
25/25 requests each. Median rates were 11.84 (target), 10.39 (original)
and 11.14 (adapted) tokens/s. Both drafts averaged 1.565 accepted tokens.
This is a separate test of the browser workflow, not a larger holdout.

## Correctness and structure

One early head update on MPS produced a large but finite confidence
projection. The artifact was rejected. A two-dimensional projection
during training kept updates within 7.5e-9 of an eight-step CPU optimizer
shadow check on the same gradients. The trainer and loader check the
confidence update before publishing or using an adapted MPS draft.
This bound checks the observed failure, not overall model quality.

At `eb5be4d`, the trace package separated ingestion, assignment history,
replay, optimization, decoding, serving and client launch. In the spirit of the
small functions and single responsibility guidance in Robert C. Martin's
*Clean Code*, chapter 3, we tracked the largest functions and their
branching. The two thresholds are **local review flags**, not rules from
the book or a quality score.

| Trace Python package | Before the refactor | After the fixes |
| --- | ---: | ---: |
| Modules / lines | 15 / 3,614 | 45 / 7,136 |
| Functions | 121 | 314 |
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
python scripts/trace_structure.py e828ec9
python -m unittest tests.test_trace_layering
```

The import test also checks transitive dependencies, including the rule
that dataset handling cannot depend on the trainer or server. An independent
package scan found no new cyclic edges or violations of the selected
trace boundaries. These checks do not prove semantic independence.

## Shared runtime and compatibility

The starting point for this second change is `eb5be4d` (the 45-module package
above). The public `draftfit trace` commands and saved receipt formats still
work. An older implementation fingerprint triggers one fresh fit while keeping
the session ledger. Repeating the same job on this version reuses the checked
exports. For commands and rollback, see the [quickstart](../AGENT_TRACE_QUICKSTART.md).

| Owner | What crosses the boundary |
| --- | --- |
| `agent_traces` | Normalized calls, lineage, selection, session partitions, token windows and loss masks. Also agent protocols, HTTP capture, profiles and local launchers. |
| `application/trace_*` | CLI and web job composition, recipe selection, verified batch paths, deployment and evaluation reports. Inject a model session into the agent transport. |
| `training/dspark_replay` | Consume groups of windows with IDs and masks. Reuse frozen target capture, `TrainBatch`, the DSpark provider, its training strategy and `TrainerCore`. One local AdamW step per window; average within each call before averaging calls. |
| `inference/dspark` and `inference/speculative` | Load the model session and verify proposals for live requests and replay. Standard generation and bounded decoding share the draft model's `propose_block`. |
| `export/to_hf` and `export/dspark_bundle` | Save materialized weights with the common HF writer. Check reloaded tensors before publication. Bundle the pinned model without the training records. |

Three forwarding modules keep the existing Python imports for `train_batch`
and `train_dataset` and the `python -m` entry points for `batch` and
`evaluation`. Use `draftfit.application.trace_training` for new Python callers.
Internal helpers such as the former trace decoder and bundle module moved;
they are not compatibility entry points. The local runner uses an unwrapped
single-device backend. It does not launch a distributed job or resume optimizer state.

### Dependency comparison

| Static Python measurement | Before | After |
| --- | ---: | ---: |
| Adapter modules / lines | 45 / 7,136 | 39 / 5,310 |
| Adapter import edges | 126 | 72 |
| Maximum outgoing edges in an adapter | 17 | 7 |
| Adapter modules importing PyTorch | 5 | 0 |
| Functions / longest function in lines | 314 / 69 | 240 / 60 |
| Expanded inventory: modules / lines | 52 / 9,777 | 59 / 10,004 |
| Expanded import edges / maximum outgoing edges | 134 / 17 | 150 / 10 |
| Cycles detected in either inventory | No | No |

Each edge is a distinct ordered pair of modules in the selected inventory.
The AST scan includes relative, conditional and function-local imports, not
runtime resolution of strings. The expanded inventory includes all adapter
files, the new owners and the complete shared product files edited here,
including CLI, web scheduling, assets and DFlash. It counts the same existing
shared files on both revisions. The adapter lost 54 edges (42.9%); explicit
composition and shared helpers added 16 edges net across the larger scope.
See `scripts/trace_dependencies.py` for the file list. The public CPU suite
rejects direct execution imports in adapters, reverse imports from the core,
cycles in these inventories and indirect dependencies on forwarding modules.

```sh
python scripts/trace_dependencies.py eb5be4d
python scripts/trace_dependencies.py
python scripts/trace_structure.py
python -m unittest tests.test_trace_layering
python -m scripts.trace_coverage
```

Run the last command from a checkout with the CPU test dependencies, web
dependencies, pytest, httpx and coverage.py 7.16.2. It combines subprocess
and web worker data, requires every inventoried file in the report, and
fails if line, branch or combined coverage is at or below 80% in either
scope. These percentages are for the selected product modules, not the
entire repository or a per-file minimum.

| Local coverage (Python 3.12) | Lines | Branches | Combined |
| --- | ---: | ---: | ---: |
| Prior adapter, 88 tests | 87.86% | 76.41% | 84.71% |
| Adapter, 39 files | 92.35% | 84.34% | 90.08% |
| Expanded, 59 files | 90.15% | 82.08% | 88.04% |

The new run used 309 unittest cases (4 CUDA skips) and 14 web tests.
The suites differ because we added both failure and compatibility tests.
Subprocess scheduling can change a few covered lines between runs.

### Equivalence checks

We used synthetic tasks and local artifacts. Each replay compares target-only,
original and adapted arms; repeated trials are not additional independent tasks.
The comparison excludes elapsed time, run paths and implementation fingerprints.

| Paired run | Training inputs | Compared outputs |
| --- | --- | --- |
| Tiny CPU | Three members, six calls; two updates | Same weights, losses, session split, unchanged reuse and all 12 measurement records |
| Qwen3-4B MPS, personal | Four captured Pi calls in three sessions; one update | Same exported weights and losses; one held-out prompt × five trials × three arms, 15/15 identical records |
| Qwen3-4B MPS, team | Two contributors, 19 calls in ten sessions; 14 updates | Same 62 exported tensors and losses in paired fits; three held-out prompts × five trials × three arms, 45/45 identical records |

For the team run we compared two new fits using the same cached weights,
environment and input order. An older archived run differs by one BF16
value from the new control. Exact equality in the paired run is not a
guarantee of deterministic training across runs. The HTTP and replay
verifier still uses sequential checks on MPS. These checks measure
compatibility, not a speed improvement or task quality.

A fresh wheel served the earlier portable team bundle. Pi, Hermes, Codex,
Claude Code and OpenCode each recalled a random value on a follow-up.
The service counted 13 requests, with capture disabled and zero stored.
The wheel check rejects obsolete adapter modules from incremental builds;
use a clean build directory after removing modules.

One intentional fix affects the ordinary DFlash generation API: an actual
mask token ID in the prompt or output is retained. Only unused positions
are discarded. A regression compares generation to the greedy target,
including that case. CUDA, distributed fitting, vLLM and SGLang execution
were not exercised by this local comparison.
