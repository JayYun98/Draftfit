# Local agent execution on three decode arms

The historical timings below used an earlier block verifier. A longer MPS replay
later exposed a token mismatch in that path. The current MPS verifier checks
each proposal with a single-token target call. Historical throughput is not
evidence of a speedup for the corrected verifier.

The longer check used three held-out Codex prompts, their last 512 input tokens,
128 generated tokens, and two repetitions. The older block verifier matched
target-only outputs in two of six requests for each draft. During diagnosis,
one target-only repetition also varied without strict deterministic settings.
On the trainer's environment with strict deterministic algorithms enabled, the
single-token verifier matched the greedy reference in all six requests for each
of target-only, baseline and adapted. This is a bounded correctness check.


The tiny CPU run verified that one live prompt reaches all three model arms.
All 15 first turns generated the same 32 token IDs. None requested the tool;
there was no second model turn, correct answer, or successful task. The
Qwen3-4B MPS run below completed the tool task on all three arms.

## Task and scoring

The [bounded agent](../../scripts/benchmark_trace_agent.py) uses one new
catalog question, not a replayed session. Before loading the models it checks
the batch snapshot and split with the replay evaluator, and rejects any batch
containing the literal fixture key or value (case insensitive). This is a
holdout from the supplied batch, not a pretraining contamination check.

The first turn must generate exactly `LOOKUP birch-7241`. Only this command
executes an in-memory lookup. Its return value, `K9F-318`, first appears in
the tool message. The second turn must return exactly that value. Comparison
ignores surrounding whitespace. Invalid commands stop the task; guessing the
answer without using the tool earns no credit. There are no retries, shell
commands, network tools, Pi sessions, or paid API calls.

Each arm uses the same loaded target, tokenizer, template (thinking disabled),
question, tool, greedy decoder and token budget. Only the draft changes:
none, batch baseline, or batch checkpoint. Each turn starts with fresh caches.
The [raw receipt](agent-trace-live-tiny.jsonl) identifies the source, weights,
batch and template by hash and records each generated turn, executed calls,
final answer, correctness and elapsed time. Tiny trajectories always carry
`success: null`. A zero process exit means measurement finished, not that
the agent solved the task.

## Tiny CPU measurements

One synthetic task, five trials per arm, rotating order, one CPU thread,
32 tokens per turn. The target and baseline have random initial weights.
These are wall times for failed first turns.

| Arm | Executed calls | Correct answers | Wall ms, median (min–max) |
| --- | ---: | ---: | ---: |
| Target only | 0 | 0/5 | 15.5 (14.4–20.8) |
| Baseline draft | 0 | 0/5 | 17.5 (16.6–18.0) |
| Adapted draft | 0 | 0/5 | 17.3 (15.6–18.1) |

Wall time starts immediately before the agent loop and ends after the last
reply and device synchronization (on MPS). It includes chat rendering,
tokenization, prefill, generation, parsing, and any in-process tool work.
Model loading, weight hashing, and writing the receipt are excluded. The historical CPU run used fixed-budget decoding. The Qwen run stopped at EOS
on every turn. Neither measures streaming, cross-process CLI overhead or a
production agent. There is no
separate warmup. First-use costs and shared-host load can affect the times.
Five repeats of one question are not five independent tasks. Compare tool
counts, answers, turn counts and token IDs before comparing any times.

## Qwen3-4B on Apple MPS

The teacher was `Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c`.
The baseline was `deepseek-ai/dspark_qwen3_4b_block7@3457dff1417cb84927f6098a5fcb7cee85c934b7`.
A workspace run imported 108 reconstructed Codex calls from four project
sessions, then adapted only the heads for one 128-token training window
and evaluated one validation window. Only three of 62 tensors changed.
The train and validation losses were 2.375 and 2.481, respectively. The
snapshot and weights used by the three-arm agent test are identified in
the [per-turn measurements](agent-trace-live-qwen.jsonl).

| Arm | Executed calls | Correct answers | Wall seconds, median (min–max) |
| --- | ---: | ---: | ---: |
| Target only | 5 | 5/5 | 1.166 (1.108–1.651) |
| Baseline draft | 5 | 5/5 | 0.470 (0.430–0.590) |
| Adapted draft | 5 | 5/5 | 0.523 (0.451–0.583) |

Every trajectory executed one lookup and returned its value. Both drafts
had lower median completion time than the target alone; a single personal
training step did not improve on the original draft on this task. The test
used a two-turn, in-process agent, a local lookup and greedy reference
inference, not a deployed vLLM/SGLang server. The task and hardware
are too narrow to predict speed on other workloads.

## Scheduled adaptation

A timer later ran the bounded daily recipe on four watched project sessions
(110 calls). The two training sessions supplied 14 calls across 16 windows;
four calls in a separate validation session supplied four validation windows.
The remaining session was an independent test. Mean training and validation
losses were 2.386 and 2.816. The output was a reloaded BF16 DSpark checkpoint.
This run used BF16 MPS and adapted only the Markov and confidence heads.

| Arm | Correct lookup tasks | Completion seconds, median (min–max) | Mean accepted proposals on recorded test prompt | Reference decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| Target Only | 5/5 | 1.144 (1.093–2.912) | N/A | 16.82 |
| Baseline | 5/5 | 0.467 (0.444–1.273) | 1 | 20.88 |
| Adapted | 5/5 | 0.571 (0.460–0.637) | 1 | 17.65 |

The lookup task is synthetic and ran five times with EOS stopping. The
separate recorded test sampled the last 192 prompt tokens of a single call,
generated 32 tokens, and repeated each arm five times. All outputs matched
target-only decoding. Neither experiment shows a benefit over the original
draft after this short adaptation. Drafts were not automatically promoted.
Per-case private receipts are retained under the local verification output.

## Reproduce

From the checkout, with the project's PyTorch and Transformers environment
active (tested with 2.11.0 and 5.12.1):

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python -m scripts.benchmark_trace_agent \
  --batch outputs/trace-validation/evaluator-pinned --device cpu \
  --tokens 32 --trials 5 --output /tmp/trace-agent-tiny.jsonl

HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python -m scripts.benchmark_trace_agent \
  --batch "$MPS_BATCH" --device mps --tokens 32 --trials 5 \
  --output /tmp/trace-agent-qwen3-4b.jsonl
```

Use a fresh output filename. For MPS, supply the completed training batch
with its receipt, snapshot, locally cached pinned target, and both draft
exports. The CPU run does not validate those weights or MPS execution.

## Impact on existing flows

The harness shares the replay evaluator's model loader and calls its existing
`decode` function. It does not change training, serving or the greedy loop.
The replay split and decode tests passed. Separate scripted-reply tests checked
that guessing bypasses no tool requirement, and that the tool result reaches
the next turn where a wrong answer fails. These checks do not count as model
tool use. Run both with
`python -m unittest tests.test_benchmark_trace_agent tests.test_agent_trace_evaluation`.
