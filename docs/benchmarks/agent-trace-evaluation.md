# Verify held-out agent trace decoding locally

Use a **completed training batch** containing `calls.jsonl` and `result.json`.
The evaluator reads the trainer's exported frozen target, tokenizer, pre-update
baseline and adapted HF checkpoint. A production target must already exist in
the local model cache at the receipt's revision. No conversion, training,
model downloads, or tool execution are part of this command.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python -m draftfit.agent_traces.evaluation \
  --batch "$BATCH_DIR" --tokens 32 --trials 5 --prompt-window 2000 \
  --output "$NEW_OUTPUT_JSONL"
```

Run from the checkout with the batch's Python environment. The output path
must be new. Omit the window to require complete prompts. CPU is the default;
`--device cuda` selects a local CUDA device. The raw snapshot's SHA256 must
match the receipt. Pass `--expect-draft DIGEST` to pin an exported candidate
before comparing it. Only an older tiny-cpu receipt may use the legacy canonical
batch fingerprint. Missing or overlapping session partitions are errors.

## What each row measures

Use every call in the reserved test sessions. An explicit but empty test
partition requires more independent sessions. For older receipts without a
test partition, use the eval partition and label it `eval`: it was held out from
gradient updates but was used to measure training validation loss. The report
records the selected partition. Each selected call is rendered with the target's
chat template, including supported tool messages and template options.
Only its prefix is passed to generation. Each arm receives the same IDs.
The report records the original and retained lengths, case and token hashes,
model weight hashes, library versions, and the actual timing and acceptance
counts. It contains no prompt, response, generated text or token IDs.

* **Correctness** is exact equality to target-only greedy tokens, checked for
  every timed request. Any mismatch exits nonzero. This does not score the
  recorded assistant answer, code quality, or task completion.
* **Accepted prefix** is the number of consecutive draft proposals accepted
  per verification round, including zero. It excludes the target's anchor
  and correction and clips at the output budget. Target-only has no proposals.
* On Apple MPS the verifier uses one target token per forward pass, matching
  the numerical path of target-only greedy decoding. The CLI enables strict
  PyTorch deterministic algorithms and records this setting. It records proposal
  acceptance, but its timing cannot establish parallel speculative serving speed.
* **Decode speed** counts output tokens after the first token and divides by
  elapsed decode time. Tokenization, loading, prefill, and the first token
  are excluded. Each request starts with fresh caches; each arm warms once.
  Arm order rotates across calls and trials. Each trial aggregates tokens
  and seconds across calls. The summary reports the median of trial rates.
* **Session replay** uses fixed-length generation, ignoring EOS, with recorded
  history held fixed. No generated tool call is executed, no tool output is
  fed back to a new trajectory, and no agent is timed.

The MLX family harness takes its own message format and measures another
runtime. This evaluator uses the trainer's HF DSpark exports directly and the
draft's own Markov proposal head. Target layer taps follow the trainer's block
outputs, including the final block before normalization. Correctness here does
not establish parity or performance in MLX, SGLang, or another serving engine.

For the split and partial-acceptance regression tests, run
`python -m unittest tests.test_agent_trace_evaluation`.

Current split contract: prefer `split.test` exclusively for final evaluation.
Empty test means no independent test data; do not substitute validation.
`split.eval` is validation used to report adaptation loss. Only legacy
two-way receipts have no test key. Use `prompt_ids(call, tokenizer)` from
the tokenization module for the exact same template options and role/tool
normalization as training without reading the recorded response.

## Local verification, 2026-12-01

Four real Codex session files produced 33 calls. In the fresh pinned
Transformers 5.12.1 batch, the trainer used 7 calls for updates and 11 for
validation. The remaining **15 calls from 2 separate test sessions** supplied
15 distinct prompts. Each reconstructed prefix was 110,253 to 221,652 tiny
tokenizer tokens long. Only the last 2,000 were replayed. The tiny Qwen3
target and baseline were randomly initialized; the adapted draft had 8
optimizer updates. This measures local reference decoding on real prompt
suffixes, not the original agent's model or its full context.

| Arm | Exact target output | Accepted proposals per round | Decode tok/s, median (range) |
| --- | ---: | ---: | ---: |
| Target only | 75/75 | N/A | 1,090 (794–1,342) |
| Baseline draft | 75/75 | 0.508 | 768 (562–923) |
| Adapted draft | 75/75 | 0.606 | 782 (587–1,061) |

Five interleaved trials, 32 tokens per call, one CPU thread, PyTorch 2.11.0.
The same 15 prompts repeat in each trial. The adapted draft accepted more
tokens, but its median speed difference from baseline was small relative to
timing variation on this shared Mac. Target-only was fastest in each trial.
There was no GPU serving run and no live agent execution.

The private per-request receipt is
`outputs/trace-validation/evaluator-pinned/test-evaluation.jsonl` (SHA256
`b584b3a01f1e7a0cab983a60aae74e34e4cdb4db171a1c2acb13c19ab1c69f9f`).
The separately produced `outputs/trace-validation/pinned-trainer` has the
same raw calls, partition, and byte-identical target, baseline and adapted
safetensors. Raw snapshot SHA256:
`5b54340a3ae75e4e7880996d80275aba8b4c42fc26789124d704eb3d9a1fbf23`.

Two other workspace runs used one **validation** session (9 calls). Neither
is an independent test set. The 5.8.1 legacy receipt yielded 45/45 exact
outputs per arm, with mean accepted prefixes 0.487 and 0.636. The 5.12.1
workspace receipt with that inherited split also yielded 45/45 per arm,
with prefixes 0.487 and 0.596. Their local evidence files are
`outputs/trace-validation/evaluator-run/workspace-final-581.jsonl` and
`outputs/trace-validation/evaluator-pinned/workspace-evaluation.jsonl`.
