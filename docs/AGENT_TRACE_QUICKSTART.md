# Use your own agent calls with a local draft

Run a question in your agent, keep the calls you choose, and adapt a DSpark
draft to a frozen Qwen3-4B target. Leave one session out to compare with the
original draft. The client talks to a local service; it does not load the
checkpoint itself. This is an opt-in reference runtime. In the
[measured Apple MPS example](reports/agent-trace-local-serving.md) the target
alone was faster.

## 1. Prepare an isolated environment

Use a checkout or wheel **containing this feature**. An older package with
the same source version may have no `trace` command. Use Python 3.12 and the
[project environment](ENVIRONMENT.md). From the checkout, install this
revision into that environment and check the binaries you intend to use:

```sh
uv pip install .
draftfit trace --help
```

Install your preferred client separately. The executable must be visible
on the PATH of the terminal running the question.

| Client argument | Executable | Transport | Optional file question |
| --- | --- | --- | --- |
| `pi` | `pi` | Chat Completions | read |
| `hermes` | `hermes-agent` | Chat Completions | read_file |
| `opencode` | `opencode` | Chat Completions | read |
| `codex` | `codex` | Responses | scoped stdio MCP tool |
| `claude` | `claude` | Messages | Read |

If a package manager tries to provision a new client for every temporary
profile, point to an existing executable. For example, pass
`--client-bin hermes=/path/to/venv/bin/hermes-agent` to `ask`, `chat`, `launch` or
`install`. Repeat for other clients. Installed shortcuts keep the absolute
paths. Regenerate them after moving or replacing those environments.

Use a private working directory. Capture includes prompt and output token
IDs, assistant text, tool arguments, and tool results in subsequent requests.
Token IDs are reversible. Include only material you intend to train on.
Keep credentials outside the data, scripts and traces. A client runs with
the permissions of your local account; temporary profiles are not an OS
sandbox. Run the service on a trusted machine.

Cache the pinned target and a matching draft while online. The serving
and comparison commands load local weights only. This example uses the
same snapshots as the measured run.

```sh
umask 077
hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c
hf download deepseek-ai/dspark_qwen3_4b_block7 --revision 3457dff1417cb84927f6098a5fcb7cee85c934b7 --local-dir ./base-draft
export HF_HUB_OFFLINE=1
```

Use a BF16-capable device. The examples below use `mps` on macOS 14+;
`--device cuda` selects CUDA where provisioned. Plan for the target, the
draft, training state and about 2.3 GiB of new exports per changed batch.
For a pipeline test without real model weights, see
[the CPU example](#cpu-pipeline-check).

## 2. Collect only the questions you select

For a single conversation with the frozen target, use one terminal:

```sh
draftfit trace launch pi --device mps --capture ./calls --capture-session project-1
```

Type one message per line, then `/exit`. The model and its temporary local
listener stop with this command. Omit both capture options to try it without
recording. Use a different session ID for each independent task. Collect
at least three unrelated sessions before evaluating on a test split.

To keep the model warm across clients or ask about a file, start the
frozen target in one terminal instead. Run the questions in a
second terminal in the same working directory and environment.

```sh
draftfit trace serve --device mps --capture ./calls --allow-read
```

```sh
draftfit trace ask pi "What is 12 + 7?" --capture-session sum-1
draftfit trace ask pi "List two prime numbers." --capture-session primes-1
echo 'lookup key = MAPLE-81' > notes.txt
draftfit trace ask pi "Return only the lookup key." --read-file notes.txt --capture-session lookup-1
```

Replace `pi` with any client from the table. Each invocation starts a
one-shot profile; the session ID groups records for splitting, it does not
restore conversation history. Give related calls the same ID and separate
unrelated tasks. Some clients make auxiliary requests. One user question
can yield several model calls. Use at least three independent sessions for
a test split. Omit `--capture-session` for an unrecorded question.
Stop the server with Ctrl+C before training on the same device.

### Talk for several turns

With a running server use `draftfit trace chat pi`. Enter one message
per line. Type `/exit` or send EOF to finish. To record the whole
conversation on a capture-enabled server:

```sh
draftfit trace chat pi --capture-session project-1
```

Pi, Claude Code and OpenCode resume within a private temporary profile.
For Codex and Hermes, a local relay holds completed text turns in memory
and inserts them into the next request to the same local server. These
clients need permission to bind a temporary loopback port. The relay
does not replay tool calls. Each new `chat` starts fresh, even with the
same capture ID. Use `ask --read-file` separately for file questions.

For a file question, choose a regular UTF-8 file of 1–16,384 bytes.
The client sees a temporary copy named `evidence.txt`. The read route allows
one matching read proposal, then expects a completed assistant response
with the linked tool result. It rejects arbitrary paths, extra arguments
and second reads. This check verifies the exchange, not the answer's
meaning. Do not use a file that would exceed the model's token budget.

## 3. Inspect, adapt and evaluate

```sh
draftfit trace inspect --source otel ./calls/otlp --native-recipe qwen3-4b-dspark-native-8k
draftfit trace train --source otel ./calls/otlp --recipe qwen3-4b-dspark-native-8k \
  --base-draft ./base-draft --output ./day1
draftfit trace evaluate --batch ./day1 --device mps --tokens 32 --trials 5 \
  --output ./day1-evaluation.jsonl
```

Check the client counts, sessions per split and `verified_pairs` before training.
A paired invocation is the whole prefix the target saw plus its actual
completion. Earlier replies and tool results are context. Only the current
completion has a loss mask of one. No tool runs during training. The frozen
target regenerates the features from the saved IDs.

| Input | Recipe | What changes |
| --- | --- | --- |
| Verified native calls, including short replies and tool calls | `qwen3-4b-dspark-native` or `qwen3-4b-dspark-native-8k` | Markov and confidence heads. 4,096 or 8,192 tokens for the entire call. Up to 16 training and four validation windows. |
| [Paired telemetry, session logs, or transcripts](AGENT_TRACE_SOURCES.md) | `qwen3-4b-dspark-heads` | Long text selector, up to 16/4 windows at 512 tokens; text may be re-rendered and windowed. |
| Same long text inputs | `qwen3-4b-dspark` | Whole draft. Requires more memory. |
| Check a compatible checkpoint | `qwen3-4b-dspark-smoke` | One short head update and one validation window. |

A strict native batch fails if any call is unverified, too long or from a
different target. Use a separate folder for observed text. A different
target's native IDs require its own matching model; see
[token-only inputs](AGENT_TRACE_REPLAY_EXPORT.md#native-invocation-jsonl).
This workflow does not regenerate missing replies.

Compare `parity` with `requests` for every arm, then compare decode speed
and mean accepted prefix. Treat any mismatch as a failed comparison. For
a new task measure full client time and quality separately. See the
[metric definitions](benchmarks/agent-trace-evaluation.md). The default
MPS verifier checks one token at a time. It measures agreement and proposal
acceptance, not parallel speculative speed.

### Batch settings

Use **Trace training → Batch settings** in the workspace, or override only the
values you need on `trace train`. For example, with a verified local capture:

```sh
draftfit trace train --source otel ./calls/otlp --recipe qwen3-4b-dspark-native-8k \
  --base-draft ./base-draft --output ./tuned \
  --max-steps 8 --max-eval-steps 2 --max-length 8192 --num-anchors 8 \
  --accumulation-steps 4 --learning-rate 0.00005 --trainable heads --device mps
```

| Option | Meaning and defaults |
| --- | --- |
| `--max-steps` | Positive cap on optimizer updates. Native and heads: 16, smoke: 1, full and tiny: one entire pass. |
| `--max-eval-steps` | Positive validation window cap. Native and heads: 4, smoke: 1, full and tiny: follow the update cap if set, otherwise all. |
| `--max-length` | Tokens per window, at least 4. Native: 4,096 or 8,192 (these are also hard limits); heads: 512, smoke: 128, full: 4,096, tiny: 2,048. Never exceed the draft context. |
| `--num-anchors` | Positive number of DSpark anchor positions. Native and heads: 16, smoke: 2, full: 64, tiny: 8. |
| `--accumulation-steps` | 1–256 windows per update. Default 1. |
| `--learning-rate` | AdamW rate, greater than zero and at most 0.001. Default 0.0001 (tiny: 0.001). |
| `--trainable` | `heads` (Markov and confidence) or `all` (entire draft). Full and tiny default to all. The target remains frozen. |
| `--device` | `auto` selects BF16 CUDA then MPS for Qwen; choose `cuda` or `mps` explicitly to require one. Tiny defaults to CPU and resolves auto to CPU. |

This example makes up to eight updates using at most 32 training windows.
Each window runs separately. Four gradients are averaged per update; a short
last group uses its actual size. This controls effective batch size without
padding calls together. It does not repeat data to reach the cap. Validation
counts windows independently. Changing the trainable weights does not change
the recipe's selection policy or native checks.

Inspect `training` in `result.json` for resolved settings and `training.metrics`
for actual windows and optimizer steps. Each changed batch starts from the
chosen base; `--previous` preserves split history and allows identical work to
be reused. It does not resume optimizer state. Use the workspace schedule to
set the interval between batches. For other JSON layouts, see
[map your own model calls](AGENT_TRACE_SOURCES.md#map-your-own-model-calls).

## 4. Use the exported draft

```sh
draftfit trace install --batch ./day1 --output ./my-draft && \
./my-draft/launch pi
```

Use `./my-draft/launch-capture pi ./calls day2-pi` for an explicitly
recorded conversation instead. Both commands load the model once and
stop it on exit. For several clients, use the shared server instead:

```sh
./my-draft/serve
```

In a second terminal:

```sh
./my-draft/status
./my-draft/ask-pi "What is 12 + 7?"
./my-draft/ask-hermes "What is 12 + 7?"
./my-draft/ask-codex "What is 12 + 7?"
./my-draft/ask-claude "What is 12 + 7?"
./my-draft/ask-opencode "What is 12 + 7?"
```

Choose one server. Stop it before switching modes.

| Start in terminal A | Invoke in terminal B | Saved content |
| --- | --- | --- |
| `./my-draft/serve` | `./my-draft/ask-pi "Question"` | None from Draftfit |
| `./my-draft/serve` | `./my-draft/chat opencode` | None from Draftfit |
| `./my-draft/serve-read` | `./my-draft/read codex notes.txt "Summarize these notes."` | None from Draftfit |
| `./my-draft/serve-capture ./calls` | `./my-draft/capture-claude day2-1 "Question"` | Completed calls in `./calls/otlp` |
| `./my-draft/serve-capture ./calls` | `./my-draft/capture-chat codex day2-3` | Completed calls together under one session ID |
| `./my-draft/serve-capture-read ./calls` | `./my-draft/capture-read opencode day2-2 notes.txt "Return only the lookup key."` | Includes file results on the following call |

Scripts pin the Python environment, port and candidate digest. Keep the
environment, model cache and original batch in place. The default service
is `127.0.0.1:8091`, one greedy text request at a time. It serves a subset
of three protocols. SSE events are buffered until generation completes.
Tool use is opt-in; the general `--allow-tools` endpoint is a separate
integration for clients that control tool execution themselves. It accepts
one declared function per completion, not parallel calls, arbitrary stateful
continuations or multimodal input.

## 5. Refresh or roll back

```sh
draftfit trace train --source otel ./calls/otlp --recipe qwen3-4b-dspark-native-8k \
  --base-draft ./base-draft --previous ./day1 --output ./day2
```

Use a fresh output directory for every run. `--previous` keeps known
sessions in the same partition. An unchanged fingerprint reuses the earlier
verified candidate. For a changed input, training starts from the supplied
base with a new optimizer. Keep the original directory referenced by
reuse receipts. If the recorded `training/session-split.json` is missing
or fails verification, restore it before continuing. This preserves the
assignments of contributors who leave and return. Missing snapshots or
exports trigger fresh training with the existing assignments.
A failed run does not publish shortcuts; correct its input
and retry with a new output folder. A mismatched digest, missing file, or
impossible MPS confidence update calls for a new export.

Stop the server with Ctrl+C. To compare or recover, start one of:

```sh
draftfit trace serve --batch ./day1 --device mps --arm baseline
draftfit trace serve --device mps --arm target
```

Use `draftfit trace ask pi "Question"` for these arms. Saved candidate
shortcuts deliberately refuse a target-only or different draft service.
Remove only the shortcut folder when done. Installation does not add a login
job or edit global agent configuration.

## Team inputs

Use one [authenticated collector inbox](AGENT_TRACE_COLLECTOR.md#team-inbox)
or explicit source owners. Never register the same file for two owners.
Keep the affiliation and session IDs stable between runs.

```sh
draftfit trace inspect --member design otel ./design/otlp --member eng otel ./eng/otlp
draftfit trace train --team ./team --recipe qwen3-4b-dspark-native-8k \
  --base-draft ./base-draft --output ./team-day1
```

Members can share the same local session ID without merging conversations.
A capped batch rotates calls among members **after** partitioning. The order
for each member follows the snapshot. This is not a quota of tokens or
windows. One long text call can use several windows. An unlabeled source
shares one local pool. For recurring collection see the
[workspace scheduler](WEB_WORKSPACE.md#use-the-workspace).

## Deliver a team draft

After evaluating a Qwen3-4B DSpark batch, create a new directory outside
the batch. Use an access-controlled location for the weights.

```sh
draftfit trace bundle --batch ./team-day1 --output ./team-draft
```

Send only `team-draft/` (`bundle.json`, `config.json`, `model.safetensors`).
Keep traces, optimizer state, membership files and the original training
directory on the trainer. Provide the printed `draft_sha256` to recipients
through a separate trusted channel. It identifies the combined draft files;
it is not a signature. Weights can still reflect private training data.

On the recipient machine install the same Draftfit build and a client.
Cache the pinned **target** from step 1. The recipient needs neither the
base draft nor access to the batch. Set `DIGEST` to the value received
from the trainer and choose a local device:

```sh
draftfit trace install --bundle ./team-draft --expect-draft "$DIGEST" \
  --device mps --output ./my-draft && \
./my-draft/launch pi
```

Installation and each server start verify the bundle. A different target,
an extra file or a digest mismatch blocks loading. For rollback, keep the
previous bundle and its shortcuts, stop this server and start the previous one.

## CPU pipeline check

Run this from the checkout or an exported asset directory. This fixture
checks import, training and export, not client answer quality or speed.

```sh
draftfit trace train --recipe tiny-cpu --output ./cpu-check \
  --source transcript examples/data/agent_traces/three-sessions.jsonl
draftfit trace evaluate --batch ./cpu-check --tokens 5 --trials 1 \
  --output ./cpu-check-evaluation.jsonl
```
