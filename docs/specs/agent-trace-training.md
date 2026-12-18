# Local agent calls to scheduled draft training

## Local deployment acceptance

Verify a new exported draft through the installed loopback service. Compare
its greedy tokens against the same frozen target on fresh prompts. Check
Pi, Hermes, OpenCode, Codex and Claude Code with isolated client settings.
Record which clients reached the model, which replies each consumed, and
which profiles were tested. Keep raw model inputs local.

Accept complete calls through OTLP even when a producer sends logs. Preserve
session boundaries across registered contributors. For native captures check
the target revision, original prompt and completion IDs, and supervision mask
before training. Verify template replay separately. Exercise unchanged reuse,
damaged checkpoint rejection and rollback. Keep live serving opt-in.

A workspace operator can register local session files or directories, enable
a collector, pick a draft recipe and schedule, and inspect the resulting local
checkpoint. This feature operates while the loopback workspace is running.
The scheduler never uploads a session, executes a tool call, or deploys weights.

| Requirement | Acceptance evidence |
| --- | --- |
| Pi, Hermes, Codex, Claude | Map each supported producer format to identified calls. Preserve context boundaries, tool messages and source quality. Fail explicitly for unsupported shapes. |
| Langfuse and OpenTelemetry | Pull generation observations using environment credentials or accept authenticated OTLP/HTTP JSON. Store them locally before training. Reject metadata-only telemetry as training data. |
| Replay | Separate the recorded response from its prompt. Measure token agreement where source tokens exist and label reconstructed histories. Never attach old tool results to newly sampled calls. |
| Adaptation | Group partitions by session. Verify a real optimizer update, checkpoint reload and held-out behavior. Distinguish CPU fixture, production GPU training and live serving evidence. |
| Recurrence | Persist the schedule across workspace restart. Use a single workspace job slot for timer and manual triggers. Repeated unchanged successful batches skip the trainer; failed batches remain retryable. |
| Management | Use the browser to register/remove sources, save/disable the schedule, run a batch, and inspect status and output. Keep source contents and credentials out of public artifacts. |
| Conversations | Use a temporary client profile with a shared service or an owned listener. Check the previous assistant turn on the second model input. Stop on incomplete answers. Record only with an explicit session. |
| Team delivery | Bind shortcuts and export commands to a verified candidate. A recipient with the pinned target, a separate digest and an inference bundle can run without access to training data. |

The existing workspace controls process execution. The trainer subprocess reads
a frozen source registration list for each run and writes a private canonical
dataset and training artifacts under the workspace state directory. The next
scheduled run scans the sources again. A stopped server misses ticks; the next
start runs one overdue batch after local execution has been enabled. Active
jobs take precedence over a due batch. Removing the last source disables the
schedule. Removing a source does not delete its input or old checkpoints.

## Batch controls and portable input

- CLI and workspace schedules share named recipes and optional overrides.
  Preserve the defaults and record resolved settings. A changed effective
  training setting must invalidate reuse, without reassigning sessions.
- One window is resident per forward pass. Accumulate gradients across
  windows using TrainerCore. Normalize the last partial update by its
  actual size. Cap optimizer updates and validation windows separately.
- Import a completed model call from JSON or JSONL with a declarative field
  map. Check values before snapshotting. Preserve call identities, tool and
  reasoning context and captured tokens. A field map cannot assert native
  agreement, change contributor ownership or execute code.
- Generate a revision-bound AST comparison and measured line, branch and
  combined coverage tables. Require all three values above 80% for both
  the adapter and expanded product inventory. Fail on missing measurements.

## Verification

- [Installed client and team replay](../reports/agent-trace-local-serving.md) covers five real local clients, scoped file reads, repeated Collector delivery, and actual MPS adaptation. See the [operator guide](../AGENT_TRACE_QUICKSTART.md).

- [Actual Pi, Hermes, Codex and Claude clients](../reports/agent-trace-connections.md) produced native logs and HTTP captures through a loopback model fixture. The checks compare wire bodies and train on the captured calls.
- [Self-hosted Langfuse](../reports/agent-trace-langfuse.md) verifies native ingestion, authenticated incremental sync, a scheduled optimizer update and unchanged checkpoint reuse.
- [Three-arm replay](../benchmarks/agent-trace-evaluation.md) checks target parity, accepted prefixes and decode time on untouched sessions.
- [Live lookup task and scheduled Qwen3-4B adaptation](../reports/agent-trace-live-evaluation.md) reports actual MPS updates, checkpoint reloads and task completion time. This is a local Transformers reference path. It does not certify a CUDA deployment, SGLang or vLLM serving, or a personal speedup.

The daily job stores baseline and candidate exports for diagnosis. On the
verified 4B setup a changed batch occupied about 2.3 GiB. Choose a state
directory with room for future checkpoints. No automatic retention or
deletion is enabled. Unchanged batches reuse the previous candidate after
verifying its checkpoint digest. Source removal leaves old snapshots intact.

### Selecting long text turns

The full and daily heads recipes keep each completed invocation whose assistant
response contains at least 64 visible text tokens (pinned Qwen tokenizer, without
special tokens). The threshold excludes template overhead and reasoning. A mixed turn is excluded unless the Codex log records one assistant text event
followed only by tool requests. In that case the selector keeps that text,
omits the tool payload and trains it without a fabricated end-of-turn token.
Later prompts retain the original complete turn. Earlier
tool requests and results stay in later turns' prompts. A session may yield
several examples and long responses can span several training windows. CPU and
one-step smoke recipes retain all turns for protocol validation.

In each production batch, `all-calls.jsonl` is the private import and `calls.jsonl`
contains the selected examples used for training and held-out replay.
`selection.json` counts selected, tool-call and short/empty turns before window
limits. A batch needs eligible turns from independent train and validation
sessions. It does not borrow held-out data if a partition is empty.

A private acceptance run selected 32 examples from eight Codex sessions:
nine complete text responses and 23 verified leading text messages. The session
split was six for training, one for validation and one for testing. A scheduled
Qwen3-4B job ran 16 optimizer steps on MPS, reloaded its exported weights,
and reused the checkpoint on an unchanged repeat. This checks the data and
training path; it does not establish that adaptation improves serving speed.
To generate a separate dataset from an existing canonical snapshot, use a
fresh output path and choose the minimum length in visible response tokens:

```sh
python -m draftfit.agent_traces.selection all-calls.jsonl long-text.jsonl --min-text-tokens 64
```

### Ownership and compatibility

| Boundary | Responsibility |
| --- | --- |
| Collectors and gateways | Authenticate sources, persist source payloads and recover observed calls. They do not choose training policy. |
| Format adapters | Convert each producer's output to a normalized call. Preserve custom tools, reasoning blocks, original token evidence, fidelity and source lineage. |
| Dataset preparation | Deduplicate calls, select text, assign related sessions together, and render training windows and masks. Both the trainer and [pretokenized export](../AGENT_TRACE_REPLAY_EXPORT.md) consume the same window iterator. |
| Workspace scheduler | Persist source registrations and deadlines, acquire the shared job slot, and launch a manifest. |
| Application | Compose CLI and web jobs, validate recipes and receipts, and pass prepared sample groups to the local trainer. Publish the verified result with its session history. |
| Training and export | The DSpark strategy and trainer consume token windows without agent records. The HF writer saves and verifies draft weights. The bundle exporter packages only the model and its manifest. |
| Verification and serving | Receipts verify checkpoints and assignment history. The same decoder runs evaluation and serving. The local HTTP adapter owns recording, request limits and the listener lifecycle. |
| Client profiles and installation | Per-client options stay in profiles. Clients manage isolated conversations and verify request receipts. Installation creates local shortcuts; a bundle contains model files and metadata only. |

See [runtime ownership and validation](../reports/agent-trace-local-serving.md#shared-runtime-and-compatibility)
for the enforced dependency rules and comparison with the previous implementation.

Existing manifests, receipts and saved schedules retain their format. The changed
training implementation invalidates the old reuse fingerprint once. Subsequent
unchanged jobs reuse the verified checkpoint as before. New snapshots order OTLP calls
within sessions by capture time when present. Capped partitions rotate
calls among contributors after assigning sessions. Each contributor retains
snapshot order. A long response can consume multiple windows. Saved
batches keep their original snapshots and assignment ledgers.
