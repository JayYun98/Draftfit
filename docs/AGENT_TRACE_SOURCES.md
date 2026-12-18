# Import local agent calls

Register one producer per source directory. Select a single file if the
directory also contains unrelated JSON. Use a private spool outside the
checkout. The importer reads locally; neither the spool nor the canonical
calls are suitable for committing.

| Source | Files for directory discovery | What to select |
| --- | --- | --- |
| Codex | `.jsonl` | A rollout under `~/.codex/sessions/YYYY/MM/DD/`. Check the first record's `payload.cwd` privately to select the intended project. The importer uses `response_item`, not the duplicate display events. |
| Claude Code | `.jsonl` | The session transcript in the intended `~/.claude/projects/<project>/` directory. UUID parents select the branch. Adjacent fragments of one assistant message ID form one response. |
| Pi | `.jsonl` | A [Pi session](https://github.com/badlogic/pi-mono/blob/main/packages/coding-agent/docs/session.md) under `~/.pi/agent/sessions/`. Keep the header and the ancestors of each entry. |
| Message transcript | `.json`, `.jsonl` | An ordered `messages` array with a stable `session_id` and optional `trace_id`. Each assistant text reply yields one row with exactly its preceding history. |
| Model calls (`calls`) | `.json`, `.jsonl` | One independent input and response per record. Map nested keys without writing an adapter. |
| Hermes | `.json`, `.jsonl` | Run `hermes sessions export --session-id "$SESSION_ID" "$PRIVATE_SPOOL/hermes.jsonl"`. Supports session objects containing `messages` and completed [ShareGPT trajectories](https://github.com/NousResearch/hermes-agent/blob/main/website/docs/developer-guide/trajectory-format.md). Trajectory markup stays as recorded text. |
| Langfuse | `.json`, `.jsonl` | Generation observation snapshots from the sync command below, a v2 API page with `data`, or one generation per line. Input must include messages; output must include an assistant reply. |
| OpenTelemetry (`otel`) | `.json`, `.jsonl` | OTLP/HTTP JSON spans or logs with paired GenAI input and output messages, including OpenCode captures. Select the receiver's `otlp/` spool or the uncompressed JSON output of the [Collector file exporter](https://github.com/open-telemetry/opentelemetry-collector-contrib/tree/main/exporter/fileexporter). |

For exact prompt and completion IDs from the local service, see the
[agent quickstart](AGENT_TRACE_QUICKSTART.md). The CLI command
`draftfit trace inspect --source otel ./calls/otlp` reports paired calls
and the available client and time information without printing bodies.
`draftfit.client` labels recognized clients; unknown producers fall back to
the import kind. Spans keep start time, logs keep event time. Timestamps
order calls within a session, with IDs as tie breakers. They never link
otherwise unrelated requests. Missing clocks cannot establish chronology.
An OTLP count alone is not evidence of token fidelity.

## Map your own model calls

Choose **Model calls (JSON / JSONL)** in the workspace or use `--source calls`.
Each JSON object represents **one completed model invocation**. Supply the entire
prompt as seen on that call, including earlier turns, tool results and the
post-compaction history. The current reply is the only supervised portion.

Try this in an empty private folder:

```sh
cat > calls.jsonl <<'DATA'
{"conversation":0,"id":1,"input":{"prompt":"Read A."},"result":"A is empty."}
{"conversation":1,"id":1,"input":{"prompt":"Read B."},"result":"B is empty."}
{"conversation":2,"id":1,"input":{"prompt":"Read C."},"result":"C is empty."}
DATA
cat > fields.json <<'MAP'
{"session_id":"conversation","call_id":"id","messages":"input.prompt","response":"result"}
MAP
draftfit trace inspect --source calls calls.jsonl --field-map fields.json
draftfit trace train --source calls calls.jsonl --field-map fields.json \
  --recipe tiny-cpu --accumulation-steps 2 --output ./demo
```

JSON files may contain one object or an array. Use one object per line in JSONL.
The map reads **destination → input path**. Dots traverse nested objects only;
there are no expressions or array indexes. Unmapped fields keep their canonical
names; omit the map entirely for canonical input. A mapped path must exist on
each record. In the CLI one map applies to all `calls` inputs, including
`--member alice calls PATH`. The workspace saves a separate map per source.
Keep map files outside watched directories.

| Destination | Accepted value |
| --- | --- |
| `session_id`, `call_id` | Required, stable string or integer (including 0). Integers become strings; booleans are invalid. Call IDs must distinguish attempts within a session. |
| `trace_id`, `parent_session_id` | Optional identifiers. Trace defaults to session. Parent links keep related sessions in the same split. |
| `messages` | Required nonempty list of role messages or a single user string. Include the tool call ID for tool results. |
| `response` | Required assistant message or a single assistant string. Function and custom tool calls and `reasoning_content` can be part of assistant messages. |
| `tools`, `model`, `chat_template`, `chat_template_kwargs` | Optional tool definition list, model and template strings, and template arguments object. |
| `original_input_ids`, `native_completion` | Optional prompt IDs and typed completion evidence. Native recipes still verify the pinned model, rendered prompt, template digest, revision, decoded reply and stop token. |
| `status`, `completed`, `partial`, `finish_reason`, `stop_reason` | Skip failed, partial or truncated generations. If present, a stop reason must be `stop`, `end_turn`, `stop_sequence`, `tool_use`, `tool_calls`, `function_call` or `completed` (case insensitive). Check warnings before training. |

Mapping does not turn text into native token evidence. For token-only logs use
[invocations](AGENT_TRACE_REPLAY_EXPORT.md#native-invocation-jsonl). A stream of
deltas, a session tree or separately recorded request and response events needs
a reader that reconstructs complete calls. Add its name to `SourceKind`, implement
a reader yielding `NormalizedCall` via `make_call`, register its extensions and
reader in `_FORMATS`, then add a workspace label and fixtures for identity,
history, masks and malformed input. The trainer, inference engine and exporter
consume the existing contract. See [casting tests](../tests/test_agent_trace_casting.py).

## Split one message trace into training examples

From the repository root:

```sh
python -m draftfit.agent_traces.selection examples/data/agent_traces/message-trace.json examples.jsonl --source transcript
```

Each JSONL row contains `messages` (input) and `response` (output).
The example emits exactly two rows: messages 1–3 predict message 4, and
messages 1–5 predict message 6. Message 4 becomes input in the second row.
Tool calls and results stay in history; neither produces an example.
A trailing tool event does not fabricate a final reply. Both rows retain
the same session ID so they stay in the same training partition.

This command includes short assistant text by default. Add
`--min-text-tokens 64` to impose a length threshold on the output only.
In the workspace, register the original file as **Message transcript**.
The scheduled production recipe applies its 64-token filter after expansion.

## Collect telemetry locally

For workspace-managed connections, producer plugins, credentials and collector options, see the [collector guide](AGENT_TRACE_COLLECTOR.md). To use the standalone CLI, create a private spool before starting either command:

```sh
umask 077
export PRIVATE_SPOOL="$(mktemp -d)"
```

For Langfuse, set `LANGFUSE_BASE_URL`, `LANGFUSE_PUBLIC_KEY`, and
`LANGFUSE_SECRET_KEY` in the collector's environment. Run the following
command again to sync newer generation observations. Register
`$PRIVATE_SPOOL/langfuse` as the Langfuse source.

```sh
python -m draftfit.agent_traces.collector sync --output "$PRIVATE_SPOOL"
```

For OTLP, set `DRAFTFIT_PRODUCER_TOKEN` privately, then start the receiver:

```sh
python -m draftfit.agent_traces.collector serve --output "$PRIVATE_SPOOL" --port 4318
```

Configure the producer to POST uncompressed OTLP JSON to
`http://127.0.0.1:4318/v1/traces` for spans or `/v1/logs` for log records
with `Content-Type: application/json` and
`Authorization: Bearer <producer token>`. Register `$PRIVATE_SPOOL/otlp` as
the OTel source. Enable message capture in the producer: spans with only
timings, token counts or external content references cannot produce a call.
A protobuf or gRPC exporter needs an intermediate Collector configured to
export OTLP/HTTP with JSON encoding. Keep the receiver local. For contributor
credentials and forwarding, see [team collection](AGENT_TRACE_COLLECTOR.md).
An inbox keeps its owner when removed and re-registered. Use a fresh inbox
for a different contributor.

## Fidelity, errors and retries

`read_calls(source, path)` yields a prefix and a separate assistant response
for each call. Transcript sources report `reconstructed`: their files can
omit hidden instructions, dynamic tools or parts of the model request.
Langfuse and OTLP report `observed` when both sides of the generation were
recorded. Neither value establishes token agreement. Recorded tool schemas,
template settings and original input IDs are carried when supplied; tool
names alone are not schemas. Structured multimodal content is not a text
training sample.

JSONL records and top-level JSON array elements are consumed incrementally.
Each session or collector envelope is decoded as a unit. Schedule imports of completed snapshots; rereading a
file reconstructs the prefix from the beginning. Calls include source and
one-based record location. Missing session IDs on telemetry fall back to the
trace ID; Hermes trajectories without a native ID use a digest of the row.
Codex tool items without a model message ID use the session and source line.
Reordering or editing such input can change generated identities.

Incomplete or failed generations produce an `IncompleteCallWarning`; invalid
JSON, missing ancestors or malformed required fields stop iteration with
`ValueError`. Do not advance a checkpoint on that failure. Retry after the
writer closes the file. Warnings and parse errors omit message contents.
To check the connectors without printing a prompt or installing a training
runtime, run:

```sh
python -m unittest tests.test_agent_trace_sources tests.test_agent_trace_collector
```

## Pi forks and tool calls

Pi copies ancestor entries into a fork. Replay keeps the header's original
session ID. The trainer uses the parent session reference to assign the whole
family to one partition, including nested forks. Import all ancestors where
possible. Standard Pi filenames identify parents even after moving a spool.
For a custom parent filename, select the parent at its referenced location;
the importer never opens paths named by a transcript. Only opaque file
references are stored for custom names. When an intermediate session is absent,
identical copied Pi entries in the snapshot also connect related sessions.

An existing train, eval or test assignment applies to every newly discovered
relative. A ledger that already assigns a family to multiple partitions is
rejected. Start a fresh training run with a clean split to evaluate such
data; an old checkpoint may already have trained on a held-out response.

The [Pi Langfuse extension](https://github.com/langfuse/pi-observability-plugin/blob/237e61c38f066c1aeebd2817f051b2a5baa1741d/src/index.ts)
attaches its tool definitions to the first input message. The importer carries
those schemas into the chat template. If a recorded function call lacks its
arguments in either the prefix or the reply, the importer warns and skips
that generation. An explicitly captured empty argument object is valid.

Codex tool inputs and outputs need a recorded `call_id` for linkage. An
item's own `id` does not establish that link. If linkage is missing, the
importer warns and skips dependent calls across turn boundaries. A complete
compaction replacement history or a new session restores a usable prefix.
