# Collect agent traces for Draftfit

Choose one destination for each producer. A workspace-managed connection writes directly to the workspace inbox. The standalone CLI writes to a directory you can register as a local source later. Both save raw, potentially sensitive content; neither reads browser cookies, discovers agent sessions, or reconstructs missing messages.

## Start a receiver

From this source checkout on Linux or macOS, use Python 3.10+ (3.12 recommended). The standalone module uses only the standard library. For a dedicated collector environment, run:

```sh
uv venv --python 3.12 .venv-collector
. .venv-collector/bin/activate
python -m draftfit.agent_traces.collector --help
umask 077
export DRAFTFIT_PRODUCER_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export TRACE_SPOOL="$HOME/.local/share/draftfit/traces"
python -m draftfit.agent_traces.collector serve --output "$TRACE_SPOOL"
```

The endpoint is `http://127.0.0.1:4318/v1/traces`. Use `--port` to change the port. Supply the same token to the producer through its private environment or settings. Restart both sides together when rotating it.

For a **managed connection**, set `DRAFTFIT_PRODUCER_TOKEN` in the workspace server environment before startup. Add a managed **OpenTelemetry** source in Trace Training. Use the workspace backend origin followed by `/v1/traces`, including its actual port. Do not start the standalone server for this source. The browser workspace token cannot publish traces; the producer bearer cannot register sources. Removing the managed registration stops new uploads.

Both endpoints accept uncompressed `application/json` OTLP trace batches up to 8 MiB. Use `Authorization: Bearer <producer token>`. The standalone listener requires Content-Length; the managed endpoint also accepts streamed/chunked requests. Neither implements gRPC, protobuf, logs or metrics. Do not send a Langfuse SDK's ingestion traffic to either endpoint.

To check connectivity without sending a conversation, export `TRACE_ENDPOINT` in the producer shell (for example, `export TRACE_ENDPOINT=http://127.0.0.1:4318/v1/traces`), then run:

```sh
python - <<'PY'
import os
from urllib.request import Request, urlopen
req = Request(os.environ["TRACE_ENDPOINT"], data=b'{"resourceSpans":[]}', headers={
    "Authorization": "Bearer " + os.environ["DRAFTFIT_PRODUCER_TOKEN"],
    "Content-Type": "application/json",
})
with urlopen(req) as res:
    print(res.status, res.read().decode())
PY
```

Expect `200 {}`. This confirms delivery only. A training call requires message content on both sides of a generation.

## Configure the producer

### Pi and Hermes via Langfuse

Use a Langfuse project you control. Set the URL explicitly to select its region or self-hosted instance. These plugins send agent data to that project **before** Draftfit downloads it. Use private environment injection for the project's public and secret keys.

- **Pi:** Install with `pi install npm:@langfuse/pi-observability-plugin`. Set `LANGFUSE_BASE_URL`, `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in the Pi environment. Restart Pi and complete a turn. Check its generation input and output in Langfuse. The [official extension](https://github.com/langfuse/pi-observability-plugin) instruments Pi events; a transcript or turn summary alone does not establish the exact provider request.
- **Hermes:** With the [official catalog plugin](https://hermes-agent.nousresearch.com/marketplace/langfuse), run `hermes plugins install langfuse` for the active profile. Configure `HERMES_LANGFUSE_BASE_URL`, `HERMES_LANGFUSE_PUBLIC_KEY` and `HERMES_LANGFUSE_SECRET_KEY`. Restart Hermes, confirm `hermes plugins list` shows it enabled, and complete a turn. Older installations may have the bundled `observability/langfuse` plugin. The catalog version sanitizes content by default and can truncate it. Metadata-only mode cannot provide training pairs. Tool spans and reasoning token counts are not assistant completions.

### Codex and Claude Code via OTLP

- **Codex CLI:** Add the following settings to the user-level `~/.codex/config.toml`, merging with any existing `[otel]` table. Set the actual endpoint and bearer locally and protect the file with mode 0600. TOML does not expand shell variables in these values. Restart Codex. See the [official configuration schema](https://developers.openai.com/codex/config-schema.json).

  ```toml
  [otel]
  log_user_prompt = false
  trace_exporter = { otlp-http = { endpoint = "http://127.0.0.1:4318/v1/traces", protocol = "json", headers = { Authorization = "Bearer REPLACE_WITH_PRODUCER_TOKEN" } } }
  ```

  Native traces can identify requests and tool activity. Prompt logging and agent response log events do not guarantee paired, ordered provider input and output on a generation span. An OTLP **log** exporter targets another signal. For a reconstructed conversation use the Codex JSONL source; for observed model turns instrument the provider boundary.

- **Claude Code:** On versions that support [beta distributed tracing](https://code.claude.com/docs/en/monitoring-usage), launch a fresh session with:

  ```sh
  export CLAUDE_CODE_ENABLE_TELEMETRY=1 CLAUDE_CODE_ENHANCED_TELEMETRY_BETA=1
  export OTEL_TRACES_EXPORTER=otlp OTEL_LOGS_EXPORTER=none OTEL_METRICS_EXPORTER=none
  export OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=http/json
  export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT="$TRACE_ENDPOINT"
  export OTEL_EXPORTER_OTLP_TRACES_HEADERS="Authorization=Bearer $DRAFTFIT_PRODUCER_TOKEN"
  claude
  ```

  Native spans relate a prompt, model request and tool executions. Prompt text and tool details are redacted by default. Enabling their logging does not guarantee the full provider message list or assistant response. Versions with only logs/metrics cannot send traces here. Managed Claude settings may override local endpoint or credential settings. Use Claude session JSONL for reconstructed history, or use an explicitly instrumented generation for observed messages.

## Sync Langfuse

Set `LANGFUSE_BASE_URL`, `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in the process running the sync; Hermes-prefixed variables alone do not configure Draftfit. The keys need project trace read access. Use HTTPS, or HTTP on loopback for a local Langfuse server. Cross-origin and same-origin redirects are refused. The collector first requests the [Observations v2 API](https://langfuse.com/docs/api-and-data-platform/features/public-api). If the first request returns 404, it uses the numbered v1 observation pages on the same server. On v1 the keys must also be able to read parent traces: the session ID lives on the trace. Authentication errors and failed page or trace reads leave the checkpoint unchanged.

```sh
python -m draftfit.agent_traces.collector sync --output "$TRACE_SPOOL"
# Re-read an earlier interval for late, updated or previously omitted generations.
python -m draftfit.agent_traces.collector sync --output "$TRACE_SPOOL" --since 2026-10-01T00:00:00Z
```

The first sync reads the last day. Later runs start ten minutes before the last completed time window. A run pins its end time, follows every cursor (including on empty pages) or numbered v1 page, and checkpoints only after its final page is on disk. A failed run may leave complete records; retrying updates the same files. A process lock serializes syncs for the same URL and project key. An older observation updated outside the overlap requires an explicit backfill. The collector pulls generations only; upstream deletion does not remove local copies. For a managed Langfuse source, the workspace worker calls `sync(private_spool_path, None)` directly using its environment.

## Register and verify the exported files

| Connection | Source kind for `read_calls` / UI | Path for a standalone source |
| --- | --- | --- |
| OTLP | `otel` / OpenTelemetry | `$TRACE_SPOOL/otlp` |
| Langfuse | `langfuse` / Langfuse | `$TRACE_SPOOL/langfuse` |

Register the individual directory, not its parent. Managed sources already point at their inbox. Each OTLP JSON file contains one `resourceSpans` envelope. Identical canonical batches share a filename. Each Langfuse file contains `{"observations":[...]}` with one generation; the filename is derived from the source, trace ID and observation ID. JSON-encoded objects or arrays in input/output are decoded. Neither filename contains raw IDs. Writes use a private temporary file and atomic rename. The spool directory must be owned by the current OS user with mode 0700; put it under a trusted parent outside source control and shared backups. Export files have mode 0600. They are not encrypted or scrubbed. Temporary files left after a killed process have no JSON suffix and are ignored by the importer.

To count usable calls without printing their content:

```sh
python - <<'PY'
import os
from pathlib import Path
from draftfit.agent_traces.sources import read_calls
for kind, folder in (("otel", "otlp"), ("langfuse", "langfuse")):
    paths = (Path(os.environ["TRACE_SPOOL"]) / folder).glob("*.json")
    print(kind, sum(1 for p in paths for _ in read_calls(kind, p)))
PY
```

A metadata-only trace can be saved successfully and yield zero calls. For OTLP, check for `gen_ai.input.messages` and `gen_ai.output.messages` on the same successful generation span. For Langfuse, inspect the generation's message list and assistant output. Do not fill missing content from token counts. A 401 means the bearer is missing or incorrect; 409 on the managed endpoint means no unique managed source is registered; 413 means split the batch; 415 means check the transport and encoding.
