# Capture the HTTP request sent to a local model

Use the gateway when a native trace has timing and token counts but lacks model input or output. It captures the UTF-8 HTTP entity bodies that crossed the inference boundary, including tool schemas and template overrides. The inference server still owns tokenization and any server-side template. A capture cannot establish the exact token IDs unless the server or request supplies them.

## Manage capture in the workspace

Open **Trace Training → Live capture** in a workspace started with
`--allow-local-execution`. Choose the client, enter a conversation ID, and
set the upstream port of your local inference server. Choose a different,
unused listener port and select **Enable capture**. Use the displayed POST
endpoint to configure that client invocation (see client-specific base URLs
below). No existing traffic or profile is changed by the workspace.

The workspace registers its private `trace-gateway/otlp` directory as an
OpenTelemetry training source. Restarting the listener reuses the same port,
settings and source. Stop capture before changing the client or session.
Stopping or closing the workspace drains accepted requests and releases the
listener. A reopened workspace starts with capture off; saved calls and the
source remain available for training.

## Start one listener for one conversation from the CLI

In the Draftfit checkout, start a local, keyless HTTP inference server first. It must implement the client's protocol at the path in the table below. The gateway does not translate between APIs. In a shell with Python 3.12, run:

```sh
umask 077
export MODEL=your-served-model
export CLIENT=codex                 # codex, claude, pi, hermes, or opencode
export SESSION_ID="$(python -c 'import uuid; print(uuid.uuid4())')"
export TRACE_SPOOL="$(mktemp -d)"
python -m draftfit.agent_traces.gateway --client "$CLIENT" \
  --session-id "$SESSION_ID" --upstream-port 8000 --port 4319 \
  --output "$TRACE_SPOOL" &
GATEWAY_PID=$!
```

Wait for `Listening on 127.0.0.1:4319`, then run **one** matching client below from the same shell. Replace `your-served-model` with an ID accepted by the inference server. The only upstream is `127.0.0.1:<upstream-port>`. Client URLs, headers and redirects cannot select a different destination. Client authentication and cookies are discarded. Use a dummy credential if the SDK requires one. Do not include credentials in prompts, tool results or model settings: the bodies are stored verbatim.

| Client | Incoming POST path | Session grouping |
| --- | --- | --- |
| Pi | `/v1/chat/completions` | Pass the same UUID to Pi and the gateway. |
| Hermes | `/v1/chat/completions` | Use a fresh capture UUID per chat, or use the native ID when resuming. |
| OpenCode | `/v1/chat/completions` | Use a fresh capture UUID per thread. One question can produce auxiliary calls. |
| Codex | `/v1/responses` | Use a fresh capture UUID for a new thread, or the known thread ID when resuming. |
| Claude Code | `/v1/messages` (also `?beta=true`) | Pass the same UUID to Claude and the gateway. |

The configured ID becomes `gen_ai.conversation.id` on every call to this listener. A capture UUID is an operator-assigned correlation key; it does not discover native session IDs. Start another listener with a separate port and ID for a concurrent conversation. Each exchange has independent trace and span IDs, even on retries.

### Codex

Use an HTTP [Responses provider](https://developers.openai.com/codex/config-reference/). Disable request compression for this invocation. In an empty disposable directory:

```sh
codex --disable enable_request_compression \
  -c 'model_provider="capture"' \
  -c 'model_providers.capture.name="Local capture"' \
  -c 'model_providers.capture.base_url="http://127.0.0.1:4319/v1"' \
  -c 'model_providers.capture.wire_api="responses"' \
  -c 'model_providers.capture.supports_websockets=false' \
  -c 'model_providers.capture.requires_openai_auth=false' \
  exec --skip-git-repo-check --sandbox read-only --model "$MODEL" 'Reply with hello.'
```

The request must contain its input history. Continuations that reference server-side conversations or previous responses cannot supply a self-contained training prefix.

### Claude Code

Use a local server that implements Anthropic Messages, including the model ID and beta features the client requests. Set the [gateway base URL](https://code.claude.com/docs/en/llm-gateway) to the origin without a trailing `/v1`:

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:4319 ANTHROPIC_AUTH_TOKEN=local-placeholder \
  claude --session-id "$SESSION_ID" --model "$MODEL" --tools "" -p 'Reply with hello.'
```

### Pi

Add this entry to the `providers` map in Pi's `~/.pi/agent/models.json`. Replace the model ID with the value of `$MODEL`. Preserve any other providers.

```json
"capture": {
  "baseUrl": "http://127.0.0.1:4319/v1",
  "api": "openai-completions",
  "apiKey": "local-placeholder",
  "models": [{"id": "your-served-model"}]
}
```

```sh
pi --provider capture --model "$MODEL" --session-id "$SESSION_ID" -p 'Reply with hello.'
```

### Hermes

Select the custom provider for this invocation. For an existing chat, set the gateway's session ID to the Hermes ID before startup and append `--resume "$SESSION_ID"` to the command.

```sh
hermes chat --provider custom --base-url http://127.0.0.1:4319/v1 \
  --api-key local-placeholder --model "$MODEL" -q 'Reply with hello.'
```

### OpenCode

Point a custom [OpenAI-compatible provider](https://opencode.ai/docs/providers/)
at `http://127.0.0.1:4319/v1` and select a model served by the configured
upstream. Check the agent's small-model setting as well. For isolated
one-shot requests to the built-in target, use
[`draftfit trace ask opencode`](AGENT_TRACE_QUICKSTART.md).

## Import and check a capture

Register `$TRACE_SPOOL/otlp` as a local **OpenTelemetry** source in Trace Training. Stop the gateway after the client exits with `kill "$GATEWAY_PID"`. Check one file without displaying its contents:

```sh
python - <<'PY'
import os
from pathlib import Path
from draftfit.agent_traces.sources import read_calls

files = sorted((Path(os.environ["TRACE_SPOOL"]) / "otlp").glob("*.json"))
assert files, "no completed captures"
for file in files:
    call, = read_calls("otel", file)
    assert call["session_id"] == os.environ["SESSION_ID"]
print(f"{len(files)} paired calls")
PY
```

The mode-0600 file is one OTLP generation span. Standard attributes carry the normalized input, assistant output, tools, model and session. `draftfit.client` identifies the configured client. `draftfit.request.body` and `draftfit.response.body` are strings containing the original UTF-8 entities, including whitespace and SSE framing. The importer reads `draftfit.chat_template_kwargs` and `draftfit.original_input_ids` directly as JSON string attributes. The gateway accepts the aliases `template_kwargs` and `input_ids` and prefers explicitly returned values over request values. Each attribute is limited to 256 KiB of encoded JSON; token lists are limited to 32,768 nonnegative 32-bit signed integers. The importer does not parse either raw body for metadata. Tool calls remain data. The gateway never invokes a tool.

## Failure and resource limits

An upstream HTTP error is returned without creating a training example. A malformed or unsupported request fails with 4xx; an unpairable successful reply or storage failure produces 502 before a JSON success body is sent. A stream relays intermediate events immediately. If it cannot pair and store the response, it closes without the terminal event or final HTTP chunk and emits a content-free error on stderr. Treat a truncated stream as a failed call. The client may retry it.

The listener accepts up to four connections, with 8 MiB limits on each request and response, a 60-second idle timeout and five-minute socket deadlines. Only length-delimited uncompressed JSON requests and uncompressed JSON or SSE generation replies are supported. The dedicated spool stops accepting new captures at 10,000 files or 1 GiB. Archive completed files privately and restart with a fresh spool. There is no automatic deletion.

The final encoded OTLP batch must also fit 8 MiB, including raw bodies and
normalized messages. This can rule out an exchange even when both HTTP
entities fit individually.

Run the protocol regressions without an external service or GPU:

```sh
python -m unittest tests.test_agent_trace_gateway
```
