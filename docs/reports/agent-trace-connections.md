# Native agent connection acceptance

This smoke runs Pi, Hermes, Codex, and Claude Code through the Draftfit gateway to a loopback model fixture. It compares each native journal with the gateway OTLP capture of the same turn. Only the calls imported from OTLP go to the trainer. No collector service or external model is required.

## Reproduce on macOS

From this checkout, use a Python interpreter with the Draftfit CPU dependencies. Set HERMES_PYTHON and HERMES_SOURCE to absolute paths for your Hermes installation:

```sh
HF_HUB_OFFLINE=1 python \
  scripts/verify_agent_trace_connections.py \
  --hermes "$HERMES_PYTHON" \
  --hermes-source "$HERMES_SOURCE"
```

Use an absolute Hermes interpreter path because each native client starts in a new working directory. Add `--clients claude` (or another client name) to run just that check. The harness prints the private temporary directory it retains. Under each client, `1-exchange.json` and `2-exchange.json` identify the native and OTLP files by path and full SHA-256. The training `receipt.json` records the split, source fidelity, replay diagnostics, losses, and checkpoint path. Keep the profiles and captures private.

| Client tested | Native entry point and evidence | Loopback endpoint |
| --- | --- | --- |
| Pi 0.80.10 | Print mode with a custom provider in the temporary agent's `models.json`; native session JSONL | `/v1/chat/completions` |
| Hermes checkout 3b42157858 | Installed source CLI `run_agent.py --save_sample` using the installation's virtualenv; native completed ShareGPT trajectory JSON | `/v1/chat/completions` |
| Codex 0.160.0 | `codex exec` with a local Responses provider; native rollout JSONL | `/v1/responses` |
| Claude Code 2.1.272 | `claude --bare -p` with a local Anthropic base URL; project transcript JSONL | `/v1/messages` |

Each turn has a unique prompt and an independently generated reply. The fixture accepts the prompt on the local model endpoint. The script imports the untouched client file with `read_calls` and requires both strings in their respective roles. Hermes can also retain its literal empty thinking block before the answer. The sandbox allows the client to connect only to its assigned gateway port. The harness compares both captured HTTP entity bodies byte for byte with the upstream fixture. After importing the capture, it checks the full text prefix in role order, the assistant reply, the session ID, and every tool definition against the request. Each client supplies two independent OTLP sessions to a separate `tiny-cpu` run. The trainer checks finite loss and reloads the saved draft weights; the harness requires one training call, one evaluation call, and an optimizer step.

## Impact on existing flows

Claude Code wrote attachment records before the parent user message. The previous reader stopped at the first forward reference. The Claude reader now holds descendants until their UUID parent arrives; the original source line remains the call's provenance. An absent parent still fails. Pi, Hermes, and Codex keep their existing import paths. A truly incomplete Claude file without its user row cannot demonstrate a training pair.

The initial Hermes launcher probe failed under an empty HOME. Its virtualenv console wrapper was also stale and ignored the query arguments. During diagnosis it loaded credentials from the installation's project dotenv, despite the clean process environment. Network egress was restricted to the fixture; this run was discarded. The final harness hides dotenv files and the real home, grants read access to the Hermes installation for its interpreter and source, and denies writes outside the test directory apart from the terminal and null devices. The fixture accepts only absent or dummy authentication headers. The Hermes entry point here is the trajectory CLI.

All four native journal readers label these examples reconstructed. This is a single text turn with a local protocol fixture and a random CPU teacher. Hosted model access, token identity with a production model, tool execution, training quality, and GPU training were not tested.

## Earlier direct-to-fixture baseline (2026-12-01)

macOS arm64, base `ac445760` with the working trace modules. The complete command exited 0. Each row had one optimizer step, one training call, and one evaluation call.

| Source | Transcript SHA-256 prefixes (runs 1, 2) | Train loss | Eval loss |
| --- | --- | ---: | ---: |
| pi | `62f6cfc7b343b7c5`, `6b92db3e8bcfdd4a` | 0.649887 | 0.647231 |
| hermes | `7c3680ec51e220d8`, `d9695d8e54566697` | 0.646271 | 0.640202 |
| codex | `af4a875727647968`, `740d01f47eaf4ebb` | 0.647470 | 0.642750 |
| claude | `2b1abf4bb368f020`, `53abcd5759a7cdca` | 0.649050 | 0.644433 |

The source regression suite also passed: `python3 -m unittest tests.test_agent_trace_sources` (8 tests).

## Gateway to training (2026-12-01)

The command above exited 0 on macOS arm64 at base `ac44576` with working gateway SHA-256 prefix `18f7e622f025d7c7`. All eight exchanges passed the wire-body and imported-message comparisons. Each row compares the native journal and OTLP capture of the same two sessions. Counts are per session.

| Client | Prefix messages, native → OTLP | Tool definitions, native → OTLP | OTLP SHA-256 prefixes (runs 1, 2) | Train loss | Eval loss |
| --- | ---: | ---: | --- | ---: | ---: |
| pi | 1 → 2 | 0 → 1 | `3934b95054f47aa1`, `98e44a8016a56754` | 0.648841 | 0.645886 |
| hermes | 2 → 2 | 0 → 19 | `f6b233fa50e504e6`, `3b4316340a41fd3a` | 0.647295 | 0.644929 |
| codex | 4 → 4 | 0 → 9 | `bc5ecb9cc6d28791`, `f7a9d9dd8159c5fe` | 0.649537 | 0.642217 |
| claude | 1 → 2 | 0 → 1 | `d2fedfc56862fde8`, `355a8fea80cc5720` | 0.648100 | 0.642342 |

Each training receipt reports two observed source calls, one training session, one held-out session, and one optimizer update. All four checkpoints reloaded with identical saved weights. Pi and Claude gained the system message missing from their journals. Hermes recorded an empty thinking wrapper in its journal that was absent from the model reply. All four gained the exact tool definitions sent by the client. No gateway protocol change was needed for these calls. The gateway and source regression suites passed together (16 tests).

Observed fidelity describes HTTP messages. The tiny CPU tokenizer reconstructed the training template; no provider token IDs were available. The 2,048-token training window dropped earlier prompt tokens for Pi, Hermes, and Codex. The capture comparison covered the full requests; training does not establish that every schema token influenced the update. The fixture returned text only. Tool execution, a production teacher, GPU behavior, and model quality were not evaluated.

### Process ownership

An early diagnostic left a wrapper and its child running. Cleanup verified their ownership, terminated their process group and confirmed it was empty.

The verifier now gives each client its own process group, denies group/session changes and `posix_spawn` inside the macOS sandbox, and blocks the osascript and launchctl launchers. After the client exits or times out, the verifier terminates the owned group and checks it is gone. A local probe exercised success, nonzero exit and timeout with a forked child that ignored SIGTERM and tried to detach. The child disappeared in all three cases and a separate control process survived. The eight native sessions above passed with the same restrictions.
