"""Run native agents through the Draftfit gateway and train from its local OTLP captures (macOS)."""

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from draftfit.agent_traces import gateway
from draftfit.agent_traces.sources import read_calls


def fixture(path, body, reply):
    model = body["model"]
    if path == "/v1/chat/completions":
        base = {"id": "chatcmpl-local", "model": model, "created": 1}
        if not body.get("stream"):
            return dict(
                **base,
                object="chat.completion",
                choices=[
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply},
                        "finish_reason": "stop",
                    }
                ],
            )
        return [
            (
                None,
                dict(
                    **base,
                    object="chat.completion.chunk",
                    choices=[{"index": 0, "delta": delta, "finish_reason": stop}],
                ),
            )
            for delta, stop in [
                ({"role": "assistant", "content": reply}, None),
                ({}, "stop"),
            ]
        ] + [(None, "[DONE]")]
    if path == "/v1/messages":
        usage = {"input_tokens": 10, "output_tokens": 5}
        msg = {
            "id": "msg_local",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": usage,
        }
        block = {"type": "text", "text": reply}
        if not body.get("stream"):
            return {**msg, "content": [block], "stop_reason": "end_turn"}
        events = [
            ("message_start", {"message": msg}),
            (
                "content_block_start",
                {"index": 0, "content_block": {**block, "text": ""}},
            ),
            (
                "content_block_delta",
                {"index": 0, "delta": {"type": "text_delta", "text": reply}},
            ),
            ("content_block_stop", {"index": 0}),
            (
                "message_delta",
                {
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": usage,
                },
            ),
            ("message_stop", {}),
        ]
    elif path == "/v1/responses":
        item = {
            "type": "message",
            "id": "msg_local",
            "role": "assistant",
            "phase": "final_answer",
            "status": "completed",
            "content": [{"type": "output_text", "text": reply, "annotations": []}],
        }
        resp = {
            "id": "resp_local",
            "object": "response",
            "created_at": 1,
            "model": model,
            "output": [item],
        }
        events = [
            (
                "response.created",
                {"response": {**resp, "output": [], "status": "in_progress"}},
            ),
            (
                "response.output_item.added",
                {"output_index": 0, "item": {**item, "content": []}},
            ),
            (
                "response.output_text.delta",
                {
                    "output_index": 0,
                    "item_id": item["id"],
                    "content_index": 0,
                    "delta": reply,
                },
            ),
            ("response.output_item.done", {"output_index": 0, "item": item}),
            ("response.completed", {"response": {**resp, "status": "completed"}}),
        ]
    else:
        raise ValueError("unexpected endpoint")
    return [(name, dict(type=name, **data)) for name, data in events]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        path = self.path.partition("?")[0]
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        if self.server.prompt.encode() not in raw:
            self.send_error(400, "Expected fixture prompt")
            return
        try:
            payload = fixture(path, json.loads(raw), self.server.reply)
        except (ValueError, KeyError):
            self.send_error(404)
            return
        if any(
            self.headers.get(k) not in (None, "fixture", "Bearer fixture")
            for k in ("Authorization", "x-api-key")
        ):
            self.send_error(403)
            return

        if path == "/v1/messages":
            time.sleep(1)  # Allow native transcript writers to flush the incoming turn.
        stream = isinstance(payload, list)
        data = (
            "".join(
                (f"event: {name}\n" if name else "")
                + "data: "
                + (val if isinstance(val, str) else json.dumps(val))
                + "\n\n"
                for name, val in payload
            )
            if stream
            else json.dumps(payload)
        ).encode()
        self.server.requests.append((path, raw, data))
        self.send_response(200)
        self.send_header(
            "Content-Type", "text/event-stream" if stream else "application/json"
        )
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


PROCESS_RULES = (
    '(deny process-exec (literal "/usr/bin/osascript") (literal "/bin/launchctl"))'
    "(deny syscall-unix (syscall-number SYS_setsid SYS_setpgid SYS_posix_spawn))"
)


def run_owned(cmd, *, timeout=90, **kwargs):
    """Start a fresh session and clean its group even if the client exited first."""
    proc = subprocess.Popen(cmd, start_new_session=True, **kwargs)
    try:
        status = proc.wait(timeout)
        if status:
            raise subprocess.CalledProcessError(status, cmd)
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    proc.poll()
                    os.killpg(proc.pid, 0)
                    time.sleep(0.05)
            except ProcessLookupError:
                break
        else:
            raise RuntimeError(f"Client process group {proc.pid} survived cleanup")
        proc.wait(timeout=2)


def exercise(client, folder, hermes, hermes_source):
    home = folder.resolve()
    home.mkdir(mode=0o700)
    cwd = home / "work"
    cwd.mkdir()
    port_server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    with port_server as server, ExitStack() as cleanup:
        listener = cleanup.enter_context(
            gateway.create_gateway(
                client,
                str(uuid4()),
                server.server_port,
                0,
                home.with_name(home.name + "-capture"),
            )
        )
        threading.Thread(target=listener.serve_forever, daemon=True).start()
        cleanup.callback(listener.shutdown)
        port = listener.server_port
        url = f"http://127.0.0.1:{port}"
        prompt = server.prompt = "Connection check " + uuid4().hex
        reply = server.reply = "Local fixture response " + uuid4().hex
        server.requests = []
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cleanup.callback(server.shutdown)
        access = ""
        if client == "hermes" and hermes_source:
            access = f"(allow file-read* (subpath {json.dumps(str(hermes_source))}))"
        profile = (
            f"(version 1)(allow default)(deny network*)"
            f'(allow network-outbound (remote ip "localhost:{port}"))'
            f"(deny file-read* (with errno ENOENT) (subpath {json.dumps(str(Path.home()))}))"
            f"{access}"
            f"{PROCESS_RULES}"
            f'(deny file-read* (with errno ENOENT) (regex #"/[.]env($|[.])"))'
            f"(deny file-read* (with errno ENOENT) (subpath {json.dumps(str(Path.home() / 'Library/Keychains'))}))"
            '(deny mach-lookup (global-name "com.apple.securityd"))'
            f"(deny file-write*)(allow file-write* (subpath {json.dumps(str(home))})"
            ' (literal "/dev/null") (literal "/dev/tty"))'
        )
        env = {
            "PATH": os.environ["PATH"],
            "HOME": str(home),
            "TMPDIR": str(home),
            "CI": "1",
            "LANG": "en_US.UTF-8",
            "DISABLE_AUTOUPDATER": "1",
            "DO_NOT_TRACK": "1",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "GIT_CONFIG_NOSYSTEM": "1",
        }
        binary = hermes if client == "hermes" else client

        def run(*args):
            cmd = [
                "/usr/bin/sandbox-exec",
                "-p",
                profile,
                shutil.which(binary) or binary,
                *args,
            ]
            with (home / "client.log").open("ab") as log:
                run_owned(
                    cmd,
                    cwd=cwd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                )

        if client == "pi":
            agent = home / ".pi/agent"
            agent.mkdir(parents=True)
            (agent / "models.json").write_text(
                json.dumps(
                    {
                        "providers": {
                            "fixture": {
                                "api": "openai-completions",
                                "baseUrl": url + "/v1",
                                "apiKey": "fixture",
                                "models": [
                                    {"id": "local-test", "name": "Local fixture"}
                                ],
                            }
                        }
                    }
                )
            )
            run(
                "-p",
                "--provider",
                "fixture",
                "--model",
                "local-test",
                "--tools",
                "read",
                "--no-extensions",
                "--no-context-files",
                "--session-dir",
                str(home / "sessions"),
                prompt,
            )
            pattern = "sessions/**/*.jsonl"
        elif client == "codex":
            run(
                "exec",
                "--skip-git-repo-check",
                "-m",
                "gpt-5",
                "-c",
                'model_provider="fixture"',
                "-c",
                'model_providers.fixture.name="Fixture"',
                "-c",
                f'model_providers.fixture.base_url="{url}/v1"',
                "-c",
                'model_providers.fixture.wire_api="responses"',
                prompt,
            )
            pattern = ".codex/sessions/**/rollout-*.jsonl"
        elif client == "claude":
            env.update(
                ANTHROPIC_BASE_URL=url,
                ANTHROPIC_API_KEY="fixture",
                CLAUDE_CODE_TMPDIR=str(home),
                CLAUDE_CONFIG_DIR=str(home / ".claude"),
            )
            run(
                "--bare",
                "-p",
                "--model",
                "claude-sonnet-4-6",
                "--tools",
                "Read",
                "--strict-mcp-config",
                "--",
                prompt,
            )
            pattern = ".claude/projects/*/*.jsonl"
        else:
            env.update(HERMES_HOME=str(home / ".hermes"))
            run(
                *([str(hermes_source / "run_agent.py")] if hermes_source else []),
                "--base_url",
                url + "/v1",
                "--api_key",
                "fixture",
                "--model",
                "local-test",
                "--query",
                prompt,
                "--save_sample",
            )
            pattern = "work/sample_*.json"
    (path,) = home.glob(pattern)
    calls = list(read_calls(client, path))
    if len(calls) != 1 or not server.requests:
        raise ValueError(f"{client}: expected one imported call and a local request")
    (call,) = calls
    if (
        call["response"]["content"]
        not in (
            [reply, "<think>\n</think>\n" + reply] if client == "hermes" else [reply]
        )
        or not any(
            m["role"] == "user" and prompt in m["content"] for m in call["messages"]
        )
        or call["fidelity"] != "reconstructed"
    ):
        raise ValueError(f"{client}: transcript differs from the live exchange")
    (capture,) = listener.directory.glob("*.json")
    (observed,) = read_calls("otlp", capture)
    ((route, request, response),) = server.requests
    (scope,) = json.loads(capture.read_bytes())["resourceSpans"][0]["scopeSpans"]
    (span,) = scope["spans"]
    attrs = {a["key"]: a["value"]["stringValue"] for a in span["attributes"]}
    wire = json.loads(request)
    tools = wire["tools"]
    prefix = []
    system = wire.get("instructions") if client == "codex" else wire.get("system")
    if system:
        prefix.append({"role": "system", "content": system})
    prefix.extend(wire["input"] if client == "codex" else wire["messages"])
    expected = []
    for msg in prefix:
        content = msg["content"]
        if isinstance(content, list):
            content = "".join(part["text"] for part in content)
        expected.append((msg["role"], content))
    if not (
        attrs["draftfit.request.body"].encode() == request
        and attrs["draftfit.response.body"].encode() == response
        and tools
        and observed.get("tools") == tools
        and [(m["role"], m["content"]) for m in observed["messages"]] == expected
        and observed["session_id"] == listener.session
        and observed["fidelity"] == "observed"
        and observed["response"]["content"] == reply
        and any(role == "user" and prompt in content for role, content in expected)
    ):
        raise ValueError(f"{client}: OTLP differs from the upstream exchange")
    evidence = {
        "route": route,
        "session": listener.session,
    }
    for key, source, record in (("native", path, call), ("otlp", capture, observed)):
        evidence[key] = {
            "path": str(source),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "fidelity": record["fidelity"],
            "messages": len(record["messages"]),
            "tools": len(record.get("tools", [])),
        }
    (home.parent / (home.name + "-exchange.json")).write_text(
        json.dumps(evidence, indent=2)
    )
    print(client, route, "tools:", len(tools), capture, flush=True)
    return observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hermes", default="hermes-agent", help="installed Hermes trajectory CLI"
    )
    parser.add_argument(
        "--clients",
        nargs="+",
        choices=["pi", "hermes", "codex", "claude"],
        default=["pi", "hermes", "codex", "claude"],
    )
    parser.add_argument(
        "--hermes-source",
        type=Path,
        help="run the installed checkout's native run_agent.py with --hermes PYTHON",
    )
    args = parser.parse_args()
    if args.hermes_source:
        args.hermes_source = args.hermes_source.resolve(strict=True)
    root = Path(mkdtemp(prefix="draftfit-connections-")).resolve()
    print("Private evidence:", root, flush=True)
    failures = []
    from draftfit.application.trace_training import train_batch

    for client in args.clients:
        try:
            group = root / client
            group.mkdir()
            calls = [
                exercise(client, group / str(i), args.hermes, args.hermes_source)
                for i in (1, 2)
            ]
            receipt = train_batch(calls, "tiny-cpu", group / "training")
            stats = receipt["metrics"]
            if (
                receipt["source_fidelity"] != {"observed": 2}
                or stats["train_calls"] != 1
                or stats["eval_calls"] != 1
                or stats["optimizer_steps"] < 1
            ):
                raise ValueError(
                    "Expected a training step and a separate evaluation call"
                )
            (group / "receipt.json").write_text(json.dumps(receipt, indent=2))
            print(client, stats, flush=True)
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
            failures.append(client)
            print(
                f"{client} failed ({type(exc).__name__}): inspect {root / client}",
                flush=True,
            )
    if failures:
        sys.exit("Failed: " + ", ".join(failures))


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
