"""One-shot, opt-in CLI profiles for the loopback Draftfit text service."""

from __future__ import annotations

import http.client
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory

from .read_profile import instruction, stage_text

MODEL = "draftfit-local"
LOCAL_KEY = "draftfit-loopback"


def _pi(folder, origin, read):
    config = dict(
        baseUrl=origin + "/v1",
        api="openai-completions",
        apiKey=LOCAL_KEY,
        models=[dict(id=MODEL, name="Draftfit")],
    )
    (folder / "models.json").write_text(json.dumps({"providers": {"draftfit": config}}))
    return [
        "-p",
        "--provider",
        "draftfit",
        "--model",
        MODEL,
        "--no-session",
        "--no-extensions",
        "--no-skills",
        "--no-context-files",
        *(["--tools", "read"] if read else ["--no-tools"]),
    ], {"PI_CODING_AGENT_DIR": str(folder)}


def _codex(folder, origin, read):
    provider = {
        "name": "Draftfit",
        "base_url": origin + "/v1",
        "wire_api": "responses",
        "supports_websockets": False,
        "requires_openai_auth": False,
    }
    options = [
        'model_provider="draftfit"',
        f"log_dir={json.dumps(str(folder))}",
        f"sqlite_home={json.dumps(str(folder))}",
        'cli_auth_credentials_store="file"',
    ] + [f"model_providers.draftfit.{k}={json.dumps(v)}" for k, v in provider.items()]
    args = [
        "exec",
        "--skip-git-repo-check",
        "--ephemeral",
        "--ignore-user-config",
        "--ignore-rules",
        "--sandbox",
        "read-only",
        "-m",
        MODEL,
    ]
    if read:
        server = folder / "evidence_mcp.py"
        shutil.copyfile(Path(__file__).with_name(server.name), server)
        options += [
            f"mcp_servers.evidence.command={json.dumps(sys.executable)}",
            f'mcp_servers.evidence.args=["-I", "-S", {json.dumps(str(server))}]',
            'web_search="disabled"',
        ]
        for feature in ("shell_tool", "tool_search", "goals", "multi_agent"):
            args.extend(["--disable", feature])
    for feature in ("hooks", "apps", "plugins", "shell_snapshot"):
        args.extend(["--disable", feature])
    for option in options:
        args.extend(["-c", option])
    return args, {}


def _claude(folder, origin, read):
    tools = ["Read", "--allowedTools", "Read", "--max-turns", "3"] if read else [""]
    return [
        "--bare",
        "-p",
        "--model",
        MODEL,
        "--tools",
        *tools,
        "--strict-mcp-config",
    ], {
        "ANTHROPIC_BASE_URL": origin,
        "ANTHROPIC_API_KEY": LOCAL_KEY,
        "CLAUDE_CONFIG_DIR": str(folder),
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_TMPDIR": str(folder),
    }


def _hermes(folder, origin, read):
    return [
        "--base_url",
        origin + "/v1",
        "--api_key",
        LOCAL_KEY,
        "--model",
        MODEL,
        "--max_turns",
        "3" if read else "1",
        "--enabled_toolsets",
        "file" if read else "none",
    ], {"HERMES_HOME": str(folder)}


def _opencode(folder, origin, read):
    provider = dict(
        npm="@ai-sdk/openai-compatible",
        name="Draftfit",
        options=dict(baseURL=origin + "/v1", apiKey=LOCAL_KEY),
        models={MODEL: {"name": "Draftfit"}},
    )
    config = dict(
        provider={"draftfit": provider},
        enabled_providers=["draftfit"],
        autoupdate=False,
        share="disabled",
        permission={"*": "deny", "read": "allow"} if read else {"*": "deny"},
        small_model="draftfit/" + MODEL,
    )
    env = {
        "OPENCODE_CONFIG_CONTENT": json.dumps(config),
        # OpenCode 1.x also scans ~/.opencode for plugins independent of XDG.
        "OPENCODE_TEST_HOME": str(folder),
        "OPENCODE_DISABLE_PROJECT_CONFIG": "true",
        "OPENCODE_DISABLE_AUTOUPDATE": "true",
        "OPENCODE_DISABLE_DEFAULT_PLUGINS": "true",
        "OPENCODE_DISABLE_MODELS_FETCH": "true",
    }
    env.update(
        {f"XDG_{k}_HOME": str(folder / k) for k in ("CONFIG", "DATA", "CACHE", "STATE")}
    )
    return ["run", "-m", "draftfit/" + MODEL], env


PROFILES = {
    "pi": _pi,
    "codex": _codex,
    "claude": _claude,
    "opencode": _opencode,
    "hermes": _hermes,
}


def _get(port, path):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", path)
        reply = conn.getresponse()
        data = json.loads(reply.read(8192))
        if reply.status != 200 or not isinstance(data, dict):
            raise ValueError("No response receipt from the local Draftfit server.")
        return data
    finally:
        conn.close()


def health(port, expected=None):
    if not 1 <= port <= 65535:
        raise ValueError("Use a port from 1 to 65535.")
    try:
        status = _get(port, "/health")
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise ValueError(
            f"No Draftfit service on 127.0.0.1:{port}. Start trace serve or check the port."
        ) from exc
    if status.get("mode") != "greedy-text" or not status.get("supports_receipts"):
        raise ValueError(
            "Expected a Draftfit service with per-run receipts. Check the port and version."
        )
    if expected and (
        status.get("arm") != "adapted" or status.get("draft_sha256") != expected
    ):
        raise ValueError("The running service does not match the selected draft.")
    return status


def profile(client, folder, port, session, prompt, *, run=None, read=False):
    url = f"http://127.0.0.1:{port}"
    if run:
        url += f"/run/{run}"
    if read:
        url += f"/read/{client}"
        prompt = instruction(client, prompt)
    if session is not None:
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", session) or session in {
            ".",
            "..",
        }:
            raise ValueError("Use a stable session ID without whitespace or slashes.")
        url += f"/capture/{session}" if read else f"/capture/{client}/{session}"
    args, extra = PROFILES[client](folder, url, read)
    env = {
        key: os.environ[key]
        for key in ("PATH", "LANG", "TERM", "TMPDIR", "USER", "LOGNAME", "HOME")
        if key in os.environ
    }
    env.update(extra, CI="1", DISABLE_AUTOUPDATER="1", DO_NOT_TRACK="1")
    if client == "pi" and prompt.startswith("-"):
        raise ValueError("Pi requires a prompt that does not start with a dash.")
    if client != "pi":
        args.append("--")
    return [binary(client), *args, prompt], env


def binary(client):
    return "hermes-agent" if client == "hermes" else client


def ask(args):
    if not args.prompt.strip():
        raise ValueError("A nonempty prompt is required.")
    if not shutil.which(binary(args.client)):
        raise ValueError(
            f"Install {binary(args.client)} and make it available on PATH."
        )
    before = health(args.port, args.expect_draft)
    if args.read_file and not before.get("read_enabled"):
        raise ValueError(
            "File reads are off. Start trace serve with --allow-read first."
        )
    if args.capture_session and not before["capture_enabled"]:
        raise ValueError(
            "This server has capture off. Start it with --capture DIR first."
        )
    run = token_hex(16)
    with TemporaryDirectory(prefix="draftfit-") as temp:
        folder = Path(temp)
        if args.read_file:
            stage_text(args.read_file, folder)
        cmd, env = profile(
            args.client,
            folder,
            args.port,
            args.capture_session,
            args.prompt,
            run=run,
            read=bool(args.read_file),
        )
        result = subprocess.run(cmd, cwd=folder, env=env, stdin=subprocess.DEVNULL)
        if result.returncode:
            raise SystemExit(result.returncode)
    after = _get(args.port, "/receipts/" + run)
    if not after.get("completed"):
        raise ValueError("No completed request reached the local server.")
    if args.read_file and not after.get("read_returned"):
        raise ValueError(
            "The client did not return a matching file result and a completed answer."
        )
    if args.capture_session is not None and after.get("captured") != after["completed"]:
        raise ValueError("Some responses were not captured. Check the token budget.")
