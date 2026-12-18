"""Per-client CLI flags, local model configuration and executable selection."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from .read_profile import instruction

MODEL = "draftfit-local"
LOCAL_KEY = "draftfit-loopback"


def _pi(folder, origin, read, session):
    flags = ["--no-session"]
    if session:
        sessions = folder / "chat"
        sessions.mkdir(exist_ok=True, mode=0o700)
        flags = ["--session", str(sessions / "turns.jsonl")]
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
        *flags,
        "--no-extensions",
        "--no-skills",
        "--no-context-files",
        *(["--tools", "read"] if read else ["--no-tools"]),
    ], {"PI_CODING_AGENT_DIR": str(folder)}


def _codex(folder, origin, read, _session):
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


def _claude(folder, origin, read, session):
    flags = []
    if session:
        conversation, resume = session
        flags = ["--resume" if resume else "--session-id", conversation]
    tools = ["Read", "--allowedTools", "Read", "--max-turns", "3"] if read else [""]
    return [
        "--bare",
        "-p",
        "--model",
        MODEL,
        "--tools",
        *tools,
        "--strict-mcp-config",
        *flags,
    ], {
        "ANTHROPIC_BASE_URL": origin,
        "ANTHROPIC_API_KEY": LOCAL_KEY,
        "CLAUDE_CONFIG_DIR": str(folder),
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_TMPDIR": str(folder),
    }


def _hermes(folder, origin, read, _session):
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


def _opencode(folder, origin, read, session):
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
    flags = ["--continue"] if session and session[1] else []
    return ["run", "-m", "draftfit/" + MODEL, *flags], env


PROFILES = {
    "pi": _pi,
    "codex": _codex,
    "claude": _claude,
    "opencode": _opencode,
    "hermes": _hermes,
}


def binary(client, overrides):
    default = "hermes-agent" if client == "hermes" else client
    return overrides.get(client, default)


def resolve_binaries(values):
    resolved = {}
    for entry in values:
        name, _, value = entry.partition("=")
        if name not in PROFILES or not value or name in resolved:
            raise ValueError("Use --client-bin CLIENT=PATH once per supported client.")
        path = Path(value).expanduser().absolute()
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"Expected an executable file for {name}.")
        resolved[name] = str(path)
    return resolved


def invocation(client, folder, url, prompt, *, overrides, read=False, session=None):
    if read:
        prompt = instruction(client, prompt)
    args, extra = PROFILES[client](folder, url, read, session)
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
    return [binary(client, overrides), *args, prompt], env
