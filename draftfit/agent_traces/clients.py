"""Opt-in CLI profiles for the loopback Draftfit text service."""

from __future__ import annotations

import http.client
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory

from .profiles import binary, invocation
from .read_profile import stage_text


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


def endpoint(client, port, session, run, read):
    url = f"http://127.0.0.1:{port}"
    if run:
        url += f"/run/{run}"
    if read:
        url += f"/read/{client}"
    if session is not None:
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", session) or session in {
            ".",
            "..",
        }:
            raise ValueError("Use a stable session ID without whitespace or slashes.")
        url += f"/capture/{session}" if read else f"/capture/{client}/{session}"
    return url


def require_client(args):
    if not shutil.which(binary(args.client, args.binaries)):
        raise ValueError(
            f"Install {binary(args.client, args.binaries)} and make it available on PATH."
        )
    endpoint(args.client, args.port, args.capture_session, None, bool(args.read_file))


def _check(args):
    require_client(args)
    before = health(args.port, args.expect_draft)
    if args.read_file and not before.get("read_enabled"):
        raise ValueError(
            "File reads are off. Start trace serve with --allow-read first."
        )
    if args.capture_session and not before["capture_enabled"]:
        raise ValueError(
            "This server has capture off. Start it with --capture DIR first."
        )
    return before


def _execute(folder, command):
    cmd, env = command
    result = subprocess.run(cmd, cwd=folder, env=env, stdin=subprocess.DEVNULL)
    if result.returncode:
        raise SystemExit(result.returncode)


def ask(args):
    if not args.prompt.strip():
        raise ValueError("A nonempty prompt is required.")
    _check(args)
    run = token_hex(16)
    with TemporaryDirectory(prefix="draftfit-") as temp:
        folder = Path(temp)
        if args.read_file:
            stage_text(args.read_file, folder)
        read = bool(args.read_file)
        url = endpoint(args.client, args.port, args.capture_session, run, read)
        command = invocation(
            args.client,
            folder,
            url,
            args.prompt,
            overrides=args.binaries,
            read=read,
        )
        _execute(folder, command)
    _completed(args, run)


def _completed(args, run):
    after = _get(args.port, "/receipts/" + run)
    if not after.get("completed"):
        raise ValueError("No completed request reached the local server.")
    if after.get("incomplete"):
        raise ValueError(
            "The response exceeded the token budget. Try a shorter reply or raise --max-tokens."
        )
    if args.read_file and not after.get("read_returned"):
        raise ValueError(
            "The client did not return a matching file result and a completed answer."
        )
    if args.capture_session is not None and after.get("captured") != after["completed"]:
        raise ValueError("Some responses were not captured. Check the token budget.")


def _questions():
    while True:
        try:
            prompt = input("You: " if sys.stdin.isatty() else "")
        except EOFError:
            return
        if prompt.strip() == "/exit":
            return
        if prompt.strip():
            yield prompt


def chat(args):
    """Continue until EOF or /exit. Never resume an unrelated persistent profile."""
    from contextlib import nullcontext
    from uuid import uuid4

    from .dialogue import forwarded_turn

    _check(args)
    history = []
    conversation = str(uuid4())
    if sys.stdin.isatty():
        mode = "Recording calls" if args.capture_session else "Recording off"
        print(f"{args.client} · {mode}. One message per line. Type /exit to end.")
    with TemporaryDirectory(prefix="draftfit-") as temp:
        folder = Path(temp)
        for index, prompt in enumerate(_questions()):
            _check(args)
            run = token_hex(16)
            url = endpoint(args.client, args.port, args.capture_session, run, False)
            relay = (
                forwarded_turn(args.client, url, history)
                if args.client in ("hermes", "codex")
                else nullcontext(url)
            )
            with relay as origin:
                command = invocation(
                    args.client,
                    folder,
                    origin,
                    prompt,
                    overrides=args.binaries,
                    session=(conversation, bool(index)),
                )
                _execute(folder, command)
                _completed(args, run)
