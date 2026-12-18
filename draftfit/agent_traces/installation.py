"""Create a removable set of commands bound to one verified export."""

from __future__ import annotations

import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from draftfit.artifacts import encode

from .clients import health
from .profiles import PROFILES, binary


def _installed_python():
    python = [sys.executable, "-I"]
    probe = subprocess.run(
        [
            *python,
            "-c",
            "from draftfit.agent_traces import installation;print(installation.__file__)",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if (
        probe.returncode
        or Path(probe.stdout.strip()).resolve() != Path(__file__).resolve()
    ):
        raise ValueError(
            "Install this build in a virtual environment and use its draftfit command."
        )
    return python


def _launcher(path, command, usage="", suffix=""):
    count = len(usage.split())
    usage = (path.name + " " + usage).strip()
    script = (
        "#!/bin/sh\n"
        f"if [ \"$#\" -ne {count} ]; then echo 'Usage: {usage}' >&2; exit 2; fi\n"
        + "exec "
        + shlex.join([str(arg) for arg in command])
        + suffix
        + "\n"
    )
    with path.open("x") as result:
        result.write(script)
    path.chmod(0o700)


def _shortcuts(dest, server, common, pin, launch):
    _launcher(dest / "launch", launch, "client", ' -- "$1"')
    _launcher(
        dest / "launch-capture",
        launch,
        "client directory session",
        ' --capture="$2" --capture-session="$3" -- "$1"',
    )
    _launcher(dest / "serve", server)
    _launcher(dest / "serve-capture", server, "directory", ' --capture="$1"')
    _launcher(dest / "serve-read", [*server, "--allow-read"])
    _launcher(
        dest / "serve-capture-read",
        [*server, "--allow-read"],
        "directory",
        ' --capture="$1"',
    )
    _launcher(dest / "status", [*common, "status", *pin])
    _launcher(dest / "chat", [*common, "chat", *pin], "client", ' -- "$1"')
    _launcher(
        dest / "capture-chat",
        [*common, "chat", *pin],
        "client session",
        ' --capture-session="$2" -- "$1"',
    )
    _launcher(
        dest / "read",
        [*common, "ask", *pin],
        "client file prompt",
        ' --read-file="$2" -- "$1" "$3"',
    )
    _launcher(
        dest / "capture-read",
        [*common, "ask", *pin],
        "client session file prompt",
        ' --capture-session="$2" --read-file="$3" -- "$1" "$4"',
    )
    for client in PROFILES:
        ask = [*common, "ask", client, *pin]
        _launcher(dest / ("ask-" + client), ask, "prompt", ' -- "$1"')
        _launcher(
            dest / ("capture-" + client),
            ask,
            "session prompt",
            ' --capture-session="$1" -- "$2"',
        )


def _source(args, resolve_artifact):
    if args.bundle:
        if not args.device:
            raise ValueError("Select --device for the recipient machine.")
        _, folder, digest = resolve_artifact(
            None, "adapted", bundle=args.bundle, expected=args.expect_draft
        )
        return "--bundle", folder, digest, args.device
    batch = args.batch.expanduser().resolve(strict=True)
    training, _, digest = resolve_artifact(batch, "adapted", expected=args.expect_draft)
    return "--batch", batch, digest, args.device or training["device"]


def install(args, resolve_artifact):
    if not 1 <= args.port <= 65535:
        raise ValueError("Use a port from 1 to 65535.")
    for name, path in args.binaries.items():
        if not shutil.which(path):
            raise ValueError(f"Expected an executable file for {name}.")
    python = _installed_python()
    option, origin, digest, device = _source(args, resolve_artifact)
    if device not in {"cpu", "mps", "cuda"}:
        raise ValueError("Choose an available device.")
    dest = args.output.expanduser().absolute()
    if dest.resolve().is_relative_to(origin):
        raise ValueError(
            "Choose an installation directory outside the batch or bundle."
        )
    common = [*python, "-m", "draftfit.cli", "trace"]
    pin = ["--expect-draft", digest]
    port = ["--port", args.port]
    model = ["--device", device, option, origin]
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        server = [*common, "serve", *port, *pin, *model]
        pin.extend(
            f"--client-bin={name}={path}" for name, path in args.binaries.items()
        )
        launch = [*common, "launch", *pin, *model]
        _shortcuts(dest, server, common, [*port, *pin], launch)
    except BaseException:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    print(
        encode(
            dict(
                directory=str(dest),
                port=args.port,
                draft_sha256=digest,
                device=device,
                clients=available_clients(args.binaries),
            )
        )
    )


def available_clients(overrides):
    return {name: bool(shutil.which(binary(name, overrides))) for name in PROFILES}


def status(args):
    data = health(args.port, args.expect_draft)
    print(encode({**data, "clients": available_clients(args.binaries)}))
