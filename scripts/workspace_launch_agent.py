"""Write a user LaunchAgent for the loopback training workspace on macOS."""

import argparse
import os
import plistlib
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--web-python", required=True, type=Path)
    parser.add_argument("--trainer-python", required=True, type=Path)
    parser.add_argument("--state-dir", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--output", type=Path, required=True, help="New .plist file")
    parser.add_argument("--allow-local-execution", action="store_true")
    args = parser.parse_args()
    if sys.platform != "darwin" or not 1 <= args.port <= 65535:
        parser.error("Use macOS and a valid port.")
    root = Path(__file__).resolve().parents[1]
    if not (root / "web/dist/index.html").exists():
        parser.error("Build the workspace frontend first.")
    for runtime in (args.web_python, args.trainer_python):
        if not runtime.is_file() or not os.access(runtime, os.X_OK):
            parser.error("Both Python interpreters must be executable.")
    state = args.state_dir.expanduser().resolve()
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    argv = [
        str(args.web_python.absolute()),
        "-m",
        "draftfit.web.server",
        "--project",
        str(root),
        "--state-dir",
        str(state),
        "--port",
        str(args.port),
    ]
    if args.allow_local_execution:
        argv.append("--allow-local-execution")
    env = {"DRAFTFIT_TRAINER_PYTHON": str(args.trainer_python.absolute())}
    fallback = os.environ.get("DRAFTFIT_FALLBACK_ENV")
    if fallback:
        env["DRAFTFIT_FALLBACK_ENV"] = fallback
    with args.output.open("xb") as stream:
        plistlib.dump(
            {
                "Label": "local.draftfit.trace-workspace",
                "ProgramArguments": argv,
                "WorkingDirectory": str(root),
                "EnvironmentVariables": env,
                "RunAtLoad": True,
                "KeepAlive": {"SuccessfulExit": False},
                "ThrottleInterval": 30,
                "StandardErrorPath": str(state / "server.log"),
                "Umask": 0o077,
            },
            stream,
        )
    print(args.output)


if __name__ == "__main__":
    main()
