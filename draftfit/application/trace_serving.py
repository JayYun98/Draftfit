"""Bind a verified draft to the agent transport or an installed launcher."""

from pathlib import Path

from draftfit.agent_traces.engine import Engine
from draftfit.agent_traces.installation import install as install_launchers
from draftfit.agent_traces.serve import launch, serve
from draftfit.application.trace_artifacts import publish_bundle, serving_artifact
from draftfit.artifacts import encode
from draftfit.data.qwen3_4b import TARGET


def _install(args):
    install_launchers(args, serving_artifact)


def load_engine(args):
    from draftfit.inference.dspark import GreedySession

    arm = args.arm or ("adapted" if args.batch or args.bundle else "target")
    training, path, sha = serving_artifact(
        args.batch, arm, bundle=args.bundle, expected=args.expect_draft
    )
    session = GreedySession.load(training, path, args.device)
    info = {
        "model": "draftfit-tiny" if training.get("profile") == "tiny-cpu" else TARGET,
        "revision": training["target_revision"],
        "arm": arm,
        "draft_sha256": sha,
        "device": args.device,
        "verification": session.verification,
        "max_tokens": args.max_tokens,
        "max_prompt": args.max_prompt,
        "mode": "greedy-text",
    }
    return Engine(session, info)


def _serve(args):
    if (
        not 0 <= args.port <= 65535
        or not 1 <= args.max_tokens <= 4096
        or not 1 <= args.max_prompt <= 32768
    ):
        raise ValueError(
            "Use port 0–65535, 1–4096 output tokens and 1–32768 prompt tokens."
        )
    if args.embedded:
        launch(args, load_engine)
    else:
        serve(args, load_engine)


def _bundle(args):
    print(encode(publish_bundle(args.batch, args.output, args.expect_draft)))


def _installation_commands(actions):
    share = actions.add_parser(
        "bundle", help="Export a portable draft without the training records"
    )
    share.add_argument("--batch", type=Path, required=True)
    share.add_argument("--output", type=Path, required=True)
    share.add_argument("--expect-draft", help="Export only the draft with this digest")
    share.set_defaults(run=_bundle)
    setup = actions.add_parser(
        "install", help="Create removable launchers for a batch or bundle"
    )
    source = setup.add_mutually_exclusive_group(required=True)
    source.add_argument("--batch", type=Path)
    source.add_argument(
        "--bundle", type=Path, help="Requires --expect-draft and --device"
    )
    setup.add_argument("--output", type=Path, required=True)
    setup.add_argument("--device", choices=("mps", "cuda", "cpu"))
    setup.add_argument("--port", type=int, default=8091)
    setup.set_defaults(run=_install)
    return setup


def _agent_commands(actions):
    from draftfit.agent_traces.clients import ask, chat
    from draftfit.agent_traces.installation import status
    from draftfit.agent_traces.profiles import PROFILES

    check = actions.add_parser(
        "status", help="Check the local server, draft digest and clients on PATH"
    )
    check.set_defaults(run=status)
    check.add_argument("--port", type=int, default=8091)
    agent = actions.add_parser(
        "ask", help="Run an installed client once with a local text profile"
    )
    conversation = actions.add_parser(
        "chat", help="Start a temporary conversation, one message per line"
    )
    launch = actions.add_parser(
        "launch", help="Load the model, chat and stop in the same terminal"
    )
    launch.set_defaults(
        run=_serve,
        embedded=True,
        port=0,
        read_file=None,
        allow_read=False,
        allow_tools=False,
    )
    for command in (agent, conversation, launch):
        command.add_argument("client", choices=sorted(PROFILES))
        command.add_argument(
            "--capture-session",
            help="Opt into recording this conversation with this ID",
        )
    for command in (agent, conversation):
        command.add_argument("--port", type=int, default=8091)
    conversation.set_defaults(run=chat, read_file=None)
    agent.add_argument("prompt")
    agent.add_argument(
        "--read-file",
        type=Path,
        help="Let the client read a temporary copy of one UTF-8 text file (up to 16 KiB)",
    )
    agent.set_defaults(run=ask)
    return agent, conversation, launch, check


def _model_options(serve):
    serving_source = serve.add_mutually_exclusive_group()
    serving_source.add_argument("--bundle", type=Path, help="Requires --expect-draft")
    serving_source.add_argument(
        "--batch",
        type=Path,
        help="Completed trace batch. Omit to collect with pinned Qwen3-4B.",
    )
    serve.add_argument("--arm", choices=("target", "baseline", "adapted"))
    serve.add_argument("--device", choices=("mps", "cuda", "cpu"), required=True)
    serve.add_argument("--max-tokens", type=int, default=256)
    serve.add_argument("--max-prompt", type=int, default=16384)
    serve.add_argument(
        "--capture",
        type=Path,
        help="Private spool root for explicitly enrolled sessions",
    )


def add_serving_commands(actions):
    setup = _installation_commands(actions)
    agent, conversation, launch, check = _agent_commands(actions)
    serve = actions.add_parser("serve", help="Start a local greedy text endpoint")
    serve.set_defaults(run=_serve, embedded=False)
    _model_options(serve)
    _model_options(launch)
    serve.add_argument("--port", type=int, default=8091)
    serve.add_argument(
        "--allow-read",
        action="store_true",
        help="Enable one constrained client-side read per file question",
    )
    for item in (agent, conversation, launch, check, setup):
        item.add_argument(
            "--client-bin",
            action="append",
            default=[],
            metavar="CLIENT=PATH",
            help="Run an existing client executable instead of searching PATH. Repeat once per client.",
        )
    for item in (agent, conversation, launch, serve, check, setup):
        item.add_argument(
            "--expect-draft", help="Require an adapted draft with this SHA-256 digest"
        )
    serve.add_argument(
        "--allow-tools",
        action="store_true",
        help="Enable single function proposals under /tools only",
    )
