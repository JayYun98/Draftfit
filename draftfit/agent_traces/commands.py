"""Prepare an agent dataset, adapt one draft, or serve a completed batch."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .formats import EXTENSIONS
from .recipes import NATIVE_BUDGETS, RecipeName, resolve_recipe, target_tokenizer
from .storage import encode, save


def _sources(args):
    from .team import team_sources

    if args.team:
        if args.member or args.source:
            raise ValueError("Use --team alone or select individual sources.")
        return team_sources(args.team)
    items = [(None, *item) for item in args.source] + args.member
    if not items:
        raise ValueError("Specify --source KIND PATH or --member ID KIND PATH.")
    sources = []
    for contributor, kind, path in items:
        if kind not in EXTENSIONS:
            raise ValueError("Choose a source type: " + ", ".join(EXTENSIONS))
        sources.append(
            dict(
                kind=kind,
                path=str(Path(path).expanduser().resolve(strict=True)),
                contributor=contributor,
            )
        )
    return sources


def _inspect(args):
    from .dataset import prepare_snapshot
    from .replay_dataset import ReplayDataset
    from .tokenization import validate_snapshot

    sources = _sources(args)
    with TemporaryDirectory() as temp:
        data = prepare_snapshot(sources, Path(temp))
        clients = Counter()
        native = timed = 0
        for call in data.calls:
            info = call["provenance"]
            clients[info.get("client", call["source"])] += 1
            native += "native_completion" in call
            timed += "started_ns" in info or "event_ns" in info
        report = {
            **data.summary,
            "native_pairs": native,
            "calls_by_client_or_source": dict(clients),
            "timestamped_calls": timed,
        }
        if args.verify_native or args.native_recipe:
            budget = NATIVE_BUDGETS[args.native_recipe or RecipeName.NATIVE]
            report["native_replay"] = validate_snapshot(
                data.calls, target_tokenizer(), budget
            )
            report["verified_pairs"] = report["call_count"]
        if report["session_count"] >= 2:
            split = ReplayDataset(data.calls).split
            report["sessions_per_split"] = {
                name: len(keys) for name, keys in split.items()
            }
        print(encode(report))


def _train(args):
    from .batch import run

    sources = _sources(args)
    base = (
        str(args.base_draft.expanduser().resolve(strict=True))
        if args.base_draft
        else None
    )
    resolve_recipe(args.recipe, base)
    output = args.output.expanduser().resolve()
    previous = (
        (args.previous / "result.json").resolve(strict=True) if args.previous else None
    )
    for source in sources:
        if output.is_relative_to(source["path"]):
            raise ValueError("Choose an output directory outside all source folders.")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest = output / "manifest.json"
    save(
        manifest,
        dict(
            sources=sources,
            recipe=args.recipe,
            base_draft=base,
            previous=str(previous) if previous else None,
        ),
    )
    run(manifest)
    receipt = json.loads((output / "result.json").read_text())
    print(
        encode(
            dict(
                batch=str(output),
                checkpoint=str(Path(receipt["output"]) / "checkpoint"),
                checkpoint_sha256=receipt["checkpoint_sha256"],
                unchanged=receipt.get("unchanged", False),
                calls=receipt["call_count"],
                sessions=receipt["session_count"],
                metrics=receipt.get("training", {}).get("metrics"),
            )
        )
    )


def _serve(args):
    from .serve import launch, serve

    if (
        not 0 <= args.port <= 65535
        or not 1 <= args.max_tokens <= 4096
        or not 1 <= args.max_prompt <= 32768
    ):
        raise ValueError(
            "Use port 0–65535, 1–4096 output tokens and 1–32768 prompt tokens."
        )
    if args.embedded:
        launch(args)
    else:
        serve(args)


def _forward(args):
    from .forward import forward

    print(
        encode(
            forward(
                args.directory.expanduser(), args.port, authenticated=args.authenticated
            )
        )
    )


def _invocations(args):
    from .invocations import export_invocations

    print(encode(export_invocations(args.source, args.policy, args.output)))


def _data_commands(actions):
    native = actions.add_parser(
        "invocations",
        help="Export token-only JSONL using a pinned target and root splits",
    )
    native.add_argument("source", type=Path)
    native.add_argument("--policy", required=True, type=Path)
    native.add_argument("--output", required=True, type=Path)
    native.set_defaults(run=_invocations)
    send = actions.add_parser(
        "forward", help="Send a private OTLP directory to a loopback collector"
    )
    send.add_argument("directory", type=Path)
    send.add_argument("--port", type=int, required=True)
    send.add_argument(
        "--authenticated",
        action="store_true",
        help="Send DRAFTFIT_PRODUCER_TOKEN to an authenticated receiver",
    )
    send.set_defaults(run=_forward)
    inspect = actions.add_parser(
        "inspect", help="Count usable calls without printing trace bodies"
    )
    verification = inspect.add_mutually_exclusive_group()
    verification.add_argument(
        "--native-recipe",
        choices=[name.value for name in NATIVE_BUDGETS],
        help="Verify native tokens with the chosen recipe's full call limit",
    )
    verification.add_argument(
        "--verify-native",
        action="store_true",
        help="Require verified Qwen3-4B prompt and completion IDs",
    )
    inspect.set_defaults(run=_inspect)
    train = actions.add_parser(
        "train", help="Train and export to a new private batch folder"
    )
    train.add_argument("--recipe", required=True, choices=[r.value for r in RecipeName])
    train.add_argument("--base-draft", type=Path)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument(
        "--previous",
        type=Path,
        help="Previous batch directory for split history and reuse",
    )
    train.set_defaults(run=_train)
    for command in (inspect, train):
        command.add_argument(
            "--team",
            type=Path,
            help="Read all member folders in one team receiver output",
        )
        command.add_argument(
            "--source",
            metavar=("KIND", "PATH"),
            nargs=2,
            action="append",
            default=[],
            help="Local " + ", ".join(EXTENSIONS),
        )
        command.add_argument(
            "--member",
            metavar=("ID", "KIND", "PATH"),
            nargs=3,
            action="append",
            default=[],
            help="Separate each contributor's session IDs",
        )


def _bundle(args):
    from .bundle import publish
    from .receipts import serving_artifact

    verified = serving_artifact(
        args.batch.expanduser(), "adapted", expected=args.expect_draft
    )
    print(encode(publish(args.batch, args.output, verified)))


def _installation_commands(actions):
    from .installation import install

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
    setup.set_defaults(run=install)
    return setup


def _agent_commands(actions):
    from .clients import ask, chat
    from .installation import status
    from .profiles import PROFILES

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


def _serving_commands(actions):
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


def main(argv=None):
    if argv and argv[0] == "evaluate":
        from .evaluation import main as evaluate

        return evaluate(argv[1:])
    parser = argparse.ArgumentParser(prog="draftfit trace", description=__doc__)
    actions = parser.add_subparsers(required=True)
    actions.add_parser(
        "evaluate",
        help="Check held-out greedy tokens and decode rates on all three arms",
    )
    _data_commands(actions)
    _serving_commands(actions)
    args = parser.parse_args(argv)
    old = os.umask(0o077)
    try:
        if hasattr(args, "client_bin"):
            from .profiles import resolve_binaries

            args.binaries = resolve_binaries(args.client_bin)
        args.run(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    finally:
        os.umask(old)
