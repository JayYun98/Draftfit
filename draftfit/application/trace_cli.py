"""Prepare an agent dataset, adapt one draft, or serve a completed batch."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from draftfit.agent_traces.formats import EXTENSIONS, validate_field_map
from draftfit.application.trace_recipes import (
    NATIVE_BUDGETS,
    BatchOptions,
    RecipeName,
    resolve_recipe,
)
from draftfit.application.trace_serving import add_serving_commands
from draftfit.artifacts import encode, save, unique_object


def _sources(args):
    from draftfit.agent_traces.team import team_sources

    field_map = None
    if args.field_map:
        field_map = json.loads(
            args.field_map.read_text(encoding="utf-8"), object_pairs_hook=unique_object
        )
        validate_field_map(field_map)
    if args.team:
        if field_map is not None:
            raise ValueError(
                "Field mapping requires --source calls or --member ID calls."
            )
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
        if field_map is not None and kind == "calls":
            sources[-1]["field_map"] = field_map
    if field_map is not None and not any("field_map" in s for s in sources):
        raise ValueError("Field mapping requires --source calls or --member ID calls.")
    return sources


def _inspect(args):
    from draftfit.application.trace_batch import inspect_sources

    budget = None
    if args.verify_native or args.native_recipe:
        budget = NATIVE_BUDGETS[args.native_recipe or RecipeName.NATIVE]
    print(encode(inspect_sources(_sources(args), budget)))


def _train(args):
    from draftfit.application.trace_batch import run

    sources = _sources(args)
    base = (
        str(args.base_draft.expanduser().resolve(strict=True))
        if args.base_draft
        else None
    )
    options = {
        key: value
        for key, value in vars(args).items()
        if key in BatchOptions.__annotations__ and value is not None
    }
    resolve_recipe(args.recipe, base, options)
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
            options=options,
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


def _forward(args):
    from draftfit.agent_traces.forward import forward

    print(
        encode(
            forward(
                args.directory.expanduser(), args.port, authenticated=args.authenticated
            )
        )
    )


def _invocations(args):
    from draftfit.agent_traces.invocations import export_invocations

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
    limits = train.add_argument_group("Override recipe defaults for this batch")
    limits.add_argument("--max-steps", type=int, help="Maximum optimizer updates")
    limits.add_argument("--max-eval-steps", type=int, help="Maximum validation windows")
    limits.add_argument(
        "--max-length",
        type=int,
        help="Tokens per window; native calls must fit in full",
    )
    limits.add_argument(
        "--num-anchors", type=int, help="DSpark anchor positions per window"
    )
    limits.add_argument(
        "--accumulation-steps",
        type=int,
        help="Windows per optimizer update (1–256; default 1)",
    )
    limits.add_argument("--learning-rate", type=float, help="AdamW learning rate")
    limits.add_argument(
        "--trainable",
        choices=("heads", "all"),
        help="Update two heads or the full draft",
    )
    limits.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        help="CPU only supports tiny-cpu",
    )
    train.set_defaults(run=_train)
    for command in (inspect, train):
        command.add_argument(
            "--field-map",
            type=Path,
            help="JSON object mapping calls fields to source paths, e.g. messages to request.messages",
        )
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


def main(argv=None):
    if argv and argv[0] == "evaluate":
        from draftfit.application.trace_evaluation import main as evaluate

        return evaluate(argv[1:])
    parser = argparse.ArgumentParser(prog="draftfit trace", description=__doc__)
    actions = parser.add_subparsers(required=True)
    actions.add_parser(
        "evaluate",
        help="Check held-out greedy tokens and decode rates on all three arms",
    )
    _data_commands(actions)
    add_serving_commands(actions)
    args = parser.parse_args(argv)
    old = os.umask(0o077)
    try:
        if hasattr(args, "client_bin"):
            from draftfit.agent_traces.profiles import resolve_binaries

            args.binaries = resolve_binaries(args.client_bin)
        args.run(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    finally:
        os.umask(old)
