"""Prepare and select v2 draft training events from pinned sources."""

import argparse
import json
import sys
from pathlib import Path

from stage import RECIPE, stage, write_json


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive number")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    source = commands.add_parser(
        "stage", help="freeze task groups and write teacher requests"
    )
    inputs = source.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--hf",
        action="store_true",
        help="stream content from the pinned Hugging Face files",
    )
    inputs.add_argument(
        "--raw-dir", type=Path, help="read one local JSONL file per pool"
    )
    source.add_argument("--recipe", type=Path, default=RECIPE)
    source.add_argument("--output", type=Path, required=True)
    source.add_argument("--limit-per-pool", type=positive, default=128)
    source.add_argument("--shards-per-pool", type=positive, default=4)
    source.add_argument("--domain-labels", type=Path)
    source.add_argument("--duplicate-clusters", type=Path)
    source.add_argument("--inherit-splits", type=Path)
    source.add_argument("--swe-tools", type=Path)

    select = commands.add_parser("select", help="apply quotas to exact teacher events")
    select.add_argument("--stage", type=Path, required=True)
    select.add_argument("--teacher-profile", type=Path, required=True)
    select.add_argument("--teacher-results", type=Path, required=True)
    select.add_argument("--size", choices=("pilot", "main"), default="pilot")
    select.add_argument("--output", type=Path, required=True)
    select.add_argument(
        "--report", type=Path, help="write a quota failure report to a new file"
    )
    select.add_argument("--allow-provisional-labels", action="store_true")
    select.add_argument("--solver-time-limit", type=positive, default=120)
    select.add_argument(
        "--train-events",
        type=positive,
        help="override the event count for a custom pilot",
    )
    select.add_argument("--validation-per-domain", type=positive)
    select.add_argument("--test-per-domain", type=positive)

    args = parser.parse_args()
    try:
        if args.command == "stage":
            manifest = stage(args)
            result = {
                k: manifest[k]
                for k in (
                    "sources_scanned",
                    "groups_by_split",
                    "requests_by_split",
                    "tasks_in_domain_review",
                    "requests_missing_tool_schema",
                )
            }
        else:
            from selection import select_events

            manifest = select_events(args)
            result = manifest["counts"]
    except (ValueError, KeyError, OSError, ImportError) as exc:
        if getattr(args, "report", None) and hasattr(exc, "report"):
            write_json(args.report, exc.report)
        print(f"{args.command}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
