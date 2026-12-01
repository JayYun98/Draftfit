"""Select long assistant text turns from an immutable call snapshot."""

import argparse
import hashlib
import json
from pathlib import Path

from .batch import EXTENSIONS, CallSnapshot, encode
from .sources import read_calls

DEFAULT_MIN_TEXT_TOKENS = 64


def select_calls(source, destination, tokenizer, minimum=DEFAULT_MIN_TEXT_TOKENS):
    return write_examples(CallSnapshot(source), destination, tokenizer, minimum)


def write_examples(calls, destination, tokenizer, minimum):
    if type(minimum) is not int or minimum < 1:
        raise ValueError("minimum response text tokens must be a positive integer")
    counts = dict(tool_call=0, short_text=0, selected=0, selected_before_tool=0)
    digest = hashlib.sha256()
    sessions = set()
    with destination.open("xb") as output:
        try:
            for call in calls:
                reply = call["response"]
                before_tool = (
                    call.get("source") == "codex"
                    and call.get("provenance", {}).get("leading_text_event") is True
                    and bool(reply.get("tool_calls"))
                )
                if before_tool:
                    reply = {"role": "assistant", "content": reply["content"]}
                    call = {
                        **call,
                        "response": reply,
                        "response_boundary": "before_tool",
                    }
                elif reply.get("tool_calls") or reply.get("function_call"):
                    counts["tool_call"] += 1
                    continue
                content = reply.get("content")
                if (
                    not isinstance(content, str)
                    or not content.strip()
                    or (
                        minimum > 1
                        and len(
                            tokenizer.encode(content.strip(), add_special_tokens=False)
                        )
                        < minimum
                    )
                ):
                    counts["short_text"] += 1
                    continue
                line = (encode(call) + "\n").encode()
                output.write(line)
                digest.update(line)
                sessions.add(call["session_id"])
                counts["selected"] += 1
                counts["selected_before_tool"] += int(before_tool)
        except BaseException:
            destination.unlink()
            raise
    return dict(
        **counts,
        minimum_text_tokens=minimum,
        sessions=len(sessions),
        snapshot_sha256=digest.hexdigest(),
    )


def target_tokenizer():
    from transformers import AutoTokenizer

    from .trainer import REVISION, TARGET

    return AutoTokenizer.from_pretrained(TARGET, revision=REVISION)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--source",
        choices=["snapshot", *EXTENSIONS],
        default="snapshot",
        help="Use transcript for an ordered session object with messages.",
    )
    parser.add_argument(
        "--min-text-tokens",
        type=int,
        help="Default: 1 for raw traces, 64 for canonical snapshots.",
    )
    args = parser.parse_args()
    import os

    os.umask(0o077)
    minimum = args.min_text_tokens
    if minimum is None:
        minimum = DEFAULT_MIN_TEXT_TOKENS if args.source == "snapshot" else 1
    calls = (
        CallSnapshot(args.snapshot)
        if args.source == "snapshot"
        else read_calls(args.source, args.snapshot)
    )
    print(
        json.dumps(
            write_examples(
                calls, args.output, target_tokenizer() if minimum > 1 else None, minimum
            )
        )
    )


if __name__ == "__main__":
    main()
