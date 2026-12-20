"""Run a bounded local lookup agent with each of a trace batch's decode arms."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import torch
import transformers

from draftfit.application import trace_evaluation as ev
from draftfit.application.trace_artifacts import comparison
from draftfit.inference import dspark as artifacts
from draftfit.inference import speculative as decoder
from draftfit.modeling.draft import dflash

KEY = "birch-7241"
CATALOG = {KEY: "K9F-318"}
SYSTEM = (
    "You have one tool, a catalog lookup. To call it, reply with exactly "
    "LOOKUP followed by one space and the requested key. After receiving "
    "the tool result, reply with only its value. Do not explain."
)
QUESTION = f"What is the catalog value for {KEY}? Use the lookup tool."


def lookup_fixture(seed=None):
    if seed is None:
        return KEY, CATALOG[KEY]
    digest = hashlib.sha256(seed.encode()).hexdigest()
    return (
        f"birch-{int(digest[:8], 16) % 10000:04d}",
        f"{digest[8:11].upper()}-{int(digest[11:19], 16) % 1000:03d}",
    )


def run_agent(reply, key=KEY, value=CATALOG[KEY]):
    messages = [
        dict(role="system", content=SYSTEM),
        dict(role="user", content=QUESTION.replace(KEY, key)),
    ]
    turns, calls = [], []
    command, evidence = reply(messages)
    turns.append(evidence)
    answer = None
    if command == f"LOOKUP {key}":
        calls.append(dict(tool="lookup", key=key, result=value))
        messages.extend(
            [dict(role="assistant", content=command), dict(role="tool", content=value)]
        )
        answer, evidence = reply(messages)
        turns.append(evidence)
    return dict(
        turns=turns,
        tool_calls=calls,
        final_answer=answer,
        correct=answer == value,
        expected=value,
    )


def trajectory_parity(trajectories):
    def signature(result):
        return [(t["prompt_sha256"], t["token_ids"]) for t in result["turns"]]

    reference = signature(trajectories["target_only"])
    return {arm: signature(result) == reference for arm, result in trajectories.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps"], required=True)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--fixture-seed",
        help="Select a reproducible fresh catalog entry before running any arm.",
    )
    args = parser.parse_args()
    if args.tokens < 2 or args.trials < 1:
        parser.error("need at least two tokens and one trial")
    snapshot, receipt = comparison(args.batch)
    ev.held_out(snapshot, receipt)
    key, value = lookup_fixture(args.fixture_seed)
    if any(s.lower().encode() in snapshot.lower() for s in (key, value)):
        raise ValueError("held-out fixture key or value occurs in the batch")
    training = receipt["training"]
    tiny = training["recipe"] == "tiny-cpu"
    runtime = decoder.configure_reference(args.device)
    target, tokenizer, arms = artifacts.load_arms(training, args.device)
    stops = target.generation_config.eos_token_id
    stops = set(stops if isinstance(stops, list) else [stops]) | {
        tokenizer.eos_token_id
    }
    stops.discard(None)
    context = min(
        m.config.max_position_embeddings
        for m in [target, arms["baseline"], arms["adapted"]]
    )

    def reply(messages):
        ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        if len(ids) + args.tokens + arms["baseline"].block_size - 2 > context:
            raise ValueError("agent turn exceeds model context")
        tokens, rounds, _ = decoder.decode(
            target, arms[arm], ids, args.tokens, stops=stops
        )
        end = next((i for i, t in enumerate(tokens) if t in stops), len(tokens))
        answer = tokenizer.decode(tokens[:end], skip_special_tokens=False).strip()
        return answer, dict(
            text=answer,
            prompt_tokens=len(ids),
            prompt_sha256=ev.digest(ids),
            token_ids=tokens,
            visible_tokens=end,
            proposal_rounds=len(rounds),
        )

    def sync():
        if args.device == "mps":
            torch.mps.synchronize()

    with args.output.open("x") as out:

        def emit(data):
            print(json.dumps(data, sort_keys=True), file=out, flush=True)

        emit(
            dict(
                kind="setup",
                **runtime,
                task=QUESTION.replace(KEY, key),
                fixture_seed=args.fixture_seed,
                lookup_key=key,
                lookup_value=value,
                system=SYSTEM,
                batch=receipt["fingerprint"],
                snapshot_sha256=hashlib.sha256(snapshot).hexdigest(),
                recipe=training["recipe"],
                target_revision=training["target_revision"],
                device=args.device,
                verifier_mode=decoder.verifier_mode(target.device),
                finite_weights_checked=True,
                tokens=args.tokens,
                trials=args.trials,
                tiny_plumbing_only=tiny,
                torch=torch.__version__,
                transformers=transformers.__version__,
                platform=platform.platform(),
                threads=torch.get_num_threads(),
                template_sha256=ev.digest(tokenizer.chat_template),
                source_sha256={
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (
                        Path(__file__),
                        Path(ev.__file__),
                        Path(artifacts.__file__),
                        Path(decoder.__file__),
                        Path(dflash.__file__),
                    )
                },
                weights={
                    k: artifacts.model_digest(target if m is None else m)
                    for k, m in arms.items()
                },
            )
        )
        names = list(arms)
        failed = False
        for trial in range(args.trials):
            trajectories = {}
            offset = trial % len(names)
            for arm in names[offset:] + names[:offset]:
                sync()
                started = time.perf_counter()
                result = run_agent(reply, key, value)
                sync()
                trajectories[arm] = result
                emit(
                    dict(
                        kind="trajectory",
                        trial=trial,
                        arm=arm,
                        wall_seconds=time.perf_counter() - started,
                        success=None if tiny else result["correct"],
                        **result,
                    )
                )
            parity = trajectory_parity(trajectories)
            emit(
                dict(
                    kind="trial_summary",
                    trial=trial,
                    parity=parity,
                    verifier_mode=decoder.verifier_mode(target.device),
                )
            )
            failed |= not all(parity.values()) or (
                not tiny and not all(r["correct"] for r in trajectories.values())
            )
        if failed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
