"""Verify greedy DSpark decoding on reconstructed, session-disjoint prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, DynamicCache, Qwen3ForCausalLM

from draftfit.modeling.draft.dspark import DSparkDraftModel

from . import tokenization
from .storage import encode


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def held_out(snapshot, receipt):
    if "snapshot_sha256" in receipt:
        if hashlib.sha256(snapshot).hexdigest() != receipt["snapshot_sha256"]:
            raise ValueError("raw calls snapshot SHA256 mismatch")
    elif receipt["training"]["recipe"] != "tiny-cpu":
        raise ValueError("missing snapshot_sha256 for production receipt")
    calls = [json.loads(line) for line in snapshot.splitlines()]
    training = receipt["training"]
    split = training["split"]
    partitions = [set(split.get(name, [])) for name in ("train", "eval", "test")]
    assigned = set.union(*partitions)
    if (
        set(split) - {"train", "eval", "test"}
        or not partitions[0]
        or not partitions[1]
        or len(assigned) != sum(map(len, partitions))
        or assigned != {c["session_id"] for c in calls}
    ):
        raise ValueError("invalid session partition")
    if "test" in split and not partitions[2]:
        raise ValueError("An independent test partition requires more sessions.")
    test = partitions[2] if "test" in split else partitions[1]
    if "snapshot_sha256" not in receipt:
        fingerprint = hashlib.sha256(encode("tiny-cpu").encode())
        for call in calls:
            fingerprint.update(b"\n" + encode(call).encode())
        if fingerprint.hexdigest() != receipt["fingerprint"]:
            raise ValueError("calls disagree with the legacy tiny batch fingerprint")
    seen = set()
    for call in calls:
        key = tuple(call[k] for k in ("session_id", "trace_id", "call_id"))
        if key in seen:
            raise ValueError("duplicate call")
        seen.add(key)
    return [c for c in calls if c["session_id"] in test]


def verifier_mode(device):
    return (
        "single_token_reference"
        if torch.device(device).type == "mps"
        else "parallel_block"
    )


def configure_reference(device):
    if torch.device(device).type == "mps":
        torch.use_deterministic_algorithms(True, warn_only=False)
    return {
        "interpreter": os.path.abspath(sys.executable),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
    }


@torch.inference_mode()
def decode(target, draft, ids, budget, *, stops=frozenset()):
    """Fixed token budget; the prefill predicts token one outside the decode timer."""
    device = target.device
    reference = verifier_mode(device) == "single_token_reference"
    prompt = torch.tensor([ids], device=device)
    cache = DynamicCache()
    taps = {}
    with ExitStack() as hooks:
        if draft is not None:
            draft_cache = DynamicCache()
            for i in draft.target_layer_ids:

                def capture(_module, _args, out, i=i):
                    taps[i] = out[0] if isinstance(out, tuple) else out

                hooks.callback(
                    target.model.layers[i].register_forward_hook(capture).remove
                )
        prefill = target(
            prompt, past_key_values=cache, use_cache=True, logits_to_keep=1
        )
        tokens = [prefill.logits[0, -1].argmax().item()]
        rounds = []
        started = time.perf_counter()
        while len(tokens) < budget and tokens[-1] not in stops:
            anchor = torch.tensor([[tokens[-1]]], device=device)
            start = len(ids) + len(tokens) - 1
            if draft is None:
                block = anchor
            else:
                size = draft.block_size
                block = anchor.new_full((1, size), draft.mask_token_id)
                block[:, :1] = anchor
                positions = torch.arange(
                    draft_cache.get_seq_length(), start + size, device=device
                )[None]
                hidden = draft(
                    target_hidden=torch.cat(
                        [taps[i] for i in draft.target_layer_ids], dim=-1
                    ),
                    noise_embedding=target.get_input_embeddings()(block),
                    position_ids=positions,
                    past_key_values=draft_cache,
                    use_cache=True,
                    is_causal=False,
                )
                draft_cache.crop(start)
                block[:, 1:] = draft._sample_draft_tokens(target, hidden, block)
                block = block[:, : min(size, budget - len(tokens) + 1)]
            if draft is None or reference:
                proposals = block[0, 1:].tolist()
                committed = []
                accepted = 0
                while True:
                    # Use exactly the target-only operation and advance only the
                    # committed cache. A mismatch is the next round's anchor.
                    next_token = (
                        target(anchor, past_key_values=cache, use_cache=True)
                        .logits.argmax(-1)[0, 0]
                        .item()
                    )
                    if draft is not None:
                        committed.append(dict(taps))
                    tokens.append(next_token)
                    matched = (
                        accepted < len(proposals) and proposals[accepted] == next_token
                    )
                    accepted += int(matched)
                    if not matched or len(tokens) == budget or next_token in stops:
                        break
                    anchor = torch.tensor([[next_token]], device=device)
                if draft is not None:
                    rounds.append(accepted)
                    taps = {
                        i: torch.cat([step[i] for step in committed], dim=1)
                        for i in taps
                    }
                continue
            posterior = (
                target(block, past_key_values=cache, use_cache=True)
                .logits.argmax(-1)[0]
                .tolist()
            )
            proposals = block[0, 1:].tolist()
            accepted = next(
                (i for i, t in enumerate(proposals) if t != posterior[i]),
                len(proposals),
            )
            if stops:
                accepted = next(
                    (i + 1 for i, t in enumerate(proposals[:accepted]) if t in stops),
                    accepted,
                )
            tokens.extend(proposals[:accepted])
            if len(tokens) < budget and tokens[-1] not in stops:
                tokens.append(posterior[accepted])
            if draft is not None:
                rounds.append(accepted)
                cache.crop(start + accepted + 1)
                taps = {i: x[:, : accepted + 1] for i, x in taps.items()}
        return tokens, rounds, time.perf_counter() - started


def model_digest(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(encode([name, str(tensor.dtype), list(tensor.shape)]).encode())
        tensor = tensor.detach().cpu().contiguous()
        if tensor.is_floating_point():
            for chunk in tensor.reshape(-1).split(1 << 22):
                if not torch.isfinite(chunk).all().item():
                    raise ValueError(f"nonfinite weight in {name}")
        h.update(tensor.view(torch.uint8).numpy())
    return h.hexdigest()


def load_arms(training, device):
    source = training["target"]
    options = dict(local_files_only=True, revision=training["target_revision"])
    if not options["revision"] and not Path(source).is_dir():
        raise ValueError("target must be local or a pinned cached snapshot")
    target = Qwen3ForCausalLM.from_pretrained(source, dtype="auto", **options).to(
        device
    )
    tokenizer = AutoTokenizer.from_pretrained(source, **options)

    def load_draft(path):
        model, status = DSparkDraftModel.from_pretrained(
            Path(path),
            local_files_only=True,
            dtype=target.dtype,
            output_loading_info=True,
        )
        if any(
            status.get(k)
            for k in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
            )
        ):
            raise ValueError("incomplete draft artifact")
        return model.to(device)

    baseline = load_draft(training["baseline"])
    adapted = load_draft(training["checkpoint"])
    if (
        baseline.block_size != adapted.block_size
        or baseline.target_layer_ids != adapted.target_layer_ids
    ):
        raise ValueError("baseline and adapted draft layouts disagree")
    models = {
        "target_only": None,
        "baseline": baseline.eval(),
        "adapted": adapted.eval(),
    }
    target.eval()
    return target, tokenizer, models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch",
        required=True,
        type=Path,
        help="Directory with calls.jsonl and result.json",
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--prompt-window",
        type=int,
        help="Explicitly keep only the last N prompt tokens",
    )
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    if (
        args.tokens < 2
        or args.trials < 1
        or (args.prompt_window is not None and args.prompt_window < 1)
    ):
        parser.error("need >=2 tokens, positive trial count and positive window")
    snapshot = (args.batch / "calls.jsonl").read_bytes()
    receipt = json.loads((args.batch / "result.json").read_text())
    selected = held_out(snapshot, receipt)
    training = receipt["training"]
    runtime = configure_reference(args.device)
    target, tokenizer, models = load_arms(training, args.device)
    baseline, adapted = models["baseline"], models["adapted"]
    cases = []
    for call in selected:
        ids = tokenization.prompt_ids(call, tokenizer)
        used = ids[-args.prompt_window :] if args.prompt_window else ids
        if not used or len(used) + args.tokens + baseline.block_size - 2 > min(
            m.config.max_position_embeddings for m in (target, baseline, adapted)
        ):
            raise ValueError(
                "prompt exceeds model context; choose an explicit --prompt-window"
            )
        key = digest([call[k] for k in ("session_id", "trace_id", "call_id")])
        cases.append((key, used, len(ids)))
    os.umask(0o077)
    with args.output.open("x") as stream:

        def emit(row):
            stream.write(encode(row) + "\n")
            stream.flush()

        emit(
            dict(
                kind="provenance",
                mode="session_replay",
                **runtime,
                verifier_mode=verifier_mode(target.device),
                finite_weights_checked=True,
                agent_execution=False,
                recipe=training["recipe"],
                target_revision=training["target_revision"],
                batch=receipt["fingerprint"],
                snapshot_sha256=hashlib.sha256(snapshot).hexdigest(),
                snapshot_check=(
                    "raw_sha256"
                    if "snapshot_sha256" in receipt
                    else "legacy_tiny_fingerprint"
                ),
                evaluator_sha256=hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
                weights={
                    k: model_digest(m if m is not None else target)
                    for k, m in models.items()
                },
                tokenization_sha256=hashlib.sha256(
                    Path(tokenization.__file__).read_bytes()
                ).hexdigest(),
                template_sha256=digest(tokenizer.chat_template),
                platform=platform.platform(),
                torch=torch.__version__,
                transformers=transformers.__version__,
                device=str(target.device),
                threads=torch.get_num_threads(),
                trials=args.trials,
                tokens=args.tokens,
                prompt_window=args.prompt_window,
                partition="test" if training["split"].get("test") else "eval",
                sessions=len({c["session_id"] for c in selected}),
                calls=len(cases),
            )
        )
        for model in models.values():
            decode(target, model, cases[0][1], args.tokens)
        expected = {}
        records = []
        for trial in range(args.trials):
            for index, (key, ids, full_length) in enumerate(cases):
                if trial == 0:
                    expected[key] = decode(target, None, ids, args.tokens)[0]
                arms = list(models)
                offset = (trial + index) % len(arms)
                for arm in arms[offset:] + arms[:offset]:
                    tokens, rounds, seconds = decode(
                        target, models[arm], ids, args.tokens
                    )
                    row = dict(
                        kind="measurement",
                        trial=trial,
                        case=key,
                        arm=arm,
                        full_prompt_tokens=full_length,
                        prompt_tokens=len(ids),
                        prompt_sha256=digest(ids),
                        output_sha256=digest(tokens),
                        parity=tokens == expected[key],
                        reference_sha256=digest(expected[key]),
                        first_mismatch_index=next(
                            (
                                i
                                for i, (a, b) in enumerate(
                                    zip(tokens, expected[key], strict=True)
                                )
                                if a != b
                            ),
                            None,
                        ),
                        decode_tokens=len(tokens) - 1,
                        seconds=seconds,
                        accepted_prefixes=rounds if arm != "target_only" else None,
                    )
                    records.append(row)
                    emit(row)
        summary = {}
        for arm in models:
            rows = [r for r in records if r["arm"] == arm]
            speeds = []
            for trial in range(args.trials):
                sample = [r for r in rows if r["trial"] == trial]
                speeds.append(
                    sum(r["decode_tokens"] for r in sample)
                    / sum(r["seconds"] for r in sample)
                )
            prefixes = [n for r in rows for n in r["accepted_prefixes"] or []]
            summary[arm] = dict(
                parity=sum(r["parity"] for r in rows),
                requests=len(rows),
                median_decode_tok_s=statistics.median(speeds),
                trial_decode_tok_s=speeds,
                mean_accepted_prefix=statistics.mean(prefixes) if prefixes else None,
            )
        result = dict(
            kind="summary", verifier_mode=verifier_mode(target.device), arms=summary
        )
        emit(result)
        print(encode(result))
        if not all(r["parity"] for r in records):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
