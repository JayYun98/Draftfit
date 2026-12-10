"""Replay a separately typed CPA head on a fixed, real DFlash block."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .inputs import AUTHOR, DRAFT, TARGET, author_modules, capture, digest
from .reference import direct

BINDING = {
    "type": "cpa.compiled.cpu-probe.v1",
    "author": AUTHOR,
    "target": TARGET,
    "draft": DRAFT,
    "layout": "fp32:rank16:heads2:top3:positions4:cap8:scales1",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def reopen(factory, path, expected):
    require(digest(path) == expected, "Head digest mismatch")
    with safe_open(path, framework="pt") as reader:
        require(reader.metadata() == BINDING, "Head binding mismatch")
    state = load_file(path)
    require(
        all(v.dtype == torch.float32 for v in state.values()), "Head dtype mismatch"
    )
    model = factory()
    model.load_state_dict(state, strict=True)
    return model


def rejection(call, exception, message):
    try:
        call()
    except exception as error:
        if message not in str(error):
            raise
    else:
        raise ValueError(f"Negative control accepted: {message}")


@torch.inference_mode()
def run(target, draft, author):
    torch.set_num_threads(2)
    topk, cls = author_modules(author)
    hidden, logits, anchor, embed = capture(target, draft)
    torch.manual_seed(261131112)

    def factory():
        return cls(*embed.shape, rank=16, top_k=3, max_proposals=4, heads=2).eval()

    head = factory()
    head.successor_projection.weight.normal_(std=0.025)
    head.head_weights.copy_(torch.tensor([0.8, -0.7]))
    head.distance_bias.normal_(std=0.2)
    unary, ids = topk(logits, 3)

    def prepare(model):
        return model.prepare_tables(hidden, ids, unary, anchor, embedding_weight=embed)

    before = head.walk(prepare(head), return_scores=True)
    state = head.state_dict()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "head.safetensors"
        save_file(state, path, metadata=BINDING)
        original = digest(path)
        original_bytes = path.read_bytes()
        loaded = reopen(factory, path, original)
        tables = prepare(loaded)
        tokens, scores = loaded.walk(tables, return_scores=True)
        require(
            torch.equal(tokens, before[0]) and torch.equal(scores, before[1]),
            "Strict reload drift",
        )
        for bad, meta, exception, msg in [
            (
                {k: v for k, v in state.items() if k != "head_weights"},
                BINDING,
                RuntimeError,
                "Missing key",
            ),
            (
                {**state, "unexpected": state["head_weights"].clone()},
                BINDING,
                RuntimeError,
                "Unexpected key",
            ),
            (state, {**BINDING, "target": "other"}, ValueError, "binding mismatch"),
            (state, {**BINDING, "type": "dflash2"}, ValueError, "binding mismatch"),
        ]:
            save_file(bad, path, metadata=meta)
            rejection(lambda: reopen(factory, path, digest(path)), exception, msg)
        # Flip only a payload bit; preserve all keys, shapes and metadata.
        path.write_bytes(original_bytes[:-1] + bytes([original_bytes[-1] ^ 1]))
        rejection(
            lambda: reopen(factory, path, original), ValueError, "digest mismatch"
        )
    max_error = 0.0
    rows = []
    for forced in [None, [0, 0, 0, 0], [1, 0, 0, 0]]:
        ref_ids, ref_tokens, ref_scores = direct(
            state, hidden, logits, anchor, embed, forced=forced
        )
        got_tokens, got = loaded.walk(
            tables,
            forced_indices=None if forced is None else torch.tensor([forced]),
            return_scores=True,
        )
        require(torch.equal(ref_ids, ids), "Shortlists differ")
        require(torch.equal(ref_tokens, got_tokens), "Tokens differ")
        error = float((ref_scores - got).abs().max())
        require(error <= 1e-4, "Scores differ")
        max_error = max(error, max_error)
        rows.append(got)
    history_delta = float((rows[1] - rows[2])[0, 2].abs().max())
    require(history_delta > 1e-5, "Missing older-prefix effect")
    a, b = ids[0, 0, :2].tolist()
    wrong = direct(state, hidden, logits, anchor, embed, swap={a: b, b: a})[2]
    swap_delta = float((wrong - scores).abs().max())
    require(swap_delta > 1e-4, "Wrong embedding rows passed")
    require(not torch.equal(unary, scores), "Corrections inactive")
    return dict(
        anchor=int(anchor.item()),
        shortlist=ids[0].tolist(),
        choices=tokens[0].tolist(),
        unary_choices=ids[0, :, 0].tolist(),
        max_abs_error=max_error,
        older_prefix_delta=history_delta,
        wrong_embedding_delta=swap_delta,
        strict_reload="exact",
        artifact_controls=5,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "draft", "author"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(run(**vars(args)), indent=2, allow_nan=False))
    return 0
