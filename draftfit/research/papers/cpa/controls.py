"""Train small CPA controls on disjoint real prefixes. Run as a module."""

import argparse
import json
import math
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from draftfit.modeling.draft.dflash import extract_context_feature
from draftfit.research.papers.narrowspec.method import WidthDraft

from .inputs import author_modules

TAPS = [0, 15, 29]
# Avoid the 16 test rows in the earlier Qwen3-4B pilot.
PILOT = {3, 4, 11, 12, 16, 17, 34, 35, 39, 43, 46, 47, 48, 49, 50, 54}


def prefixes(tokenizer, dataset, indices):
    import pyarrow.parquet as pq

    def read(split):
        return pq.read_table(
            dataset / f"{split}-00000-of-00001.parquet",
            columns=["text"],
            use_threads=False,
        )["text"].to_pylist()

    def encode(text):
        return tuple(tokenizer.encode(text.strip(), add_special_tokens=False)[:16])

    validation = read("validation")
    used = {
        encode(validation[i])
        for i in json.loads(indices.read_text())["draft_validation"]
    }
    if len(used) != 128:
        raise ValueError("expected the published 128 validation prefixes")

    def select(rows, order, count):
        out = []
        for i in order:
            t = rows[i].strip()
            if len(t) < 200 or t.startswith("="):
                continue
            seq = encode(t)
            if len(seq) == 16 and seq not in used:
                out.append(seq)
                used.add(seq)
            if len(out) == count:
                return out
        raise ValueError("insufficient distinct prefixes")

    rows = read("train")
    order = list(range(len(rows)))
    random.Random(23835).shuffle(order)
    train = select(rows, order, 2304)
    test = read("test")
    held = select(test, (i for i in range(len(test)) if i not in PILOT), 1024)
    return train[:384], train[384:], held


@torch.no_grad()
def capture(target, rows, eos):
    parts = []
    for ids in torch.tensor(rows).split(8):
        out = target(ids, output_hidden_states=True, use_cache=False)
        context = extract_context_feature(out.hidden_states, TAPS)
        anchor = out.logits[:, -1].argmax(-1)
        block = ids.new_zeros((len(ids), 4))
        block[:, 0] = anchor
        inputs = target.get_input_embeddings()(block)
        seq = torch.cat((ids, anchor[:, None]), dim=1)
        for _ in range(3):
            token = target(seq, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
            seq = torch.cat((seq, token), dim=1)
        live = (seq[:, 16:19] != eos).cumprod(-1).bool()
        parts.append((inputs, context, seq[:, 17:], live, anchor))
    return tuple(torch.cat(items) for items in zip(*parts))


def states(model, x, c):
    return model(x, c, torch.arange(20).expand(len(x), -1))[:, 1:]


def update(loss, model, optimizer):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    if not torch.isfinite(loss) or not norm > 0:
        raise ValueError("invalid optimizer step")
    optimizer.step()


def fit_draft(data, head):
    from transformers import Qwen3Config

    torch.manual_seed(17)
    config = Qwen3Config(
        vocab_size=len(head),
        hidden_size=144,
        intermediate_size=288,
        num_attention_heads=3,
        num_key_value_heads=1,
        head_dim=48,
        num_hidden_layers=1,
        num_target_layers=30,
        block_size=4,
        dflash_config={"target_layer_ids": TAPS, "mask_token_id": 0},
    )
    config._attn_implementation = "sdpa"
    model = WidthDraft(config, target_width=576)
    rng = torch.Generator().manual_seed(17)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=0.01, foreach=False
    )
    schedule = torch.cat([torch.randperm(384, generator=rng) for _ in range(6)])
    for i, idx in enumerate(schedule.split(4), 1):
        x, c, y, live, _ = [v[idx] for v in data]
        opt.param_groups[0]["lr"] = 0.001 * (
            i / 24 if i <= 24 else 0.5 * (1 + math.cos(math.pi * (i - 24) / 552))
        )
        scores = F.linear(states(model, x, c)[live], head)
        update(F.cross_entropy(scores, y[live]), model, opt)
    return model.requires_grad_(False).eval()


@torch.no_grad()
def candidates(target, model, rows, eos, head, topk):
    parts = []
    for start in range(0, len(rows), 32):
        x, c, y, live, anchor = capture(target, rows[start : start + 32], eos)
        h = states(model, x, c)
        unary, ids = topk(F.linear(h, head), 16)
        # Once a gold token falls off the shortlist the rest is unreachable.
        valid = ((ids == y[:, :, None]).any(-1) & live).cumprod(-1).bool()
        parts.append((h, ids, unary, anchor, y, valid))
    return tuple(torch.cat(items) for items in zip(*parts))


def fit_selector(factory, data, head, seed, history):
    torch.manual_seed(seed)
    model = factory()
    if not history:
        model.set_history_trainable(False)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=0.1, foreach=False
    )
    rows = torch.where(data[-1][:, 0])[0]
    if not len(rows):
        raise ValueError("no reachable first tokens")
    order = torch.cat(
        [rows[torch.randperm(len(rows))] for _ in range(3072 // len(rows) + 1)]
    )
    for idx in order[:3072].split(16):
        h, ids, unary, anchor, y, valid = [x[idx] for x in data]
        scores = model.score_teacher_prefix(
            h, ids, unary, anchor, y, embedding_weight=head
        )
        labels = (ids == y[:, :, None]).long().argmax(-1)
        update(F.cross_entropy(scores[valid], labels[valid]), model, opt)
    restored = factory()
    restored.load_state_dict(model.state_dict(), strict=True)
    return restored.eval()


@torch.no_grad()
def measure(model, data, head):
    h, ids, unary, anchor, y, valid = data
    tables = model.prepare_tables(h, ids, unary, anchor, embedding_weight=head)
    path, scores = model.walk(tables, return_scores=True)
    ref = model.score_teacher_prefix(h, ids, unary, anchor, path, embedding_weight=head)
    torch.testing.assert_close(scores, ref, atol=1e-4, rtol=0)

    def count(tokens):
        return ((tokens == y) & valid).cumprod(-1).sum(-1).tolist()

    return dict(
        ceiling=valid.sum().item(),
        unary=count(ids[:, :, 0]),
        selected=count(path),
        disabled=count(model.walk(tables._replace(history_scale=0.0))),
        max_error=(scores - ref).abs().max().item(),
    )


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "author", "dataset", "indices"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    topk, selector = author_modules(args.author)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    target = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            attn_implementation="eager",
            dtype=torch.float32,
            local_files_only=True,
            use_safetensors=True,
        )
        .eval()
        .requires_grad_(False)
    )
    head = target.get_output_embeddings().weight
    if (
        head.shape[1] != 576
        or head.data_ptr() != target.get_input_embeddings().weight.data_ptr()
    ):
        raise ValueError("expected SmolLM2-135M with tied weights")
    draft_rows, other, test = prefixes(tokenizer, args.dataset, args.indices)
    eos = tokenizer.eos_token_id
    model = fit_draft(capture(target, draft_rows, eos), head)

    def factory():
        return selector(*head.shape, rank=16, heads=2, top_k=16, max_proposals=3)

    train = candidates(target, model, other[:1536], eos, head, topk)
    models = [
        (history, seed, fit_selector(factory, train, head, seed, history))
        for history in (True, False)
        for seed in (17, 29, 43)
    ]
    for split, rows in [
        ("development", other[1536:]),
        ("test", test[:512]),
        ("confirmation", test[512:]),
    ]:
        data = candidates(target, model, rows, eos, head, topk)
        for history, seed, fitted in models:
            print(
                json.dumps(
                    dict(
                        split=split,
                        seed=seed,
                        history=history,
                        **measure(fitted, data, head),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
