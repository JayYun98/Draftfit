"""Matched, in-memory byte LM probe. Does not write weights or download data."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .alignment import budget_law
from .copying import copyro
from .diagnostics import ceiling
from .verification import asd, greedy_optimum

DIGESTS = {
    "train": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    "validation": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
}


def inputs(directory):
    import pyarrow.parquet as pq

    used = set()
    splits = []
    for split, n in (("train", 1024), ("validation", 256)):
        path = directory / f"{split}-00000-of-00001.parquet"
        if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[split]:
            raise ValueError("unexpected WikiText-2 split")
        rows = []
        for text in pq.read_table(path, columns=["text"], use_threads=False)[
            "text"
        ].to_pylist():
            row = text.strip().encode()
            if len(row) < 128 or row[:32] in used:
                continue
            rows.append(list(row[:128]))
            used.add(row[:32])
            if len(rows) == n:
                break
        if len(rows) != n:
            raise ValueError("insufficient distinct byte prefixes")
        splits.append(torch.tensor(rows))
    return splits


def fit(rows, width, hidden, seed, steps):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(
        torch.nn.Embedding(256, 12),
        torch.nn.Flatten(1),
        torch.nn.Linear(width * 12, hidden),
        torch.nn.Tanh(),
        torch.nn.Linear(hidden, 256),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.006, foreach=False)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        i = torch.randint(len(rows), (256,), generator=generator)
        j = torch.randint(8, 128, (256,), generator=generator)
        x = rows[i[:, None], j[:, None] - torch.arange(width, 0, -1)]
        loss = F.cross_entropy(model(x), rows[i, j])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return model.eval()


def minimum(p, q):
    return sum(map(min, p, q))


@torch.no_grad()
def compare(target, draft, rows):
    prefix = rows[:, :32]
    history = prefix
    target_scores = []
    for _ in range(4):
        target_scores.append(target(history[:, -8:]))
        token = draft(history[:, -2:]).argmax(-1, keepdim=True)
        history = torch.cat((history, token), dim=1)
    target_scores.append(target(history[:, -8:]))
    logits = torch.stack(target_scores, dim=1).double()
    p = logits[:, 0].softmax(-1)
    q = draft(prefix[:, -2:]).double().softmax(-1)
    draft_tokens = history[:, 32:].tolist()
    accepted = []
    relaxed = []
    changed = 0
    copied = 0
    for row, block, scores in zip(prefix.tolist(), draft_tokens, logits.tolist()):
        strict = asd(block, scores, 0, 0, 0)[0]
        approx = asd(block, scores, 0.5, 0.25, 1)[0]
        accepted.append(len(strict) - 1)
        relaxed.append(len(approx) - 1)
        changed += approx[: len(strict)] != strict
        copied += copyro(row, 5, -1, 2)[1][1] == strict[0]

    def mean(xs):
        return sum(xs) / len(rows)

    pairs = list(zip(p.tolist(), q.tolist()))
    return {
        "validation_rows": len(rows),
        "target_nll": F.cross_entropy(logits[:, 0], rows[:, 32]).item(),
        "draft_nll": F.nll_loss(q.log(), rows[:, 32]).item(),
        "single": mean(minimum(a, b) for a, b in pairs),
        "two_slots": mean(greedy_optimum(a, b, 2) for a, b in pairs),
        "four_slots": mean(greedy_optimum(a, b, 4) for a, b in pairs),
        "power_1.25": mean(budget_law(a, b, 1.25)[0] for a, b in pairs),
        "strict": ceiling(accepted, 5),
        "relaxed": ceiling(relaxed, 5),
        "diverged_blocks": changed,
        "copy_first_matches": copied,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    train, validation = inputs(args.dataset)
    steps = 2 if args.smoke else 512
    report = {
        "steps_per_model": steps,
        "sha256": DIGESTS,
        "torch": str(torch.__version__),
        "seeds": {},
    }
    for seed in [17] if args.smoke else [17, 29, 43]:
        target = fit(train, 8, 96, seed, steps)
        draft = fit(train, 2, 32, seed, steps)
        report["seeds"][seed] = compare(target, draft, validation)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
