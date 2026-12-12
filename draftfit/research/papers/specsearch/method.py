"""A within-device control for the compact ranker in SpecSearch Appendix B."""

import math
from statistics import mean

import torch
from torch import nn

from .measurements import Workload, workloads


class CompactRanker(nn.Module):
    """Predict one relative log rate per static action and workload."""

    def __init__(self):
        super().__init__()
        self.workload = nn.Sequential(nn.Linear(2, 32), nn.GELU())
        self.action = nn.Sequential(nn.Linear(3, 32), nn.GELU())
        self.score = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
        self.register_buffer(
            "actions",
            torch.tensor(
                [[float(k > 0), k / 15, fp8] for k in (0, 3, 7, 15) for fp8 in (0, 1)]
            ),
        )

    def forward(self, x):
        work = self.workload(x)[:, None, :].expand(-1, 8, -1)
        actions = self.action(self.actions).expand(len(x), -1, -1)
        return self.score(torch.cat([work, actions], dim=-1)).squeeze(-1)


def objective(scores, log_rates):
    """Compare centered log rates and the soft ranking within each workload."""
    error = scores - log_rates
    centered = error - error.mean(dim=-1, keepdim=True)
    rank = nn.functional.cross_entropy(scores / 0.1, (log_rates / 0.1).softmax(-1))
    return centered.square().mean() + 0.1 * rank


def features(keys):
    return torch.tensor(
        [[(math.log2(batch) - 3) / 4, (math.log2(cap) - 8) / 3] for cap, batch in keys]
    )


def predict(train: list[Workload], queries: list[tuple[int, int]], *, steps=900):
    """Fit a fresh model. Query rates and author choices are not inputs."""
    train_keys = [(r.cap, r.concurrency) for r in train]
    if not train or not queries or set(train_keys).intersection(queries):
        raise ValueError("Expected disjoint, nonempty training and query workloads")
    if steps <= 0:
        raise ValueError("Expected positive update count")
    x = features(train_keys)
    rates = torch.tensor([r.rates for r in train], dtype=x.dtype)
    log_rates = rates.log()
    fixed = (rates / rates.amax(-1, keepdim=True)).mean(0).argmax().item()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = CompactRanker()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model(x), log_rates)
        if not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite policy loss")
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        scores = model(features(queries))
        if not torch.isfinite(scores).all():
            raise ArithmeticError("Nonfinite policy score")
        return scores.argmax(-1).tolist(), fixed


def evaluate(rows, *, by, steps=900):
    """Hold out all rows sharing the given cap or concurrency."""
    if by not in ("cap", "concurrency"):
        raise ValueError("Unknown split")
    compact = {}
    baseline = {}
    for value in sorted({getattr(r, by) for r in rows}):
        train = [r for r in rows if getattr(r, by) != value]
        queries = [(r.cap, r.concurrency) for r in rows if getattr(r, by) == value]
        actions, fixed = predict(train, queries, steps=steps)
        compact.update(zip(queries, actions, strict=True))
        baseline.update(dict.fromkeys(queries, fixed))
    keys = [(r.cap, r.concurrency) for r in rows]
    return [compact[k] for k in keys], [baseline[k] for k in keys]


def report(name, rows, choices):
    ratios = [r.rates[i] / max(r.rates) for r, i in zip(rows, choices, strict=True)]
    print(
        f"{name}: {ratios.count(1)}/{len(rows)} best, {100*mean(ratios):.2f}% of ceiling; actions {choices}"
    )


def main():
    torch.set_num_threads(1)
    rows = workloads()
    report("Saved IDW", rows, [r.idw for r in rows])
    report("Saved Jev", rows, [r.jev for r in rows])
    report("Best KV at k=15", rows, [6 + int(r.rates[7] > r.rates[6]) for r in rows])
    for by in ("cap", "concurrency"):
        compact, fixed = evaluate(rows, by=by)
        report(f"Hold out {by}, compact", rows, compact)
        report(f"Hold out {by}, fixed", rows, fixed)


if __name__ == "__main__":
    main()
