"""Run a small CPU control on fixed Qwen3-0.6B prefixes, without generation."""

import argparse
import copy
import io
import json

import torch
from torch import nn

from .method import distill, sparse_labels


@torch.no_grad()
def collect(model_dir):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    layers = model.model.layers
    if model.config.model_type != "qwen3" or len(layers) != 28:
        raise ValueError("expected a 28-layer Qwen3 model")
    prompts = [
        "The train arrived at the station just before sunset.",
        "A red fox ran across the snow under the moon.",
        "There are twelve months in a year and seven days in a week.",
        "To make fresh bread, first mix flour, salt and water.",
        "A square has four sides of equal length.",
        "The next three numbers after one and two are three, four and five.",
        "Water freezes at zero degrees Celsius under normal pressure.",
        "The moon orbits the Earth about once a month.",
        "A piano has black keys and white keys.",
        "The library opens on Monday morning and closes at night.",
        "In autumn the leaves turn yellow and red.",
        "A triangle has three sides and three angles.",
    ]
    rows = []
    try:
        for prompt in prompts:
            x = tokenizer(prompt, return_tensors="pt").input_ids
            model.model.layers = layers
            target = model(x, use_cache=False).logits[0, -8:].double()
            model.model.layers = nn.ModuleList(list(layers[:12]) + list(layers[16:]))
            draft = model(x, use_cache=False).logits[0, -8:].double()
            ids = draft.topk(16).indices.sort().values
            labels, valid = sparse_labels(target, ids)
            # Use the draft's full omitted mass instead of training an OTHER head.
            token = draft.log_softmax(-1).gather(1, ids)
            rest = draft.scatter(1, ids, -torch.inf).logsumexp(-1) - draft.logsumexp(-1)
            gap = rest - valid[:, ::2].sum(-1).double().log()
            base = torch.zeros_like(labels)
            base[:, 1::2] = token
            base[:, ::2] = gap[:, None]
            rows.append((base, labels, valid))
    finally:
        model.model.layers = layers
    return [torch.cat(t) for t in zip(*rows)]


class Calibration(nn.Module):
    """Reduced features: bin log mass and relative location in the shortlist."""

    def __init__(self):
        super().__init__()

        def head():
            network = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 1))
            nn.init.zeros_(network[-1].weight)
            nn.init.zeros_(network[-1].bias)
            return network

        self.token = head()
        self.gap = head()

    def forward(self, base):
        rank = torch.linspace(-1, 1, base.size(1), dtype=base.dtype).expand_as(base)
        features = torch.stack([base / 10, rank], -1)
        logits = base.clone()
        logits[:, 1::2] += 4 * self.token(features[:, 1::2]).squeeze(-1).tanh()
        logits[:, ::2] += self.gap(features[:, ::2]).squeeze(-1)
        return logits


def fit(initial, data, weight):
    base, labels, valid = data
    net = copy.deepcopy(initial)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0015)
    history = {}
    for step in range(101):
        if step in (0, 50, 100):
            with torch.no_grad():
                ce, all_pred, mse = distill(net(base), labels, valid, 0)
                pred = all_pred[64:]
                history[step] = {
                    "ce": ce[64:].mean().item(),
                    "cdf_mse": mse[64:].mean().item(),
                    "train_ce": ce[:64].mean().item(),
                    "train_cdf_mse": mse[:64].mean().item(),
                }
        if step == 100:
            break
        loss, _, _ = distill(net(base[:64]), labels[:64], valid[:64], weight)
        optimizer.zero_grad()
        loss.mean().backward()
        if not all(torch.isfinite(p.grad).all() for p in net.parameters()):
            raise ArithmeticError("nonfinite gradient")
        optimizer.step()
    stream = io.BytesIO()
    torch.save(net.state_dict(), stream)
    stream.seek(0)
    restored = Calibration().double()
    restored.load_state_dict(torch.load(stream, weights_only=True))
    with torch.no_grad():
        _, replay, _ = distill(restored(base), labels, valid)
        torch.testing.assert_close(pred, replay[64:], atol=0, rtol=0)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir")
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = collect(args.model_dir)
    if data[0].shape != (96, 33):
        raise ValueError("expected eight positions for each of twelve prompts")
    torch.manual_seed(47627)
    initial = Calibration().double()
    results = {}
    for start in (8, 0, 4):
        split = [t.roll((8 - start) * 8, 0) for t in data]
        results[start] = {w: fit(initial, split, w) for w in (0, 3)}
    print(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
