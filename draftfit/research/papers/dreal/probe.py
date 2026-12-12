"""Train a tiny bigram draft on CPU with fresh paths at every update."""

import json

import torch
from torch import nn

from .method import on_policy_loss


@torch.no_grad()
def _expected_count(draft, target, horizon):
    mass = torch.minimum(draft.weight.softmax(-1), target.weight.softmax(-1))
    value = mass.new_zeros(mass.size(0))
    for _ in range(horizon):
        value = mass @ (1 + value)
    return value.mean().item()


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    generator = torch.Generator(device="cpu").manual_seed(21)
    vocab, horizon, steps = 5, 3, 8
    anchors = torch.arange(vocab, device="cpu").repeat(4).unsqueeze(1)
    draft, target = [
        nn.Embedding.from_pretrained(
            torch.randn(vocab, vocab, generator=generator, device="cpu"), freeze=freeze
        ).eval()
        for freeze in (False, True)
    ]
    optimizer = torch.optim.SGD(draft.parameters(), lr=0.5)
    initial = draft.weight.detach().clone()
    before = _expected_count(draft, target, horizon)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = on_policy_loss(
            draft, target, anchors, horizon=horizon, generator=generator
        )
        loss.backward()
        if not torch.isfinite(loss) or not torch.isfinite(draft.weight.grad).all():
            raise RuntimeError("nonfinite loss or draft gradient")
        optimizer.step()

    delta = (draft.weight.detach() - initial).abs().max().item()
    if not delta > 0 or target.weight.grad is not None:
        raise RuntimeError("expected a draft-only update")
    print(
        json.dumps(
            {
                "steps": steps,
                "last_sample_loss": loss.item(),
                "max_weight_change": delta,
                "exact_count_before": before,
                "exact_count_after": _expected_count(draft, target, horizon),
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
