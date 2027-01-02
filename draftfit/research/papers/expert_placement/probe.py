"""Generate CPU router traces on a tiny, locally initialized Qwen3 MoE."""

import json

import torch

from .method import ExpertPlacementConfig


@torch.no_grad()
def replay(model, tokens):
    # One four-position forward per prompt. Capture actual selected indices
    # and cross-check the selected experts from the emitted router logits.
    rows = []
    for i, sequence in enumerate(tokens):
        layers = []

        def capture(module, inputs, output):
            layers.append(output[2].tolist())

        hooks = [
            layer.mlp.gate.register_forward_hook(capture)
            for layer in model.model.layers
        ]
        try:
            result = model(sequence[None], use_cache=False, output_router_logits=True)
        finally:
            for hook in hooks:
                hook.remove()
        if len(result.router_logits) != len(layers):
            raise AssertionError("incomplete router capture")
        for logits, routes in zip(result.router_logits, layers):
            top = logits.float().softmax(-1).topk(2).indices
            if top.tolist() != routes:
                raise AssertionError("router trace mismatch")
        rows.append(dict(prompt_id=str(i), layers=layers))

    def split(profile, evaluation):
        return ExpertPlacementConfig(
            method="expert_placement",
            output_dir="unused",
            experts_per_layer=8,
            offload_layers=2,
            profile=profile,
            evaluation=evaluation,
        ).execute()

    return {
        "forward": split(rows[:16], rows[16:]),
        "swapped": split(rows[16:], rows[:16]),
    }


def main():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.set_num_threads(1)
    torch.manual_seed(47734)
    config = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=8,
        num_experts_per_tok=2,
        attn_implementation="eager",
    )
    model = Qwen3MoeForCausalLM(config)
    # Distinct starting tokens separate training, profiling and evaluation.
    tokens = (torch.arange(64)[:, None] + torch.arange(4)) % 64
    train, held_out = tokens[:32], tokens[32:]
    before = replay(model.eval(), held_out)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for step in range(100):
        batch = train[step % 4 :: 4]
        loss = model(batch, labels=batch, use_cache=False).loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    after = replay(model.eval(), held_out)
    print(json.dumps({"initial": before, "step_100": after}, indent=2))


if __name__ == "__main__":
    main()
