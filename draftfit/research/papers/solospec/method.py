"""Independent single-request, greedy, no-carry SoloSpec research reference."""

from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class Residual(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)
        self.active = False

    def forward(self, x):
        y = self.base(x)
        return y + 2 * self.up(self.down(x)) if self.active else y


@contextmanager
def drafting(adapters):
    try:
        for adapter in adapters:
            adapter.active = True
        yield
    finally:
        for adapter in adapters:
            adapter.active = False


def verify(proposal, predictions, eos, limit):
    """Row zero predicts the token after the target-supplied anchor."""
    output = []
    for token, target in zip(proposal, predictions, strict=True):
        if len(output) == limit or target in eos:
            return output, True
        output.append(target)
        if token != target:
            return output, len(output) == limit
    return output, len(output) == limit


def objective(draft, teacher):
    """Both tensors contain reachable positions through the first mismatch."""
    q = draft.float().log_softmax(-1)
    p = teacher.detach().float().log_softmax(-1)
    overlap = torch.minimum(q, p).logsumexp(-1).exp().clamp(max=1)
    expected_loss = 1 - overlap.cumprod(0).mean()
    weights = (-0.1 * torch.arange(len(q), device=q.device)).softmax(0)
    ce = F.nll_loss(q, p.argmax(-1), reduction="none")
    return 2.7 * expected_loss + 0.3 * (weights * ce).sum()


def block(net, adapters, x, width, mask_id):
    with torch.no_grad():
        prefill = net(x, use_cache=True, logits_to_keep=1)
        anchor = int(prefill.logits[0, -1].argmax())
    slots = torch.full((1, width), mask_id, dtype=x.dtype)
    slots[0, 0] = anchor
    mask = torch.zeros(1, 1, width, x.size(1) + width)
    with drafting(adapters):
        draft = net(
            slots,
            past_key_values=prefill.past_key_values,
            attention_mask=mask,
            use_cache=True,
        ).logits[0, 1:]
    guess = draft.detach().clone()
    guess[:, mask_id] = -torch.inf
    proposed = guess.argmax(-1)
    with torch.no_grad():
        tail = torch.cat([slots[:, :1], proposed[None]], 1)
        teacher = net(
            torch.cat([x, tail], 1), use_cache=False, logits_to_keep=width
        ).logits[0, :-1]
    return anchor, proposed.tolist(), draft, teacher


@torch.no_grad()
def evaluate(net, adapters, prompts, cfg, mask_id, eos):
    rows = []
    for x in prompts:
        ref = []
        current = x
        for _ in range(cfg.max_new_tokens):
            t = int(net(current, use_cache=False, logits_to_keep=1).logits.argmax())
            if t in eos:
                break
            ref.append(t)
            current = torch.cat([current, torch.tensor([[t]])], 1)
        out = []
        current = x
        accepted = corrected = rounds = 0
        while len(out) < cfg.max_new_tokens:
            anchor, prop, _, teacher = block(net, adapters, current, cfg.width, mask_id)
            rounds += 1
            if anchor in eos:
                break
            emitted, done = verify(
                prop,
                teacher.argmax(-1).tolist(),
                eos,
                cfg.max_new_tokens - len(out) - 1,
            )
            matched = sum(a == b for a, b in zip(prop, emitted))
            accepted += matched
            corrected += len(emitted) - matched
            extension = [anchor, *emitted]
            out.extend(extension)
            if done:
                break
            current = torch.cat([current, torch.tensor([extension])], 1)
        if ref != out:
            raise RuntimeError("verified output differs from the frozen greedy target")
        rows.append(
            {
                "token_ids": out,
                "blocks": rounds,
                "accepted_draft_tokens": accepted,
                "target_corrections": corrected,
            }
        )
    return rows


def experiment(cfg):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(cfg.seed)
        return _run(cfg, AutoModelForCausalLM, AutoTokenizer)


def _run(cfg, model_cls, tokenizer_cls):
    path = Path(cfg.model_path)
    tokenizer = tokenizer_cls.from_pretrained(path, local_files_only=True)
    net = (
        model_cls.from_pretrained(
            path, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
    )
    if (
        net.config.model_type != "qwen3"
        or cfg.last_layers > net.config.num_hidden_layers
    ):
        raise ValueError(
            "requires dense Qwen3 and an available number of output projections"
        )
    if any(kind != "full_attention" for kind in net.config.layer_types):
        raise ValueError("SoloSpec requires full attention in every Qwen3 layer")
    mask_id = tokenizer.convert_tokens_to_ids("<|fim_pad|>")
    if mask_id is None or tokenizer.convert_ids_to_tokens(mask_id) != "<|fim_pad|>":
        raise ValueError("missing <|fim_pad|> mask token")
    stop = net.generation_config.eos_token_id
    eos = {stop} if isinstance(stop, int) else set(stop or [])
    adapters = nn.ModuleList()
    for layer in net.model.layers[-cfg.last_layers :]:
        adapter = Residual(layer.self_attn.o_proj, cfg.rank)
        layer.self_attn.o_proj = adapter
        adapters.append(adapter)
    params = {k: p for k, p in adapters.named_parameters() if p.requires_grad}
    if cfg.adapter_path:
        state = torch.load(cfg.adapter_path, weights_only=True, map_location="cpu")
        if state.keys() != params.keys():
            raise ValueError("adapter parameters do not match the recipe")
        with torch.no_grad():
            for k, p in params.items():
                if state[k].shape != p.shape:
                    raise ValueError("adapter shape mismatch")
                p.copy_(state[k])
    train, test = [
        [tokenizer(s, return_tensors="pt").input_ids for s in strings]
        for strings in (cfg.train_prompts, cfg.eval_prompts)
    ]
    if any(x.shape[1] == 0 for x in train + test):
        raise ValueError("prompt has no token IDs")
    before = evaluate(net, adapters, test, cfg, mask_id, eos)
    opt = torch.optim.AdamW(params.values(), lr=0.001)
    losses = []
    for i in range(cfg.steps):
        anchor, prop, q, p = block(
            net, adapters, train[i % len(train)], cfg.width, mask_id
        )
        if anchor in eos:
            raise ValueError("training prompt ends at a target stop token")
        count = next(
            (
                j + 1
                for j, (a, b) in enumerate(zip(prop, p.argmax(-1).tolist()))
                if a != b or b in eos
            ),
            len(prop),
        )
        loss = objective(q[:count], p[:count])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 1, error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
    after = evaluate(net, adapters, test, cfg, mask_id, eos)
    return {
        "before": before,
        "after": after,
        "loss": losses,
        "trainable_parameters": sum(p.numel() for p in params.values()),
    }, {k: p.detach().clone() for k, p in params.items()}
