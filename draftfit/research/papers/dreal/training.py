"""CPU on-policy training with one pending, replayable draft batch per checkpoint."""

import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .method import dreal_loss, sample_proposals


def file_digest(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def _identity(model):
    digest = hashlib.sha256(model.config.to_json_string(use_diff=False).encode())
    for key, value in model.state_dict().items():
        digest.update(str((key, value.dtype, tuple(value.shape))).encode())
        digest.update(value.contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def _load(path):
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.float32,
            attn_implementation="eager",
            trust_remote_code=False,
        )
        .cpu()
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    vocab = tokenizer.get_vocab()
    if len(vocab) != model.config.vocab_size or set(vocab.values()) != set(
        range(model.config.vocab_size)
    ):
        raise ValueError("D-REAL needs a dense vocabulary covering every model logit")
    return model, vocab, tokenizer.eos_token_id


def _resume(directory, contract):
    root = Path(directory)
    report = json.loads((root / "result.json").read_text())
    with (root / "training.pt").open("rb") as stream:
        if file_digest(stream) != report.get("checkpoint_sha256"):
            raise ValueError("D-REAL checkpoint digest mismatch")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    if state["contract"] != contract or state["step"] != report["step"]:
        raise ValueError("D-REAL checkpoint model, context or schedule mismatch")
    return state


def train(config):
    """Train to an absolute endpoint. Each update uses every anchor once."""
    target, vocab, eos = _load(config.target_path)
    target.requires_grad_(False)
    draft, draft_vocab, draft_eos = _load(config.draft_path)
    if vocab != draft_vocab or eos != draft_eos:
        raise ValueError("target and draft must share token IDs and EOS")
    if any(max(row) >= len(vocab) for row in config.anchors):
        raise ValueError("anchor token outside model vocabulary")
    anchors = [torch.tensor([row], dtype=torch.long) for row in config.anchors]
    contract = {
        "version": 1,
        "recipe": config.model_dump(exclude={"steps", "output_dir", "resume_from"}),
        "target": _identity(target),
        "initial_draft": _identity(draft),
        "vocabulary": hashlib.sha256(
            json.dumps(vocab, sort_keys=True).encode()
        ).hexdigest(),
        "eos": eos,
    }
    optimizer = torch.optim.AdamW(
        draft.parameters(), lr=config.learning_rate, foreach=False
    )
    start = 0
    batch = None
    if config.resume_from:
        state = _resume(config.resume_from, contract)
        start = state["step"]
        if start >= config.steps:
            raise ValueError("steps must exceed the saved D-REAL step")
        draft.load_state_dict(state["draft"])
        optimizer.load_state_dict(state["optimizer"])
        batch = state["pending"]
        del state

    def score(ids):
        return draft(ids, use_cache=False).logits

    def sample(step):
        rng = torch.Generator().manual_seed(config.seed + step)
        return [
            sample_proposals(
                score, x, horizon=config.horizon, generator=rng, eos_token_id=eos
            )
            for x in anchors
        ]

    if config.resume_from:
        if (
            not isinstance(batch, list)
            or len(batch) != len(anchors)
            or any(
                set(saved) != set(fresh)
                or any(
                    saved[k].dtype != v.dtype or not torch.equal(saved[k], v)
                    for k, v in fresh.items()
                )
                for saved, fresh in zip(batch, sample(start))
            )
        ):
            raise ValueError("pending proposals do not match the restored draft")
    else:
        batch = sample(start)
    trace = []
    for step in range(start + 1, config.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for anchor, path in zip(anchors, batch, strict=True):
            ids = torch.cat((anchor, path["proposal_ids"][:, :-1]), 1)
            with torch.no_grad():
                teacher = target(ids, use_cache=False).logits[:, -config.horizon :]
            loss = dreal_loss(score(ids)[:, -config.horizon :], teacher, **path) / len(
                anchors
            )
            if not torch.isfinite(loss):
                raise ValueError("nonfinite D-REAL loss")
            loss.backward()
            total += loss.item()
        norm = torch.nn.utils.clip_grad_norm_(
            draft.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        trace.append({"step": step, "loss": total, "gradient_norm": norm.item()})
        batch = sample(step)
    checkpoint = dict(
        contract=contract,
        step=config.steps,
        draft=draft.state_dict(),
        optimizer=optimizer.state_dict(),
        pending=batch,
    )
    return {"step": config.steps, "start": start, "updates": trace}, checkpoint
