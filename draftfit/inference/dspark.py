"""Load a pinned teacher and validate local DSpark exports before use."""

import hashlib
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

from draftfit.artifacts import encode
from draftfit.export.to_hf import load_hf_draft
from draftfit.inference.speculative import configure_reference, decode, verifier_mode
from draftfit.modeling.draft.dspark import DSparkDraftModel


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


def load_target(training, device):
    source = training["target"]
    options = dict(local_files_only=True, revision=training["target_revision"])
    if not options["revision"] and not Path(source).is_dir():
        raise ValueError("target must be local or a pinned cached snapshot")
    target = Qwen3ForCausalLM.from_pretrained(source, dtype="auto", **options).to(
        device
    )
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    return target.eval(), tokenizer


def load_draft(path, dtype):
    return load_hf_draft(DSparkDraftModel, Path(path), dtype)


def load_arms(training, device):
    target, tokenizer = load_target(training, device)
    baseline = load_draft(training["baseline"], target.dtype).to(device)
    adapted = load_draft(training["checkpoint"], target.dtype).to(device)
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
    return target, tokenizer, models


def context_limit(target, *drafts):
    """Reserve space for a full proposal even for the last short block."""
    limit = target.config.max_position_embeddings
    if not drafts:
        return limit
    return (
        min(limit, *(d.config.max_position_embeddings for d in drafts))
        - max(d.block_size for d in drafts)
        + 2
    )


class GreedySession:
    """A loaded target and optional draft for bounded single-request decoding."""

    @classmethod
    def load(cls, training, path, device):
        configure_reference(device)
        target, tokenizer = load_target(training, device)
        draft = load_draft(path, target.dtype).to(device) if path else None
        return cls(target, tokenizer, draft)

    def __init__(self, target, tokenizer, draft=None):
        self.target = target
        self.tokenizer = tokenizer
        self.draft = draft
        self.verification = verifier_mode(target.device)
        self.limit = (
            context_limit(target, draft) if draft is not None else context_limit(target)
        )
        eos = self.target.generation_config.eos_token_id
        self.stops = set(eos if isinstance(eos, list) else [eos]) | {
            self.tokenizer.eos_token_id
        }
        self.stops.discard(None)

    def generate(self, ids, budget):
        if not ids or budget < 1 or len(ids) + budget > self.limit:
            raise ValueError("Request exceeds the local context budget.")
        tokens, rounds, seconds = decode(
            self.target, self.draft, ids, budget, stops=self.stops
        )
        return tokens, rounds, seconds, tokens[-1] in self.stops
