"""Load a pinned teacher and validate local DSpark exports before use."""

import hashlib
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

from draftfit.modeling.draft.dspark import DSparkDraftModel

from .storage import encode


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
    model, status = DSparkDraftModel.from_pretrained(
        Path(path),
        local_files_only=True,
        dtype=dtype,
        output_loading_info=True,
    )
    if any(
        status.get(k)
        for k in (
            "missing_keys",
            "unexpected_keys",
            "mismatched_keys",
            "error_msgs",
        )
    ):
        raise ValueError("incomplete draft artifact")
    return model.eval()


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
