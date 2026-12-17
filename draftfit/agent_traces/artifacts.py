"""Load a pinned teacher and validate local DSpark exports before use."""

import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

from draftfit.modeling.draft.dspark import DSparkDraftModel

from .recipes import REVISION, TARGET
from .storage import checkpoint_digest, encode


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


def serving_artifact(batch, arm):
    """Resolve an unchanged run to the verified export, never to a fresh draft."""
    if batch is None:
        if arm != "target":
            raise ValueError("Choose a completed batch to use a draft.")
        return {"target": TARGET, "target_revision": REVISION}, None, None
    receipt = json.loads((Path(batch) / "result.json").read_text())
    output = Path(receipt["output"]).resolve(strict=True)
    source = (
        json.loads((output.parent / "result.json").read_text())
        if receipt.get("unchanged")
        else receipt
    )
    if (
        source["fingerprint"] != receipt["fingerprint"]
        or source["checkpoint_sha256"] != receipt["checkpoint_sha256"]
        or output != Path(source["output"]).resolve()
    ):
        raise ValueError("Reused batch does not match its source.")
    training = source["training"]
    if training.get("profile") == "tiny-cpu":
        if Path(training["target"]).resolve() != output / "target":
            raise ValueError("Invalid tiny target location.")
    elif (training["target"], training["target_revision"]) != (TARGET, REVISION):
        raise ValueError("Unsupported trace target or revision.")
    if arm == "target":
        return training, None, None
    name = {"adapted": "checkpoint", "baseline": "baseline"}[arm]
    directory = output / name
    if Path(training[name]).resolve() != directory:
        raise ValueError("Draft location differs from the training export.")
    expected = source.get(name + "_sha256")
    if not expected or checkpoint_digest(directory) != expected:
        raise ValueError(
            f"Missing or mismatched {name} digest. Check the batch or retrain."
        )
    return training, directory, expected
