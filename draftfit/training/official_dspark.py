"""Identify genuine Taichu exports and verify published target-tensor copies."""

from __future__ import annotations

import json
import os


def is_taichu_config(payload: dict) -> bool:
    """A nested Qwen config alone does not identify the Taichu release."""
    if payload.get("official_dspark_format") == "taichu_speculators":
        return True
    transformer = payload.get("transformer_layer_config") or {}
    return (
        payload.get("architectures") == ["DSparkDraftModel"]
        and payload.get("aux_hidden_state_layer_ids") == [1, 8, 15, 22, 29]
        and transformer.get("hidden_size") == 4096
        and transformer.get("vocab_size") == 248320
        and transformer.get("num_hidden_layers") == 5
        and transformer.get("head_dim") == 256
    )


def is_official_taichu_source(source: str) -> bool:
    if source.startswith("TaichuAI/ZDTaichu5.0-9B-DSpark"):
        return True
    source = os.path.expanduser(source.removeprefix("file://"))
    config_path = (
        os.path.join(source, "config.json") if os.path.isdir(source) else source
    )
    if not os.path.isfile(config_path):
        return False
    with open(config_path, encoding="utf-8") as stream:
        payload = json.load(stream)
    # A native re-save contains only draft tensors. It is not the original
    # nested export carrying the mandatory target copies.
    return "transformer_layer_config" in payload and is_taichu_config(payload)


def verify_target_copies(
    source: str,
    target_parts,
    *,
    cache_dir=None,
    require_both: bool = False,
    expected_keys=(),
) -> None:
    """Check every saved target copy exactly, without lossy dtype conversion.

    Generic exports may omit either copy. Genuine Taichu exports require both.
    Safetensors slices avoid another full embedding/head allocation.
    """
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    source = os.path.expanduser(source.removeprefix("file://"))
    from huggingface_hub.errors import EntryNotFoundError

    local = os.path.isdir(source)

    def resolve(name):
        if local:
            return os.path.join(source, name)
        return hf_hub_download(source, name, cache_dir=cache_dir)

    # A standard index maps names to shards; only open shards containing target copies.
    if local:
        index = os.path.join(source, "model.safetensors.index.json")
    else:
        try:
            index = resolve("model.safetensors.index.json")
        except EntryNotFoundError:
            index = None
    weight_map = None
    if index and os.path.isfile(index):
        with open(index, encoding="utf-8") as stream:
            weight_map = json.load(stream)["weight_map"]
        if not isinstance(weight_map, dict):
            raise ValueError("invalid safetensors weight map")
    label = "official Taichu" if require_both else "published draft"
    for key, target in (
        ("embed_tokens.weight", target_parts.embed_tokens.weight),
        ("lm_head.weight", target_parts.lm_head.weight),
    ):
        required = require_both or key in expected_keys
        filename = (
            weight_map.get(key) if weight_map is not None else "model.safetensors"
        )
        if filename is None and not required:
            continue
        if filename is None:
            raise ValueError(f"{label} draft is missing {key}")
        if (
            not isinstance(filename, str)
            or os.path.basename(filename) != filename
            or not filename.endswith(".safetensors")
        ):
            raise ValueError("invalid safetensors shard filename")
        with safe_open(resolve(filename), framework="pt", device="cpu") as checkpoint:
            if key not in checkpoint.keys():
                if required or weight_map is not None:
                    raise ValueError(f"{label} draft is missing {key}")
                continue
            source_tensor = checkpoint.get_slice(key)
            if tuple(source_tensor.get_shape()) != tuple(target.shape):
                raise ValueError(f"{label} {key} shape differs from target")
            for start in range(0, target.shape[0], 512):
                end = min(start + 512, target.shape[0])
                actual = source_tensor[start:end]
                expected = target[start:end].detach().cpu()
                dtype = torch.promote_types(actual.dtype, expected.dtype)
                if not torch.equal(actual.to(dtype), expected.to(dtype)):
                    raise ValueError(
                        f"{label} {key} differs from target at rows {start}:{end}"
                    )


def verify_taichu_target_copies(source: str, target_parts, *, cache_dir=None) -> None:
    """Keep the genuine Taichu release's mandatory embedding/head checks."""
    verify_target_copies(source, target_parts, cache_dir=cache_dir, require_both=True)
