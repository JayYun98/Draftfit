"""Load a pinned MLX Qwen4 text checkpoint from cache or temporary shards."""

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import requests
from huggingface_hub import constants, snapshot_download
from mlx_lm.utils import _get_classes, infer_quant_config, load_tokenizer

REPO = "mlx-community/Qwen4-35B-A3B-4bit-text"
REV = "a273992c21ffb7ce7fdfd67c360a6497d5bb364f"
FILES = (
    "config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "chat_template.jinja",
)


def _fetch(name, path, size, sha256, repo, revision):
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    started = time.monotonic()
    for attempt in range(2):
        try:
            digest, count = hashlib.sha256(), 0
            with requests.get(url, stream=True, timeout=(15, 40)) as response:
                response.raise_for_status()
                with path.open("wb") as output:
                    for block in response.iter_content(4 * 1024**2):
                        output.write(block)
                        digest.update(block)
                        count += len(block)
            if count != size or (sha256 and digest.hexdigest() != sha256):
                raise ValueError(f"Size or digest mismatch for {name}")
            print(
                f"Loaded source file {name}: {count / 1e9:.3f} GB in {time.monotonic() - started:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            return path
        except (requests.RequestException, ValueError):
            path.unlink(missing_ok=True)
            if attempt:
                raise


def _read_shard(path, index):
    params = mx.load(str(path))
    if params.keys() != {key for key, shard in index.items() if shard == path.name}:
        raise ValueError(f"Unexpected tensors in {path.name}")
    mx.eval(params)
    return params


def _index(directory):
    return json.loads((directory / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]


def load_directory(directory):
    directory = Path(directory)
    index = _index(directory)
    weights = {}
    for shard in sorted(set(index.values())):
        weights.update(_read_shard(directory / shard, index))
    return assemble(directory, weights)


def load_cached(repo, revision, *, local_files_only=None):
    if local_files_only is None:
        local_files_only = constants.HF_HUB_OFFLINE
    return load_directory(
        snapshot_download(
            repo,
            revision=revision,
            token=False,
            allow_patterns=[*FILES, "*.safetensors"],
            local_files_only=local_files_only,
        )
    )


def load(directory, *, repo=REPO, revision=REV):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    response = requests.get(
        f"https://huggingface.co/api/models/{repo}/revision/{revision}",
        params={"blobs": "true"},
        timeout=20,
    )
    response.raise_for_status()
    manifest = response.json()
    if manifest["sha"] != revision:
        raise ValueError("Unexpected checkpoint revision")
    siblings = {entry["rfilename"]: entry for entry in manifest["siblings"]}
    for name in FILES:
        path, meta = directory / name, siblings[name]
        if not path.is_file() or path.stat().st_size != meta["size"]:
            _fetch(
                name,
                path,
                meta["size"],
                meta.get("lfs", {}).get("sha256"),
                repo,
                revision,
            )

    index = _index(directory)
    shards = sorted(set(index.values()))
    weights = {}
    # Leave room for other local work and for the OS. Never evict an existing cache.
    prefetch = 2 if shutil.disk_usage(directory).free > (13 * 1024**3) else 1
    if shutil.disk_usage(directory).free < 7 * 1024**3:
        raise OSError("Need at least 7 GiB free to stage one checkpoint shard")
    with tempfile.TemporaryDirectory(prefix="shards-", dir=directory) as tmp:
        with ThreadPoolExecutor(max_workers=prefetch) as pool:

            def submit(name):
                meta = siblings[name]
                return pool.submit(
                    _fetch,
                    name,
                    Path(tmp) / name,
                    meta["size"],
                    meta["lfs"]["sha256"],
                    repo,
                    revision,
                )

            pending = {name: submit(name) for name in shards[:prefetch]}
            for i, name in enumerate(shards):
                path = pending.pop(name).result()
                params = _read_shard(path, index)
                path.unlink()
                weights.update(params)
                print(
                    f"Resident weights: {mx.get_active_memory() / 1e9:.2f} GB",
                    file=sys.stderr,
                    flush=True,
                )
                if i + prefetch < len(shards):
                    nxt = shards[i + prefetch]
                    pending[nxt] = submit(nxt)

    return assemble(directory, weights)


def assemble(directory, weights):
    config = json.loads((directory / "config.json").read_text())
    model_class, args_class = _get_classes(config)
    model = model_class(args_class.from_dict(config))
    weights = model.sanitize(weights)
    quant = config["quantization"]
    nn.quantize(
        model,
        group_size=quant["group_size"],
        bits=quant["bits"],
        mode=quant["mode"],
        class_predicate=lambda name, module: (
            infer_quant_config(name, module, weights)
            if hasattr(module, "to_quantized") and f"{name}.scales" in weights
            else False
        ),
    )
    model.load_weights(list(weights.items()), strict=True)
    model.freeze()
    model.eval()
    mx.eval(model.parameters())
    eos = json.loads((directory / "generation_config.json").read_text())["eos_token_id"]
    tokenizer = load_tokenizer(
        directory, {"trust_remote_code": False}, eos_token_ids=eos
    )
    return model, tokenizer


if __name__ == "__main__":
    mx.set_cache_limit(512 * 1024**2)
    model, tokenizer = load(os.environ["QWEN4_CHECKPOINT_DIR"])
    print("Qwen4 weights and tokenizer ready", flush=True)
