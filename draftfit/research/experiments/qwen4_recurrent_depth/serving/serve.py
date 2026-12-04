"""Launch the cold Qwen4 text loop in an installed vLLM or SGLang runtime."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from engine_patches import ENGINES, find_source, patch_source
from native_runtime import ADAPTER_VAR, REPO, REVISION, expanded_config

ROOT = Path(__file__).resolve().parent
ENGINE_VAR = "LOOPED_QWEN4_ENGINE"
CONFIG_SHA256 = "fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f"
INDEX_SHA256 = "2b2c439ee21216b63d9fb49fe214c37f527077f4b40454a34c6e87ced12c0d28"
TOKENIZER_SHA256 = {
    "tiktoken.model": "8dde380a6405e935f5de16a99eb61c824f3f814dd1ed298784c72babb7a03cdd",
    "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
    "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    "processing_qwen4.py": "8dc71255f89c3011b1b5ff58fc273b924c758a7cc08b80655a319d41b582bef8",
    "qwen4_detector.py": "c2d6667ed07497bda43030ad7e5b971d5248dd36a1e95f85fa2d80c8f42c3e05",
    "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
    "processor_config.json": "7d9a7834fe6f1b1510142f99002d51cef1654761976925642f08997b4dc276af",
    "preprocessor_config.json": "87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b",
    "video_preprocessor_config.json": "c84e9c5e79d3d05b7cdd19362a03d9b41cc1cc1af4c41b7ddabe399c1628a85a",
    "generation_config.json": "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
}


def stage_checkpoint(base, destination, passes):
    """Share the downloaded shard files between both engines and the stock arm."""
    config = (base / "config.json").read_bytes()
    index = (base / "model.safetensors.index.json").read_bytes()
    if (
        hashlib.sha256(config).hexdigest() != CONFIG_SHA256
        or hashlib.sha256(index).hexdigest() != INDEX_SHA256
    ):
        raise ValueError("Expected the pinned official Qwen4 FP8 checkpoint")
    shards = set(json.loads(index)["weight_map"].values())
    if not all((base / name).is_file() for name in shards):
        raise ValueError("The base snapshot is missing checkpoint shards")
    # The Qwen4 reference tokenizer is custom code. Copy only the pinned files
    # and verify the exact bytes before allowing the native tokenizer to import them.
    for name, digest in TOKENIZER_SHA256.items():
        data = (base / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Expected the pinned Qwen4 tokenizer asset: {name}")
        (destination / name).write_bytes(data)
    for name in shards | {"model.safetensors.index.json"}:
        (destination / name).symlink_to((base / name).resolve(strict=True))
    new_config = (
        expanded_config(json.loads(config)) if passes == 2 else json.loads(config)
    )
    (destination / "config.json").write_text(json.dumps(new_config))


def server_command(
    engine,
    model,
    served_name,
    host,
    port,
    context,
    fraction,
    *,
    engram_storage=None,
    kv_cache_mib=None,
):
    if engine == "vllm":
        engram = json.dumps({f"{engram_storage or 'cpu'}_offload": True})
        command = [
            sys.executable,
            "-m",
            "vllm.entrypoints.cli.main",
            "serve",
            str(model),
            "--served-model-name",
            served_name,
            "--host",
            host,
            "--port",
            str(port),
            "--max-model-len",
            str(context),
            "--max-num-seqs",
            "2",
            "--tensor-parallel-size",
            "1",
            "--pipeline-parallel-size",
            "1",
            "--gpu-memory-utilization",
            str(fraction),
            "--kv-cache-dtype",
            "fp8",
            "--trust-remote-code",
            "--language-model-only",
            "--engram-config",
            engram,
            "--enforce-eager",
            "--no-enable-prefix-caching",
        ]
        if kv_cache_mib is not None:
            command.extend(("--kv-cache-memory-bytes", str(kv_cache_mib * 1024**2)))
        return command
    return [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(model),
        "--served-model-name",
        served_name,
        "--host",
        host,
        "--port",
        str(port),
        "--context-length",
        str(context),
        "--max-running-requests",
        "2",
        "--tp-size",
        "1",
        "--pp-size",
        "1",
        "--mem-fraction-static",
        str(fraction),
        "--language-model-only",
        "--trust-remote-code",
        "--ple-offload-embedding",
        "--disable-radix-cache",
        "--disable-decode-cuda-graph",
        "--disable-piecewise-cuda-graph",
    ]


def worker_env(engine, adapter, passes):
    env = dict(os.environ)
    env.pop(ENGINE_VAR, None)
    env.pop(ADAPTER_VAR, None)
    if passes == 2:
        env[ENGINE_VAR] = engine
        env[ADAPTER_VAR] = str(adapter.resolve(strict=True))
        paths = [str(ROOT / "worker_hook"), str(ROOT)]
        if inherited := env.get("PYTHONPATH"):
            paths.append(inherited)
        env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=ENGINES)
    parser.add_argument("--adapter", type=Path, default=ROOT / "adapter.safetensors")
    parser.add_argument(
        "--base-dir",
        type=Path,
        help="Existing snapshot of the exact official FP8 revision",
    )
    parser.add_argument("--passes", type=int, choices=(1, 2), default=2)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.88)
    parser.add_argument(
        "--engram-storage", choices=("cpu", "disk"), help="vLLM Engram table location"
    )
    parser.add_argument(
        "--kv-cache-mib", type=int, help="Explicit vLLM KV cache memory in MiB"
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Check the installed source and overlay without loading weights",
    )
    args = parser.parse_args(argv)
    if (
        args.context < 32
        or not 0 < args.gpu_memory_fraction < 1
        or not 1 <= args.port <= 65535
    ):
        parser.error("Invalid context, GPU memory fraction, or port")
    if args.engine != "vllm" and (
        args.engram_storage is not None or args.kv_cache_mib is not None
    ):
        parser.error("Engram storage and explicit KV cache memory apply only to vLLM")
    if args.kv_cache_mib is not None and args.kv_cache_mib < 1:
        parser.error("KV cache memory must be positive")
    native_file = find_source(ENGINES[args.engine][0])
    compile(
        patch_source(args.engine, Path(native_file).read_bytes()), native_file, "exec"
    )
    if args.passes == 2:
        from cold_reference import load_cold_gate

        load_cold_gate(args.adapter)
    if args.preflight:
        print(
            f"{args.engine} native source and T={args.passes} release inputs passed preflight"
        )
        return 0

    import torch
    from huggingface_hub import snapshot_download

    if not torch.cuda.is_available() or torch.version.hip is not None:
        raise RuntimeError("This version needs a supported NVIDIA CUDA runtime")
    base = args.base_dir or Path(
        snapshot_download(REPO, revision=REVISION, token=False)
    )
    env = worker_env(args.engine, args.adapter, args.passes)
    served_name = f"Looped-Qwen4-35B-A3B-FP8-T{args.passes}"
    with tempfile.TemporaryDirectory(prefix="qwen4-fp8-") as tmp:
        stage = Path(tmp)
        stage_checkpoint(base, stage, args.passes)
        command = server_command(
            args.engine,
            stage,
            served_name,
            args.host,
            args.port,
            args.context,
            args.gpu_memory_fraction,
            engram_storage=args.engram_storage,
            kv_cache_mib=args.kv_cache_mib,
        )
        # An explicit bootstrap guards the frontend; sitecustomize also loads
        # the same hook in engine worker interpreters started by multiprocessing.
        if args.passes == 2:
            prefix = (
                "import runpy, sys; from engine_patches import install; "
                f"install({args.engine!r}); module = sys.argv.pop(1); "
                "runpy.run_module(module, run_name='__main__', alter_sys=True)"
            )
            command[1:2] = ["-c", prefix]
        return subprocess.call(command, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
