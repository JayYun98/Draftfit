"""Generate text with the released, untrained Qwen4 loop on Apple silicon."""

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
from load import REPO, REV, load, load_cached, load_directory
from loop import Loop

BASES = {
    3: (
        "mlx-community/Qwen4-35B-A3B-3bit-text",
        "4516e87f30a760cf71d80a71b3f36fbdd866242a",
    ),
    4: (REPO, REV),
    6: (
        "mlx-community/Qwen4-35B-A3B-6bit-text",
        "fecea25b27ab18ee40217e20f1e5277ec10cf472",
    ),
}
ADAPTER = Path(__file__).with_name("adapter.safetensors")
SHA256 = "81d4efc1ccb19b3ae0a81e90e5505fb15d9c0daec1ee3c028dd3942cf7354b42"
SPAN = (12, 28)


def bundled_base(directory):
    manifest = directory / "bundle.json"
    if not manifest.exists():
        return None
    spec = json.loads(manifest.read_text())
    bits = spec["bits"]
    if BASES.get(bits) != (spec["repo"], spec["revision"]):
        raise ValueError("Bundle does not identify a pinned MLX base")
    return bits


def read_adapter(path):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != SHA256:
            raise ValueError("Release adapter SHA-256 mismatch")
    state, meta = mx.load(str(path), return_metadata=True)
    expected = {
        "phase": "cold",
        "repo": REPO,
        "revision": REV,
        "span": f"{SPAN[0]}:{SPAN[1]}",
    }
    if meta != expected:
        raise ValueError("Release adapter metadata mismatch")
    return state


def generate(loop, tokenizer, prompt, *, passes, max_tokens, effort):
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=effort,
        enable_thinking=effort != "off",
    )
    prefix = tokenizer.encode(rendered, add_special_tokens=False)
    cache = loop.make_cache(passes)
    x = mx.array([prefix], mx.int32)
    tokens = []
    for _ in range(max_tokens):
        token = loop(x, passes, cache).argmax().item()
        if token in tokenizer.eos_token_ids:
            break
        tokens.append(token)
        x = mx.array([[token]], mx.int32)
    return tokenizer.decode(tokens)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument(
        "--quant",
        type=int,
        choices=tuple(BASES),
        help="Base precision (default: 4 or bundled)",
    )
    parser.add_argument("--passes", type=int, choices=(1, 2), default=2)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument(
        "--reasoning-effort", choices=("off", "low", "high", "xhigh"), default="low"
    )
    parser.add_argument(
        "--low-disk",
        type=Path,
        metavar="DIR",
        help="Use temporary shard downloads under DIR",
    )
    args = parser.parse_args(argv)
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    bits = bundled_base(ADAPTER.parent)
    if bits is not None and (
        args.quant not in (None, bits) or args.low_disk is not None
    ):
        parser.error(f"This bundle runs at {bits} bits from its local base/ directory")
    state = read_adapter(ADAPTER)
    mx.set_cache_limit(512 * 1024**2)
    if bits is not None:
        directory = ADAPTER.parent / "base"
        cfg = json.loads((directory / "config.json").read_text())
        if cfg["quantization"]["bits"] != bits:
            raise ValueError("Bundled base precision does not match bundle.json")
        base, tokenizer = load_directory(directory)
    else:
        repo, revision = BASES[args.quant or 4]
        if args.low_disk is None:
            base, tokenizer = load_cached(repo, revision)
        else:
            base, tokenizer = load(
                args.low_disk / revision, repo=repo, revision=revision
            )
    loop = Loop(base, *SPAN)
    loop.restore(state)
    print(
        generate(
            loop,
            tokenizer,
            args.prompt,
            passes=args.passes,
            max_tokens=args.max_tokens,
            effort=args.reasoning_effort,
        )
    )


if __name__ == "__main__":
    main()
