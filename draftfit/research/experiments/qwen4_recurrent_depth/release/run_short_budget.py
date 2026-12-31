# SPDX-License-Identifier: MIT
"""Run the released Qwen4 short-budget profiles on Apple silicon."""

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
from huggingface_hub import constants, hf_hub_download
from load import REPO, REV, load_cached, load_directory
from loop import Loop
from run import ADAPTER as COLD_ADAPTER
from run import read_adapter as read_cold_adapter
from titus_mlx_sidecar import MlxLoopedQwen4Adapter

TITUS_REPO = "sliderforthewin/Looped-Qwen4-35B-A3B"
TITUS_REV = "7b08957d6bf36562a825e3c248285c37f6c361b6"
TITUS_SHA = {
    2: "28aa4d1c8d8d84ed565f085655266cd8eec67f3443075084d631f21185e227ee",
    3: "524a79685d138a227196895d7d5aa833886bf2ea7042409305940ad2115f220a",
}
SPAN = (12, 28)
PROFILES = {"math": (640, 128, "\n\\boxed{"), "code": (1280, 384, "\n```python\n")}
POLICIES = ("reserve", "titus-t3", "titus-t3-cd", "titus-t2", "cold-t2")


def load_adapter(passes):
    def download(name):
        return Path(
            hf_hub_download(
                TITUS_REPO,
                f"mlx/default_t{passes}/{name}",
                revision=TITUS_REV,
                token=False,
            )
        )

    path = download("loop_adapter_mlx.safetensors")
    meta = json.loads(download("loop_adapter_mlx.json").read_text())
    expected_sha = TITUS_SHA[passes]
    with path.open("rb") as handle:
        if (
            hashlib.file_digest(handle, "sha256").hexdigest() != expected_sha
            or meta["sha256"] != expected_sha
        ):
            raise ValueError(f"Unexpected Titus T={passes} sidecar digest")
    return MlxLoopedQwen4Adapter(mx.load(str(path)), meta, backend="mlx")


class TitusLoop:
    def __init__(self, base, adapter, passes):
        self.loop = Loop(base, *SPAN)
        self.adapter = adapter
        self.passes = passes
        self.n_layers = len(base.layers)
        if (
            (
                self.n_layers,
                adapter.num_passes,
                adapter.core_start,
                adapter.core_end,
                adapter.hc_count,
                adapter.hidden_size,
                adapter.mixer_layers,
                adapter.mixer_source,
                adapter.s_hat_mode,
                adapter.delta_rms_match,
                adapter.loop_cd_omega,
            )
            != (
                40,
                passes,
                *SPAN,
                4,
                2048,
                {15, 19, 23, 27},
                "core_exit",
                "rms_match",
                True,
                0.0,
            )
            or adapter.meta["coda_lora_layers"]
            or any(k.endswith(".b_eff_t") for k in adapter.weights)
        ):
            raise ValueError(
                f"Unexpected base or Titus T={passes} sidecar configuration"
            )

    def make_cache(self):
        base = self.loop.base
        start, end = SPAN
        cache = base.make_cache()
        for _ in range(self.passes - 1):
            cache.extend(base.make_cache()[start:end])
        return cache

    def __call__(self, ids, cache, *, cd=False):
        start, end = SPAN
        loop, adapter = self.loop, self.adapter
        offsets = [
            self.n_layers - start + i * (end - start) for i in range(self.passes - 1)
        ]
        masks = [
            loop._masks(
                ids, cache, loop._extra_attention + offset, loop._extra_linear + offset
            )
            for offset in offsets
        ]
        anchor, _, first, ordinary = loop.first_pass(ids, cache)
        h = first
        for p, (offset, mask) in enumerate(zip(offsets, masks, strict=True), 1):
            prev = h
            h = adapter.apply_workspace_entry(p, anchor, prev)
            for i in range(start, end):
                h = adapter.apply_mixer(p, i, h, prev)
                h = loop._layer(i, h, ids, mask, cache[i + offset])
        if cd:
            h = adapter.apply_loop_cd(h, first, omega=0.15)
        for i in range(end, self.n_layers):
            h = loop._layer(i, h, ids, ordinary, cache[i])
        return loop.head(loop.base.model.hyper_connection_mixer(h)[:, -1:])


class ColdT2:
    def __init__(self, base):
        self.loop = Loop(base, *SPAN)
        self.loop.restore(read_cold_adapter(COLD_ADAPTER))

    def make_cache(self):
        return self.loop.make_cache(2)

    def __call__(self, ids, cache, *, cd=False):
        return self.loop(ids, 2, cache)


def make_loop(base, policy):
    mx.random.seed(381)
    if policy == "cold-t2":
        return ColdT2(base)
    passes = 2 if policy == "titus-t2" else 3
    return TitusLoop(base, load_adapter(passes), passes)


def render(tokenizer, prompt):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="low",
        enable_thinking=True,
    )
    return tokenizer.encode(prompt, add_special_tokens=False)


def generate(loop, tokenizer, prompt, *, profile, policy):
    if policy not in POLICIES:
        raise ValueError(f"Unknown decode policy: {policy}")
    cap, reserve, answer_prefix = PROFILES[profile]
    (end_think,) = tokenizer.encode("</think>", add_special_tokens=False)
    eos = set(tokenizer.eos_token_ids)
    forced_ids = [end_think, *tokenizer.encode(answer_prefix, add_special_tokens=False)]
    if (
        end_think in eos
        or len(forced_ids) >= reserve
        or any(t in eos for t in forced_ids)
    ):
        raise ValueError("Unexpected Qwen4 answer prefix tokenization")
    cache = loop.make_cache()
    ids = mx.array([render(tokenizer, prompt)], mx.int32)
    tokens, think_end, forced, stop = [], None, None, None
    for pos in range(cap):
        logits = loop(ids, cache, cd=policy == "titus-t3-cd")
        if policy == "reserve" and pos == cap - reserve and think_end is None:
            forced = pos
        if forced is not None and pos - forced < len(forced_ids):
            mx.eval(logits)
            token = forced_ids[pos - forced]
        else:
            token = logits.argmax().item()
        if token in eos:
            stop = token
            break
        if token == end_think and think_end is None:
            think_end = pos
        tokens.append(token)
        ids = mx.array([[token]], mx.int32)
    return dict(
        text=tokenizer.decode(tokens),
        tokens=tokens,
        eos=stop,
        capped=stop is None,
        think_end=think_end,
        forced=forced,
    )


def load_runtime(bundle=None, *, policy="reserve"):
    mx.set_cache_limit(512 * 1024**2)
    if bundle is None:
        base, tokenizer = load_cached(
            REPO, REV, local_files_only=constants.HF_HUB_OFFLINE
        )
    else:
        spec = json.loads((bundle / "bundle.json").read_text())
        if (spec["bits"], spec["repo"], spec["revision"]) != (4, REPO, REV):
            raise ValueError(
                "The short-budget profiles require the released 4-bit bundle"
            )
        directory = bundle / "base"
        if (
            json.loads((directory / "config.json").read_text())["quantization"]["bits"]
            != 4
        ):
            raise ValueError("Bundled base precision does not match bundle.json")
        base, tokenizer = load_directory(directory)
    return make_loop(base, policy), tokenizer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--profile", choices=tuple(PROFILES), required=True)
    parser.add_argument("--policy", choices=POLICIES, default="reserve")
    parser.add_argument(
        "--bundle", type=Path, metavar="DIR", help="Reuse the standalone MLX-4bit base"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the answer, token IDs, and stop state as JSON",
    )
    args = parser.parse_args(argv)
    loop, tokenizer = load_runtime(args.bundle, policy=args.policy)
    result = generate(
        loop, tokenizer, args.prompt, profile=args.profile, policy=args.policy
    )
    print(json.dumps(result, ensure_ascii=False) if args.json else result["text"])


if __name__ == "__main__":
    main()
