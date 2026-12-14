"""Run the fixed two-stage training and paired text evaluation on Apple Silicon."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from data import freeze, save_json
from load import REPO, REV
from loop import Loop
from mlx.utils import tree_flatten, tree_map

ARMS = {"stock": 1, "cold": 2, "scaffold": 2, "merge": 2}
CAP = {"think": 384, "direct": 256}
SEED = 381


def freeze_cohort(out, path, tokenizer):
    cohort = freeze(path, tokenizer)
    path = out / "cohort.json"
    digest = hashlib.sha256(json.dumps(cohort, sort_keys=True).encode()).hexdigest()
    if (
        path.exists()
        and hashlib.sha256(
            json.dumps(json.loads(path.read_text()), sort_keys=True).encode()
        ).hexdigest()
        != digest
    ):
        raise ValueError("Existing cohort differs")
    save_json(path, cohort)
    print(f"Cohort digest: {digest}", flush=True)
    return cohort


def check_runtime(loop, prompts, *, enforce_tolerance=True):
    loop.phase("eval")
    metrics = []
    n = len(loop.base.layers)
    for prefix in prompts:
        ids = mx.array([prefix], mx.int32)
        native_cache = loop.base.make_cache()
        wrapped_cache = loop.make_cache(1)
        mx.eval(
            loop.base(ids[:, :-1], native_cache), loop(ids[:, :-1], 1, wrapped_cache)
        )
        stock = loop.base(ids[:, -1:], native_cache)
        if not mx.array_equal(stock, loop(ids[:, -1:], 1, wrapped_cache)).item():
            raise AssertionError("One-pass readout changed native logits")
        for passes in (1, 2):
            cache = loop.make_cache(passes)
            if passes == 2 and any(
                cache[i] is cache[n + j] for j, i in enumerate(loop.mid)
            ):
                raise AssertionError("Reused a cache across passes")
            reference = loop(ids, passes)
            first = loop(ids[:, :-1], passes, cache)
            mx.eval(first, [c.state for c in cache])
            actual = loop(ids[:, -1:], passes, cache)
            mae = float(
                mx.mean(
                    mx.abs(actual.astype(mx.float32) - reference.astype(mx.float32))
                ).item()
            )
            same = int(mx.argmax(actual).item()) == int(mx.argmax(reference).item())
            expanded = list(range(n)) + (loop.mid if passes == 2 else [])
            for i, physical in enumerate(expanded):
                if loop.base.layers[physical].layer_type == "full_attention":
                    if cache[i][0].offset != len(prefix):
                        raise AssertionError("Attention cache was advanced incorrectly")
                elif cache[i][1] is None:
                    raise AssertionError("Missing independent recurrent state")
            metrics.append(
                dict(
                    passes=passes,
                    prefix_tokens=len(prefix),
                    max_error=float(mx.max(mx.abs(actual - reference)).item()),
                    mae=mae,
                    same_greedy=same,
                )
            )
            if not math.isfinite(mae) or (
                enforce_tolerance and (not same or mae > 0.35)
            ):
                raise AssertionError(
                    f"Cached and full-prefix results diverge: {metrics[-1]}"
                )
    print(f"Runtime parity: {metrics}", flush=True)
    return metrics


def _arrays(row):
    seq = row["seq"]
    indexes = list(range(len(row["prefix"]) - 1, len(seq) - 1))
    # Bound the vocabulary projection. Include the end token and sample uniformly.
    if len(indexes) > 64:
        indexes = [indexes[i * (len(indexes) - 1) // 63] for i in range(64)]
    return (
        mx.array([seq[:-1]], mx.int32),
        mx.array(indexes, mx.int32),
        mx.array([seq[i + 1] for i in indexes], mx.int32),
    )


def _logits(loop, ids, pos, passes=2, prepared=None, training=False):
    hidden = loop.hidden(ids, passes, prepared=prepared, training=training)
    return loop.head(hidden[0, pos]).astype(mx.float32)


def _hazard(logits, stops):
    return mx.clip(
        mx.exp(mx.logsumexp(logits[:, stops], axis=-1) - mx.logsumexp(logits, axis=-1)),
        1e-6,
        1 - 1e-6,
    )


def _target(logits, stops):
    k = min(128, logits.shape[-1])
    idx = mx.argpartition(-logits, kth=k - 1, axis=-1)[:, :k]
    p = nn.log_softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
    out = (idx, p, _hazard(logits, stops))
    mx.eval(out)
    return out


def _divergence(logits, target, stops):
    idx, ref, p = target
    student = nn.log_softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
    kl = mx.mean(mx.sum(mx.exp(ref) * (ref - student), axis=-1))
    q = _hazard(logits, stops)
    stop = mx.mean(
        p * (mx.log(p) - mx.log(q)) + (1 - p) * (mx.log1p(-p) - mx.log1p(-q))
    )
    return kl, stop


def _capture_teacher(loop, rows, passes, stops):
    loop.phase("eval")
    result = {}
    for row in rows:
        ids, pos, _ = _arrays(row)
        result[row["id"]] = _target(_logits(loop, ids, pos, passes), stops)
    return result


def _snapshot(loop, path, phase):
    state = loop.adapter()
    mx.eval(state)
    mx.save_safetensors(
        str(path),
        state,
        {
            "phase": phase,
            "repo": REPO,
            "revision": REV,
            "span": f"{loop.start}:{loop.end}",
        },
    )
    return state


def _restore(loop, out, phase):
    state, meta = mx.load(str(out / f"{phase}.safetensors"), return_metadata=True)
    expected = {
        "phase": phase,
        "repo": REPO,
        "revision": REV,
        "span": f"{loop.start}:{loop.end}",
    }
    if meta != expected:
        raise ValueError(f"Checkpoint metadata mismatch: {phase}")
    loop.restore(state)


def _changed(a, b):
    return [k for k in a if not mx.array_equal(a[k], b[k]).item()]


def _training(
    loop, out, phase, examples, stops, direct_teacher=None, think_teacher=None, lr=3e-4
):
    loop.phase(phase)
    opt = optim.AdamW(learning_rate=lr, weight_decay=0)
    trainable = tree_flatten(loop.trainable_parameters())
    allowed = lambda key: key.endswith(
        (".out_proj.a", ".out_proj.b", ".o_proj.a", ".o_proj.b")
    ) or (phase == "scaffold" and key.startswith(("entry.", "bridges.")))
    if not trainable or not all(allowed(key) for key, _ in trainable):
        raise AssertionError("Unexpected trainable parameters")

    def loss(ids, pos, labels, prepared, target, kind):
        logits = _logits(loop, ids, pos, prepared=prepared, training=True)
        if kind == "retain":
            kl, stop = _divergence(logits, target, stops)
            return kl + 0.30 * stop
        ce = nn.losses.cross_entropy(logits, labels, reduction="mean")
        if kind == "direct":
            kl, _ = _divergence(logits, target, stops)
            return ce + 0.15 * kl
        return ce

    value_and_grad = nn.value_and_grad(loop, loss)

    def grad(row, target, kind):
        ids, pos, labels = _arrays(row)
        prepared = loop.prepare(ids)
        value, grads = value_and_grad(ids, pos, labels, prepared, target, kind)
        mx.eval(value, grads)
        return value, grads, ids.size, pos.size

    path = out / f"train-{phase}.jsonl"
    started = time.monotonic()
    with path.open("w") as log:
        for step, example in enumerate(examples, 1):
            if phase == "scaffold":
                v, g, length, count = grad(example, None, "sft")
                detail = dict(sft=float(v.item()), ids=[example["id"]])
            else:
                direct, think = example
                v, gd, length, count = grad(
                    direct, direct_teacher[direct["id"]], "direct"
                )
                vt, gt, length_t, count_t = grad(
                    think, think_teacher[think["id"]], "retain"
                )
                g = tree_map(lambda x, y: (x + y) * 0.5, gd, gt)
                detail = dict(
                    direct=float(v.item()),
                    retain=float(vt.item()),
                    ids=[direct["id"], think["id"]],
                )
                length, count = length + length_t, count + count_t
            g, norm = optim.clip_grad_norm(g, max_norm=1.0)
            norm = float(norm.item())
            if not math.isfinite(norm) or any(
                not math.isfinite(v) for k, v in detail.items() if k != "ids"
            ):
                raise FloatingPointError(f"Non-finite update at {phase} step {step}")
            opt.update(loop, g)
            mx.eval(loop.trainable_parameters(), opt.state)
            info = dict(
                **detail,
                step=step,
                input_tokens=length,
                loss_tokens=count,
                grad_norm=norm,
                elapsed_s=time.monotonic() - started,
                peak_GB=mx.get_peak_memory() / 1e9,
            )
            log.write(json.dumps(info, allow_nan=False) + "\n")
            log.flush()
            if step == 1 or step % 4 == 0:
                print(f"{phase} step {step}: {info}", flush=True)


def train(loop, out, cohort, stops):
    loop.phase("eval")
    probe = mx.array([cohort["scaffold"][0]["prefix"]], mx.int32)
    baseline = loop(probe, 1)
    mx.eval(baseline)
    cold = _snapshot(loop, out / "cold.safetensors", "cold")
    _training(loop, out, "scaffold", cohort["scaffold"], stops, lr=3e-4)
    scaffold = _snapshot(loop, out / "scaffold.safetensors", "scaffold")
    changed = _changed(cold, scaffold)
    if not any(k.startswith("entry.") for k in changed) or not any(
        k.startswith("lora.") for k in changed
    ):
        raise AssertionError("Scaffold and projection parameters did not both learn")
    think = _capture_teacher(loop, cohort["retain_train"], 2, stops)
    direct = _capture_teacher(loop, cohort["direct_train"], 1, stops)
    _training(
        loop,
        out,
        "merge",
        zip(cohort["direct_train"], cohort["retain_train"], strict=True),
        stops,
        direct,
        think,
        lr=1.5e-4,
    )
    state = _snapshot(loop, out / "merge.safetensors", "merge")
    delta = _changed(scaffold, state)
    if not delta or not all(k.startswith("lora.") for k in delta):
        raise AssertionError("Merge must change only the projection LoRA tensors")
    loop.phase("eval")
    if not mx.array_equal(baseline, loop(probe, 1)).item():
        raise AssertionError("Training changed the stock one-pass behavior")
    return dict(
        scaffold_changed=len(changed),
        merge_changed=len(delta),
        frozen_bridge_tensors=len(state) - sum(k.startswith("lora.") for k in state),
        stock_logits_unchanged=True,
        adapter_parameters=sum(value.size for value in state.values()),
    )


def generate(loop, tokenizer, prefix, passes, cap, eos):
    cache = loop.make_cache(passes)
    x = mx.array([prefix], mx.int32)
    tokens, end = [], None
    t0 = time.perf_counter()
    for _ in range(cap):
        next_id = loop(x, passes, cache).argmax().item()
        if next_id in eos:
            end = next_id
            break
        tokens.append(next_id)
        x = mx.array([[next_id]], mx.int32)
    secs = time.perf_counter() - t0
    return dict(
        text=tokenizer.decode(tokens),
        tokens=tokens,
        eos=end,
        seconds=secs,
        capped=end is None,
    )


def evaluate(loop, tokenizer, out, cohort, stops):
    loop.phase("eval")
    think = cohort["think_eval"]
    _restore(loop, out, "scaffold")
    teacher = _capture_teacher(loop, think, 2, stops)
    eos = set(tokenizer.eos_token_ids)
    for arm, passes in ARMS.items():
        _restore(loop, out, arm if arm != "stock" else "cold")
        runtime = (
            check_runtime(loop, [cohort["scaffold"][0]["prefix"]])
            if arm in {"cold", "merge"}
            else []
        )
        save_json(out / f"runtime-{arm}.json", runtime)
        for mode, rows in (("direct", cohort["direct_eval"]), ("think", think)):
            path = out / f"{arm}-{mode}.jsonl"
            print(f"Evaluating {arm}/{mode} ({len(rows)} cases)", flush=True)
            # JIT warmup uses a training prompt and is excluded from timings.
            generate(loop, tokenizer, cohort["scaffold"][0]["prefix"], passes, 3, eos)
            with path.open("w") as f:
                for i, row in enumerate(rows, 1):
                    ids, pos, labels = _arrays(row)
                    logits = _logits(loop, ids, pos, passes)
                    nll = nn.losses.cross_entropy(
                        logits, labels, reduction="mean"
                    ).item()
                    metrics = dict(nll=nll, nll_tokens=pos.size)
                    if mode == "think":
                        kl, stop = _divergence(logits, teacher[row["id"]], stops)
                        metrics.update(kl=float(kl.item()), stop_kl=float(stop.item()))
                    del logits
                    output = generate(
                        loop, tokenizer, row["prefix"], passes, CAP[mode], eos
                    )
                    f.write(
                        json.dumps(
                            dict(id=row["id"], **metrics, **output), allow_nan=False
                        )
                        + "\n"
                    )
                    f.flush()
                    if i % 4 == 0:
                        print(f"{arm}/{mode}: {i}/{len(rows)}", flush=True)


def run(model, tokenizer, out, source):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cohort = freeze_cohort(out, source, tokenizer)
    stop = tokenizer.encode("</think>", add_special_tokens=False)
    if len(stop) != 1:
        raise ValueError("Unexpected multi-token thinking delimiter")
    stops = mx.array(sorted(set(tokenizer.eos_token_ids) | {stop[0]}), mx.int32)
    mx.random.seed(SEED)
    loop = Loop(model)
    save_json(
        out / "smoke.json",
        check_runtime(loop, [row["prefix"] for row in cohort["scaffold"][:3]]),
    )
    save_json(out / "adapter-checks.json", train(loop, out, cohort, stops))
    evaluate(loop, tokenizer, out, cohort, stops)


if __name__ == "__main__":
    from load import load

    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("checkpoint", "out", "data"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    mx.set_cache_limit(512 * 1024**2)
    run(*load(args.checkpoint), args.out, args.data)
