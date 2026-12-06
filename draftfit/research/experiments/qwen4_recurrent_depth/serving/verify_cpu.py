"""Exercise the pinned native forward functions with small CPU layer fixtures."""

import argparse
import ast
import json
import sys
from collections import Counter
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import native_runtime as native
import torch
from cold_reference import entry_carry, execution_slots
from engine_patches import find_source, patch_source
from serve import TOKENIZER_SHA256, stage_checkpoint


def _step(h, weight_id, state):
    update = (h.float()[:, :1] / 32 + (weight_id + 1) / 128).cumsum(dim=0) + state
    return (h.float() / 32 + update / 16).to(h.dtype), update[-1].clone()


def _combine(h, block, injection):
    return h + block * injection


def verify_namespace_source(scratch):
    name = "_draftfit_qwen4_source_probe"
    fixture = scratch / name / "namespace" / "regular"
    fixture.mkdir(parents=True)
    (fixture / "__init__.py").write_text('raise RuntimeError("Engine imported")\n')
    source = fixture / "model.py"
    source.write_text('raise RuntimeError("Engine model imported")\n')
    with patch.object(sys, "path", [str(scratch), *sys.path]):
        assert Path(find_source(f"{name}.namespace.regular.model")) == source
    assert not any(n == name or n.startswith(name + ".") for n in sys.modules)
    print("Native source discovery: resolved nested namespace without engine imports")


class _Layer:
    def __init__(self, layer_id, request, trace):
        self.id, self.trace, self.request = layer_id, trace, request
        self.weight_id = layer_id if layer_id < 40 else layer_id - 40 + 12
        self.ple = (
            NS(start_prefetch=lambda **_: trace.append(("prefetch", self.id)))
            if layer_id == 1
            else None
        )
        self.state = {}
        self.mlp_hyper_connection = NS(combine=_combine)
        self.attn_hyper_connection = NS(hc_norm=lambda h: h / 2)

    @contextmanager
    def hc_norms(self, previous, next_norm):
        self.norms = NS(previous=previous, next_norm=next_norm, output=None)
        yield self.norms

    def __call__(self, hidden_states, **kwargs):
        self.trace.append(("layer", self.id))
        vllm = "prev_block_output" in kwargs
        if vllm and kwargs["prev_block_output"] is not None:
            hidden_states = _combine(
                hidden_states, kwargs["prev_block_output"], kwargs["prev_injection"]
            )
        if hidden_states.shape[-1] == 8:
            hidden_states = hidden_states.repeat(1, 4)
        if not vllm and self.norms.previous is not None:
            torch.testing.assert_close(
                self.norms.previous, hidden_states / 2, rtol=0, atol=0
            )
        k = self.request[0]
        block, self.state[k] = _step(
            hidden_states, self.weight_id, self.state.get(k, 0)
        )
        if vllm:
            return hidden_states, block, 0.75
        result = _combine(hidden_states, block, 0.75)
        if self.norms.next_norm is not None:
            self.norms.output = self.norms.next_norm(result)
        return result


def _embed(ids):
    return (ids.float().view(-1, 1) + torch.arange(8)) / 32


def _mix(h):
    return h.view(-1, 4, 8).mean(1)


def _method(source, namespace):
    tree = ast.parse(source)
    (model,) = [
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "Qwen4ExpModel"
    ]
    (forward,) = [
        n for n in model.body if isinstance(n, ast.FunctionDef) and n.name == "forward"
    ]
    forward.decorator_list = []
    module = ast.Module(
        body=[ast.parse("from __future__ import annotations").body[0], forward],
        type_ignores=[],
    )
    exec(
        compile(ast.fix_missing_locations(module), "native-forward", "exec"), namespace
    )
    return namespace["forward"]


def _reference(history, ids, request, gate):
    # Compute the two explicit span calls with separate (pass, weight) states.
    def segment(h, begin, end, repeat):
        for weight in range(begin, end):
            key = (request, repeat, weight)
            delta, history[key] = _step(h, weight, history.get(key, 0))
            h = _combine(h, delta, 0.75)
        return h

    h = _embed(ids).repeat(1, 4)
    if gate is not None:
        anchor = segment(h, 0, 12, False)
        first = segment(anchor, 12, 28, False)
        return _mix(
            segment(
                segment(entry_carry(anchor, first, gate), 12, 28, True), 28, 40, False
            )
        )
    return _mix(segment(h, 0, 40, False))


def verify_engine(engine, source, passes):
    trace, request, history = [], [None], {}
    gate = torch.full((4, 8), 0.05) if passes == 2 else None
    count = 56 if gate is not None else 40
    pp = NS(is_first_rank=True, is_last_rank=True)
    mixer = NS(
        combine_and_mix=lambda h, b, i: (None, _mix(_combine(h, b, i)), None),
        hc_norm=lambda h: h / 2,
    )
    backbone = NS(
        start_layer=0,
        end_layer=count,
        _mtp_hidden_buffer=None,
        _cold_entry_gate=gate,
        embed_input_ids=_embed,
        embed_tokens=_embed,
        use_hc_sequence_parallel=False,
        pp_group=pp,
        has_ple=True,
        ple_ngram_size=3,
        ple_ngram_eos_token_id=0,
        config=NS(hc_count=4, hidden_size=8),
        hyper_connection_mixer=mixer,
        layers=[_Layer(layer, request, trace) for layer in range(count)],
        _start_layer_ple_prefetch=lambda layer, *_: (
            layer.ple.start_prefetch() if layer.ple else None
        ),
    )
    ns = dict(
        _cold_loop=native,
        torch=torch,
        get_pp_group=lambda: pp,
        residual_batch=NS(start=lambda _: None, final_norm=lambda h, b, f: f(h)),
        AuxHiddenStateList=list,
        _MixStreams=lambda mixer, normalized: _mix,
        _shards_rows_over_cp=lambda _: False,
        is_in_breakable_cuda_graph=lambda: False,
        _prepare_ple_batch=lambda **_: object(),
        _commit_ple_batch=lambda **_: None,
        get_global_expert_distribution_recorder=lambda: NS(
            with_current_layer=lambda _: nullcontext()
        ),
    )
    if gate is not None:
        source_text = patch_source(engine, source)
    else:
        from itertools import islice

        ns["islice"] = islice
        source_text = source.decode("utf-8")
    forward = _method(source_text, ns)
    batch = NS(forward_mode=NS(is_idle=lambda: False))
    for key, ids in enumerate(([1, 5, 3, 9, 6], [1, 5, 3, 9, 6], [3], [8], [2], [5])):
        request[0] = key % 2
        trace.clear()
        ids = torch.tensor(ids)
        positions = torch.arange(len(ids))
        actual = (
            forward(backbone, ids, positions)
            if engine == "vllm"
            else forward(backbone, ids, positions, batch)[0]
        )
        expected = _reference(history, ids, request[0], gate)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert sum(1 for event in trace if event == ("prefetch", 1)) == 1
        actual_cache_ids = [layer for action, layer in trace if action == "layer"]
        assert len(actual_cache_ids) == count and set(actual_cache_ids) == set(
            range(count)
        )
    for part in backbone.layers:
        repeat = part.id >= 40
        for key, state in part.state.items():
            torch.testing.assert_close(
                state, history[key, repeat, part.weight_id], rtol=0, atol=0
            )
    print(
        f"{engine} T={passes} pinned forward fixture: matched outputs, PLE prefetch and states on interleaved requests"
    )


def verify_checkpoint(base, scratch):
    config = json.loads((base / "config.json").read_text())
    index = json.loads((base / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    out = scratch / "linked-view"
    out.mkdir()
    stage_checkpoint(base, out, 2)
    assert all((out / name).is_symlink() for name in set(index.values()))
    transformed = json.loads((out / "config.json").read_text())
    assert (
        len(execution_slots(config["text_config"]))
        == len(transformed["text_config"]["layer_types"])
        == 56
    )
    assert (
        transformed["text_config"]["ple_layer_ids"]
        == config["text_config"]["ple_layer_ids"]
    )
    value = object()
    expanded = list(native.checkpoint_weights((name, value) for name in index))
    names = Counter(name for name, tensor in expanded if tensor is value)
    assert len(expanded) == len(names) and set(index) <= set(names)
    assert all(
        native.extra_weight_name(name) is None
        or native.extra_weight_name(name) in names
        for name in index
    )
    skipped = transformed["quantization_config"]["modules_to_not_convert"]
    assert "model.language_model.layers.40.linear_attn.out_proj" in skipped
    print(
        f"FP8 checkpoint plan: {len(index)} original tensor keys, {len(expanded)-len(index)} added load names"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-source", required=True, type=Path)
    parser.add_argument("--sglang-source", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--tokenizer-files", required=True, type=Path)
    args = parser.parse_args()
    import tempfile

    with tempfile.TemporaryDirectory(prefix="qwen4-cpu-check-") as tmp:
        scratch = Path(tmp)
        verify_namespace_source(scratch)
        base = scratch / "fixture"
        base.mkdir()
        (base / "config.json").write_bytes(args.config.read_bytes())
        (base / "model.safetensors.index.json").write_bytes(args.index.read_bytes())
        for name in TOKENIZER_SHA256:
            (base / name).write_bytes((args.tokenizer_files / name).read_bytes())
        for name in set(json.loads(args.index.read_bytes())["weight_map"].values()):
            (base / name).touch()
        verify_checkpoint(base, scratch)
    for engine, path in (("vllm", args.vllm_source), ("sglang", args.sglang_source)):
        for passes in (1, 2):
            verify_engine(engine, path.read_bytes(), passes)


if __name__ == "__main__":
    main()
