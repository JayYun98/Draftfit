"""Reference for porting the published cold loop to PyTorch serving engines."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

START, END, N_LAYERS = 12, 28, 40
ADAPTER_SHA256 = "81d4efc1ccb19b3ae0a81e90e5505fb15d9c0daec1ee3c028dd3942cf7354b42"


@dataclass(frozen=True)
class Slot:
    logical_id: int
    weight_layer: int
    kind: str


def execution_slots(text_config):
    """Index cache state by logical_id and immutable weights by weight_layer."""
    kinds = text_config["layer_types"]
    if text_config["num_hidden_layers"] != N_LAYERS or len(kinds) != N_LAYERS:
        raise ValueError("Expected the 40-layer Qwen4 text backbone")
    group = ["linear_attention"] * 3 + ["full_attention"]
    kinds = [
        "full_attention" if kind == "indexed_attention" else kind for kind in kinds
    ]
    if kinds != group * 10:
        raise ValueError("Unexpected Qwen4 attention schedule")
    if any(not 1 <= layer <= START for layer in text_config["ple_layer_ids"]):
        raise ValueError("The Qwen4 PLE lookups must stay in the prelude")
    sources = (*range(END), *range(START, END), *range(END, N_LAYERS))
    return tuple(Slot(i, source, kinds[source]) for i, source in enumerate(sources))


def load_cold_gate(path: Path) -> torch.Tensor:
    """Extract only the active parameter of the exact published cold adapter."""
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ADAPTER_SHA256:
            raise ValueError("Expected the published cold adapter")
    with safe_open(path, framework="pt", device="cpu") as adapter:
        gate = adapter.get_tensor("entry.state_gate")
        for key in adapter.keys():
            if (
                key.endswith((".delta_gate", ".b"))
                or key.startswith("bridges.")
                and key.endswith(".state_gate")
            ):
                if torch.count_nonzero(adapter.get_tensor(key)).item():
                    raise ValueError(f"Nonzero term in cold adapter: {key}")
        if gate.shape != (4, 2048) or gate.dtype != torch.float32:
            raise ValueError("Unexpected gate geometry")
        return gate


def entry_carry(anchor, first_exit, gate):
    """Mix the materialized layer boundary states, in FP32 per HC stream."""
    a = anchor.unflatten(-1, gate.shape).float()
    e = first_exit.unflatten(-1, gate.shape).float()
    a_rms = torch.sqrt(a.square().mean(-1, keepdim=True) + 1e-6)
    e_rms = torch.sqrt(e.square().mean(-1, keepdim=True) + 1e-6)
    mixed = a + gate.float().tanh() * ((e / e_rms) * a_rms - a)
    return mixed.flatten(-2).to(anchor.dtype)
