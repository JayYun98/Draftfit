"""Weight-name and cache-slot contract for the two native serving ports."""

import copy
import os
import re
from pathlib import Path

from cold_reference import (
    END,
    N_LAYERS,
    START,
    entry_carry,
    execution_slots,
    load_cold_gate,
)

REPO = "Qwen/Qwen4-35B-A3B-FP8"
REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"
N_EXTRA = END - START
N_SLOTS = N_LAYERS + N_EXTRA
LAYER_PREFIX = re.compile(r"^model\.language_model\.layers\.(\d+)\.")
MARKER = "looped_qwen4_cold"
ADAPTER_VAR = "LOOPED_QWEN4_ADAPTER"


def extra_weight_name(name):
    match = LAYER_PREFIX.match(name)
    if match is None:
        return None
    layer = int(match[1])
    if START <= layer < END:
        start, stop = match.span(1)
        return name[:start] + str(N_LAYERS + layer - START) + name[stop:]
    return None


def expanded_config(config):
    """Keep physical IDs 0..39 and append the second-pass cache modules."""
    config = copy.deepcopy(config)
    text = config["text_config"]
    execution_slots(text)
    if (text["hc_count"], text["hidden_size"]) != (4, 2048):
        raise ValueError("This release is for Qwen4-35B-A3B")
    text["num_hidden_layers"] = N_SLOTS
    text["layer_types"].extend(text["layer_types"][START:END])
    text[MARKER] = True
    # The engines resolve FP8 skip rules using the layer names at construction.
    for field in ("modules_to_not_convert", "modules_to_convert", "ignored_layers"):
        names = config["quantization_config"].get(field)
        if names:
            names.extend(
                extra for name in list(names) if (extra := extra_weight_name(name))
            )
    return config


def checkpoint_weights(weights):
    """Feed identical source tensors to normal engine weight loaders twice."""
    seen = set()
    for name, tensor in weights:
        yield name, tensor
        if (extra := extra_weight_name(name)) is not None:
            seen.add(int(LAYER_PREFIX.match(name)[1]))
            yield extra, tensor
    if seen != set(range(START, END)):
        raise RuntimeError(
            "The native weight loader did not see the entire recurrent span"
        )
    print(f"Cold Qwen4 weights mapped for all {N_EXTRA} repeated layers", flush=True)


def register_gate(model, config):
    if not getattr(config, MARKER, False) or config.num_hidden_layers != N_SLOTS:
        raise RuntimeError("The loop worker requires the expanded Qwen4 text config")
    gate = load_cold_gate(Path(os.environ[ADAPTER_VAR]))
    model.register_buffer(
        "_cold_entry_gate",
        gate.to(device=model.embed_tokens.weight.device),
        persistent=False,
    )
    print(
        f"Cold Qwen4 T=2 native worker initialized with {N_SLOTS} cache slots",
        flush=True,
    )


def layer_order(start, end):
    if (start, end) != (0, N_SLOTS):
        raise RuntimeError(
            "The cold loop requires one pipeline stage with 56 cache modules"
        )
    return (*range(END), *range(N_LAYERS, N_SLOTS), *range(END, N_LAYERS))


def carry(gate, anchor, first_exit):
    return entry_carry(anchor, first_exit, gate)
