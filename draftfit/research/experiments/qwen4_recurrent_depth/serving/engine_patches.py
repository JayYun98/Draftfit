"""Load narrow patches against the pinned upstream model sources in each worker."""

import ast
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys

ENGINES = {
    "vllm": (
        "vllm.models.qwen4_exp.nvidia.model",
        "7231086ca7f183da3806f30ffc9eb4f9e697c81e6471c206a715fcd2dd8a18cb",
    ),
    "sglang": (
        "sglang.srt.models.qwen4_exp",
        "0095eb95813ec9070b7a8a5e81c535f73b4e5f2065c95b5f226e32cfaf01d259",
    ),
}


def _replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected upstream source at {old.splitlines()[0]}")
    return source.replace(old, new, 1)


def _method(source, class_name, method_name, edit):
    tree = ast.parse(source)
    (cls,) = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    ]
    (method,) = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == method_name
    ]
    lines = source.splitlines(keepends=True)
    first, last = method.lineno - 1, method.end_lineno
    return (
        "".join(lines[:first])
        + edit("".join(lines[first:last]))
        + "".join(lines[last:])
    )


def _vllm(source):
    source = _method(
        source,
        "Qwen4ExpModel",
        "__init__",
        lambda s: _replace_once(
            s,
            "        intermediate_size = config.hidden_size * config.hc_count\n",
            "        _cold_loop.register_gate(self, config)\n"
            "        intermediate_size = config.hidden_size * config.hc_count\n",
        ),
    )
    source = _method(
        source,
        "Qwen4ExpModel",
        "forward",
        lambda s: _replace_once(
            s,
            """\
        for layer_idx, layer in islice(
            enumerate(self.layers), self.start_layer, self.end_layer
        ):
            last_layer = layer
            if layer_idx + 1 < self.end_layer:
                self._start_layer_ple_prefetch(
                    self.layers[layer_idx + 1],
""",
            """\
        order = _cold_loop.layer_order(self.start_layer, self.end_layer)
        anchor = None
        for slot, layer_idx in enumerate(order):
            layer = self.layers[layer_idx]
            if layer_idx in (_cold_loop.START, _cold_loop.N_LAYERS):
                if block_output is not None:
                    hidden_states = last_layer.mlp_hyper_connection.combine(
                        hidden_states, block_output, injection
                    )
                    block_output = injection = None
                if layer_idx == _cold_loop.START:
                    anchor = hidden_states.clone()
                else:
                    hidden_states = _cold_loop.carry(self._cold_entry_gate, anchor, hidden_states)
            last_layer = layer
            if slot + 1 < len(order):
                self._start_layer_ple_prefetch(
                    self.layers[order[slot + 1]],
""",
        ),
    )
    return _method(
        source,
        "Qwen4ExpForConditionalGeneration",
        "load_weights",
        lambda s: _replace_once(
            s,
            "        return loader.load_weights(weights, mapper=mapper)\n",
            "        return loader.load_weights(_cold_loop.checkpoint_weights(weights), mapper=mapper)\n",
        ),
    )


def _sglang(source):
    source = _method(
        source,
        "Qwen4ExpModel",
        "__init__",
        lambda s: _replace_once(
            s,
            "        super().__init__(config, quant_config, prefix, is_nextn)\n",
            "        super().__init__(config, quant_config, prefix, is_nextn)\n"
            "        _cold_loop.register_gate(self, config)\n",
        ),
    )

    def forward(s):
        s = _replace_once(
            s,
            """\
        for i in range(self.start_layer, self.end_layer):
            layer = self.layers[i]
            if i + 1 < self.end_layer:
                next_ple = self.layers[i + 1].ple
""",
            """\
        order = _cold_loop.layer_order(self.start_layer, self.end_layer)
        anchor = None
        for slot, i in enumerate(order):
            layer = self.layers[i]
            if i == _cold_loop.START:
                anchor = hidden_states.clone()
            elif i == _cold_loop.N_LAYERS:
                hidden_states = _cold_loop.carry(self._cold_entry_gate, anchor, hidden_states)
                normalized_input = None
            next_i = order[slot + 1] if slot + 1 < len(order) else None
            if next_i is not None:
                next_ple = self.layers[next_i].ple
""",
        )
        return _replace_once(
            s,
            """\
            if i + 1 < self.end_layer:
                next_layer = self.layers[i + 1]
                if next_layer.ple is None:
                    next_norm = next_layer.attn_hyper_connection.hc_norm
            elif self.pp_group.is_last_rank:
""",
            """\
            if next_i is not None:
                next_layer = self.layers[next_i]
                if next_i != _cold_loop.N_LAYERS and next_layer.ple is None:
                    next_norm = next_layer.attn_hyper_connection.hc_norm
            elif self.pp_group.is_last_rank:
""",
        )

    source = _method(source, "Qwen4ExpModel", "forward", forward)
    return _method(
        source,
        "Qwen4ExpForConditionalGeneration",
        "load_weights",
        lambda s: _replace_once(
            s,
            "    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):\n",
            "    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):\n"
            "        weights = _cold_loop.checkpoint_weights(weights)\n",
        ),
    )


def patch_source(engine, source):
    if hashlib.sha256(source).hexdigest() != ENGINES[engine][1]:
        raise ValueError(
            f"Unsupported {engine} Qwen4 source; use the pinned engine revision"
        )
    text = _replace_once(
        source.decode("utf-8"),
        "\nimport torch\n",
        "\nimport native_runtime as _cold_loop\nimport torch\n",
    )
    return {"vllm": _vllm, "sglang": _sglang}[engine](text)


def find_source(fullname):
    """Find the installed native model source without importing its packages."""
    parts = fullname.split(".")
    parent = None
    for i in range(1, len(parts) + 1):
        name = ".".join(parts[:i])
        # An editable top-level install may register its own finder. Resolve
        # children by their local name: a dotted namespace spec would look up
        # its parent in sys.modules, but we have not imported that parent.
        spec = (
            importlib.util.find_spec(name)
            if i == 1
            else importlib.machinery.PathFinder.find_spec(parts[i - 1], parent)
        )
        if spec is None:
            raise ModuleNotFoundError(f"Missing native engine module: {name}")
        parent = spec.submodule_search_locations
        if i < len(parts) and parent is None:
            raise ModuleNotFoundError(f"Native engine module is not a package: {name}")
    return spec.origin


class _Loader(importlib.machinery.SourceFileLoader):
    def __init__(self, fullname, path, engine):
        super().__init__(fullname, path)
        self.engine = engine

    def get_code(self, fullname):
        source = self.get_data(self.path)
        return compile(patch_source(self.engine, source), self.path, "exec")


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, engine):
        self.engine = engine

    def find_spec(self, fullname, path, target=None):
        if fullname != ENGINES[self.engine][0]:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or not spec.origin:
            raise ImportError(f"Cannot find the pinned engine module: {fullname}")
        spec.loader = _Loader(fullname, spec.origin, self.engine)
        return spec


def install(engine):
    name, _ = ENGINES[engine]
    if name in sys.modules:
        raise RuntimeError(
            "Install the cold-loop patch before importing the engine model"
        )
    if not any(
        isinstance(finder, _Finder) and finder.engine == engine
        for finder in sys.meta_path
    ):
        sys.meta_path.insert(0, _Finder(engine))
