"""Two-pass Qwen4 text loop using the native MLX blocks and independent caches."""

from contextlib import contextmanager

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.utils import checkpoint
from mlx.utils import tree_flatten
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.recurrent import create_ssm_mask


def _rms(x):
    return mx.sqrt(mx.mean(mx.square(x), axis=-1, keepdims=True) + 1e-6)


class Bridge(nn.Module):
    def __init__(self, streams, hidden, rank, *, entry):
        super().__init__()
        self._shape = (streams, hidden)
        width = streams * hidden
        self._entry = entry
        self.state_gate = mx.full((streams, hidden), 0.05 if entry else 0.0)
        self.delta_gate = mx.zeros((streams, hidden))
        self.down = nn.Linear(width * (2 if entry else 1), rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)

    def __call__(self, x, prior):
        xf = x.reshape(*x.shape[:-1], *self._shape).astype(mx.float32)
        pf = prior.reshape(*xf.shape).astype(mx.float32)
        scale = mx.stop_gradient(_rms(xf))
        p = pf / _rms(pf)
        parts = mx.concatenate((p, xf / _rms(xf)), axis=-2) if self._entry else p
        delta = self.up(self.down(parts.reshape(*x.shape[:-1], -1))).reshape(*xf.shape)
        carry = p * scale - xf if self._entry else xf
        y = xf + mx.tanh(self.state_gate) * carry
        y = y + mx.tanh(self.delta_gate) * delta * (scale / _rms(delta))
        return y.reshape(*x.shape).astype(x.dtype)


class OutputLoRA(nn.Module):
    def __init__(self, base, inputs, outputs, rank):
        super().__init__()
        self.base = base
        self.a = mx.random.normal((inputs, rank)) / inputs**0.5
        self.b = mx.zeros((rank, outputs))
        self._enabled = False

    def __call__(self, x):
        y = self.base(x)
        if self._enabled:
            y = y + (
                2 * ((x @ self.a.astype(x.dtype)) @ self.b.astype(x.dtype))
            ).astype(y.dtype)
        return y


class Loop(nn.Module):
    def __init__(self, base, start=12, end=28, protect=8, bridge_rank=16, lora_rank=8):
        super().__init__()
        self.base = base
        self.start, self.end = start, end
        args = base.args.text
        n = len(base.layers)
        readout = n - protect
        interval = args.full_attention_interval
        if not (
            0 < start < end <= readout <= n and start % interval == end % interval == 0
        ):
            raise ValueError(
                "Loop must fit complete attention groups before the protected readout"
            )
        if any(layer.ple is not None for layer in base.layers[start:end]):
            raise ValueError("The recurrent span must exclude the PLE layer")
        self.mid = list(range(start, end))
        self._extra_attention = next(
            i for i in self.mid if base.layers[i].layer_type == "full_attention"
        )
        self._extra_linear = next(
            i for i in self.mid if base.layers[i].layer_type == "linear_attention"
        )
        shape = (args.hc_count, args.hidden_size, bridge_rank)
        self.entry = Bridge(*shape, entry=True)
        self.bridges = [Bridge(*shape, entry=False) for _ in self.mid]
        self._adapted = tuple(range(start, readout))
        for i in self._adapted:
            layer = self.base.layers[i]
            if layer.layer_type == "linear_attention":
                layer.linear_attn.out_proj = OutputLoRA(
                    layer.linear_attn.out_proj,
                    args.linear_num_value_heads * args.linear_value_head_dim,
                    args.hidden_size,
                    lora_rank,
                )
            else:
                layer.self_attn.o_proj = OutputLoRA(
                    layer.self_attn.o_proj,
                    args.num_attention_heads * args.head_dim,
                    args.hidden_size,
                    lora_rank,
                )
        self.phase("eval")

    def _projection(self, i):
        layer = self.base.layers[i]
        if layer.layer_type == "linear_attention":
            return layer.linear_attn.out_proj
        return layer.self_attn.o_proj

    def phase(self, phase):
        if phase not in {"eval", "scaffold", "merge"}:
            raise ValueError(phase)
        self.freeze()
        self.eval()
        if phase == "scaffold":
            for part in [self.entry, *self.bridges]:
                part.unfreeze()
        if phase in {"scaffold", "merge"}:
            for i in range(self.start, len(self.base.layers)):
                self.base.layers[i].train()
            for i in self._adapted:
                self._projection(i).unfreeze(
                    recurse=False, keys=["a", "b"], strict=True
                )

    @contextmanager
    def _mode(self, i, active, training):
        layer = self.base.layers[i]
        was_training = layer.training
        lora = self._projection(i) if i in self._adapted else None
        previous = lora._enabled if lora is not None else False
        if lora is not None:
            lora._enabled = active
        if was_training != training:
            layer.train(training)
        try:
            yield
        finally:
            if lora is not None:
                lora._enabled = previous
            if was_training != training:
                layer.train(was_training)

    def _layer(
        self, i, hidden, ids, masks, cache=None, *, active=False, training=False
    ):
        block = self.base.layers[i]

        def forward(x):
            with self._mode(i, active, training):
                return block(x, mask=masks[0], conv_mask=masks[1], cache=cache, ids=ids)

        # The reference Gated DeltaNet backward saves a state per token.
        if training and block.layer_type == "linear_attention":
            return checkpoint(block, forward)(hidden)
        return forward(hidden)

    def _masks(self, hidden, cache, full, linear):
        return (
            create_attention_mask(
                hidden, cache=cache[full][0] if cache[full] is not None else None
            ),
            create_ssm_mask(hidden, cache=cache[linear]),
        )

    def first_pass(self, ids, cache):
        model = self.base.model
        h = model.embed_tokens(ids)
        masks = self._masks(h, cache, model.first_attention, model.first_linear)
        h = mx.tile(h, (1, 1, model.hc))
        for i in range(self.start):
            h = self._layer(i, h, ids, masks, cache[i])
        anchor, taps = h, []
        for i in self.mid:
            taps.append(h)
            h = self._layer(i, h, ids, masks, cache[i])
        return anchor, taps, h, masks

    def head(self, hidden):
        if self.base.args.text.tie_word_embeddings:
            return self.base.model.embed_tokens.as_linear(hidden)
        return self.base.lm_head(hidden)

    def make_cache(self, passes):
        cache = self.base.make_cache()
        if passes == 2:
            cache.extend(self.base.make_cache()[self.start : self.end])
        elif passes != 1:
            raise ValueError("Only one or two passes are supported")
        return cache

    def hidden(self, ids, passes=2, cache=None, *, prepared=None, training=False):
        n = len(self.base.layers)
        if passes not in {1, 2} or (training and (cache is not None or passes != 2)):
            raise ValueError("Training requires a fresh two-pass prefix")
        if passes == 1:
            return self.base.model(ids, cache=cache)
        if cache is None:
            cache = [None] * (n + len(self.mid))
        if len(cache) != n + len(self.mid):
            raise ValueError("Incorrect cache geometry")
        shifted = n - self.start
        # Build masks before either pass advances its cache offsets.
        extra_masks = self._masks(
            ids, cache, self._extra_attention + shifted, self._extra_linear + shifted
        )
        anchor, taps, first, masks = (
            self.first_pass(ids, cache) if prepared is None else prepared
        )
        h = self.entry(anchor, first)
        for j, i in enumerate(self.mid):
            h = self.bridges[j](h, taps[j])
            h = self._layer(
                i,
                h,
                ids,
                extra_masks,
                cache[i + shifted],
                active=True,
                training=training,
            )
        for i in range(self.end, n):
            h = self._layer(i, h, ids, masks, cache[i], active=True, training=training)
        return self.base.model.hyper_connection_mixer(h)

    def prepare(self, ids):
        pack = self.first_pass(ids, [None] * len(self.base.layers))
        mx.eval(pack[:3])
        return pack

    def __call__(self, ids, passes=2, cache=None):
        return self.head(self.hidden(ids, passes, cache)[:, -1:])

    def adapter(self):
        pieces = dict(
            entry=self.entry.parameters(),
            bridges=[b.parameters() for b in self.bridges],
        )
        lora = {
            str(i): {k: self._projection(i)[k] for k in ("a", "b")}
            for i in self._adapted
        }
        return dict(tree_flatten(dict(**pieces, lora=lora)))

    def restore(self, state):
        current = self.adapter()
        if state.keys() != current.keys() or any(
            (v.shape, v.dtype) != (current[k].shape, current[k].dtype)
            for k, v in state.items()
        ):
            raise ValueError("Adapter tensor contract mismatch")
        self.entry.load_weights(
            [
                (k.removeprefix("entry."), v)
                for k, v in state.items()
                if k.startswith("entry.")
            ]
        )
        for j, bridge in enumerate(self.bridges):
            prefix = f"bridges.{j}."
            bridge.load_weights(
                [
                    (k.removeprefix(prefix), v)
                    for k, v in state.items()
                    if k.startswith(prefix)
                ]
            )
        for i in self._adapted:
            p = self._projection(i)
            p.a, p.b = state[f"lora.{i}.a"], state[f"lora.{i}.b"]
