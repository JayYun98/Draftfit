# DNeo: which target layers reach the shared router?

[DNeo (Sandler et al., arXiv v1)](https://arxiv.org/abs/2611.21925v1) uses Mixture-of-Features Attention (MoFA) to mix target features at the same hidden coordinate. Does its released router use exactly the seven configured taps and share the result across draft layers and key/value heads?

**Yes, on this CPU fixture.** The authors’ [unmodified Conditioner](https://github.com/J-sandler/DNeo/blob/8449a3ce891f6b3321efafc1e5c0c7e5c40e11c7/src/dneo/modeling_dneo.py#L103-L128) with the released Qwen3-4B-DNeo gate matched an independent sum over the seven taps. The largest absolute error with the learned weights was **3.29e-8**. This checks one component; Draftfit has no DNeo runtime or CLI recipe.

## What the comparison checks

The [configuration](https://huggingface.co/J-sandler/Qwen3-4B-DNeo/blob/8451a2e8446c0bfa09be47623ff044d896540ec4/config.json) selects zero-based target layers 0, 17, 21, 24, 28, 31 and 35. The [upstream feature extractor](https://github.com/J-sandler/DNeo/blob/8449a3ce891f6b3321efafc1e5c0c7e5c40e11c7/src/dneo/reference.py) takes normalized attention inputs. Here, deterministic sine values stand in for those features: two batches, three positions, 36 layers and four hidden coordinates. No target was loaded. Each reference sum uses scalar softmax weights and float64 accumulation; the author module runs on float32 CPU inputs. The BF16 logits come unchanged from the checkpoint before conversion to float32.

| Intervention | Acceptance criterion, fixed before comparison | Observed maximum |
| --- | --- | --- |
| Released logits | Every coordinate in all five layers and eight heads agrees with the per-tap sum within 2e-6 | 3.29e-8 absolute error |
| All logits zero | Same tolerance against the arithmetic mean; output differs from learned routing by more than 1e-3 somewhere | 1.70e-8 error; 0.152107 change |
| Add 8 to allowed tap 0’s logit | Same tolerance against the adjusted reference; change exceeds 1e-3 somewhere | 5.69e-8 error; 0.955485 change |
| Set all 29 excluded logits to +1000; separately add 1000 to their features | Both outputs equal the learned result in every entry | 0 change in each control |

## Repeat on CPU

Run the block in an empty directory with Git, curl, shasum and uv. Tested on macOS arm64, Python 3.12.8. The pinned [checkpoint](https://huggingface.co/J-sandler/Qwen3-4B-DNeo/blob/8451a2e8446c0bfa09be47623ff044d896540ec4/model.safetensors) contains a 9,872-byte safetensors header after its eight-byte length field. Its data offsets locate the 72-byte BF16 logits and 36-byte Boolean mask. The commands fetch just these two byte ranges and check their individual digests. The publisher’s [whole-file SHA-256](https://huggingface.co/J-sandler/Qwen3-4B-DNeo/blob/8451a2e8446c0bfa09be47623ff044d896540ec4/SHA256SUMS) is separate; this probe does not hash the entire checkpoint.

```sh
set -eu
git init -q author
git -C author fetch -q --depth 1 https://github.com/J-sandler/DNeo.git 8449a3ce891f6b3321efafc1e5c0c7e5c40e11c7
git -C author checkout -q --detach FETCH_HEAD
rev=8451a2e8446c0bfa09be47623ff044d896540ec4
hf="https://huggingface.co/J-sandler/Qwen3-4B-DNeo/resolve/$rev"
curl -fsSL "$hf/config.json" -o config.json
for span in 234825436-234825507 1277137190-1277137225; do
    # Allow the redirect response; the digests below check each final payload.
    curl -fsSL --range "$span" --max-filesize 65536 \
        "$hf/model.safetensors?range=$span" -o "part-$span"
done
shasum -a 256 -c <<'SUMS'
c9371489171ede8c8728177234c406671e02123668271574351b467328858a8d  author/src/dneo/modeling_dneo.py
4e81201f4d0a6d00ab00fd7a9b2bf1a444a5d05d6b58411e82541d3a4cbfe862  config.json
7c4a62f5c13a1829edcb13ad9b3267e91a1df57464cc74e0f4d2edc9bcfdf6f9  part-234825436-234825507
440278935401f019b973ad2ea9bacbd54efcdbf88cd5838e26b783d89de64212  part-1277137190-1277137225
SUMS
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.11.0 transformers==5.8.1
PYTHONPATH=author/src .venv/bin/python - <<'PY'
if not __debug__:
    raise SystemExit("DNeo verification requires assertions. Unset PYTHONOPTIMIZE and run without -O or -OO.")

import json
import math
from pathlib import Path

import torch
from dneo.configuration_dneo import DNeoConfig
from dneo.modeling_dneo import Conditioner

cfg = DNeoConfig(**json.loads(Path("config.json").read_text()))
taps = [0, 17, 21, 24, 28, 31, 35]
assert cfg.shared_layer_mofa and cfg.target_layer_ids == taps
route = Conditioner(cfg).eval().requires_grad_(False)
def tensor(name, dtype):
    return torch.frombuffer(bytearray(Path(name).read_bytes()), dtype=dtype)

scores = tensor("part-234825436-234825507", torch.bfloat16).float()
mask = tensor("part-1277137190-1277137225", torch.bool)
assert mask.nonzero().flatten().tolist() == taps
assert torch.equal(route.shared_mofa_candidate_mask, mask)
assert list(route.router_logits.shape) == [1, 1, 36]
x = torch.arange(2*3*36*4, dtype=torch.float32).sin().reshape(2, 3, 36, 4)

def run(s, features):
    route.router_logits.copy_(s.reshape(1, 1, 36))
    contexts = route(features)
    assert len(contexts) == 5 and all(c.shape == (2, 3, 8, 4) for c in contexts)
    return torch.stack(contexts)

def reference(s):
    # Only visit listed taps. Compute their weights and sum in float64.
    w = [math.exp(float(s[i]) - max(float(s[t]) for t in taps)) for i in taps]
    return sum(x[:, :, i].double() * (v / sum(w)) for i, v in zip(taps, w))

def check(name, result, ref):
    error = (result - ref[None, :, :, None, :]).abs().max().item()
    print(f"{name}: max absolute error {error:.3g}")
    assert error <= 2e-6

learned = run(scores, x)
check("learned", learned, reference(scores))
uniform = run(torch.zeros_like(scores), x)
check("uniform", uniform, x[:, :, taps].double().mean(dim=2))
boost = scores.clone()
boost[taps[0]] += 8
shifted = run(boost, x)
check("boost tap 0", shifted, reference(boost))
for label, a, b in [("learned vs uniform", learned, uniform),
                    ("boost vs learned", shifted, learned)]:
    delta = (a - b).abs().max().item()
    print(f"{label}: max change {delta:.6f}")
    assert delta > 1e-3
changed = x.clone()
changed[:, :, ~mask] += 1000
assert torch.equal(run(scores.masked_fill(~mask, 1000), x), learned)
assert torch.equal(run(scores, changed), learned)
print("excluded logits and excluded features: both unchanged")
PY
```

## What remains open

The CPU result covers static layer routing for finite constructed inputs. It does not test target feature capture, rejection memory, draft tokens, training, export, GPU parity, acceptance or latency. A next correctness check would compare the **actual normalized taps** on identical token IDs before examining full-model outputs. The authors’ [published throughput table](https://github.com/J-sandler/DNeo/blob/8449a3ce891f6b3321efafc1e5c0c7e5c40e11c7/BENCHMARKS.md) measures an earlier per-layer-router checkpoint; those numbers do not describe this shared gate.

The [author repository](https://github.com/J-sandler/DNeo/blob/8449a3ce891f6b3321efafc1e5c0c7e5c40e11c7/LICENSE) is MIT-licensed. The checkpoint [NOTICE](https://huggingface.co/J-sandler/Qwen3-4B-DNeo/blob/8451a2e8446c0bfa09be47623ff044d896540ec4/NOTICE) distinguishes MIT model code, Apache-2.0 draft weights and separate upstream terms for Qwen components. The commands fetch upstream artifacts directly. This guide distributes neither their source nor their tensors.

## Reduced routing control

The independent [shared router](method.py) mixes the normalized attention
inputs and broadcasts one result across KV heads. The returned view shares
storage. As in the author's shared mode, reuse it across layers. With the
released logits and mask, five author outputs matched the local result exactly
on CPU for both FP32 and BF16 inputs of shape [2,16,36,48] drawn from a unit
normal distribution. This tests routing, not a Qwen forward.

For the small-model test, take normalized inputs to layers 0, 14, 17, 20,
23, 25 and 29 of SmolLM2-135M. Mix them with seven learned logits initialized
at zero. Use one resulting vector per token as input to the [width-144
DFlash draft](../narrowspec/README.md#training-results). This tests the
routing mechanism in a reduced DFlash backbone. It omits DNeo's other
components, including rejection memory.

| Evaluation | Fixed uniform | Learned | Reset after training |
| --- | ---: | ---: | ---: |
| 128 validation prefixes | 27 / 13 / 32 | 30 / 12 / 34 | 29 / 12 / 34 |
| 512 test prefixes | 114 / 96 / 131 | 111 / 95 / 128 | 111 / 95 / 130 |

See [matched training controls](../dynadflash/README.md#matched-training-controls)
for the schedule and metric. The learned router fell below the fixed uniform
control for all three seeds on test. The differences are small and provide
no evidence to prefer this intervention on the reduced model.
