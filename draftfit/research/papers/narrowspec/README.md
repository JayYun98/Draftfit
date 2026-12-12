# NarrowSpec: does a narrow DFlash draft survive a save and reload?

**Yes on a small, randomly initialized CPU model.** We ran the first author’s narrow [SpecForge DFlash model](https://github.com/sgl-project/SpecForge/blob/d1f9b44d4115e36ed1a06be9d0b99e900a11569b/specforge/modeling/draft/models/dflash.py) with a 16-wide residual stream and 32-wide target tables. All 512 logits were bit-identical after a strict reload and rebinding the target tables. A separately serialized 16-wide vocabulary head differed from the original path by at most **2.09e-7** and gave the same eight greedy IDs.

## Train and check the Draftfit block

[WidthDraft](method.py) uses the native Qwen3 DFlash backbone with bias-free input and output adapters. The context projection reads every target tap at full width. The final RMSNorm runs before the output adapter. At equal widths, both adapters are identities. The caller supplies the target embeddings and bias-free readout. The research state dictionary contains the body and adapters only; it is not an upstream checkpoint format.

Run `python -m unittest draftfit.research.tests.test_narrowspec`. The [tests](../../tests/test_narrowspec.py) check native equal-width parity, strict reload, a missing adapter, folded logits and gradients. For a single unpadded block with target-width embeddings, concatenated context taps and combined context-plus-block positions:

```python
from draftfit.research.papers.narrowspec.method import WidthDraft

draft = WidthDraft(config, target_width=576)
hidden = draft(embeddings, context, positions)
logits = hidden @ readout.T
normalized = draft.block_states(embeddings, context, positions)
folded_logits = normalized @ draft.folded_weight(readout).T
```

### Training results

We trained 18 one-layer drafts on CPU with a frozen [SmolLM2-135M target](../draft_calibration/README.md#run-the-experiment). Each cell counts correct greedy proposals through the first mismatch (exclusive) or EOS (inclusive), excluding the target bonus. Each seed used the same 128 validation prefixes. No untrained draft accepted a first proposal.

| Draft width | Trainable parameters | 192 steps, seeds 17 / 29 / 43 | Total | 576 steps, same seeds | Total |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 576 | 3,873,120 | 20 / 16 / 17 | 53 | 12 / 33 / 37 | 82 |
| 288 | 1,549,536 | 18 / 13 / 20 | 51 | 27 / 36 / 20 | 83 |
| 144 | 595,104 | 21 / 17 / 10 | 48 | 36 / 34 / 27 | 97 |

The smallest draft used 84.6% fewer trainable parameters, excluding target tables. Its relative acceptance changed direction across schedules and seeds. The longer run also changed the learning-rate schedule. These results do not establish a preferred width, equivalent quality or a speed gain.

Use [WikiText2 raw and the validation row IDs](../../../../docs/research/results/causal-losses-20261212.md#controlled-inputs-and-updates) from the causal comparisons (`draft_validation`). Shuffle training row indices with Python `random.Random(23835)`, strip text, skip headings starting with `=` and rows shorter than 200 characters. Keep the first 384 distinct 16-token prefixes without validation overlap. Tokenize without special tokens. Read target layers 0, 15 and 29. Feed the target's greedy bonus and three placeholders (ID 0) through its embedding, then predict the next three target-greedy tokens in parallel. No future target token is an input. The combined context and block positions are 0–19.

Use SDPA, head dimension 48, width/48 query heads, width/144 KV heads, MLP dimension twice the width and a block size of four. Minimize cross entropy against greedy IDs through EOS, batch four. Generate each epoch's order using successive `torch.randperm` calls from one generator per seed. AdamW uses weight decay 0.01 and gradient clipping at 1. The two-epoch run uses 0.001 throughout. The six-epoch follow-up warms up linearly to 0.001 for 24 updates and decays to zero with a cosine schedule.

On macOS CPU (Torch 2.11.0, Transformers 5.8.1), strict in-memory state reload preserved each endpoint's last-batch hidden outputs exactly. The ordinary and folded heads agreed on greedy IDs at all 384 held-out positions per endpoint. The largest absolute logit difference was 4.39e-5. This exceeds the smaller random fixture's 2e-5 threshold below; exact greedy agreement does not imply floating-point equality. No production export, serving parity or timing test ran.

## What was compared

[Valliappan et al., NarrowSpec (v1)](https://arxiv.org/html/2611.23835v1) narrow the residual stream. At its input, an adapter maps target-width embeddings to draft width. A separate projection reads the concatenated target features. At its output, let `z` be the **already normalized** draft vector, `A` the bias-free output adapter and `W` the frozen target head. The two-stage readout is `W(Az)`; a head with weights `W @ A` computes the same linear map on `z`. Moving normalization between the two projections changes that map.

| CPU gate fixed before the comparison | Required | Observed |
| --- | --- | --- |
| Frozen head-only fixture, widths 8 and 4 vs target width 16 | Fold error <1e-12 in FP64 and <2e-5 in FP32; misplaced norm changes logits by >0.1 | Worst errors 1.42e-14 and 5.72e-6; smallest wrong-norm difference 14.39 |
| Fresh model built from saved config; strict disk reload of all draft tensors | Identical logits with the same IDs, context and rebound target tables | 27 draft tensors; 512/512 logits identical |
| Reload folded head, apply to the reloaded backbone’s final norm | Maximum absolute error <2e-5; identical greedy IDs | 2.09e-7; 8/8 IDs |
| Omit the output adapter; load narrow state into full-width model; negate folded weights | Strict load rejects each invalid state for the expected reason; negation moves logits by >0.1 | Both rejected; negation changed logits by 2.52 |

The first row repeats an algebra check with fixed inputs. The other rows execute the actual two-layer DFlash backbone, including attention and the MLP. The [upstream test config](https://github.com/sgl-project/SpecForge/blob/d1f9b44d4115e36ed1a06be9d0b99e900a11569b/tests/test_config/draft_fixtures.py) keeps the attention geometry and MLP width fixed while narrowing the residual stream. The fixture supplies two target taps, two batches and four draft positions per batch. It does not simulate a trained target.

## Reproduce

Run in an empty directory with Git and uv. The script fetches the unmodified source and uses its public model builder and [test inputs](https://github.com/sgl-project/SpecForge/blob/d1f9b44d4115e36ed1a06be9d0b99e900a11569b/tests/test_modeling/test_canonical_dflash.py). The comparison and negative controls below are independent of upstream test assertions. Tested on macOS arm64, CPython 3.12.8, eager CPU and FP32 for the model. The small CPU dependency set below differs from the upstream training environment. The script writes a config and two safetensors files; they are experiment artifacts, not an SGLang export.

```sh
set -eu
git init -q specforge-src
rev=d1f9b44d4115e36ed1a06be9d0b99e900a11569b
git -C specforge-src fetch -q --depth 1 https://github.com/sgl-project/SpecForge.git "$rev"
git -C specforge-src checkout -q --detach FETCH_HEAD
test "$(git -C specforge-src rev-parse HEAD)" = "$rev"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.11.0 transformers==5.8.1 safetensors==0.8.0
cat > check_narrow.py <<'PY'
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from specforge.config.draft.codec import decode_config, encode_config
from specforge.modeling import build_draft_model
from tests.test_config.draft_fixtures import draft_config, narrow_draft_config
from tests.test_modeling.test_canonical_dflash import inputs_for

def require(ok, message):
    if not ok:
        raise ValueError(message)

def must_reject(cfg, weights, fragment):
    try:
        build_draft_model(cfg).load_state_dict(weights, strict=True)
    except RuntimeError as exc:
        require(fragment in str(exc), f"unexpected rejection: {exc}")
        return
    raise ValueError(f"strict loader accepted invalid state: {fragment}")

# Replay the head-only fixture separately; reset the seed before building the model.
torch.manual_seed(23835)
for d in (8, 4):
    h, a, w = [torch.randn(*shape, dtype=torch.float64)
               for shape in [(3, 5, d), (16, d), (23, 16)]]
    for dt, tol in [(torch.float64, 1e-12), (torch.float32, 2e-5)]:
        x, A, W = [t.to(dt) for t in (h, a, w)]
        lin, rms = torch.nn.functional.linear, torch.nn.functional.rms_norm
        z = rms(x, (d,), eps=1e-6)
        ref = lin(lin(z, A), W)
        delta = (lin(z, W @ A) - ref).abs().max().item()
        wrong = (lin(rms(lin(x, A), (16,), eps=1e-6), W) - ref).abs().max().item()
        require(delta < tol and wrong > 0.1, "head-only control")
        print(f"head only D={d} {dt}: {delta:.3g}; wrong norm {wrong:.3g}")

torch.manual_seed(23835)
torch.set_num_threads(1)
torch.set_grad_enabled(False)
cfg = narrow_draft_config()
m = build_draft_model(cfg).eval()
tables = {k: torch.randn(64, 32) for k in cfg.target_bindings}
def bind(model):
    for k, t in tables.items():
        getattr(model, k).load_target_weight(t)

bind(m)
args = inputs_for(cfg)
require(m.input_adapter.weight.shape == (16, 32) and
        m.output_adapter.weight.shape == (32, 16) and
        m.fusion.fc.weight.shape == (16, 64), "adapter or tap dimensions")
original = m(*args).logits
require(original.shape == (2, 4, 64) and torch.isfinite(original).all(), "reference")
# Disk format for this experiment, independent of a serving exporter.
Path("draft.json").write_text(json.dumps(encode_config(cfg)))
save_file(m.state_dict(), "draft.safetensors")
save_file({"weight": tables["lm_head"] @ m.output_adapter.weight}, "fold.safetensors")

restored_cfg = decode_config(json.loads(Path("draft.json").read_text()))
weights = load_file("draft.safetensors")
require(not ({"embed_tokens.weight", "lm_head.weight"} & weights.keys()), "bound table leaked")
restored = build_draft_model(restored_cfg).eval()
restored.load_state_dict(weights, strict=True)
bind(restored)
norm = []
hook = restored.backbone.final_norm.register_forward_hook(lambda mod, args, out: norm.append(out))
reloaded = restored(*args).logits
hook.remove()
require(torch.equal(original, reloaded), "ordinary head changed after strict reload")
require(len(norm) == 1 and norm[0].shape == (2, 4, 16), "final norm boundary")

head = torch.nn.Linear(16, 64, bias=False)
head.load_state_dict(load_file("fold.safetensors"), strict=True)
folded = head(norm[0])
error = (folded-original).abs().max().item()
ids = (folded.argmax(-1) == original.argmax(-1)).sum().item()
require(error < 2e-5 and ids == 8, "fold changed logits or greedy IDs")

missing = dict(weights)
del missing["output_adapter.weight"]
must_reject(restored_cfg, missing, 'Missing key(s) in state_dict: "output_adapter.weight"')
must_reject(draft_config(), weights, "size mismatch")
head.weight.neg_()
bad = (head(norm[0])-original).abs().max().item()
require(bad > 0.1, "undetected sign error")
print(f"{len(weights)} draft tensors; strict reload exact; folded error {error:.8g}; IDs {ids}/8")
print(f"missing adapter and full-width reload rejected; sign-flip error {bad:.8g}")
PY
PYTHONPATH=specforge-src .venv/bin/python check_narrow.py
```

## Sources, rights and remaining gate

As of December 12, 2026, the [arXiv record](https://arxiv.org/abs/2611.23835) lists v1, with no withdrawal and a CC BY 4.0 paper license. The first author’s Model Optimizer work has merged. [Its width contract](https://github.com/NVIDIA/Model-Optimizer/blob/b8820e639ee18b4af681c0948e64c388e53e7736/examples/speculative_decoding/doc/dflash.md#L199) keeps context taps at target width and excludes DFlash2. We implemented that layout independently. Only the SpecForge code ran as an upstream reference:

| Author change | Revision inspected | License at that revision |
| --- | --- | --- |
| [SpecForge #1259](https://github.com/sgl-project/SpecForge/pull/1259), model and export changes | `d1f9b44d4115e36ed1a06be9d0b99e900a11569b` | [MIT](https://github.com/sgl-project/SpecForge/blob/d1f9b44d4115e36ed1a06be9d0b99e900a11569b/LICENSE) |
| [SGLang #54229](https://github.com/sgl-project/sglang/pull/54229), serving with both adapters; folded head explicitly outside that PR | `bd9c9b2f030fca7b5fec15b94727cf847ea4a623` | [Apache-2.0](https://github.com/sgl-project/sglang/blob/bd9c9b2f030fca7b5fec15b94727cf847ea4a623/LICENSE) |
| [NVIDIA Model Optimizer #3738](https://github.com/NVIDIA/Model-Optimizer/pull/3738), narrow training and export | `b8820e639ee18b4af681c0948e64c388e53e7736` | [Apache-2.0 with third-party notices](https://github.com/NVIDIA/Model-Optimizer/blob/b8820e639ee18b4af681c0948e64c388e53e7736/LICENSE) |

We did not identify a downloadable, author-attributed **trained narrow checkpoint** tied to the paper in its linked resources or the inspected PRs. The full-width public baselines are not substitutes. To test a trained artifact, pin its config, narrow weights and matching target tables; strictly reload the narrow state, then repeat the folded-vs-unfolded comparison on identical real target features. That gate remains open. This guide does not add a Draftfit CLI method or establish training, export, serving, quantized parity, acceptance length or speed. DFlash2 and EAGLE-3 were not tested.
