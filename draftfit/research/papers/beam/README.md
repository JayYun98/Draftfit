# Beam DFlash2: checkpoint layout and window-boundary parity

The [Beam Model Technical Report](https://arxiv.org/abs/2611.26358v1) describes a DFlash2 drafter that shares its target’s embeddings and vocabulary head. **The ordinary Draftfit checkpoint loader rejects the published architecture name.** An explicit CPU adapter in this guide matched a separate reference calculation on a small five-layer forward. It does not install a loader or run Beam inference.

## Blocker / Repair / Verification

- **Blocker:** the bundled MiniCPM DFlash2 config loads; the [unchanged Beam config](https://huggingface.co/reflection/Beam-1.0-501B-A23B-DFlash2/blob/163b276be744c8ce2b8385ea85de54edb3088211/config.json) fails at architecture registration. A name change cannot check tensor layout, target taps or attention semantics.
- **Repair tried:** construct a local DFlash2 instance explicitly. Compare its parameter names and shapes on the meta device against the actual safetensors header. All **81/81** released tensors have direct counterparts; no QKV packing is needed for Draftfit’s split projections. The reference concatenates Q/K/V and gate/up as in the [vLLM TP=1 mapping](https://github.com/vllm-project/vllm/blob/1fd30e4f6e8fd621ac68cf44fb36bfe710646a69/vllm/models/beam/nvidia/dflash2.py). Strictly load a reduced state by those names. Omission of the fusion weight must fail.
- **Verification:** feed the same synthetic target taps (4, 16, 28, 40, 46), embeddings and head to both arms. The package uses its dense non-causal block mask. The FP32 reference enumerates each query’s visible keys from position `max(0, query - 4096 + 1)` through the block end. It runs the pinned [vLLM CPU convolution and selector edge functions](https://github.com/vllm-project/vllm/blob/1fd30e4f6e8fd621ac68cf44fb36bfe710646a69/vllm/model_executor/models/qwen3_dflash2.py); attention, packing and residual computation are independent CPU calculations. This does not execute a vLLM worker.

| Prefix tokens | Max absolute logit error | Max absolute selector edge error | Greedy proposals, both arms |
| ---: | ---: | ---: | --- |
| 4,095 | 1.43e-6 | 1.43e-6 | 21, 18, 13 |
| 4,096 | 9.54e-7 | 9.54e-7 | 21, 18, 13 |
| 4,097 | 1.91e-6 | 1.43e-6 | 21, 18, 13 |

The preset gate required errors below 2e-4, identical top-three candidate sets and the same three-step greedy walk. Scores are compared by token ID for every predecessor, including candidates off the greedy path. At 4,097 tokens, removing the window changed logits by 0.004208; reversing tap order changed them by 0.282184 (required >1e-6). In a constructed near-tie, the unary winner was token 19; the conditional selector chose token 8. The nine agreeing proposal positions measure **reference parity**, not acceptance by the 501B target.

## Repeat on CPU

Use an empty directory, a POSIX shell, Git, curl, shasum and uv. Tested on macOS arm64 with Python 3.12.8. The probe keeps Beam’s five layers, tap order, window and logit cap but reduces widths, vocabulary, block length and selector size. It reads the header and two byte ranges of [Reflection’s BF16 draft](https://huggingface.co/reflection/Beam-1.0-501B-A23B-DFlash2/tree/163b276be744c8ce2b8385ea85de54edb3088211). Only the first four ranks of the first 32 predecessor and successor rows enter the tiny forward. The remaining weights, target tables and taps are constructed. No full weight file, GPU or prompt is required.

```sh
set -eu
git init -q draftfit-src
git -C draftfit-src fetch -q --depth 1 https://github.com/JayYun98/Draftfit.git 1d7484841f917654b7deb73044e87f2c1af6c8b1
git -C draftfit-src checkout -q --detach FETCH_HEAD
cp draftfit-src/configs/minicpm5-2b-dflash2.json native.json
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --no-deps ./draftfit-src
uv pip install --python .venv/bin/python torch==2.11.0 transformers==5.8.1 safetensors==0.8.0 'pydantic>=2,<3'
hf=https://huggingface.co/reflection/Beam-1.0-501B-A23B-DFlash2/resolve/163b276be744c8ce2b8385ea85de54edb3088211
curl -fsSL "$hf/config.json" -o beam.json
for pair in 'hdr 0-65535' 'predecessor.bin 2630392-2646775' 'successor.bin 80421624-80438007'; do
    set -- $pair
    curl -fsSL --range "$2" --max-filesize 131072 "$hf/model.safetensors?range=$2" -o "$1"
done
curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm/1fd30e4f6e8fd621ac68cf44fb36bfe710646a69/vllm/model_executor/models/qwen3_dflash2.py -o qwen.py
shasum -a 256 -c <<'SUMS'
baf609fba9dd9c8c42b5dd49deff50ee52d515ff8a25758ba166607b1385648b  beam.json
5405f6f6d36f6cda727230e346eb47827fa69a4a576e2337c2ce307cfe61ee62  hdr
b876200aa1db59c280f72f3ac356f389b51dd7df0fa2a9802ac98d2a042074ea  predecessor.bin
f61d9cc799aad5e9dd2dbb6832f16fc71bbe4f484b6b5430240420193ac0e976  successor.bin
ad979f22cd9bfeae8ee4ba640ac4f26f319264f915e8af869f693c5b9363137f  qwen.py
SUMS
cat > check_beam.py <<'PY'
import ast, json, struct
from pathlib import Path
import torch
import torch.nn.functional as F
from draftfit.training.model_loading import load_draft_config_source as load_config
from draftfit.modeling.draft.dflash2 import DFlash2Config, DFlash2DraftModel
from draftfit.modeling.draft.dflash import extract_context_feature
from draftfit.algorithms.common.dflash_family_model import create_dflash_sdpa_mask

def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)

torch.manual_seed(26358)
torch.set_num_threads(1)
torch.set_grad_enabled(False)
raw = json.loads(Path("beam.json").read_text())
check(load_config("native.json").architectures == ["DFlash2DraftModel"], "native loader")
try:
    load_config("beam.json")
except ValueError as e:
    check("draft architecture 'DFlash2BeamDraftModel' is not registered" in str(e), str(e))
else:
    raise RuntimeError("Beam loader changed; reassess")
# Private instance, explicitly select DFlash2; do not modify the registry.
def model(cfg):
    c = DFlash2Config(**cfg)
    c._attn_implementation = "eager"
    return DFlash2DraftModel(c).eval()

b = Path("hdr").read_bytes()
n = struct.unpack_from("<Q", b)[0]
header = json.loads(b[8:8+n])
header.pop("__metadata__")
with torch.device("meta"):
    schema = model(raw).state_dict()
check({k:list(v.shape) for k,v in schema.items()} ==
      {k:v["shape"] for k,v in header.items()}, "checkpoint key/shape mismatch")
check(all(v["dtype"] == "BF16" for v in header.values()), "released tensor type")
taps = [4,16,28,40,46]
check(raw["dflash_config"]["target_layer_ids"] == taps and raw["sliding_window"] == 4096, "layout")
cfg = dict(raw, hidden_size=16, intermediate_size=32, head_dim=4, num_attention_heads=4,
           num_key_value_heads=2, vocab_size=32, draft_vocab_size=32, pad_token_id=0,
           eos_token_id=30, dflash_config=dict(raw["dflash_config"], mask_token_id=31,
           block_size=4, conv_group_size=8, selector_top_k=3, selector_rank=4))
m = model(cfg)
# Generate by released tensor name, not by local state iteration order.
S = {}
for k in sorted(header):
    shape = m.state_dict()[k].shape
    v = torch.randn(shape) * 0.12
    if "norm.weight" in k:
        v += 1
    if k.endswith("base_kernel"):
        v[:, 0] += 1
    S[k] = v
for side in ("predecessor","successor"):
    blob = bytearray(Path(side+".bin").read_bytes())
    S["candidate_selector."+side+"_codebook"] = torch.frombuffer(
        blob, dtype=torch.bfloat16).reshape(32,256)[:, :4].float().contiguous()
m.load_state_dict(S, strict=True)
try:
    m.load_state_dict({k:v for k,v in S.items() if k!="fc.weight"}, strict=True)
except RuntimeError as e:
    check("Missing key" in str(e) and "fc.weight" in str(e), str(e))
else:
    raise RuntimeError("missing fc accepted")

# Run the two unmodified CPU helpers from a digest-checked, pinned Apache-2.0 file.
scope = {"torch":torch, "F":F}
tree = ast.parse(Path("qwen.py").read_text())
for name in ("_grouped_conv", "_score_edges_reference"):
    fn, = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == name]
    exec(compile(ast.Module([fn], []), "qwen.py", "exec"), scope)

def rms(x, w):
    return x * (x.square().mean(-1,keepdim=True)+1e-6).rsqrt() * w

def rope(x, pos):
    phase = pos[:,None] * torch.tensor([1.,0.01])
    a,b = x.chunk(2,-1)
    c,s = phase.cos()[:,None],phase.sin()[:,None]
    return torch.cat((a*c-b*s,b*c+a*s),-1)

def reference(features, noise):
    # Packed QKV and gate/up, as at TP=1. Attend by slicing keys, no dense mask.
    ctx = rms(F.linear(features, S["fc.weight"]), S["hidden_norm.weight"])
    L = len(ctx)
    x = noise
    for i in range(5):
        prefix = f"layers.{i}."
        def w(k): return S[prefix+k]
        def pre(x, stage, norm):
            z = rms(x, w(norm+".weight"))
            key = stage+"_conv."
            d = F.linear(z,w(key+"kernel_projection.weight")).reshape(4,2,2,2)
            base = w(key+"base_kernel")
            conv = scope["_grouped_conv"]
            return conv(z,d[:,0],base[0],4,2,8,2), lambda y:conv(y,d[:,1],base[1],4,2,8,2)
        z, finish = pre(x,"attention","input_layernorm")
        qkv = torch.cat([w("self_attn."+k+"_proj.weight") for k in "qkv"])
        q,k,v = F.linear(torch.cat([ctx,z]),qkv).split([16,8,8],-1)
        pos = torch.arange(L+4)
        q = rope(rms(q[-4:].reshape(4,4,4),w("self_attn.q_norm.weight")),pos[-4:])
        k = rope(rms(k.reshape(-1,2,4),w("self_attn.k_norm.weight")),pos).repeat_interleave(2,1)
        v = v.reshape(-1,2,4).repeat_interleave(2,1)
        out = []
        for j in range(4):
            start = max(0,L+j-4096+1)
            p = torch.einsum("hd,thd->ht",q[j],k[start:]).mul(0.5).softmax(-1)
            out.append(torch.einsum("ht,thd->hd",p,v[start:]).flatten())
        x = x + finish(F.linear(torch.stack(out),w("self_attn.o_proj.weight")))
        z, finish = pre(x,"mlp","post_attention_layernorm")
        gate,up = F.linear(z,torch.cat([w("mlp.gate_proj.weight"),w("mlp.up_proj.weight")])).chunk(2,-1)
        x = x + finish(F.linear(F.silu(gate)*up,w("mlp.down_proj.weight")))
    return rms(x,S["norm.weight"])

# Mock target outputs indexed by tap ID; no real target model or prompt.
bank = {i:torch.randn(1,4097,16) for i in taps}
emb, vocab = torch.randn(32,16),torch.randn(32,16)
anchor = 7
noise = emb[[anchor,31,31,31]]
def logits(x): return 30*(F.linear(x,vocab)/30).tanh()
for L in (4095,4096,4097):
    states = [None]*53
    for i in taps: states[i+1] = bank[i][:,:L]
    feats = extract_context_feature(states,taps)
    ref = reference(torch.cat([bank[i][0,:L] for i in taps],-1),noise)
    mask = create_dflash_sdpa_mask(torch.tensor([[L]]),torch.tensor([[True]]),
        L,4,torch.device("cpu"),is_causal=False,sliding_window=4096)
    def forward(f,mask):
        return m(position_ids=torch.arange(L+4)[None], attention_mask=mask,
                 target_hidden=f,noise_embedding=noise[None])[0]
    h = forward(feats,mask)
    local, expected = logits(h)[1:],logits(ref)[1:]
    err = (local-expected).abs().max().item()
    unary,ids = expected.topk(3,dim=-1)
    scores = scope["_score_edges_reference"](S["candidate_selector.predecessor_codebook"],
        S["candidate_selector.successor_codebook"],ids[None],unary[None],
        F.linear(ref[1:],S["candidate_selector.hidden_projection.weight"])[None],
        torch.tensor([anchor]),3)[0]
    max_edge = 0.
    path, truth = [], []
    for j in range(3):
        prev = [anchor]*3 if j==0 else ids[j-1].tolist()
        row = 0 if j==0 else prev.index(truth[-1])
        truth.append(int(ids[j,scores[j,row].argmax()]))
        chosen_prev = anchor if j==0 else path[-1]
        local_row = 0 if j==0 else prev.index(chosen_prev)
        for k,pred in enumerate(prev):
            sc, tok = m.score_candidates(h[j+1],local[j],torch.tensor(pred))
            check(set(tok.tolist())==set(ids[j].tolist()), "top-k mismatch")
            ix = [tok.tolist().index(int(t)) for t in ids[j]]
            diff = (sc[ix]-scores[j,k]).abs().max().item()
            check(diff < 2e-4,"edge parity")
            max_edge = max(max_edge,diff)
            if k == local_row:
                path.append(int(tok[sc.argmax()]))
    check(err < 2e-4 and path==truth, "logits or path")
    print(f"prefix {L}: logits {err:.3g}, edges {max_edge:.3g}, proposal {path}")
    if L==4097:
        # Arrange close unary scores so that the real codebook term changes the winner.
        sel = m.candidate_selector
        bias = sel.successor_codebook @ (sel.predecessor_codebook[anchor] * sel.hidden_projection(h[1]))
        lo,hi = int(bias.argmin()),int(bias.argmax())
        u = torch.full((32,), -100.)
        u[hi],u[lo] = 0.,float((bias[hi]-bias[lo])/2)
        val,tok = m.score_candidates(h[1],u,torch.tensor(anchor))
        check(lo != hi and int(u.argmax())==lo and int(tok[val.argmax()])==hi,"selector insensitive")
        print(f"near-tie control: unary {lo}, conditional {hi}")
        from safetensors.torch import save_file
        save_file(S, "tiny-state.safetensors")
        save_file({"features":feats, "embeddings":emb, "head":vocab,
                   "anchor":torch.tensor(anchor), "logits":expected.contiguous(),
                   "candidate_ids":ids.contiguous(), "edges":scores.contiguous(),
                   "path":torch.tensor(truth)}, "boundary.safetensors")
        Path("tiny-config.json").write_text(json.dumps(cfg))
        for label,f,msk in [("no window",feats,torch.ones_like(mask)),
                ("reverse taps",extract_context_feature(states,taps[::-1]),mask)]:
            delta = (logits(forward(f,msk))[1:]-local).abs().max().item()
            check(delta>1e-6,label+" not detected")
            print(f"{label}: logit change {delta:.6g}")
print(f"{len(schema)} keys/shapes matched; strict missing-key rejection passed")
PY
.venv/bin/python check_beam.py
```

## Remaining acceptance condition

**Native Beam parity remains blocked.** The probe uses FP32 and synthetic positions. It does not measure trained proposal quality, target verification, BF16 kernel rounding, TP sharding, cache reuse, training, export, throughput or latency. The accepted scope is the local CPU mapping only.

For another FP32 implementation, the recipe leaves `tiny-config.json`, `tiny-state.safetensors` and `boundary.safetensors`. On the 4,097-token case, feed the saved features, head and embeddings, with query IDs `[7,31,31,31]` at positions 4,097–4,100. Export the final three post-cap logits, candidate IDs, all predecessor/successor edge scores and realized greedy IDs as `candidate.safetensors`. Order both candidate axes by the reference token IDs (first predecessor is the repeated anchor). Then run:

```sh
.venv/bin/python - <<'PY'
import torch
from safetensors.torch import load_file
ref, actual = map(load_file, ["boundary.safetensors", "candidate.safetensors"])
for k in ("logits", "edges", "candidate_ids", "path"):
    if actual[k].shape != ref[k].shape:
        raise ValueError(k + " shape mismatch")
    if k in ("logits", "edges"):
        torch.testing.assert_close(actual[k], ref[k], rtol=0, atol=2e-4, equal_nan=False)
    elif not torch.equal(actual[k], ref[k]):
        raise ValueError(k + " IDs differ")
print("matched supplied FP32 boundary capture")
PY
```

A matching independent capture is the next gate; the reference file itself is not that capture. A native BF16 test also needs a rounding-matched reference and its own tolerance before claiming runtime parity.

**Provenance (December 9, 2026).** The [v1 report](https://arxiv.org/abs/2611.26358) lists CC BY-SA 4.0 and no withdrawal. Reflection’s [draft card](https://huggingface.co/reflection/Beam-1.0-501B-A23B-DFlash2/blob/163b276be744c8ce2b8385ea85de54edb3088211/README.md) and [target card](https://huggingface.co/reflection/Beam-1.0-501B-A23B/blob/c44fcf32af1019a6d7761d9bf3488dfec85d0b82/README.md) declare Apache-2.0. The target pin identifies the inspected repository revision; no target weights were loaded. The [engine license](https://github.com/vllm-project/vllm/blob/1fd30e4f6e8fd621ac68cf44fb36bfe710646a69/LICENSE) is Apache-2.0. The pin identifies the inspected implementation, not the paper’s benchmark commit. The recipe fetches upstream artifacts; this guide distributes neither their source files nor their weights.
