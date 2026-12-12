# D-REAL training on draft-sampled prefixes

Use the [research recipe](../../../../examples/configs/research/dreal-train.yaml) to train a local causal draft with a frozen teacher.
The [PyTorch loss and sampler](method.py) also work independently. The [training probe](probe.py) runs without model files.

[Find papers by task](../README.md) · [Verification index](../../README.md)

## Train and resume on CPU

Use the [two pinned SmolLM2 snapshots](../draft_calibration/README.md#run-the-experiment).
The example uses two short token sequences to check the update, not to estimate quality.
Replace `anchors` with lists of unpadded token IDs from your shared tokenizer for your own run.
Every update uses all anchors once. The trainer scores one anchor at a time and averages the losses.
It loads local safetensors in FP32, freezes the target and updates the full draft with AdamW.

```sh
python -m draftfit.research -c examples/configs/research/dreal-train.yaml --plan
python -m draftfit.research -c examples/configs/research/dreal-train.yaml
python -m draftfit.research -c examples/configs/research/dreal-train.yaml \
  resume_from=outputs/research-dreal steps=4 output_dir=outputs/research-dreal-resumed
```

Use a new output directory for each run. `steps` is the absolute endpoint.
The second run performs updates 3 and 4. Keep the same CPU runtime, thread count, models and input order.
Inspect `result.json` for losses, gradient norms and the digest of `training.pt`.
The checkpoint contains the draft, optimizer and next draft paths, including token IDs, sampled log probabilities and EOS masks.
The trainer checks the file digest and input identities, then regenerates the pending paths before it updates the draft.
The frozen teacher scores those draft paths directly. No verifier bonus or corrective token enters the loss.

This is a standalone research trainer for causal language models. It does not load DSpark or DFlash2 blocks,
consume packed offline captures or export a serving bundle.

## Run the CPU probe

Run these commands from a source checkout with PyTorch installed:

```sh
nice -n 15 env PYTHONPATH="$PWD" OMP_NUM_THREADS=1 python -m draftfit.research.papers.dreal.probe
nice -n 15 env PYTHONPATH="$PWD" OMP_NUM_THREADS=1 python -m unittest -v draftfit.research.tests.test_dreal
```

The probe trains a five-token bigram draft against a frozen random bigram teacher. Each of eight SGD steps draws fresh three-token paths for 20 anchors. The JSON report includes the last sampled loss and the largest absolute weight change. It also reports the exact expected accepted count before and after training. For each possible anchor, the probe sums the minimum transition masses times one plus the remaining count, then averages over anchors.

On CPU with Python 3.12.8, PyTorch 2.11.0 and seed 21, the count changed from 0.73125 to 0.79146 tokens. This checks the update on the training anchors. It does not measure generalization, greedy acceptance or serving speed.

The [tests](../../tests/test_dreal.py) enumerate all eight paths of a depth-three binary tree. The expected loss and every draft logit gradient must match a separate tree recursion within 1e-12 in float64. A live denominator must preserve the loss and miss at least one gradient by more than 1e-4. Other checks cover replay on a sampled branch, the denominator floor, stale log probabilities, masks and frozen inputs.

## Train with your own causal models

Pass two deterministic functions that map unpadded token IDs `[B, L]` to next-token logits `[B, L, V]`. Use the same vocabulary and token order. Disable dropout during sampling and replay. For models that return an object with a `logits` field, use:

```python
from draftfit.research.papers.dreal import on_policy_loss

draft.eval()
teacher.eval().requires_grad_(False)
for anchors in batches:
    optimizer.zero_grad(set_to_none=True)
    loss = on_policy_loss(
        lambda ids: draft(ids, use_cache=False).logits,
        lambda ids: teacher(ids, use_cache=False).logits,
        anchors,
        horizon=4,
        eos_token_id=eos_id,
    )
    loss.backward()
    optimizer.step()
```

Use an optimizer over the draft parameters only. The sampler draws from the draft softmax without gradients. It records the sampled log probabilities, scores the same prefixes with the frozen teacher and replays the draft with gradients. This reference implementation recomputes full prefixes. It omits the paper's shared KV cache and parallel drafting backbone.

If you already sample draft trajectories, import `dreal_loss` from the same module:

```python
from draftfit.research.papers.dreal import dreal_loss

loss = dreal_loss(
    draft_logits, target_logits,
    proposal_ids=sampled_ids,
    proposal_log_probs=stored_log_probs,
    proposal_mask=mask,
)
loss.backward()
```

Both logits have shape `[B, K, V]`. Position `t` predicts the proposal after the anchor and the first `t` sampled tokens, with indexing starting at zero. Supply long IDs and original floating log probabilities of shape `[B, K]`. The loss rejects active log probabilities that differ from replay by more than 1e-4. This check cannot prove how the path was sampled. Keep the same draft snapshot, anchor, temperature and proposal history until backward.

The optional Boolean mask `[B, K]` selects a nonempty contiguous prefix per row. Count a sampled EOS and ignore later slots. The sampler still draws all K tokens. Exclude anchors, padding, verifier bonuses and corrections. Keep the proposal path even after a verifier rejection. Never select just the accepted tokens. The loss divides by the fixed budget K and averages over rows.

## Which model sampled the path?

[D-REAL, Section 3.2](https://arxiv.org/html/2611.10432v1#S3.SS2) optimizes the expected number of consecutive accepted draft tokens in one stochastic verification round at a fixed context. The anchor and the verifier's bonus or corrective token do not count. [Algorithm 1](https://arxiv.org/html/2611.10432v1#alg1) draws a path from the draft without gradients, then scores that same path again with gradients.

At each prefix, let `p` be the frozen teacher distribution, `q` the differentiable draft distribution, and `b` the draft distribution that sampled the token. Each position contributes its full overlap, `sum(min(p, q))`, multiplied by the survival factors from **earlier** positions. For an earlier sampled token `d`, the factor is `min(p[d], q[d]) / b[d]`. Freeze the stored denominator; keep gradients through the numerator and the overlap. At the sampling snapshot, substituting a live denominator leaves the value unchanged but can change the gradient.

Draftfit's [REAL loss](../real/README.md) takes **target-sampled** paths. [PR #12](https://github.com/JayYun98/Draftfit/pull/12) integrated that comparator. Its training results and source license belong to REAL.

The default denominator floor of 1e-8 follows [Section 3.3](https://arxiv.org/html/2611.10432v1#S3.SS3). Below that probability the floor changes the estimator. Set `denominator_floor=0` for the exact ratio in Eq. 8. The code accumulates log ratios in float32 or float64. The paper's gradient identity assumes locally unchanged proposal support and differentiability away from ties.

## CPU evidence

The following records predate the importable loss. The standalone fixtures below use unfloored denominators. They do not test the current module.

On December 3, 2026, we repeated the November 18 comparison using the [current REAL component](../real/method.py) at Draftfit revision `ac445760e8b9`. Python 3.12.8 and PyTorch 2.11.0 ran on CPU in double precision. Two complete binary trees had three proposal positions, eight paths each, full support and no probability ties.

We enumerated the path expectations and differentiated each normalized loss, `1 - expected accepted count / 3`. The independent reference recursively summed each token's minimum mass times one plus its child's expected count. The two reference losses were 0.507500 and 0.591167.

| Estimator and path source | Max. absolute loss error | Max. absolute logit-gradient error |
| --- | ---: | ---: |
| D-REAL, draft paths, stored denominator | 2.22e-16 | 6.94e-18 |
| REAL component, target paths | 1.11e-16 | 2.78e-17 |
| D-REAL, draft paths, live denominator | 2.22e-16 | 0.03575 |
| REAL component, deliberately given draft paths | 0.118782 | 0.03350 |

The first two rows passed the 1e-12 tolerance. Both negative controls exceeded the 1e-4 gradient-error threshold. A November 23 CUDA check also covered synthetic algebra only. The tree comparison did not train a model or measure quality or serving speed.

## Reproduce the gradient counterexample

This smaller fixture needs only Python 3. It perturbs the root logit and uses central differences instead of autograd. Both replay variants sum over the same frozen path probabilities. The reference counts accepted prefixes directly; replay weights the next position's overlap. Here the unit is accepted tokens, without loss normalization.

```sh
python3 - <<'PY'
from math import exp, log

if not __debug__:
    raise SystemExit("Run without -O or -OO; these checks require assertions.")


p = (0.4, 0.6, 0.3)  # P(token 0) at root, after 0, after 1
b = (0.7, 0.3)       # frozen root proposal; children stay fixed
children = ((0.25, 0.75), (0.6, 0.4))
theta = log(b[0] / b[1])

def draft(x):
    q = 1 / (1 + exp(-x))
    return (q, 1 - q)

def exact(x):
    # Enumerate all one- and two-token accepted prefixes.
    total = 0
    for i, qi in enumerate(draft(x)):
        m = min(qi, (p[0], 1 - p[0])[i])
        total += m
        for j, qj in enumerate(children[i]):
            total += m * min(qj, (p[i+1], 1 - p[i+1])[j])
    return total

def replay(x, live=False):
    q = draft(x)
    m = tuple(map(min, q, (p[0], 1 - p[0])))
    # Binary overlap is 1 - abs(P(0) - Q(0)).
    return sum(b[i] * (sum(m) + m[i] / (q[i] if live else b[i])
                       * (1 - abs(p[i+1] - children[i][0]))) for i in (0, 1))

def slope(f):
    h = 1e-5
    return (f(theta + h) - f(theta - h)) / (2 * h)

bad = lambda x: replay(x, live=True)
for f in (exact, replay, bad):
    print(f"{f(theta):.8f} {slope(f):.8f}")
assert max(abs(f(theta) - exact(theta)) for f in (replay, bad)) < 1e-12
assert abs(slope(replay) - slope(exact)) < 1e-8
assert abs(slope(bad) - slope(exact)) > 1e-3
PY
```

The exact count, frozen replay and live replay all give 1.17 tokens. Their root-logit slopes are −0.357, −0.357 and −0.288, respectively. Checking only the count would miss the live denominator error.

## Replay a real draft block

The [runnable CPU example](#reproduce-the-model-replay) uses a four-layer draft cut from SmolLM2-135M and the full model as teacher. It saves four sampled IDs and their log probabilities, then reloads the same draft weights. The first proposal differs from the teacher's greedy token.

| Check | Observed maximum absolute difference |
| --- | ---: |
| Stored vs. replayed draft log probability | 4.77e-6 |
| Batched vs. serial teacher log probability on the sampled path | 3.62e-5 |
| Teacher row on the **wrong** prefix vs. the sampled prefix immediately after divergence | 14.22 |
| Final normalization weight gradient vs. a separate product-rule calculation | 0 in FP32 |

One SGD update changed a normalization weight by up to 7.58e-5. Replay rejected the updated snapshot and a changed anchor. This is a consistency check on one block. It does not estimate expected acceptance or compare training methods.

The pretrained example has no native capture, GPU training or serving path. The [offline loader check](#what-survives-the-offline-training-loader) below isolates the storage and alignment questions on tiny random models.

## Reproduce the model replay

This example checks whether a stored proposal still means the same thing after loading the draft again. It uses the first four pretrained decoder layers, final normalization and output head from the same checkpoint as the teacher. Set `SMOLLM2_DIR` to a local copy of [SmolLM2-135M revision 93efa2f](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2), including the tokenizer. The published weights have SHA-256 `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1`.

Save the following block as `replay.py` and run `python replay.py`. The recorded run used Python 3.12.8, PyTorch 2.11.0 and Transformers 5.8.1 on macOS CPU. Sampling and tolerances apply to that environment.

<details>
<summary>Show the Python reproduction</summary>

```python
"""CPU reproduction with locally cached SmolLM2-135M; no network or service."""
if not __debug__:
    raise SystemExit("Run without -O or -OO; these checks require assertions.")

import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(1)
torch.manual_seed(20261204)
root = os.environ["SMOLLM2_DIR"]
options = dict(local_files_only=True, dtype=torch.float32, attn_implementation="eager")
tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
teacher = AutoModelForCausalLM.from_pretrained(root, **options).eval().requires_grad_(False)


def draft():
    m = AutoModelForCausalLM.from_pretrained(root, **options).eval().requires_grad_(False)
    m.model.layers = m.model.layers[:4]
    m.config.num_hidden_layers = 4
    return m


def snapshot(m):
    h = hashlib.sha256()
    for name, v in m.named_parameters():
        h.update(name.encode() + b"\0")
        h.update(v.detach().numpy().tobytes())
    return h.hexdigest()


def rows(m, ids):
    return m(torch.tensor([ids]), use_cache=False).logits[0].log_softmax(-1)


def bind(record, m, anchor):
    if record["snapshot"] != snapshot(m) or record["anchor"] != anchor:
        raise ValueError("snapshot or anchor mismatch")


def proposals(tokens, eos):
    return tokens[:tokens.index(eos) + 1] if eos in tokens else list(tokens)


prompt = "The capital of France is"
anchor = tok.encode(prompt)
cap, eos = 4, tok.eos_token_id
source, sampled, stored = draft(), [], []
with torch.no_grad():
    for _ in range(cap):
        logq = rows(source, anchor + sampled)[-1]
        token = int(torch.multinomial(logq.exp(), 1))
        sampled.append(token)
        stored.append(logq[token].item())
        if token == eos:
            break
record = dict(snapshot=snapshot(source), anchor=anchor, tokens=sampled, logq=stored,
              seed=20261204, temperature=1.0, mask=[True] * len(sampled))
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "rollout.json"
    path.write_text(json.dumps(record))
    record = json.loads(path.read_text())
del source
m = draft()
bind(record, m, anchor)
try:
    bind(record, m, anchor[:-1])
except ValueError:
    pass
else:
    raise AssertionError("changed anchor accepted")

assert len(record["mask"]) == len(record["tokens"]) == len(record["logq"])
assert all(record["mask"])  # Single unpadded block. No verifier bonus in the capture.
tokens = proposals(record["tokens"], eos)
assert len(tokens) == cap and eos not in tokens  # This fixed example needs a post-divergence row.
assert proposals([tokens[0], eos, tokens[-1]], eos) == [tokens[0], eos]
seq = anchor + tokens
start, K = len(anchor) - 1, len(tokens)
idx = torch.arange(K)
ids = torch.tensor(tokens)
weight = m.model.norm.weight.requires_grad_(True)
logq = rows(m, seq)[start:start + K]
b_log = torch.tensor(record["logq"], dtype=torch.float64)
replay_error = (logq[idx, ids].double() - b_log).abs().max().item()
with torch.no_grad():
    logp = rows(teacher, seq)[start:start + K]
    serial = torch.stack([rows(teacher, anchor + tokens[:j])[-1] for j in range(K)])
    teacher_error = (logp - serial).abs().max().item()
    greedy = []
    for _ in range(K):
        greedy.append(int(rows(teacher, anchor + greedy)[-1].argmax()))
    divergence = next(j for j in range(K - 1) if tokens[j] != greedy[j])
    j = divergence + 1
    wrong_prefix_error = (logp[j] - rows(teacher, anchor + greedy[:j])[-1]).abs().max().item()
assert max(replay_error, teacher_error) <= 1e-4 and wrong_prefix_error > 1e-3

q, p = logq.double().exp(), logp.double().exp()
ratio = torch.minimum(q[idx, ids], p[idx, ids]) / b_log.exp()
overlap = torch.minimum(q, p).sum(-1)
survival = torch.cat((ratio.new_ones(1), ratio[:-1])).cumprod(0)
loss = 1 - (overlap * survival).sum() / K
g, = torch.autograd.grad(loss, weight, retain_graph=True)

# Product rule with detached coefficients. No division by a survival factor.
with torch.no_grad():
    slope = (q < p).double() + 0.5 * (q == p).double()
    dq = torch.zeros_like(q)
    for j in range(K):
        dq[j] += survival[j] * slope[j]
        for t in range(j):
            other = torch.cat((ratio[:t], ratio[t + 1:j])).prod()
            dq[t, ids[t]] += overlap[j] * other * slope[t, ids[t]] / b_log[t].exp()
oracle, = torch.autograd.grad(q, weight, grad_outputs=-dq / K)
torch.testing.assert_close(g, oracle, atol=1e-6, rtol=1e-4)
before = weight.detach().clone()
with torch.no_grad():
    weight.add_(g, alpha=-0.01)
delta = (weight - before).abs().max().item()
assert torch.isfinite(weight).all() and delta > 0
try:
    bind(record, m, anchor)
except ValueError:
    pass
else:
    raise AssertionError("updated model accepted for old rollout")
print(json.dumps(dict(record=record, greedy=greedy, divergence=divergence,
                      replay_error=replay_error, teacher_error=teacher_error,
                      wrong_prefix_error=wrong_prefix_error, loss=loss.item(),
                      grad_error=(g-oracle).abs().max().item(), update_max=delta)))
```

</details>

### Read the result

The four sampled IDs were `[30, 28, 216, 216]`; the teacher's greedy continuation started with `260`. Both executions of the draft agreed within the requested tolerance. Scoring the teacher on the greedy prefix instead of the sampled prefix failed that tolerance. See the [results table](#replay-a-real-draft-block).

The gradient reference expands the product rule for each earlier sampled position. Both calculations use the same network Jacobian. They compare one conditional surrogate update, not an average over sampled blocks. The earlier [exact tree check](#cpu-evidence) tests the estimator in expectation.

The capture contains proposals only. The model did not sample EOS; an explicit list checks the truncation rule separately. This example does not test Draftfit serialization, padded batches, or a verifier bonus.

## What survives the offline training loader?

The normal EAGLE3 loader keeps the token IDs and target features. It does not keep the draft snapshot, proposal mask or sampling log probabilities. Its loss mask cannot identify a verifier bonus. This CPU example joins a separate rollout record to each loaded sample using the digest of its capture file. The capture also stores a digest of the original anchor, proposal IDs, sampling log probabilities, bonus, seed and draft snapshot. Replay checks both digests against the unchanged capture before using the record. This binds the boundaries even when two splits have the same concatenated token IDs.

Three-layer random Llama models supplied the draft and target. The fixture searches fixed seeds for the specified verifier outcomes. It exercises boundaries; the selected paths cannot estimate expected acceptance. For the optimizer check, the target accepted every sampled proposal on two unequal rows:

| Stored proposals | Committed suffix after the proposals | What the objective scored |
| --- | --- | --- |
| 1, 3, 2 (sampled EOS) | None | All three proposals, including EOS |
| 0, 9, 0, 16 | Target bonus 10 | Four proposals; the bonus and padding contributed nothing |

The program captures real target features, writes two local checkpoint files, saves and reloads the draft, and reverses the file references. Draftfit's EAGLE3 reader, normalizer and collator then build a padded `TrainBatch`. The research loss runs **after** batch assembly. Full teacher log distributions and stored sampled-token draft log probabilities differed from serial replay by at most 2.39e-7. The gradient of the final normalization weight differed by 5.59e-9. One update changed the snapshot. For each row, replay rejected four controls: swapped records, a stale snapshot, a mask selecting a non-proposal, and a record that moved the first proposal into the anchor without changing any input ID.

A separate rejection control sampled draft IDs 14, 5, 13, 12. The verifier accepted 14 and 5, rejected 13, and sampled correction 6 from the positive residual. Replaying all four draft-prefix teacher rows from capture matched serial scoring within 2.39e-7. Substituting the committed prefix ending in 6 for the proposal prefix ending in 13 changed the next log distribution by up to 0.250741. The correction belongs to the committed stream, not the draft-sampled trajectory.

This historical loader check covers offline captures. The [research trainer](training.py) generates its own fresh proposals.
Its [resume tests](../../tests/test_dreal_training.py) use the same two anchors, compare uninterrupted and resumed updates,
and reject changed contexts and stale sampling records. Importing stored EAGLE3 captures into a packed production trainer remains open.

<details>
<summary>Reproduce the offline CPU check</summary>

In the Draftfit CPU environment, save this block as `native_replay.py` and run `python native_replay.py`. No model download is needed. The recorded environment used Python 3.12.8, PyTorch 2.11.0 and Transformers 5.12.1. ID 2 is EOS for this fixture; ID 0 is a valid proposal, so padding must be identified by position.

```python
"""Two local random Llamas; no download or server. Run with assertions enabled."""

import hashlib
import json
import tempfile
from pathlib import Path

if not __debug__:
    raise SystemExit("Run without -O or -OO; this experiment requires assertions.")

import torch
from transformers import LlamaConfig, LlamaForCausalLM
from draftfit.algorithms.builtin import builtin_algorithm_registry
from draftfit.offline_capture.transformers import OfflineTransformersCapture
from draftfit.runtime.data_plane.feature_dataloader import FeatureDataLoader
from draftfit.runtime.data_plane.feature_store import LocalFeatureStore

torch.set_num_threads(1)
torch.manual_seed(37)
K, EOS = 4, 2
cfg = LlamaConfig(
    vocab_size=17,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
    eos_token_id=EOS,
)
cfg._attn_implementation = "eager"
teacher, draft = [LlamaForCausalLM(cfg).eval().requires_grad_(False) for _ in range(2)]


def snapshot(m):
    h = hashlib.sha256()
    for name, p in m.named_parameters():
        h.update(name.encode() + b"\0")
        h.update(p.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def last(model, ids):
    return model(torch.tensor([ids]), use_cache=False).logits[0, -1].log_softmax(-1)


@torch.no_grad()
def select(anchor, early):
    # Select boundary coverage; these two records cannot estimate acceptance.
    for seed in range(4096):
        rng = torch.Generator().manual_seed(seed)
        path, logb = [], []
        for _ in range(K):
            seq = anchor + path
            q, p = last(draft, seq), last(teacher, seq)
            t = torch.multinomial(q.exp(), 1, generator=rng).item()
            if torch.rand((), generator=rng) >= (p[t] - q[t]).clamp_max(0).exp():
                break  # Do not use a rejection case in these two controls.
            path.append(t)
            logb.append(q[t].item())
            if t == EOS:
                break
        if early and path and path[-1] == EOS and len(path) < K:
            bonus = []
        elif not early and len(path) == K and EOS not in path:
            bonus = torch.multinomial(
                last(teacher, anchor + path).exp(), 1, generator=rng
            ).tolist()
        else:
            continue
        return dict(anchor=anchor, path=path, logb=logb, bonus=bonus, seed=seed)
    raise RuntimeError("Missing coverage")


def rollout_hash(record):
    fields = {
        k: record[k] for k in ("anchor", "path", "bonus", "logb", "seed", "snapshot")
    }
    encoded = json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def bind(record, filehash, modelhash, ids, mask, trusted):
    a, path, bonus = (record[k] for k in ("anchor", "path", "bonus"))
    if (
        rollout_hash(record) != trusted
        or record["capture"] != filehash
        or record["snapshot"] != modelhash
        or ids != a + path + bonus
        or len(record["logb"]) != len(path)
        or mask != [False] * len(a) + [True] * len(path) + [False] * len(bonus)
    ):
        raise ValueError("Capture, snapshot, tokens or mask mismatch")


def objective(lp, lq, ids, stored):
    p, q = lp.double().exp(), lq.double().exp()
    overlap = torch.minimum(p, q)
    ratio = overlap[torch.arange(len(ids)), ids] / stored.double().exp()
    return (
        overlap.sum(-1) * torch.cat([ratio.new_ones(1), ratio[:-1]]).cumprod(0)
    ).sum()


@torch.no_grad()
def rejection_control(capture):
    a = [1, 4, 6]
    for seed in range(4096):
        rng = torch.Generator().manual_seed(seed)
        path, qs = [], []
        for _ in range(K):
            q = last(draft, a + path).exp()
            path.append(torch.multinomial(q, 1, generator=rng).item())
            qs.append(q)
            if path[-1] == EOS:
                break
        if len(path) != K or EOS in path:
            continue
        for j, (token, q) in enumerate(zip(path, qs)):
            p = last(teacher, a + path[:j]).exp()
            if torch.rand((), generator=rng) < (p[token] / q[token]).clamp_max(1):
                continue
            residual = (p - q).clamp_min(0)
            correct = torch.multinomial(residual, 1, generator=rng).item()
            if j == K - 1 or correct == EOS:
                break
            assert correct != token
            committed = a + path[:j] + [correct]

            def logrows(seq):
                ids = torch.tensor([seq])
                ones = torch.ones_like(ids)
                rec = capture.capture(
                    input_ids=ids, attention_mask=ones, loss_mask=ones
                )
                return teacher.lm_head(rec.last_hidden_states[0]).log_softmax(-1)

            replay = logrows(a + path)[len(a) - 1 : len(a) - 1 + K]
            serial = torch.stack([last(teacher, a + path[:t]) for t in range(K)])
            err = (replay - serial).abs().max().item()
            wrong = (replay[j + 1] - logrows(committed)[-1]).abs().max().item()
            assert err < 1e-5 and wrong > 1e-3
            return dict(
                seed=seed,
                proposals=path,
                rejected_index=j,
                correction=correct,
                committed_after_anchor=committed[len(a) :],
                teacher_error=err,
                committed_branch_error=wrong,
            )
    raise RuntimeError("Missing early rejection")


def run(root):
    features = root / "features"
    features.mkdir()
    provider = builtin_algorithm_registry().resolve("eagle3").providers.offline[0]
    capture = OfflineTransformersCapture(teacher)
    capture.set_capture_layers([0, 1, 2])
    modelhash = snapshot(draft)
    draft.save_pretrained(root / "draft")
    records = [select([1, 3], True), select([1, 7, 9], False)]
    for i, rec in enumerate(records):
        ids = torch.tensor([rec["anchor"] + rec["path"] + rec["bonus"]])
        ones = torch.ones_like(ids)
        result = capture.capture(input_ids=ids, attention_mask=ones, loss_mask=ones)
        raw = provider.capture_layout.materialize(
            dict(
                input_ids=ids[0],
                loss_mask=ones[0],
                aux_hidden_states=result.hidden_states,
                last_hidden_states=result.last_hidden_states,
            )
        )
        fn = features / f"{i}.ckpt"
        rec["snapshot"] = modelhash
        raw["rollout_sha256"] = rollout_hash(rec)
        torch.save(raw, fn)
        rec["capture"] = hashlib.sha256(fn.read_bytes()).hexdigest()
        (root / (rec["capture"] + ".json")).write_text(json.dumps(rec))

    m = LlamaForCausalLM.from_pretrained(
        root / "draft", attn_implementation="eager"
    ).eval()
    m.requires_grad_(False)
    weight = m.model.norm.weight.requires_grad_(True)
    replayhash = snapshot(m)
    assert replayhash == modelhash
    refs = provider.build_reader(
        str(features), run_id="replay", ttt_length=1, max_len=32
    ).read()[::-1]
    keys = {}
    for r in refs:
        file = Path(r.feature_store_uri.removeprefix("file://"))
        keys[r.sample_id] = (
            hashlib.sha256(file.read_bytes()).hexdigest(),
            torch.load(file, weights_only=True)["rollout_sha256"],
        )
    loader = FeatureDataLoader(
        LocalFeatureStore(),
        refs=refs,
        batch_size=2,
        strategy="eagle3",
        device="cpu",
        gc_interval_s=None,
        per_sample_transform=provider.build_normalizer(max_len=32),
        collate_fn=provider.build_collator(),
    )
    try:
        (batch,) = list(loader)
    finally:
        loader.close()
    t = batch.tensors
    assert not {"proposal_logq", "proposal_mask", "draft_snapshot"}.intersection(t)
    assert batch.sample_ids == [r.sample_id for r in refs]
    qbatch = m(
        t["input_ids"], attention_mask=t["attention_mask"], use_cache=False
    ).logits.log_softmax(-1)
    pbatch = teacher.lm_head(t["target"]).log_softmax(-1)
    left, right, teacher_errors, draft_errors, failures = [], [], [], [], []
    for i, sid in enumerate(batch.sample_ids):
        digest, trusted = keys[sid]
        rec = json.loads((root / (digest + ".json")).read_text())
        a, path, bonus = (rec[k] for k in ("anchor", "path", "bonus"))
        valid = t["attention_mask"][i].bool()
        seq = t["input_ids"][i, valid].tolist()
        mask = torch.zeros_like(valid)
        mask[len(a) : len(a) + len(path)] = True
        assert not (mask & ~valid).any()
        bind(rec, digest, replayhash, seq, mask[valid].tolist(), trusted)
        wrong = mask.clone()
        wrong[len(a) + len(path) if bonus else len(a) - 1] = True
        shifted = dict(rec, anchor=a + path[:1], path=path[1:], logb=rec["logb"][1:])
        shifted_mask = mask.clone()
        shifted_mask[len(a)] = False
        for label, args in [
            (
                "same IDs, shifted boundary",
                (shifted, digest, replayhash, seq, shifted_mask[valid].tolist()),
            ),
            ("wrong row", (records[i], digest, replayhash, seq, mask[valid].tolist())),
            ("wrong snapshot", (rec, digest, "stale", seq, mask[valid].tolist())),
            ("wrong mask", (rec, digest, replayhash, seq, wrong[valid].tolist())),
        ]:
            try:
                bind(*args, trusted)
            except ValueError:
                failures.append(label)
            else:
                raise AssertionError(label)
        pos = mask.nonzero().flatten() - 1
        ids = torch.tensor(path)
        stored = torch.tensor(rec["logb"])
        ps = torch.stack([last(teacher, a + path[:j]) for j in range(len(path))])
        qs = torch.stack([last(m, a + path[:j]) for j in range(len(path))])
        teacher_errors.append((pbatch[i, pos] - ps).abs().max().item())
        draft_errors.append(
            (qbatch[i, pos].gather(1, ids[:, None])[:, 0] - stored).abs().max().item()
        )
        left.append(objective(pbatch[i, pos], qbatch[i, pos], ids, stored))
        right.append(objective(ps, qs, ids, stored))
    # Fixed proposal budget, not the number of realized non-EOS-suffix tokens.
    loss = 1 - sum(left) / (2 * K)
    oracle = 1 - sum(right) / (2 * K)
    (g,) = torch.autograd.grad(loss, weight)
    (ref,) = torch.autograd.grad(oracle, weight)
    torch.testing.assert_close(loss, oracle, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(g, ref, atol=1e-5, rtol=1e-4)
    assert max(teacher_errors + draft_errors) < 1e-5 and len(failures) == 8
    with torch.no_grad():
        weight.add_(g, alpha=-0.1)
    assert g.isfinite().all() and snapshot(m) != replayhash
    print(
        json.dumps(
            dict(
                paths=[r["path"] for r in records],
                bonus=[r["bonus"] for r in records],
                lengths=t["attention_mask"].sum(1).tolist(),
                teacher_error=max(teacher_errors),
                logb_error=max(draft_errors),
                grad_error=(g - ref).abs().max().item(),
                loss=loss.item(),
                rejected=failures,
                rejection=rejection_control(capture),
            )
        )
    )


with tempfile.TemporaryDirectory() as directory:
    run(Path(directory))
```

</details>

## Source and license

On December 12, 2026, the [arXiv submission history](https://arxiv.org/abs/2611.10432) listed only v1 (November 7). The [arXiv distribution license](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) applies to the article. Its links and GitHub repository searches by arXiv ID, method name and expanded name did not identify an author-linked D-REAL implementation or checkpoint. No author code revision or code license was verified. This component independently implements [Eqs. 8 to 10](https://arxiv.org/html/2611.10432v1#S3.SS2) and the two-pass update in [Algorithm 1](https://arxiv.org/html/2611.10432v1#alg1). It includes no third-party code or weights.
