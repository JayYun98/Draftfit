# D-REAL: checking the gradient on draft-sampled prefixes

**Blocked investigation.** Draftfit has no D-REAL training recipe. Two CPU checks cover the gradient on enumerated trees and one draft-sampled block from a small language model. The second check uses an independent harness; replay through Draftfit capture and training remains open.

[Find papers by task](../README.md) · [Verification index](../../README.md)

## Which model sampled the path?

[D-REAL, Section 3.2](https://arxiv.org/html/2611.10432v1#S3.SS2) optimizes the expected number of consecutive accepted draft tokens in one stochastic verification round at a fixed context. The anchor and the verifier's bonus or corrective token do not count. [Algorithm 1](https://arxiv.org/html/2611.10432v1#alg1) draws a path from the draft without gradients, then scores that same path again with gradients.

At each prefix, let `p` be the frozen teacher distribution, `q` the differentiable draft distribution, and `b` the draft distribution that sampled the token. Each position contributes its full overlap, `sum(min(p, q))`, multiplied by the survival factors from **earlier** positions. For an earlier sampled token `d`, the factor is `min(p[d], q[d]) / b[d]`. Freeze the stored denominator; keep gradients through the numerator and the overlap. At the sampling snapshot, substituting a live denominator leaves the value unchanged but can change the gradient.

Draftfit's [REAL loss](../real/README.md) takes **target-sampled** paths. [PR #12](https://github.com/JayYun98/Draftfit/pull/12) integrated that comparator. Its training results and source license belong to REAL.

## CPU evidence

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

**Next gate:** repeat the stored-vs-replayed checks in a Draftfit capture/trainer round trip with unequal block lengths. Require agreement on sampled-prefix teacher rows, sampled-token log probabilities and proposal masks. Cover EOS, padding and a verifier bonus before measuring held-out acceptance. The example has no native capture, GPU training or serving path.

## Reproduce the model replay

This example checks whether a stored proposal still means the same thing after loading the draft again. It uses the first four pretrained decoder layers, final normalization and output head from the same checkpoint as the teacher. Set `SMOLLM2_DIR` to a local copy of [SmolLM2-135M revision 93efa2f](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2), including the tokenizer. The published weights have SHA-256 `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1`.

Save the following block as `replay.py` and run `python replay.py`. The recorded run used Python 3.12.8, PyTorch 2.11.0 and Transformers 5.8.1 on macOS CPU. Sampling and tolerances apply to that environment.

<details>
<summary>Show the Python reproduction</summary>

```python
"""CPU reproduction with locally cached SmolLM2-135M; no network or service."""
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

## Source and license

On December 3, 2026, the [arXiv submission history](https://arxiv.org/abs/2611.10432) listed only v1 (November 7), with no withdrawal notice. The record links the [arXiv non-exclusive distribution license](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) for the article. The abstract, paper links and GitHub repository searches by ID and method did not identify an author-linked D-REAL implementation or checkpoint. Its code revision and code license remain unverified. The fixture above uses an independent calculation.
