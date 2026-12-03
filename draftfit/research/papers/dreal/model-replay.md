# Replay one D-REAL block on CPU

This example checks whether a stored proposal still means the same thing after loading the draft again. It uses the first four pretrained decoder layers, final normalization and output head from the same checkpoint as the teacher. Set `SMOLLM2_DIR` to a local copy of [SmolLM2-135M revision 93efa2f](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2), including the tokenizer. The published weights have SHA-256 `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1`.

Save the following block as `replay.py` and run `python replay.py`. The recorded run used Python 3.12.8, PyTorch 2.11.0 and Transformers 5.8.1 on macOS CPU. Sampling and tolerances apply to that environment.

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

## Read the result

The four sampled IDs were `[30, 28, 216, 216]`; the teacher's greedy continuation started with `260`. Both executions of the draft agreed within the requested tolerance. Scoring the teacher on the greedy prefix instead of the sampled prefix failed that tolerance. See the [results table](README.md#replay-a-real-draft-block).

The gradient reference expands the product rule for each earlier sampled position. Both calculations use the same network Jacobian. They compare one conditional surrogate update, not an average over sampled blocks. The earlier [exact tree check](README.md#cpu-evidence) tests the estimator in expectation.

The capture contains proposals only. The model did not sample EOS; an explicit list checks the truncation rule separately. This example does not test Draftfit serialization, padded batches, or a verifier bonus.
