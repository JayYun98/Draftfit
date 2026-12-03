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

The [runnable CPU example](model-replay.md) uses a four-layer draft cut from SmolLM2-135M and the full model as teacher. It saves four sampled IDs and their log probabilities, then reloads the same draft weights. The first proposal differs from the teacher's greedy token.

| Check | Observed maximum absolute difference |
| --- | ---: |
| Stored vs. replayed draft log probability | 4.77e-6 |
| Batched vs. serial teacher log probability on the sampled path | 3.62e-5 |
| Teacher row on the **wrong** prefix vs. the sampled prefix immediately after divergence | 14.22 |
| Final normalization weight gradient vs. a separate product-rule calculation | 0 in FP32 |

One SGD update changed a normalization weight by up to 7.58e-5. Replay rejected the updated snapshot and a changed anchor. This is a consistency check on one block. It does not estimate expected acceptance or compare training methods.

**Next gate:** repeat the stored-vs-replayed checks in a Draftfit capture/trainer round trip with unequal block lengths. Require agreement on sampled-prefix teacher rows, sampled-token log probabilities and proposal masks. Cover EOS, padding and a verifier bonus before measuring held-out acceptance. The example has no native capture, GPU training or serving path.

## Source and license

On December 3, 2026, the [arXiv submission history](https://arxiv.org/abs/2611.10432) listed only v1 (November 7), with no withdrawal notice. The record links the [arXiv non-exclusive distribution license](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) for the article. The abstract, paper links and GitHub repository searches by ID and method did not identify an author-linked D-REAL implementation or checkpoint. Its code revision and code license remain unverified. The fixture above uses an independent calculation.
