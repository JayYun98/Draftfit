# DynaDFlash: does the released gate change the projected feature?

**Yes on constructed CPU inputs.** With the released gate and two rows of the released feature projection, flipping only the last tap changed a gate multiplier by up to **0.964008**. On that same flipped input, freezing the multipliers at their original values changed the projection by up to **6.893074**. These are feature values, not accepted tokens.

[Aadi Kulshrestha and Reese Chong’s paper (v1)](https://arxiv.org/html/2611.19085v1) gives each token its own five multipliers before the DFlash projection. The [config](https://huggingface.co/midas-llm-research/qwen3-8b-dynadflash/blob/29ea309d64409ab702c4b512085021d2b685d3d3/config.json) selects decoder blocks 1, 9, 17, 25 and 33 counting from zero. The paper numbers them 2, 10, 18, 26 and 34. The [released adapter](https://huggingface.co/midas-llm-research/qwen3-8b-dynadflash/blob/29ea309d64409ab702c4b512085021d2b685d3d3/serving/dynamic_dflash/native.py) RMS-normalizes the last tap for the gate query (epsilon 1e-6). Five times softmax gives multipliers that sum to five. The projection receives the original five taps, each scaled by its multiplier.

## CPU comparison

Both arms use the **same** released projection rows and input features. One arm recomputes the gains per input; the other freezes the gains from the first input. This isolates routing. The authors’ [separately trained baseline](https://huggingface.co/midas-llm-research/qwen3-8b-dflash-baseline/tree/a04694781c428b62cc1a72bc59dfbe2775dbf365) is a different comparison and was not run here.

| Check fixed before evaluation | Pass condition | Observed |
| --- | --- | --- |
| Vectorized gains and two projection coordinates vs. independent scalar sums over five taps | Max absolute error ≤1e-9 on all four inputs | 1.55e-15 for gains; 5.24e-14 for projection |
| Negate last tap; compare conditional and frozen gains on the changed input | Gain and projection differences both >1e-5 | 0.964008 and 6.893074 |
| Add one to the first tap only | Same gains exactly; projection changes by >1e-5 | 0 and 5.963892 |
| Zero the last tap; separately zero the gate weights | Zero query gives five ones; zero weights recover the unscaled projection within 1e-9 | Both passed; positive gains summed to five within 1e-12 on every input |

### Repeat in an empty directory

Use curl, shasum and uv. Tested with Python 3.12.8 and NumPy 2.2.6 on macOS arm64. No target, author Python module or pickled artifact is loaded. The [router file](https://huggingface.co/midas-llm-research/qwen3-8b-dynadflash/blob/29ea309d64409ab702c4b512085021d2b685d3d3/router.safetensors) contains 20,480 FP32 parameters. The [main weight file](https://huggingface.co/midas-llm-research/qwen3-8b-dynadflash/blob/29ea309d64409ab702c4b512085021d2b685d3d3/model.safetensors) starts its BF16 `fc.weight[4096,20480]` at byte 6,208. The 81,920-byte range covers output rows 0 and 1. Both downloads are checked by digest; only the slice of the main file is verified.

```sh
set -eu
url=https://huggingface.co/midas-llm-research/qwen3-8b-dynadflash/resolve/29ea309d64409ab702c4b512085021d2b685d3d3
curl -fsSL --max-filesize 131072 "$url/router.safetensors" -o router.safetensors
curl -fsSL --max-filesize 131072 --range 6208-88127 \
  "$url/model.safetensors?range=6208-88127" -o fc2.bin
shasum -a 256 -c <<'HASH'
c94777812741a6465c7eca24e8993f86dbcaf445f4f0a8b7dd17a4fedbdb6c54  router.safetensors
0263f9cf84463f2e3407018bf2b587207fc83889bd8b35d6395bbfb2784eb0d9  fc2.bin
HASH
cat > gate_probe.py <<'PY'
import json
import math
import struct
from pathlib import Path
import numpy as np

def require(ok, message):
    if not ok:
        raise ValueError(message)

blob = Path("router.safetensors").read_bytes()
offset = 8 + struct.unpack_from("<Q", blob)[0]
entry = json.loads(blob[8:offset])["gate.weight"]
require(entry == {"dtype": "F32", "shape": [5, 4096], "data_offsets": [0, 81920]},
        "unexpected gate tensor")
W = np.frombuffer(blob[offset:], "<f4").reshape(5, 4096).astype("d")
# BF16 stores the high 16 bits of float32.
bits = np.fromfile("fc2.bin", "<u2").astype("<u4") << 16
F = bits.view("<f4").reshape(2, 5, 4096).astype("d")

def gains(x, w):
    q = x[:, -1, :]
    norm = q / np.sqrt((q*q).mean(axis=1, keepdims=True) + 1e-6)
    logits = np.einsum('nd,ld->nl', norm, w)
    v = np.exp(logits - logits.max(axis=1, keepdims=True))
    return 5 * v / v.sum(axis=1, keepdims=True)

def project(x, g):
    flat = (x * g[:, :, None]).reshape(-1, 20480)
    return np.einsum('ni,ri->nr', flat, F.reshape(2, -1))

def scalar(taps):
    last = taps[4]
    rms = math.sqrt(math.fsum(v*v for v in last)/4096 + 1e-6)
    scores = [math.fsum(a*b for a, b in zip(row, last))/rms for row in W]
    exps = [math.exp(s-max(scores)) for s in scores]
    g = [5*e/math.fsum(exps) for e in exps]
    y = [math.fsum(g[i]*math.fsum(a*b for a, b in zip(taps[i], row[i]))
                   for i in range(5)) for row in F]
    return g, y

def peak(x):
    return float(np.max(np.abs(x)))

if __name__ == "__main__":
    j = np.arange(4096)
    base = np.array([np.sin(j/(11+i)) + np.cos(j/(37+i)) for i in range(5)])
    x = np.stack([base.copy() for _ in range(4)])
    x[1, 4] *= -1
    x[2, 0] += 1
    x[3, 4] = 0
    g = gains(x, W)
    y = project(x, g)
    ref_g, ref_y = map(np.array, zip(*(scalar(t) for t in x)))
    err_g, err_y = peak(g-ref_g), peak(y-ref_y)
    require(np.isfinite(y).all() and (g > 0).all() and
            peak(g.sum(1)-5) <= 1e-12, "invalid gains or output")
    require(err_g <= 1e-9 and err_y <= 1e-9, "oracle mismatch")
    unit = gains(x, np.zeros_like(W))
    fixed = np.einsum('ntd,rtd->nr', x, F)
    require(np.all(unit == 1) and peak(project(x, unit)-fixed) <= 1e-9, "identity")
    require(np.all(g[3] == 1) and np.array_equal(g[0], g[2]), "query isolation")
    dg = peak(g[1]-g[0])
    dy = peak(y[1]-project(x[1:2], g[0:1])[0])
    early = peak(y[2]-y[0])
    require(min(dg, dy, early) > 1e-5, "insensitive control")
    print(f"oracle max error: gains {err_g:.3g}, readout {err_y:.3g}")
    print(f"query flip: gain change {dg:.6f}, conditional vs frozen readout {dy:.6f}")
    print(f"early tap: gain change 0, readout change {early:.6f}; identity and zero query passed")
PY
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy==2.2.6
.venv/bin/python -W error gate_probe.py
```

## What this leaves open

This is float64 arithmetic on decoded weights and constructed features, before the final hidden normalization. It does not exercise all 4,096 output coordinates, native low-precision rounding, full target capture, generation, training or serving. The paper’s reported math acceptance and throughput gains were not measured here. Draftfit has no DynaDFlash runtime.

**Next falsifiable check (not run):** capture the same two or more real token positions from the [pinned Qwen3-8B target](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) and a native gate evaluated in FP32. Save the ordered, unscaled decoder taps and the native post-softmax multipliers (including the factor of five) for those positions as `taps` and `gains` in `native-fp32.npz`. A matched capture is missing. After running the recipe, the following command rejects a maximum gain discrepancy above 1e-4. It does not qualify BF16 serving.

```sh
.venv/bin/python - <<'PY'
import numpy as np
from gate_probe import W, gains, peak, require
with np.load("native-fp32.npz", allow_pickle=False) as d:
    x, expected = d["taps"], d["gains"]
require(x.ndim == 3 and x.shape[0] >= 2 and x.shape[1:] == (5, 4096), "tap layout")
require(expected.shape == (len(x), 5) and x.dtype == expected.dtype == np.float32, "capture layout")
err = peak(gains(x.astype("d"), W) - expected)
require(err <= 1e-4, f"native gain mismatch: {err}")
print(f"native FP32 gain error: {err:.6g}")
PY
```

**Reuse boundary (checked December 7, 2026):** the paper’s [arXiv record](https://arxiv.org/abs/2611.19085v1) links CC0. The dynamic and baseline Hugging Face cards label their model repositories MIT. The pinned [author GitHub tree](https://github.com/midas-llm-research/DynaDFlash/tree/c8ccf6ed61f76ff5b41f14aa95954662eecf875e) has no identified repository license. The model cards do not establish permission to redistribute that repository’s training or serving code. This guide ships an independent calculation and no upstream code or weights.

## Matched training controls

The [independent router](method.py) accepts five ordered decoder outputs.
On 32 constructed positions with the released 5-by-4,096 gate, all scaled
features and the two published projection rows matched the native adapter's
projection function on CPU in FP32 and BF16. We replaced the final norm with
identity for this comparison. This leaves real Qwen capture open.

For a separate training comparison, use zero-based SmolLM2-135M decoder
outputs 1, 8, 14, 21 and 27. Start with zero gate weights, so all gains are
one. Scale the features before the fusion linear layer. The fixed control
keeps the same zero weights for all updates. The reset control takes the
trained model and zeroes only the gate at evaluation.

| Evaluation | Fixed uniform | Learned | Reset after training |
| --- | ---: | ---: | ---: |
| 128 validation prefixes | 21 / 31 / 26 | 14 / 32 / 27 | 15 / 31 / 26 |
| 512 test prefixes | 100 / 155 / 116 | 97 / 158 / 124 | 104 / 167 / 116 |

The learned gate showed no consistent improvement over both controls.

For both this gate and [DNeo](../dneo/README.md#reduced-routing-control),
use the [NarrowSpec six-epoch schedule](../narrowspec/README.md#training-results)
with width 144 and the same 384 training prefixes. Replace only the input taps
and corresponding fusion dimensions. Train separately with seeds 17, 29 and
43 (column order). Each model takes 576 updates; reload all parameters strictly
before evaluation. The repeat for the test cohort reproduced all 6,912 training
steps, including every loss and clipped-gradient input norm.

Count consecutive correct proposals in one block of three, stopping at
mismatch or EOS, excluding the target anchor. Sum over the published 128
validation prefixes, then separately over the first 512 eligible WikiText-2
raw test paragraphs in file order. Strip whitespace, require 200 characters
and 16 tokens, exclude headings starting with "=" and skip any 16-token
prefix seen in training, validation or earlier test rows. These controls
do not measure throughput or compare the two routing architectures directly.
