# Qwen4-35B-A3B recurrent depth pilot

**Question.** Can a short frozen-scaffold continual merge improve Direct code generation on Qwen4-35B-A3B while retaining the preceding two-pass model's reasoning behavior? Compare against the stock one-pass model as well. A small, paired pilot decides whether this recipe merits a larger run.

[Run results and decision](RESULTS.md).

The untrained T=2 arm is available as [Looped-Qwen4-35B-A3B-MLX](https://huggingface.co/jayyun98/Looped-Qwen4-35B-A3B-MLX). See the [public model card source](release/README.md) for the runner and quantization choices.

The same release also offers Short Budget, an MLX 4-bit decoding profile for Titus's public three-pass adapter. See the [comparison and usage](release/README.md#head-to-head-at-the-same-output-limits) and [paired evaluation protocol](release/BENCHMARKS.md).

[Serving port notes](SERVING.md) document the cache layout and local reference checks for vLLM and SGLang.

## Transfer from Flash-Next

The [released configuration](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next/blob/e494c4da2b1461e128e3034f1a006148dbd50d9f/ckpt_final.json) has 48 trunk layers, begins its loop at zero-based layer 16, and has hidden width 2,560. The [continual merge trainer](https://github.com/jasontitus/loopedqwen-next/blob/f5a65e6eec17505dc26b862bc91209a13ab86bf5/scripts/run_option2_continual_merge.py) starts from a separately trained SFT plus RLVR adapter. It freezes the entry, cross-pass mixers, and pass conditioning, then alternates Direct supervision and reasoning retention. Qwen4 has 40 layers, hidden width 2,048 and four hyper-connection streams. The Flash-Next tensors do not fit this model.

Use Qwen4's own frozen base. Run layers 12–27 twice, preserving complete four-layer attention groups and keeping the PLE layer in the prelude. Initialize a four-stream RMS-matched entry gate and one cross-pass mixer per reused block. Learn these and rank-8 attention output LoRA on reasoning examples. The LoRA applies on the second pass and on the first four coda layers. The final eight base blocks and the readout receive no adapters. During the merge, freeze the entry and mixers, and update the existing LoRA with paired Direct and retention examples. The Direct loss is completion cross-entropy plus 0.15 times the stock top-128 KL. Retention uses frozen scaffold top-128 KL plus 0.30 times the Bernoulli KL on end-of-thinking or EOS probability. Stock and retention target distributions come from the same loaded base.

This is a reduced text experiment: one T=2 horizon, no RLVR, no router or MLP LoRA, no vision or MTP. It does not attempt to reproduce the Flash-Next scores or its original training scale.

## Fixed comparison

| Arm | Initialization and treatment |
| --- | --- |
| Stock | Published base at T=1 |
| Cold loop | T=2, entry carry initialized to `tanh(0.05)`, other residual gates and LoRA deltas zero |
| Scaffold | Cold loop + 24 reasoning SFT steps (`3e-4`) |
| Merge | Scaffold + 16 paired Direct and Think steps (`1.5e-4`); freeze recurrence |

The model and tokenizer are [the same pinned MLX 4-bit conversion](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text/tree/a273992c21ffb7ce7fdfd67c360a6497d5bb364f) in all arms. Use MLX `0.32.5`, MLX LM [PR 2140 at `7b35ab571`](https://github.com/ml-explore/mlx-lm/pull/2140), and seed 381. `data.py` freezes GSM8K train rows for initial SFT and distinct retention rows, MBPP sanitized train rows for Direct SFT, and 16 test rows per task. Record the cohort hash. Train examples fit 128 tokens. Score greedy MBPP at 256 output tokens on assertions withheld from the prompt and greedy GSM8K at 384 output tokens with `reasoning_effort=low` and an exact boxed numeric answer. Report caps, assistant-only NLL, paired wins and losses, stop KL, token count, and end-to-end generation time (prefill included; model load, warmup, and judging excluded). NLL/KL use up to 64 evenly selected completion positions. Both datasets are public and may have been seen in base training.

The merge merits follow-up only if Direct gains at least two net paired examples over the scaffold, Think loses at most one net example, and held-out Think top-128 KL stays at or below 0.035. Check the stock comparison and wall time before claiming a net user benefit. This pilot alone cannot establish general quality or speed. A cache failure, unsuccessful optimizer update, incomplete cohort, or judge failure is an execution issue rather than evidence against the method.

## Local runtime and spend

Use Apple silicon, Python 3.12, uv, and Docker. The model loader verifies and
removes temporary shards after loading. It does not keep a 31 GB checkpoint cache.
The data commands below download only the pinned public training and test splits.

```sh
cd draftfit/research/experiments/qwen4_recurrent_depth
PILOT_DIR="$(mktemp -d)"
PILOT_VENV="$PILOT_DIR/venv"
uv venv --python 3.12 "$PILOT_VENV"
uv pip install --python "$PILOT_VENV/bin/python" -r release/requirements.txt 'pyarrow==25.0.0'
"$PILOT_VENV/bin/python" - "$PILOT_DIR/data" <<'PYTHON'
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from data import SOURCES

for name, (repo, revision, subset) in SOURCES.items():
    dest = Path(sys.argv[1]) / name
    files = [f"{subset}/{split}-00000-of-00001.parquet" for split in ("train", "test")]
    snapshot_download(repo, revision=revision, repo_type="dataset", token=False,
                      local_dir=dest, allow_patterns=files)
    (dest / ".upstream-revision").write_text(revision + "\n")
PYTHON
docker build -t loopedminicpm-lcb-judge:py312-np226 - <<'DOCKERFILE'
FROM python:3.12-slim
RUN pip install --no-cache-dir numpy==2.2.6
DOCKERFILE
"$PILOT_VENV/bin/python" -u pilot.py --checkpoint "$PILOT_DIR/model" \
  --out "$PILOT_DIR/run" --data "$PILOT_DIR/data"
"$PILOT_VENV/bin/python" score.py "$PILOT_DIR/run" --references
"$PILOT_VENV/bin/python" score.py "$PILOT_DIR/run"
```

The reference check confirms that the withheld assertions accept the public MBPP
reference solutions. Read `summary.json` in the run directory for the paired scores.

The pilot runs on the local Apple GPU. Rental is only relevant if the local runtime passes and a comparable remote run fits USD 0.10 inclusive of startup, storage, and transfers. A remote price quote does not establish CUDA compatibility or authorize a different experiment.
