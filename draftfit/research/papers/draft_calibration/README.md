# Draft calibration: does one verified token still follow the target?

[Draft Calibration for Speculative Decoding](https://arxiv.org/html/2611.33111v1) (Liu et al.) adjusts the draft temperature while leaving the target distribution fixed.
This CPU experiment asks two separate questions: which temperature maximizes overlap on calibration requests, and does verification preserve the target on different requests?

## Run the experiment

From a source checkout or an exported assets directory, use a contributor CPU environment.
Download the two Apache-2.0 checkpoints once. These are smaller public causal language models, not the paper's DSpark checkpoints.

```sh
python - <<'PY'
from huggingface_hub import snapshot_download
for name, revision in [
    ("SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"),
    ("SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"),
]:
    snapshot_download("HuggingFaceTB/" + name, revision=revision,
                      local_dir="models/" + name,
                      allow_patterns=["*.json", "*.safetensors", "merges.txt"])
PY
OMP_NUM_THREADS=2 python -m draftfit.research -c examples/configs/research/draft-calibration.yaml
```

Read `outputs/research-draft-calibration/result.json`. Use a fresh output directory for another run.
The 135M draft and 360M target must assign the same IDs to tokens and encode every request identically.
The recipe rejects duplicate tokenized requests within or across splits.

## What is sampled

Each request supplies one final prefix position. Both models evaluate those same IDs in FP32 on CPU.
The target temperature stays at one. On six calibration requests, select the draft temperature with the highest mean full-vocabulary overlap.
The grid is 1, 0.8, 0.6, 0.4 and 1.2; the baseline wins exact ties.
Freeze the choice before scoring six separate evaluation requests. Always exercise 0.6 even if calibration selects one.

For each evaluation prefix and distinct arm, draw 32,768 proposal IDs from the calibrated distribution `q`.
Accept a proposal with probability `min(1, p[id] / q[id])`; on rejection draw from the normalized positive part of `p - q`.
Both steps use the complete FP64 proposal distribution. A NumPy calculation independently adds the accepted and replacement masses for every token.
The negative control verifies **the same proposals** with the uncalibrated distribution instead.
Its distinguishing event contains the IDs whose predicted probability exceeds the target under this incorrect verifier.

| Observation on these requests | Result |
| --- | --- |
| Calibration choice | Temperature 1; mean overlap 0.68637 |
| Expected / sampled acceptance on evaluation | 0.66084 / 0.66046 at 1; 0.59138 / 0.59131 at 0.6 |
| Correct verifier | Maximum analytic total variation from target below 6e-15; maximum sampled event error below 0.0045 |
| Stale verifier at 0.6 | Excess event probability above 0.02 on all six requests; largest predicted / sampled excess 0.34589 / 0.34728 |

The event checks also cover the target's most likely ID and eight buckets by ID modulo eight.
Finite samples cannot certify every token frequency. This is a conditional one-token experiment on authored prompts;
it measures neither multi-token accepted length nor serving speed. The selection did not improve on baseline here.

## Source and remaining blocker

As of December 11, 2026, [arXiv](https://arxiv.org/abs/2611.33111) lists v1 under CC BY 4.0.
The paper links [DeepSpec evaluation data](https://github.com/deepseek-ai/DeepSpec/tree/005e03b81cec38b7da6399833d609ee89a2587f2/eval_datasets)
and baseline checkpoints, including [RedHatAI](https://huggingface.co/RedHatAI/Qwen3.6-35B-A3B-speculator.dspark/tree/53814b238c3a6ce5f332066a6bedb9d179777ede)
(Apache-2.0) and [RadixArk](https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark/tree/b9a5dbdf03bc999c6c73c426b19c2d9041cea393) (card: other).
We did not verify a released author calibration patch or its software license. This independent replay includes no author code.
The [vLLM proposal](https://github.com/vllm-project/vllm/issues/70780) is a separate request for runtime support.

Native DSpark support remains unverified. Its ID-only proposal boundary cannot supply the conditional law used to draw each token.
Reopen with a native trace containing the committed prefix, sampled ID and actual full proposal law at each attempted position.
Compare a rejection and residual draw against that trace before measuring accepted length on disjoint requests.
