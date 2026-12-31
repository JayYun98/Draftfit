# Serving the cold Qwen4 loop

## Distribution

- `Looped-Qwen4-35B-A3B-MLX` is the shared overlay with selectable pinned MLX bases.
- [Looped-Qwen4-35B-A3B-MLX-4bit](https://huggingface.co/jayyun98/Looped-Qwen4-35B-A3B-MLX-4bit) bundles the evaluated base under `base/`, plus the same overlay. The custom runner uses the bundled files without fetching a second checkpoint. Leaving the stock config under `base/` prevents automatic loaders from silently running the stock network at the model ID.
- [MLX-3bit](https://huggingface.co/jayyun98/Looped-Qwen4-35B-A3B-MLX-3bit) and [MLX-6bit](https://huggingface.co/jayyun98/Looped-Qwen4-35B-A3B-MLX-6bit) are separate bundles with the same layout. The model cards and [run record](RESULTS.md) describe the functional checks and the 3-bit prefill split difference.
- Separate IDs make sense for executable, validated packages. Prefer the same official FP8 base for the first vLLM and SGLang ports. Publish engine-specific launchers and verification results before advertising support; the base checkpoint can be shared.

## Native engine contract

The [official Qwen4 FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c) has the same 40-layer, four-stream text layout as the evaluated MLX base. It is a different quantization; output tokens need not match the 4-bit pilot. The [vLLM model port](https://github.com/vllm-project/vllm/pull/71659) and [SGLang model port](https://github.com/sgl-project/sglang/pull/55182) serve stock Qwen4. The [original loop plugin](https://github.com/jasontitus/loopedqwen-next/tree/f5a65e6eec17505dc26b862bc91209a13ab86bf5/vllm_looped_qwen4_exp) targets Qwen3.8-Flash-Next and uses a different checkpoint schema and recurrence.

The text loop uses 40 sets of weights and 56 independent cache slots in execution order. The second pass reuses original weights 12–27, with 12 additional Gated DeltaNet states and four additional Qwen Sparse Attention states. The PLE lookup in the prelude runs once. At slot 12, retain the materialized hyper-connection state. At slot 28, use the retained state and the first-pass exit for the FP32 per-stream carry before invoking layer 12 again. Slot 44 resumes the original readout at layer 28. All other bridge and LoRA contributions in the published cold adapter are zero.

| Engine | Integration point | Port scope |
| --- | --- | --- |
| vLLM | Patch the pinned Qwen4 text path. Materialize the pending hyper-connection combine at both recurrence boundaries. | Text, one GPU, FP8 KV, eager execution, prefix caching disabled. |
| SGLang | Patch the pinned Qwen4 text path. Give cache planning the expanded layer IDs and recompute the cached input normalization after the carry. | Text, one GPU, eager execution, radix caching disabled. |

The ports preserve the original module IDs 0–39 and assign 40–55 to the repeated calls. The importer checks the source hash before applying the patch in each worker. The checkpoint view has one copy of the official shard files on disk. The native FP8 loader loads the repeated tensors and scales into separate in-memory module parameters; allow for more weight memory than stock Qwen4. T=1 uses the original config and bypasses the patch.

### Reproduce the preflight

| Engine | Pinned ARM64 Docker image | Model source SHA-256 |
| --- | --- | --- |
| vLLM | `vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67` | `7231086ca7f183da3806f30ffc9eb4f9e697c81e6471c206a715fcd2dd8a18cb` |
| SGLang | `lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf` | `0095eb95813ec9070b7a8a5e81c535f73b4e5f2065c95b5f226e32cfaf01d259` |

Run from `serving/` in the Python environment of the matching engine. `--preflight` needs the exact release adapter (supplied by `--adapter`) and does not download the checkpoint. Reuse one download of the official FP8 revision with `--base-dir`.

The launcher uses the [reference Qwen4 tokenizer](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/4d35041fcd017a5608bd83bb65388757919d029c/README-tokenizer.md). It checks the original tokenizer and processor asset digests before letting the engine import the code. The pinned tokenizer ran locally with Transformers, `tiktoken`, and `xgrammar` and round-tripped a mixed Korean and English test string.

```sh
python serve.py vllm --adapter /path/to/adapter.safetensors --preflight
python serve.py vllm --adapter /path/to/adapter.safetensors --base-dir /path/to/pinned-fp8 --context 640
python smoke.py --passes 2
```

Use `sglang` in place of `vllm` to inspect the other port. Use `--passes 1` with the server and smoke commands for the stock control. The smoke sends short and long text requests individually and concurrently and reports whether the responses match across request schedules. It covers startup and text generation on those requests. A full CUDA check needs matched-precision logits and state comparisons against an independent recurrence reference.

### Run the CPU fixture

Use a Python environment with PyTorch and `safetensors`. Extract the two model
source files from the pinned images above. Their modules are
`vllm.models.qwen4_exp.nvidia.model` and `sglang.srt.models.qwen4_exp`.
Set `VLLM_SOURCE` and `SGLANG_SOURCE` to the extracted file paths.

```sh
FP8_ASSETS="$(mktemp -d)"
hf download Qwen/Qwen4-35B-A3B-FP8 --revision 4d35041fcd017a5608bd83bb65388757919d029c \
  --include '*.json' --include '*.py' --include 'tiktoken.model' --local-dir "$FP8_ASSETS"
python verify_cpu.py --vllm-source "$VLLM_SOURCE" --sglang-source "$SGLANG_SOURCE" \
  --config "$FP8_ASSETS/config.json" --index "$FP8_ASSETS/model.safetensors.index.json" \
  --tokenizer-files "$FP8_ASSETS"
```

The fixture uses placeholder shard files and does not download the FP8 weights.
The patch code adapts small source fragments from [vLLM](https://github.com/vllm-project/vllm/blob/main/LICENSE) and [SGLang](https://github.com/sgl-project/sglang/blob/main/LICENSE), both under Apache 2.0.

## Local evidence

[`cold_reference.py`](serving/cold_reference.py) checks the exact release SHA-256, extracts the only active gate, and maps weight IDs to cache slots. The official FP8 and released MLX text configs produce the same slot map: 42 GDN and 14 QSA slots. PyTorch CPU and MLX agreed on the published gate's carry to a maximum absolute difference of `2.38e-7` in FP32 and zero on the BF16 fixture. A tiny 4-bit native Qwen4 with the lowered slot map matched the original MLX runner's logits and GDN states bit for bit during prefill and two incremental calls; QSA offsets also matched.

[`verify_cpu.py`](serving/verify_cpu.py) uses the actual model source extracted from each pinned image. On CPU fixtures, both T=1 and T=2 matched the independent reference for output, two interleaved prefill and decode requests, distinct states, and one PLE prefetch per model call. The official FP8 index has 64,361 original tensor names and 24,928 additional load names for the repeated modules. These checks cover the scheduling and weight mapping. They do not establish FP8 kernel execution or native server compatibility.

The live GB10 vLLM image also parsed the original config as 30 GDN and 10 QSA layers and the staged config as 42 GDN and 14 QSA layers. It preserved the cold loop flag on the expanded config. That check did not load any weights.

## December 5 CUDA attempt

Vast.ai ran the pinned ARM64 vLLM image on an NVIDIA GB10 (`sm_121`, PyTorch 2.14.0+cu132). SSH, model source validation, adapter validation, and both config parses passed. The official FP8 snapshot downloaded and the T=2 server started initializing. The host closed the SSH connection before the API returned a result or the engine log could be collected. The cause of the disconnect was not verified. Neither arm returned text during that attempt.

The first offer reached the SSH authentication timeout and was removed before downloading model weights. The second was removed after the connection closed. The provider's charges were $0.010 and $0.034, respectively, including storage and metered transfers. Both removals were confirmed. There was no qualifying offer for another full run within the remaining budget.

The launcher accepts `--engram-storage disk` with a bounded `--kv-cache-mib`. The December 5 attempt did not verify that configuration on GB10.

## December 6 native checks

The pinned [x86 vLLM image](https://hub.docker.com/r/vllm/vllm-openai/tags) at `sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae` generated text in stock and Cold T2 on an NVIDIA RTX PRO 6000 Blackwell Server Edition. The test used one GPU, eager mode, a 4,096-token context, disk Engram storage and 1,536 MiB of KV cache. Cold T2 matched both 16-token smoke responses across serial and concurrent schedules. One of the stock responses changed. `VLLM_BATCH_INVARIANT=1` stopped stock initialization because the build does not implement it for the GDN attention backend.

The RTX smoke used `python serve.py vllm --base-dir /path/to/pinned-fp8 --gpu-memory-fraction 0.87 --engram-storage disk --kv-cache-mib 1536 --context 4096`, once with `--passes 2` and once with `--passes 1`.

Both arms completed the same 23 benchmark prompts. Stock and Cold T2 both passed 4/9 BigCodeBench and 7/8 BFCL prompts; HumanEval+ was 5/6 for stock and 4/6 for Cold T2. An independent reviewer regraded all recorded outputs offline. See the [published scope and results](https://huggingface.co/jayyun98/Looped-Qwen4-35B-A3B-MLX/blob/0aa201773e86eb3b4e5255f2fbe090477d59446e/BROAD_EVALUATION.md#serving-beyond-apple-silicon). Use official Qwen4 FP8 for general NVIDIA deployment.

The first SGLang run reached the pinned ARM64 image but stopped in preflight because the model source resolver looked up a namespace parent before it had been imported. The resolver now finds nested namespace packages without loading the engine. With the exact model source from the deployment images, local preflight passed for stock and Cold T2, as did both engines' CPU forward fixtures. The first SGLang run did not reach GPU generation.

The next SGLang attempt passed the namespace preflight on GB10 but stopped before loading weights: the packaged parser rejected `--disable-piecewise-cuda-graph` in both arms. The launcher now uses `--disable-prefill-cuda-graph` and retains `--disable-decode-cuda-graph`. The argument parser extracted from the exact ARM image accepted and prepared both corrected commands locally.

The final GB10 run verified those same commands in the installed image before transferring the FP8 snapshot. At server configuration, both arms stopped because this build rejects `--language-model-only` for `Qwen4ExpForConditionalGeneration`. We reproduced that architecture check locally with the pinned config and no model shards. Both arms stopped before weight loading and returned no text. A future run should check configuration resolution with the pinned config and tokenizer before fetching the shards. SGLang is outside the verified engine scope for the loop.
