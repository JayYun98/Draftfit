---
license: apache-2.0
base_model: mlx-community/Qwen4-35B-A3B-4bit-text
base_model_relation: adapter
pipeline_tag: text-generation
tags:
- mlx
- qwen4
- recurrent-depth
- 4-bit
- experimental
---

# Looped-Qwen4-35B-A3B-MLX-4bit

This is the standalone 4-bit Apple silicon build of [Looped-Qwen4-35B-A3B-MLX](https://huggingface.co/jayyun98/Looped-Qwen4-35B-A3B-MLX). The repository includes the 31.26 GB MLX text base in `base/`, the untrained two-pass overlay, and its runner. The runner reads its local base and does not download a second model.

Layers 12 through 27 (zero-based) execute twice, sharing weights and keeping independent caches; all other layers run once. The overlay was not fine-tuned. This package is for text generation through `run.py` on Apple silicon.

## Run

Use Python 3.12, Git, and enough disk and unified memory for the 31.26 GB base plus generation overhead. The full 35B 4-bit base and this overlay were evaluated together on an M5 Pro with 64 GiB of unified memory.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'huggingface-hub==1.33.0'
hf download jayyun98/Looped-Qwen4-35B-A3B-MLX-4bit --local-dir Looped-Qwen4-35B-A3B-MLX-4bit
cd Looped-Qwen4-35B-A3B-MLX-4bit
python -m pip install -r requirements.txt
python run.py 'What is 17 × 24? Give the final number.' --reasoning-effort off
```

Use `--passes 1` for the stock comparison. For temporary shard downloads that use less disk, or to select 3-bit or 6-bit bases, use the [shared overlay](https://huggingface.co/jayyun98/Looped-Qwen4-35B-A3B-MLX).

## Provenance and validation

- Base: [Qwen's Apache-2.0 original](https://huggingface.co/Qwen/Qwen4-35B-A3B) and the unmodified [4-bit MLX text weights](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text/tree/a273992c21ffb7ce7fdfd67c360a6497d5bb364f) by `mlx-community`.
- Overlay: `adapter.safetensors`, SHA-256 `81d4efc1ccb19b3ae0a81e90e5505fb15d9c0daec1ee3c028dd3942cf7354b42`. The shared overlay model card reports the small 4-bit pilot: MBPP 12/16 for both settings; GSM8K 13/16 for stock and 14/16 for two passes. Two passes took longer on both tasks.
- The base and overlay are Apache 2.0. The runner is MIT (see `LICENSE-code`). Weight quantization does not make the loop executable in vLLM or SGLang; those engines need a port of the loop and its cache handling.
