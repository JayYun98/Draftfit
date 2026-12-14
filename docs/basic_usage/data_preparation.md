# 📝 Data Preparation

## 📍 Overview

Data is an important aspect of speculative decoding as the quality of the dataset directly affects the acceptance rate of the draft model. In this section, we will introduce how to prepare the dataset for both online and offline training.

## ☁️ Canonical Dataset Presets

`draftfit data presets --dataset NAME` exposes the checked-in text presets
and fixed-size mixtures:

| Family | Presets |
| --- | --- |
| General chat | `ultrachat`, `sharegpt`, `eaglechat`, `perfectblend`, `perfectblend-dedup`, `perfectblend-llama3.1-8b-instruct`, `perfectblend-llama3.3-70b-instruct`, `perfectblend-llama4-scout-instruct`, `perfectblend-llama4-maverick-instruct`, `magpie-qwen2.5-pro-1m-v0.1`, `nebius-llama31-8b-infinity-instruct` |
| Reasoning, math, and code | `opc`, `gsm8k`, `hendrycks_math`, `math_qa`, `codealpaca-20k`, `opencodeinstruct`, `magicoder-evol-instruct`, `sciq`, `camel` |
| Agentic | `apigen-mt`, `nemotron-agentic` |

VLM data preparation and training, including ALLaVA and ShareGPT4V, are not
supported.

Every successful preset writes the same stable `id` + `conversations` JSONL
contract. Use `--split-eval` to create a deterministic 95/5 train/eval split;
`opc` additionally accepts `--opc-subset`.

Run the script from the repository root:

```bash
# ultrachat
python -m draftfit.data.prepare_presets --dataset ultrachat

# sharegpt
python -m draftfit.data.prepare_presets --dataset sharegpt
```

By default, each command writes `<preset>_train.jsonl` under `cache/dataset`.
Use `--output-path` to choose another output directory and `--sample-size` to
cap the number of source rows.

For a local ShareGPT-format dataset, pass a JSON or JSONL file with
`--data-path`:

```bash
python -m draftfit.data.prepare_presets \
    --dataset sharegpt \
    --data-path ./raw_sharegpt.jsonl \
    --output-path ./cache/dataset
```

Each raw row must contain an `id` and a `conversations` list whose messages use
ShareGPT's `from` and `value` keys. Custom paths are intentionally limited to
the `sharegpt` preset.

For event quotas, grouped splits, and exact tokenizer IDs, use the source checkout
[dataset recipes](../../scripts/datasets/README.md). The existing presets below
continue to sample conversation rows.

### Fixed-size dataset mixtures

From the repository root with the [CPU environment](../ENVIRONMENT.md) active,
choose a total number of output conversation rows:

```bash
uv run --no-project python -m draftfit.data.prepare_presets \
  --dataset baseline --sample-size 10000 --output-path ./cache/baseline-dataset

uv run --no-project python -m draftfit.data.prepare_presets \
  --dataset agent-aware --sample-size 10000 --output-path ./cache/agent-dataset

uv run --no-project python -m draftfit.data.prepare_presets \
  --dataset mix --sample-size 10000 --output-path ./cache/custom-dataset \
  --ratios perfectblend-dedup=60,opencodeinstruct=20,apigen-mt=10,nemotron-agentic=10
```

| Mixture | PerfectBlend dedup | OpenCodeInstruct | APIGen-MT | Nemotron-Agentic |
| --- | ---: | ---: | ---: | ---: |
| `baseline` | 80% | 20% | 0% | 0% |
| `agent-aware` | 70% | 10% | 10% | 10% |

`--ratios` can override either named mixture. Specify percentages as
`source=weight` pairs separated by commas; omitted sources get 0%, and weights
must sum to 100%. Fractional percentages are accepted. Counts use
largest-remainder rounding, so the total equals `--sample-size`. `--seed`
(default 42) fixes source sampling and output order. `--split-eval` reserves
5% of the selected total for a separate `_test.jsonl` file; source proportions
apply before that split. Existing mixture files are never overwritten. A source
with too few usable unique rows raises an error instead of changing the ratio.

Sources: [PerfectBlend deduplicated](https://huggingface.co/datasets/tepirale/open-perfectblend-deduplicate-mlabonne),
[OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct),
[APIGen-MT-5k](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k), and
[Nemotron-Agentic-v1](https://huggingface.co/datasets/nvidia/Nemotron-Agentic-v1).
The Nemotron preset uses its `interactive_agent` split (about 19k raw rows);
APIGen-MT has about 5k raw rows. Incomplete raw dialogues are skipped and
replaced with another row; `apigen-mt` and `nemotron-agentic` also require
`--sample-size` when used alone so this filtering remains in effect. Large
requests can exhaust either source. APIGen-MT
is **CC BY-NC 4.0**; review its noncommercial terms and every source's license
before training or distributing a model. Tool calls are retained, so use a
tokenizer/chat template that supports tool messages.


## Resident local generation

The server backend remains the default. To generate training conversations
inside one instance without starting a separate inference server, opt into
the Transformers backend:

```sh
draftfit data regenerate --backend transformers \
  --model /path/to/local-target --local-files-only \
  --input-file-path ./data/train.jsonl \
  --output-file-path ./data/target-generated.jsonl \
  --device cuda --torch-dtype bfloat16 \
  --max-tokens 128 --temperature 0 \
  --auto-batch --max-auto-batch 32 --tuning-seconds 60 \
  --memory-fraction 0.9
```

Every input row needs a unique string or integer `id` and a valid text-only
`conversations` list. A configured tokenizer chat template is required.
Existing assistant replies are replaced. Later turns use the replies generated
for preceding turns, rather than the original assistant text.
Use the target's existing runtime and dependencies for quantized checkpoints;
this command does not dequantize or fall back to a floating-point target.
Remote model IDs require an exact `--revision`.
Structured reasoning output (`--reasoning save`) and GPT-OSS-specific request
handling remain on the server backend.

`--auto-batch` runs short CUDA generation probes using the longest representative
prompt. It reuses the existing throughput selector, keeps memory headroom and
prefers the smaller batch when throughput differs by less than 3%.
Probe calls preserve sampling RNG and do not write training rows.
Only CUDA OOM triggers a smaller-batch retry; other runtime errors propagate.
Batch one OOM fails. A shared GPU can lose free memory after a probe, so a saved
choice is advisory and the OOM fallback remains active.
This changes generation batching only, not training batch size, optimizer or LR.

The command writes an `.autotune.json` receipt, a `.regeneration.json` contract
and a `.progress.json` status beside the output. Tuning receipts contain timing,
memory and model/runtime identity, not prompt content. A cached choice must
match its identity, generation settings and tested prompt-length envelope.
The JSONL files commit only complete conversations. Resume with the same command
and `--resume`; a changed input or generation contract requires a new output.
This is completed-row resume, not bitwise sampling-RNG replay.
`--deadline-unix` supplies an optional absolute deadline; generation checks it
between batches and uses a cooperative generation time bound. A single native
kernel cannot be preempted by this option.

For a CPU smoke test, replace auto tuning with `--batch-size 1 --device cpu
--torch-dtype float32`. CUDA memory tuning, native serving correctness and
throughput need separate checks on the selected GPU/runtime. CPU tests do not
establish GPU performance or acceptance improvements.

## ↩️ Regenerate Datasets

When training speculative decoding draft models for a specific target model, instead of using the original dataset, we can regenerate the assistant responses using the target model to better align the draft model with the target model's output distribution. This will improve the acceptance rate of the draft model and the overall performance of the speculative decoding. According to the [EAGLE1 paper](https://arxiv.org/pdf/2401.15077), the EAGLE method is not very sensitive to the dataset quality, which means the performance is still good even if you use the original dataset. However, if you are looking for optimal performance in the production environment, it is recommended to regenerate the dataset using the target model.

The regeneration utility uses the OpenAI-compatible client to call SGLang's
HTTP API. Install it in the source-checkout environment before running the
repository script:

```bash
pip install -e '.[data]'
```

We can follow the following steps to regenerate the dataset. In the example below, we will use `meta-llama/Llama-3.1-8B-Instruct` as an example, you can replace it with your own target model.

1. Start the SGLang server for the target model.

```shell
python3 -m sglang.launch_server \
    --model-path meta-llama/Llama-3.1-8B-Instruct \
    --cuda-graph-max-bs 128 \
    --dtype bfloat16 \
    --mem-fraction-static 0.8 \
    --port 30000
```

2. Regenerate the dataset using the `regenerate_train_data.py` script.

```shell
python -m draftfit.data.regenerate \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --concurrency 128 \
    --max-tokens 98304 \
    --server-address localhost:30000 \
    --temperature 0.8 \
    --input-file-path ./cache/dataset/sharegpt_train.jsonl \
    --output-file-path ./cache/dataset/sharegpt_train_regen.jsonl
```

For reasoning models, add `--reasoning save` to store `reasoning_content` in the regenerated dataset. To use a reasoning model with thinking disabled, add `--reasoning disable`, which forwards `chat_template_kwargs.enable_thinking=false` to the SGLang server and does not save `reasoning_content`.

### Multi-turn structured reasoning

A regenerated multi-turn reasoning conversation stores several assistant
targets in one row. When training uses last-turn-only loss masking, only the
final assistant target is supervised. Convert the validated conversation-level
output into one generation-event row per assistant turn so every reasoning
target is trained with the visible history available at its serving boundary:

```bash
python -m draftfit.data.expand_reasoning \
    --input-file-path ./cache/dataset/sharegpt_train_regen_reasoning.jsonl \
    --output-file-path ./cache/dataset/sharegpt_train_regen_reasoning_exploded.jsonl
```

Each event ends at its current assistant target and preserves that turn's
`reasoning_content` and visible `content`. Historical assistant messages keep
only visible `content`; their hidden reasoning is removed from the event
context. Train the exploded output with `data.train_only_last_turn: true` in
the typed run config.

The converter accepts only successful rows with non-empty IDs, message content,
and assistant `reasoning_content`. Invalid input is written to a skipped JSONL;
if any turn is invalid, the entire source conversation is skipped. Output files
must be fresh and distinct from the input.

For maximum performance, we recommend to scale the number of GPUs to regenerate the dataset in data parallel mode. To do this, you can simply add more server addresses to the `--server-address` argument, e.g. `--server-address localhost:30000 localhost:30001 localhost:30002 localhost:30003`.

### Qwen ShareGPT recipes

The Qwen recipe wraps regeneration, complete-row accounting, and output
validation. It expects one or more SGLang servers to already be running; it does
not launch or stop the servers itself.

For Qwen3-8B non-reasoning regeneration, start a target server in one terminal:

```bash
python -m sglang.launch_server \
    --model-path Qwen/Qwen3-8B \
    --tp-size 1 \
    --dtype bfloat16 \
    --mem-fraction-static 0.8 \
    --host 0.0.0.0 \
    --port 30000
```

After `curl --fail http://127.0.0.1:30000/health` succeeds, run the recipe from
the Draftfit repository root:

```bash
MODEL_PROFILE=qwen3-8b \
INPUT_FILE=./cache/dataset/sharegpt_train.jsonl \
OUTPUT_FILE=./cache/dataset/sharegpt_train_regen_qwen3_8b_temperature0_non_reasoning.jsonl \
SERVER_ADDRESSES="localhost:30000" \
bash examples/data_regeneration/run_qwen_sharegpt_regeneration.sh
```

This profile sets temperature to zero, disables thinking through
`chat_template_kwargs.enable_thinking=false`, and rejects non-empty structured
reasoning in successful rows.

For Qwen3.6-27B structured-reasoning regeneration, start SGLang with the Qwen3
reasoning parser so the OpenAI-compatible response includes
`reasoning_content`:

```bash
python -m sglang.launch_server \
    --model-path Qwen/Qwen3.6-27B \
    --tp-size 1 \
    --dtype bfloat16 \
    --mem-fraction-static 0.8 \
    --reasoning-parser qwen3 \
    --host 0.0.0.0 \
    --port 30000
```

After `curl --fail http://127.0.0.1:30000/health` succeeds, run:

```bash
MODEL_PROFILE=qwen3.6-27b \
INPUT_FILE=./cache/dataset/sharegpt_train.jsonl \
OUTPUT_FILE=./cache/dataset/sharegpt_train_regen_qwen3.6-27b_temperature0_reasoning.jsonl \
SERVER_ADDRESSES="localhost:30000" \
bash examples/data_regeneration/run_qwen_sharegpt_regeneration.sh
```

The default maximum completion lengths are 4096 tokens for Qwen3-8B and 32768
tokens for Qwen3.6-27B. The server context length must accommodate both the
rendered prompt and `MAX_TOKENS`; override `MAX_TOKENS` when using a shorter
server context.

`INPUT_FILE` may point to another dataset without changing the recipe as long
as it is JSONL in the conversation format documented below, with a non-empty
string `id` and alternating `user`/`assistant` messages. Always choose a fresh
`OUTPUT_FILE`: the recipe deliberately refuses to overwrite or resume an
existing run.

For an output such as `dataset_regen.jsonl`, the recipe produces:

- `dataset_regen.jsonl`: successful regenerated training rows;
- `dataset_regen_error.jsonl`: request or generation errors;
- `dataset_regen_skipped.jsonl`: schema-invalid inputs and outputs excluded by the
  selected reasoning contract.

The run passes accounting only when
`success + error + skipped == input`. It prints the success fraction without a
fixed minimum threshold, then strictly validates every successful row,
including its conversation structure, reasoning contract, and absence of raw
`<think>` markers.

To distribute regeneration across independently launched servers, provide all
addresses as a space-separated list, for example:

```bash
SERVER_ADDRESSES="localhost:30000 localhost:30010" \
CONCURRENCY=64 \
bash examples/data_regeneration/run_qwen_sharegpt_regeneration.sh
```

## 🤩 Prepare your own dataset

Besides the provided datasets, you can also prepare your own dataset. We support two formats:

### Option 1: Conversation Format

You should prepare the dataset in jsonl format and the schema should look like this:

```json
{
    "id": "xxxx",
    "conversations": [
        {
            "role": "user | assistant",
            "content": "The message content"
        }
    ],
}
```

### Option 2: Pre-formatted Text Format

If you already have conversations formatted with a specific chat template, you can use the pre-formatted text directly:

```json
{
    "id": "xxxx",
    "text": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\nHi there!<|im_end|>\n"
}
```

This format is useful when you have pre-formatted prompts that were used during training of the target model and have raw generations from the target model.

To use preformatted datasets, set `data.is_preformatted: true` in the run
config. `data.chat_template` is still required and must match the template used
to create the text. Draftfit uses it to identify assistant spans and build the
loss mask.

```bash
# After copying a disaggregated online example YAML, set these data fields:
# data:
#   train_data_path: ./your_preformatted_dataset.jsonl
#   is_preformatted: true
#   chat_template: llama3
draftfit train -c ./my-eagle3-disaggregated.yaml
```

## 💾 Prepare offline target features

Offline EAGLE3, DFlash, Domino, and DSpark runs consume target features created
by `draftfit capture`. Select the same strategy and draft
configuration that the later training recipe uses; these values determine both
the target layers captured and the checkpoint schema. For example, prepare the
checked-in Qwen3-8B DFlash recipe with:

```bash
torchrun --nproc_per_node=8 \
    -m draftfit.offline_capture.prepare \
    --strategy dflash \
    --target-model-path Qwen/Qwen3-8B \
    --draft-model-config configs/qwen3-8b-dflash.json \
    --data-path ./cache/dataset/sharegpt_train.jsonl \
    --output-path ./cache/hidden_states/qwen3-8b-dflash-sharegpt \
    --chat-template qwen \
    --max-length 3072 \
    --tp-size 1 \
    --batch-size 32
```

Use these strategy/model pairs for the checked-in local offline recipes:

| Strategy | Target model | Draft config | Output path used by the recipe |
| --- | --- | --- | --- |
| EAGLE3 | `Qwen/Qwen3-8B` | `configs/qwen3-8b-eagle3.json` | `cache/hidden_states/qwen3-8b-sharegpt` |
| DFlash | `Qwen/Qwen3-8B` | `configs/qwen3-8b-dflash.json` | `cache/hidden_states/qwen3-8b-dflash-sharegpt` |
| Domino | `Qwen/Qwen3-8B` | `configs/qwen3-8b-domino.json` | `cache/hidden_states/qwen3-8b-domino-sharegpt` |
| DSpark | `Qwen/Qwen3-4B` | `configs/qwen3-4b-dspark.json` | `cache/hidden_states/qwen3-4b-dspark-sharegpt` |

`--strategy` defaults to `eagle3` for compatibility. Pass it explicitly in
reproducible jobs. `--draft-model-config` is required for Domino and DSpark;
passing the same explicit config used by training is recommended for every
strategy. Capture layers come from the resolved draft config. EAGLE3 retains
target-derived defaults for legacy configs that do not define
`eagle_config.eagle_aux_hidden_state_layer_ids`.

Each output record contains the strategy's exact offline feature contract:

| Strategy | Tensors in each `.ckpt` or `.ckpt.gz` record |
| --- | --- |
| EAGLE3 | `input_ids`, `loss_mask`, `hidden_state`, `aux_hidden_state` |
| DFlash and Domino | `input_ids`, `loss_mask`, `hidden_states` |
| DSpark | `input_ids`, `loss_mask`, `hidden_states`, `target_last_hidden_states` |

For the DFlash family, `hidden_states` concatenates the target layers selected
by the draft config. DSpark additionally stores the target model's final hidden
state for its L1 and confidence objectives. Keep each strategy in a separate
output directory; the offline reader validates the contract instead of
silently adapting incompatible features.

D-PACE uses `training.strategy: dflash` and the DFlash feature schema. DTA also
uses `--strategy dflash`, but feature preparation must receive its DTA draft
config so the captured layer contract matches the training run.

For preformatted input, add `--is-preformatted` to the same command and keep
`--chat-template` aligned with the template already applied to the text:

```bash
torchrun --nproc_per_node=8 \
    -m draftfit.offline_capture.prepare \
    --strategy eagle3 \
    --target-model-path meta-llama/Llama-3.1-8B-Instruct \
    --draft-model-config configs/llama3.1-8b-eagle3.json \
    --data-path ./your_preformatted_dataset.jsonl \
    --output-path ./cache/hidden_states/llama3.1-8b-eagle3 \
    --chat-template llama3 \
    --is-preformatted \
    --max-length 2048
```

The preparation world size only parallelizes capture. The subsequent offline
run still uses the one `draftfit train` entry and self-launches the
data-parallel or EAGLE3 USP topology recorded under `deployment.trainer`.
Launch the matching recipe after its `data.hidden_states_path` points at the
generated directory:

```bash
draftfit train -c examples/configs/qwen3-8b-dflash-offline.yaml
```

See the [Training](training.md) guide for the complete run schema and supported
combinations.


## ➕ Handling Multiple Datasets

If you have multiple datasets, you can just merge them into the one jsonl file. For example, you can do something like this

```bash
cat dataset1.jsonl dataset2.jsonl > merged_dataset.jsonl
```

## Installed commands

Dataset tools ship with Draftfit; a source checkout is not required.
Use `draftfit data presets`, `draftfit data regenerate`,
`draftfit data expand-reasoning`, and `draftfit data validate`.
Offline capture is available as `draftfit capture`; for multiple ranks use
`torchrun --nproc_per_node=2 -m draftfit.offline_capture.prepare`.
Each command accepts `--help`. Default data and feature caches live under
`./cache/` relative to the working directory, never inside the installed package.
These commands replace the former preparation/regeneration scripts.
