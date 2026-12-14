# Export trace windows for regular training

Use the selected `calls.jsonl` from a trace batch to build pretokenized datasets
without loading model weights. From a checkout with the trainer dependencies and
the pinned Qwen3 target tokenizer in the local Hugging Face cache:

```sh
python -m draftfit.agent_traces.replay_dataset \
  "$BATCH/calls.jsonl" "$BATCH/prompt-windows" \
  --max-length 512 --max-train-windows 16 --max-eval-windows 4
```

For a completed batch, the exporter automatically uses its saved session split.
Pass `--previous-split` for a ledger in another location.
To reproduce a completed training run, take the tokenizer, window length and
train/eval budgets from its `result.json` training record. For a tiny CPU
batch, add `--tokenizer-dir "$BATCH/training/target"`. Omit a budget for an
uncapped partition. Standalone snapshots without a ledger receive a new split. The command
also works before training: it needs canonical selected calls, not a checkpoint.

If selection removed calls, retain the complete snapshot. For `calls.jsonl`
the exporter discovers its sibling `all-calls.jsonl`; for other file names,
pass `--lineage-calls PATH`. This file supplies fork ancestry, including parents
with no eligible calls. Only selected calls produce windows. The export neither
reselects responses nor changes the source snapshots.

The output directory must be new. It contains `train.jsonl`, `eval.jsonl`,
`test.jsonl`, and a manifest of session assignments, history, budgets and
window counts. Each JSONL row has integer arrays `input_ids` and `loss_mask`.
Rows follow snapshot order within their partition. A capped partition can end
partway through a response. Continuation windows include the same one-token
response overlap used by the trainer. Text selected before a tool call has no
synthetic end-of-turn token.

Pass `train.jsonl` as the normal trainer's training data and `eval.jsonl` as
validation data. The standard `prepare_prompt_tasks` reader detects the two
arrays automatically; use the export window length or larger as its
`max_length`. Keep `test.jsonl` for independent evaluation. It is empty if
the ledger has no test sessions. Token IDs can be decoded back to private
conversation text; keep the export as private as the source batch.
