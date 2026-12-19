# Export trace windows for regular training

Use the selected `calls.jsonl` from a trace batch to build pretokenized datasets
without loading model weights. From a checkout with the trainer dependencies and
the pinned Qwen3 target tokenizer in the local Hugging Face cache:

```sh
python -m draftfit.agent_traces.replay_dataset \
  "$BATCH/calls.jsonl" "$BATCH/prompt-windows" \
  --max-length 512 --max-train-windows 16 --max-eval-windows 4
```

For a completed batch, the exporter verifies the saved session assignments,
selected calls and, where applicable, the original pre-selection calls
against the training receipt. Explicit `--previous-split` and
`--lineage-calls` must agree with that batch. Older selected batches
without either `imported_sha256` or `split_history_sha256` can be recovered
with `--legacy-selection` on a trusted batch. This checks the selected file
digest and reproduces the recorded roles from the saved ledger. It ignores
unverifiable pre-selection data. The new manifest marks the assignment
source as `legacy_recorded_split`. This option rejects newer receipts and
external split or lineage overrides. For standalone calls, pass
`--previous-split` to reuse a ledger from another location.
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
An uncapped partition follows snapshot order. A capped partition rotates
calls across registered contributors within the partition; order is stable
within each contributor. A capped partition can end
partway through a response. Continuation windows include the same one-token
response overlap used by the trainer. Text selected before a tool call has no
synthetic end-of-turn token.

Pass `train.jsonl` as the normal trainer's training data and `eval.jsonl` as
validation data. The standard `prepare_prompt_tasks` reader detects the two
arrays automatically; use the export window length or larger as its
`max_length`. Keep `test.jsonl` for independent evaluation. It is empty if
the ledger has no test sessions. Token IDs can be decoded back to private
conversation text; keep the export as private as the source batch.

## Native invocation JSONL

If a model adapter recorded the actual IDs and a root assignment, convert
them directly without re-rendering. This is an alternative to collecting
paired messages. For example, save this single line in `calls-native.jsonl`:

```json
{"root_id":"task-1","session_id":"session-1","invocation_id":"call-3","attempt_id":"attempt-1","request_id":"req-3","target_identity":{"model":"example","revision":"r1","tokenizer":"v1"},"finished":true,"error":null,"finish_reason":"stop","prompt_token_ids":[10,11,12],"completion_token_ids":[13,14]}
```

Save a matching `policy.json`:

```json
{"root_splits":{"task-1":"train"},"target_identity":{"model":"example","revision":"r1","tokenizer":"v1"},"max_length":4096}
```

```sh
draftfit trace invocations calls-native.jsonl --policy policy.json --output ./windows
```

The example produces `input_ids=[10,11,12,13,14]` and
`loss_mask=[0,0,0,1,1]`. Keep earlier assistant and tool messages in the
actual prompt IDs. A tool's result first appears on the next invocation.
For nested captures, replace `completion_token_ids` with
`"outputs":{"0":{"token_ids":[13,14],"finish_reason":"stop"}}`.

Use one root per independent task including its subagents. Assign roots to
`train`, `dev` (written to `eval.jsonl`) or `test`. A session cannot cross
splits. Keep the complete call shorter than `max_length`. Supply at least
two completion tokens and one stopped output. Identical retries collapse;
conflicting IDs or token evidence abort the export. Use `index.jsonl`
for lineage and `manifest.json` for counts. The identity is compared to
your policy, not verified against installed model files. Include a positive
integer `vocab_size` in both target identities to enforce the token ID
range on prompt and completion. Otherwise IDs are checked only against
the nonnegative signed 32-bit range. Use a matching
target and tokenizer in regular training; this command does not turn
another target's IDs into Qwen3-4B calls.
