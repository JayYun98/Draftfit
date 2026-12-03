# Draft dataset v2 instructions

Use this source checkout recipe to build a draft corpus with explicit source, domain, and length quotas.
The [recipe](draft_dataset_v2.yaml) pins eight pools in seven Hugging Face repositories.
Its percentages count completed assistant generation events. The `agent-aware` preset in
`draftfit data presets` samples source conversation rows.

The v2 default does not include APIGen-MT. For an optional research comparison,
substitute up to five percentage points of Nemotron interactive events where
permitted by the [APIGen-MT license](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k).
Keep its related evaluation environment separate from an independent holdout.

## Resume an experiment

1. Find the matching local manifest and run receipt. If the files are missing,
   restore a saved run or repeat its pinned scan. Compare its digest before
   treating a rebuild as the same artifact.
2. Read the artifact's `manifest.json` and verify its file digests. Resume from the
   last step with matching artifacts:

   | Artifact | Next step |
   | --- | --- |
   | `kind: draft_dataset_v2_stage` | Count source rows, unique task groups, and candidate requests separately. Review labels and tool schemas, pin the serving profile, and generate a small real sample. The request JSONL files have no current target responses. |
   | Stage plus matching teacher profile and results | Check actual prefix and output lengths per pool, expand the candidate supply with the same split assignments, and attempt selection. |
   | `kind: draft_dataset_v2_selection` | Check `recipe_run`, `counts.*.events`, and the stage, teacher, and file digests. Confirm the planned corpus size and exact tokens and mask before capture. |

3. Record the input manifest path and SHA-256, the split and event counts, and
   the next unmet gate with the experiment results. Count completed training events
   from a real selection manifest and its `train.tokens.jsonl`.

## Stage the source tasks

Use the [dataset environment](../README.md). Run this command from the source
checkout root:

```sh
dataset_python=${DATASET_PYTHON:-.dataset-work/venv/bin/python}
dataset_tool=scripts/datasets/draft_dataset_v2/prepare.py
dataset_work=.dataset-work/draft-dataset-v2

"$dataset_python" "$dataset_tool" stage --hf \
  --limit-per-pool 192 --shards-per-pool 6 \
  --output "$dataset_work/staged"
```

The command streams pinned files. The JSONL sources start at the first row.
Treat this scan as an adapter check. Use larger, reviewed candidate pools for the corpus.
To reuse local source files, replace `--hf` with `--raw-dir DIR`. Name each file
`<pool>.jsonl` and keep the upstream schema. The stage records local input digests separately.

Read `manifest.json` for split, source, and format counts. Inspect `domain_review.jsonl` for
PerfectBlend domain labels. Pass a reviewed JSON map of source row IDs to
`primary_domain` values with `--domain-labels FILE`. Use `--duplicate-clusters FILE`
with a JSON array of source row ID arrays to group known near duplicates.

Pass the serving harness's OpenAI function definitions with `--swe-tools FILE` for
SWE-smith. The dataset rows carry history and call IDs. They do not supply a tool registry.
Inspect `requests_missing_tool_schema` before sending requests to the teacher.
Known tool result IDs are retained. The adapter rejects ambiguous results and conflicting schemas.

The stage groups known source IDs, matching user turns, and matching evidence before expansion.
SWE-smith sometimes uses the user role for environment observations. Later observations stay
in the prefix and do not link separate issues. The initial issue still counts as a user turn.
The seed assigns those groups to 90/5/5 hash ranges. Actual group counts can differ.
When you add candidates, pass the previous stage with `--inherit-splits DIR`.
This retains task and document ownership, including earlier distractors, and
rejects an identical message and tool prefix assigned to a different split.
If a duplicate links frozen groups, resolve it before rebuilding, even when one row is absent.

## Generate one assistant event per request

Use the actual serving target, tokenizer, chat template, context, reasoning mode, and decoding settings.
The v2 recipe requires 12,288 tokens of context. The teacher output must include exact token IDs.
`prepare.py` stages inputs and selects events. Supply a generation adapter for the chosen backend
to write the teacher ledger below.
Send the `prefix` and `tools` fields from each split's request file to the selected backend.
Keep source histories fixed. Generate only the next assistant response.
Keep call arguments and returned text as data. Do not execute tools during this step.

Write a teacher profile JSON with these fields:

| Field | Value |
| --- | --- |
| `target_id`, `tokenizer_id`, `runtime`, `reasoning_mode` | Exact backend identities and selected mode |
| `target_revision`, `tokenizer_revision` | 40 digit commit ID or 64 digit SHA-256 |
| `template_sha256` | Digest of the serving template |
| `context_limit`, `vocab_size` | Integer limits of the actual target |
| `decode_settings` | Settings used for this run |

Keep this profile with the ledger. The selected manifest pins its digest.

Write one JSONL result per request with `id`, `request_sha256`, the profile file's
`profile_sha256`, and `finish_reason`. A `stop` or `tool_calls` result must also include
`assistant`, `prefix_ids`, and `output_ids`. Record `length`, `context_limit`, and `error`
separately. The selector excludes these rows.

The teacher adapter owns template application and exact token capture.
Do not retokenize the response text to construct `output_ids`.
For an initial feasibility check, measure the actual prefix and output on a small sample from every pool.
Use the stage reports and the measured lengths to set the next scan size.
LongMIT can add whole distractor documents while keeping every clue document.
LongCite keeps the full document and uses a plain question instruction.
These operations do not establish a token length until the teacher renders the request.

## Select the corpus

```sh
"$dataset_python" "$dataset_tool" select \
  --stage "$dataset_work/staged" \
  --teacher-profile "$dataset_work/teacher-profile.json" \
  --teacher-results "$dataset_work/teacher-results.jsonl" \
  --size pilot --output "$dataset_work/pilot" \
  --report "$dataset_work/pilot-shortfall.json"
```

The pilot requires 20,000 training events, 400 validation requests, and 1,000 test requests.
The main recipe requires 100,000 training events. Each selection writes its own evaluation files.
Archive the pilot's `test.requests.jsonl` and its digest. Use that same file for later comparisons.
Select checkpoints on validation.
Use the `--train-events`, `--validation-per-domain`, and `--test-per-domain` overrides for a small test.
The selector records these runs as custom. Review PerfectBlend labels before the pilot.
`--allow-provisional-labels` enables a separate exploratory selection.

Selection applies all quotas together. It caps each training group at four events
and uses one request per evaluation group. It requires long inputs among the long
tool and document events. If candidate supply falls short, inspect the quota report.
The selector stops without producing a corpus.

| Output | Use |
| --- | --- |
| `train.jsonl` | Canonical conversations with source history and the regenerated assistant turn |
| `train.tokens.jsonl` | Exact teacher IDs and a loss mask for the current response |
| `validation.requests.jsonl`, `test.requests.jsonl` | Selected requests without the current reference answer |
| `*.events.jsonl` | Source and task IDs, length counts, diagnostic tags, and the training view |
| `manifest.json` | Verified output digests, actual quotas, distinct groups, and supervised token counts |

For online training, set `data.prompts_path` to the selected
`train.tokens.jsonl` in the run config. Clear `data.train_data_path` and
`data.hidden_states_path`. Match the selection's `teacher_profile` target and
tokenizer revisions to the run and verify retained IDs and masks with its limits.
`target prepare --train-data` expects conversation JSONL.
For offline capture, verify that the adapter preserves the exact IDs and mask.
Use conversation JSONL only after verifying that the chosen renderer reproduces
both. The native `hf` renderer rejects `data.train_only_last_turn: true`.
See the [input paths](../../../docs/DRAFTFIT_TRAINING_CAPABILITIES.md#dataset-and-capture-inputs).
The text benchmark in this checkout does not handle tool histories.
Use the serving harness for tool and repository cases.
Count training anchors at capture or training time.

## Evaluate the selected draft

Compare identical requests across runs and report decode throughput, TTFT and
end-to-end latency separately. Report accepted and committed tokens per
verification, whether the committed count includes the bonus token, and
acceptance by draft position and current context length. Keep per-domain sample
counts and report both balanced and recipe-weighted aggregates. Also report
task success for tool and repository work.

Optional external panels include [LongBench](https://huggingface.co/datasets/zai-org/LongBench)
for document and code context, [BFCL](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard)
with its evaluation harness for tools, and [SWE-bench Verified](https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified)
for repository tasks. Pin the chosen benchmark files, harness and cohort. Check
training overlap at the task level and exclude held-out repositories entirely
if the claim requires unseen repositories.

## Verify the preparation path

```sh
"$dataset_python" scripts/datasets/draft_dataset_v2/test_prepare.py -v
```

The tests cover grouping, valid tool history, exact quotas, truncated results, and the loss mask.
They use a synthetic teacher ledger. Check the real target adapter before capturing features.
