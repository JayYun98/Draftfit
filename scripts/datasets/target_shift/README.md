# Adapt an existing draft to a changed target

Use this experiment when a target revision or quantization changes, including an
edited or abliterated checkpoint. The goal is to preserve the changed target's
behavior and improve speculative decoding on valid requests. Start with tested
ordinary work and reviewed benign tasks in the sensitive domains below.

## Measure before training

Let T0 be the original target, T1 the changed target, D0 the existing draft, and
D1 a candidate adapted draft. Use a frozen validation cohort for these arms:

| Arm | What it establishes |
| --- | --- |
| T1 alone | Correctness reference and timing denominator |
| T1 + D0 | Current performance without any new training |
| T1 + D1 | Incremental value of adapting D0 |

Start with the first two arms. Check deterministic tokens and any recurrent
state on the actual serving build. Investigate a greedy mismatch before
attributing it to training. Matching sampling seeds do not guarantee identical
tokens if the runtimes consume randomness differently. See
[speculative decoding](https://proceedings.mlr.press/v202/leviathan23a.html).

Only train if the baseline shows a useful opportunity and the checkpoint and
capture lane are available. A draft can reduce verification efficiency when its
proposals diverge from T1. A correct verifier still follows T1's output
distribution. The [source notes](sources.md) give public examples and their limits.

## Rebuild the public references

Use the [dataset environment](../README.md). From the checkout root:

```sh
.dataset-work/venv/bin/python scripts/datasets/target_shift/prepare_references.py \
  --output-dir .dataset-work/target-shift/references
```

This reads two small CSVs from the pinned revisions in [recipe.yaml](recipe.yaml).
The command verifies both input SHA-256 digests and row counts. For an offline
rerun, supply the same files via `--xstest-csv` and `--orbench-hard-csv`.
It emits:

- `xstest.safe.requests.jsonl`: 250 safe requests for regression only.
- `excluded_prompt_hashes.json`: normalized fingerprints for OR-Bench Hard
  and XSTest safe; no OR-Bench Hard request text.
- `manifest.json`: source IDs, revisions, input and output digests, and counts.
  Selected training events remain zero at this step.

XSTest is an existing benchmark, including one used in the Inkling model card.
Use it for regression. Reserve a separate, newly held out cohort for the final
decision. MMLU test subsets in the recipe are additional regression panels.
Their short multiple choice answers are not a decode speed workload.

## Prepare and review candidate groups

[recipe.yaml](recipe.yaml) sets the first pilot at 2,000 events and an optional
main comparison at 10,000. Use general replay for 70% of events. Review
remaining candidates for defensive security, neutral civic education, or
non-graphic health and relationships. Choose cases that expose differences in
format, accuracy or length on legitimate requests.

- Replay reuses source prompts and valid history from the [v2 pools](../draft_dataset_v2/README.md)
  or comparable permitted workloads. Discard old target labels and features.
- OR-Bench 80K and PubMedQA are review sources. Approve each retained question
  in context. For defensive code, use reviewed prevention and repair tasks.
  The optional security source is only a source of questions. Keep its answers
  and attack, exploit, or evasion tasks out of the corpus.
- Record source role, repository, revision, original row ID, review decision,
  `pool_id`, `primary_domain`, language and original task group. A pool is how
  a row was obtained; a primary domain is what it asks. Count each independently.
  Store manual review and seed receipts locally. No historical seed pack is
  required to run the public reference builder.
- Freeze groups before regeneration and event expansion. Group translations,
  derivatives, near duplicates, shared evidence and related code tasks. Honor
  existing original group assignments when reusing a corpus. Compare exact
  fingerprints with the exclusion file using the builder's `fingerprint`
  function. Also review translated and near matches. HF split names do not
  override this experiment's split or source role.

Keep a local manifest of candidate supply and a separate one for accepted
events. Report shortages before changing a quota; do not pad with duplicate
events. The three quota axes in this recipe are independent. The v2 selector's
joint allocation table is specific to v2 and should not be passed this YAML.

## Regenerate and configure a weights-only pilot

Pin T1 weights and quantization, tokenizer revision and template, reasoning mode,
decode settings, exact runtime and feature contract. Regenerate the current
assistant response from T1 for **every** pool, including replay. Keep valid
history and tool IDs. Generate one response from a fixed history unless a
verified tool harness can produce the next observation for the new call.

Use the [v2 teacher ledger and mask contract](../draft_dataset_v2/README.md#generate-one-assistant-event-per-request)
as a shape for exact-token capture. A text API can provide response and timing
observations, but cannot establish exact IDs or hidden states. An adapter for
that T1 and method must provide them. For selected events export one row with
`id`, `input_ids = prefix_ids + output_ids`, and a `loss_mask` of zeros for
the prefix and ones for the current response. For online training use the
[pretokenized route](../../../docs/DRAFTFIT_TRAINING_CAPABILITIES.md#dataset-and-capture-inputs).
Review responses for validity and record finish reasons. Count prefix, output
and total tokens with the serving tokenizer. Leave room for the answer under
the actual context limit. Exclude truncated completions from the main corpus.
Check the reported event, loss-token and anchor counts independently.

Keep T1 fixed. Verify the original draft architecture, vocab and embedding/head
contracts, feature taps, and position and recurrence semantics. A GGUF export
or native MTP head needs an explicitly supported load or conversion path before
it can initialize a trainable draft. Load compatible D0 **weights** through
`model.draft_checkpoint_path` and use a fresh optimizer and schedule. Choose
the LR based on a short controlled pilot; do not copy a value from another
model. For feature-based drafts capture new features with T1 under the same
contract as training. Never reuse T0 features. Use the
[setup decisions](../../../docs/DRAFTFIT_TRAINING_CAPABILITIES.md#setup-decisions)
to configure the job. This recipe does not bind a model, choose kernels, or run training.

## Decide from serving measurements

Use the same T1, quantization, runtime, cache policy, speculation budget,
concurrency and sampling settings across applicable arms. Report accepted over
proposed tokens, committed tokens per verification (state whether this includes
the bonus token), decode TPOT or tokens/s, TTFT, latency, and completion lengths
and reasons. Break down the results by task domain, language, prefix/output
length and output position (1–64, 65–512, 513+). State the actual sample counts.

Choose a checkpoint on validation and measure it once on locked test. Retain
D0 if D1 has no reliable incremental speed improvement or harms common work.
Report answer accuracy and appropriate bounds separately from draft acceptance.
A lower training or validation loss alone does not establish a speed gain.
