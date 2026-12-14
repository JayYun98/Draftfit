# Dataset recipes

These source checkout tools keep data preparation separate from the trainer.
Git tracks recipe files, source pins, code, tests, and instructions. Write raw
downloads, review lists, requests, teacher results, selected corpora, and
feature caches to the ignored `.dataset-work/` directory. Preserve immutable
manifests and file hashes with local or access controlled run records.

| Recipe | First action | Outputs |
| --- | --- | --- |
| [Draft dataset v2](draft_dataset_v2/README.md) | Stage the pinned pools or equivalent local files. | Candidate manifests, then exact-token selection after teacher generation. |
| [Changed target adaptation](target_shift/README.md) | Compare the existing draft against the changed target. Materialize the public regression and exclusion references. | Reference manifest and a corpus and evaluation plan for a bounded adaptation. |
| [Legacy row presets](../../docs/basic_usage/data_preparation.md) | Choose a preset when the unit is a conversation row. | Conversation JSONL. |

Use a separate Python 3.12 environment so dataset dependencies do not replace
dependencies in a tested training runtime.

```sh
uv venv --python 3.12 .dataset-work/venv
uv pip install --python .dataset-work/venv/bin/python -r scripts/datasets/requirements.txt
```
