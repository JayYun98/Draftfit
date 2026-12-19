# Source-checkout verification tools

User workflows ship in the installed package:

| Command | Purpose |
| --- | --- |
| `draftfit data prepare` | Normalize local conversations |
| `draftfit data presets` | Prepare public dataset mixtures |
| `draftfit data regenerate` | Regenerate target responses |
| `draftfit data expand-reasoning` | Expand reasoning events |
| `draftfit data validate` | Validate conversations |
| `draftfit capture` | Capture offline teacher features |

Repository verification lives in `packaging/check_public_install.py`,
`integration/validate_ling_replay.py`, and [GPU gates](integration/README.md).
The patch installer is [patches/sglang/apply.sh](../patches/sglang/apply.sh).
Performance tools live in [benchmarks](../benchmarks/README.md).
See [data preparation](../docs/basic_usage/data_preparation.md) and
[environment setup](../docs/ENVIRONMENT.md) for commands and requirements.
GPU gates are opt-in checks, not a general production certification.

## Agent trace verification

Use a disposable Python 3.12 CPU environment. From the checkout root, choose
a fetched base revision and a **new** output file. For the last commit use
`--base HEAD^`; omit the flag to compare local work with HEAD.

```sh
uv venv --python 3.12 .venv-trace
uv pip sync --python .venv-trace/bin/python --torch-backend cpu --require-hashes \
  requirements-cpu.lock requirements-trace-validation.lock
.venv-trace/bin/python -m scripts.trace_coverage --base origin/dev --markdown trace-report.md
```

The **Public CPU gate → trace-validation** job runs the same check for a PR
using its actual base and head commits. The job summary contains the Markdown
tables. Link that summary or copy the generated tables into PR verification.
For manual workflow runs the baseline is the previous commit. Compare a feature
change with a specific earlier feature commit when the PR base predates the
adapter. A missing package is marked absent; a missing commit fails the command.

- **Python AST dependencies:** before and after module count, physical lines,
  distinct directed import edges, maximum outgoing neighbors, cycle detection
  and number of adapter modules importing PyTorch. The adapter and the wider
  [shared inventory](../scripts/trace_dependencies.py) use the same path rules
  on both sides. Counts include local imports in functions; they describe
  static imports inside each scope, not dynamic imports or runtime calls.
- **Function structure:** largest adapter function, decision sites and counts
  over the local review thresholds (80 lines or 15 decisions). These flag
  code for review; see [counting rules](../docs/reports/agent-trace-local-serving.md#correctness-and-structure).
- **Test coverage:** candidate covered/total line, branch and combined counts
  and percentages for each scope. The [runner](../scripts/trace_coverage.py)
  collects offline unit, shared, web and subprocess tests. It sums counts before
  division. All six unrounded ratios must be **strictly above 80%**. Missing
  files, missing branch data, changed product code or failed tests fail the
  check. A partial report is not a pass. This is separate from repository-wide
  coverage, frontend tests, installed-wheel checks and GPU verification.

For dependency data alone, run `python -m scripts.trace_dependencies` with
an optional positional revision. Keep generated reports out of source control.
