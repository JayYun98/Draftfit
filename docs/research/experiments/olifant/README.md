# Olifant: which tokens reach the training set?

**Status: blocked.** The author’s four-token window builder drops the last piece of each input block in the fixture below.
A one-piece document therefore contributes no training target. Account for this behavior before using a tiny corpus to compare proposers.

In [Antal van den Bosch’s paper](https://arxiv.org/abs/2611.16714v1), an IGTree orders the four context positions by information gain.
It predicts the majority label at the deepest matching node. Each predicted piece becomes part of the next query.
This differs from counting n-grams in the current prompt or retrieving stored continuations with SpecMem.

## CPU check: two pretokenized documents

The intended fixture has four targets, one per real piece, with a fresh context after the blank line.
The following results came from the unmodified [author trainer](https://github.com/antalvdb/olifant-speculative/blob/6d7d17fe37bbfca6e4f0c1e2ca6f8f4c0d853ab8/scripts/train_olifant.py) on macOS arm64, Python 3.12.8, Transformers 5.8.1.

| Input blocks | Expected targets | Actual targets | Interpretation |
| --- | --- | --- | --- |
| `A` and `B C D` | A, B, C, D | B, C | Both block-final pieces are absent, including the singleton. |
| `A END` and `B C D END` | A, B, C, D | A, B, C, D | A disposable final piece restores the intended fixture rows. |

The trainer stops one position before the end of each block. The second run changes only the fixture.
`END` is an artificial piece, not a tokenizer EOS ID or a recommendation to alter published training data.

To reproduce, run in an empty scratch directory with Python and Transformers installed.
The check calls only the window builder; it needs no model, tokenizer download or TiMBL executable.

```sh
set -e
curl -fsSLo train_olifant.py https://raw.githubusercontent.com/antalvdb/olifant-speculative/6d7d17fe37bbfca6e4f0c1e2ca6f8f4c0d853ab8/scripts/train_olifant.py
echo '9f8eb474c5f28d449749b989ac46170ecb5d582f206fae5b0554b5ccc2ec5de4  train_olifant.py' | shasum -a 256 -c -
python -B - <<'PY'
from pathlib import Path
from train_olifant import window

expected = ["_ _ _ _ A", "_ _ _ _ B", "_ _ _ B C", "_ _ B C D"]
for name, pieces, observed in [
    ("plain", "A\n\nB C D\n", expected[1:3]),
    ("marked", "A END\n\nB C D END\n", expected),
]:
    path = Path(name + ".tok")
    path.write_text(pieces)
    rows = window(path, 4).read_text().splitlines()
    print(name, rows)
    assert rows == observed
PY
```

## Next CPU check and exit criterion

With the generated files still present, run the following command in a CPU environment with TiMBL installed:

```sh
python -B -c 'from pathlib import Path as P; from train_olifant import train_timbl; train_timbl(P("marked.l4r0"), P("model"), "a1")'
```

**Actual on this host:** the command exited 1 because `timbl` was absent from PATH. It wrote no instance base.
An earlier Linux TiMBL 6.5 file-based check classified a different 16-row fixture; it did not exercise the server adapter.

**Exit criterion:** record the TiMBL and timblserver versions, reload the new base, and compare file and server predictions for the same rows.
After `B`, both paths must return `C`, then `D` when fed back. The all-padding context has a tie between `A` and `B`: record the chosen label and require both paths to agree.
Also compare an unseen branch using the same pinned token-to-ID mapping. An instance base on disk alone does not pass this check.

Keep adoption blocked until the intended tokenizer yields the same draft IDs as the author adapter.
Then compare verified output with target-only greedy decoding, including EOS and rollback after a rejected draft.
Check startup failure, timeout and cleanup of the socket and child process.
This run did not exercise a published base, target model or GPU; it gives no acceptance, throughput or energy measurement.

## Sources and redistribution

The [source license](https://github.com/antalvdb/olifant-speculative/blob/6d7d17fe37bbfca6e4f0c1e2ca6f8f4c0d853ab8/LICENSE) is Apache-2.0.
The [author model repository](https://huggingface.co/antalvdb/olifant-speculative-ibases/tree/17fe65882f5149b8be73bb2cdc3a943ce6ff0a06) lists four binary instance bases and declares Apache-2.0.
Its EurLex config selects `mistralai/Mistral-7B-v0.1`, a four-piece window, `a1` and no class distributions.
The generation adapter uses a separate timblserver process, greedy decoding and batch size one.
[TiMBL](https://github.com/LanguageMachines/timbl/tree/a6883c3a5c468f0a353e4a796097734a5596a130) and [timblserver](https://github.com/LanguageMachines/timblserver/tree/7c1dfd3173acd2141a782a2c2b63b92cc49bb8ef) declare GPL-3.0.
Check each corpus and artifact’s terms before redistribution. This investigation ships no upstream code, model, dependency or training data.
