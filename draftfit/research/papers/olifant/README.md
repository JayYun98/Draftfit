# Olifant: from corpus windows to greedy verification

**CPU investigation verified for the published EurLex base.** On Linux, the author’s loader and socket client returned the same draft IDs as the TiMBL file classifier on 24 distinct windows. The greedy boundary tests below use a small constructed verifier. Draftfit has no Olifant serving adapter or measured deployment speedup.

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

## Linux: do the file and server classifiers agree?

The December 3 CPU run used Debian arm64 packages `timbl 6.5-3` and `timblserver 1.14-3`. It trained two new IGTree bases with `-a1`. Both write-only training commands returned 1 but produced nonempty bases. Both batch reloads exited 0. A diagnostic socket client queried the same saved bases through a real timblserver.

Each base received six fixed contexts and three feedback queries. The last three windows depend on the preceding prediction, so they can differ between bases.

| Training rows | Labels in query order | File vs. server |
| --- | --- | --- |
| Four marked rows from the window check | A C D A A D A A A | 9/9 identical |
| Control: four copies each of four rows mapping contexts to A, B, C, D | A C D A B D A B C | 9/9 identical |

For example, the all-padding tie in the marked base returned `A`; the unseen `X X X X` also returned `A`. After `B`, feeding back the predicted `C` gave `D`. The harness stopped each test server and checked that its port no longer accepted connections.

To reproduce the marked pair, use a fresh scratch directory containing the `marked.l4r0` produced above. Use the Linux package versions given above:

```sh
set -e
rc=0
timbl -f marked.l4r0 -a1 -I marked.ibase || rc=$?
test "$rc" -eq 0 || test "$rc" -eq 1
test -s marked.ibase
printf '%s\n' '_ _ _ B ?' '_ _ B C ?' > pair.test
timbl -a1 -i marked.ibase -t pair.test -o pair.pred
awk '{print $NF}' pair.pred   # C, then D
```

For the server half, start `timblserver -a1 -i marked.ibase -S 39917 --daemonize=no` in a separate terminal with that port free. Read the greeting, then send these lines to the same connection. Stop the foreground server after the check.

```text
request: c _ _ _ B ?     response label: CATEGORY {C}
request: c _ _ B C ?     response label: CATEGORY {D}
```

## Greedy verification: rejection, token limit and EOS

The target and tokenizer were [SmolLM2-135M at 93efa2f](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2). The prompt was `The capital of France is`. The fixture builder took eight target-only greedy tokens and wrote one four-piece context per token. It replaced the second label with `Z`, repeated the eight rows three times, and trained a new IGTree. The first two rows show the forced mismatch:

```text
Ġcapital Ġof ĠFrance Ġis Ġthe
Ġof ĠFrance Ġis Ġthe Z
```

The pinned [author adapter](https://huggingface.co/antalvdb/olifant-speculative-ibases/blob/17fe65882f5149b8be73bb2cdc3a943ce6ff0a06/custom_generate/generate.py) supplied `draft_ids` and `generate`. The harness substituted a prebuilt drafter for `load_drafter` and a diagnostic client for the author's wire transport. That client used the real Linux timblserver. All three cases used `num_draft_tokens=3`, `do_sample=False`, and compared the full output IDs with the target's own `generate` at the same limit and EOS.

| Token limit | EOS ID | Target-only and verified continuation IDs | Accepted / proposed |
| ---: | ---: | --- | ---: |
| 8 | 0 | 260, 2240, 282, 7042, 30, 657, 314, 260 | 6 / 8 |
| 1 | 0 | 260 | 1 / 1 |
| 8 | 260 (first generated token) | 260 | 1 / 3 |

The observer recorded two `DynamicCache.crop(-2)` calls across the three cases and forwarded both to the original method. These counts describe a fixture derived from the target's answer. They do not estimate acceptance on other prompts, throughput or energy use.

## Published EurLex base: loader, transport and tokenizer

The published [EurLex base and loader](https://huggingface.co/antalvdb/olifant-speculative-ibases/tree/17fe65882f5149b8be73bb2cdc3a943ce6ff0a06) specify four context pieces and IGTree algorithm `a1`. We used the [configured Mistral tokenizer](https://huggingface.co/mistralai/Mistral-7B-v0.1/tree/27d67f1b5f57dc0953326b2601d68371d40ea8da). The base has 144,494,675 bytes and SHA-256 `0c0343d2644b59131956fe73ed2c446d2f178b8f1f87d7aa782fd1199b4c7b6f`. No upstream weights or instance base are included here.

The CPU environment was Linux arm64, TiMBL 6.5-3, timblserver 1.14-3, PyTorch 2.11.0+cpu and Transformers 5.12.1. Both classification paths used the same local base. Only the server path used the author's loader and persistent socket client. The file classifier independently predicted a label for each recorded window.

| Check | Observed result |
| --- | --- |
| Six prompts, four recursive proposals per prompt | All 24 window classifications matched token for token. The 24 windows were distinct and produced 21 different token IDs. |
| Length cap 8, length cap 1, forced early EOS | Full output IDs matched ordinary greedy generation in all three cases. Two cache crops removed two rejected tokens each. |
| Missing base; zero startup deadline with a valid base | Both reported startup failure. The corresponding child exited and its port stopped accepting connections. Closing the normal run also cleared the loader cache. |

For the greedy checks we used a seeded, one-layer Mistral model with a 32-wide hidden state and the tokenizer's 32,000-entry vocabulary. We set its output head to favor the first proposal for `European Parliament and the Council`, forcing a match followed by a rejection. The long case emitted token 356 eight times. These constructed outputs test rollback, length and EOS; they cannot estimate acceptance, quality, speed or energy.

### Reproduce the 24 comparisons

Use an empty directory. From the two pinned revisions above, place the three EurLex files in `base/`, the tokenizer files and config in `tokenizer/`, and the audited `custom_generate/generate.py` in `adapter/`. Verify the base hash above and the adapter SHA-256 `f48084e6cd1014510e0b3dc8aaa36bb0f1753615ca27d17e80b1d585f83220a3`. With TiMBL and timblserver on PATH, run:

```python
import subprocess
import sys
from pathlib import Path
from transformers import AutoTokenizer

sys.path.insert(0, "adapter")
import generate as author

tok = AutoTokenizer.from_pretrained("tokenizer", local_files_only=True)
drafter = author.load_drafter(str(Path("base").resolve()), None, tok)
prompts = ["", "The", "European Parliament and the Council",
           "This Regulation shall enter into force", "A kettle boils when", "a b c 123"]
windows, proposed = [], []
try:
    for prompt in prompts:
        prefix = tok.encode(prompt, add_special_tokens=False)
        draft = drafter.draft_ids(prefix, 4)
        assert len(draft) == 4
        for j, token in enumerate(draft):
            pieces = tok.convert_ids_to_tokens((prefix + draft[:j])[-4:])
            windows.append(" ".join(["_"] * (4 - len(pieces)) + pieces))
            proposed.append(token)
finally:
    author._close_all()

Path("cases.test").write_text("".join(w + " ?\n" for w in windows))
subprocess.run(["timbl", "-a1", "-i", "base/eurlex_train.tok.ibase",
                "-t", "cases.test", "-o", "cases.pred"], check=True)
labels = [row.split()[-1] for row in Path("cases.pred").read_text().splitlines()]
assert tok.convert_tokens_to_ids(labels) == proposed
assert (len(set(windows)), len(set(proposed))) == (24, 21)
```

### Native reader comparison

The [author's native reader](https://github.com/antalvdb/olifant-speculative/tree/adf36fc277bbb78c4e968300b3997c2c07abd48a/native)
matched all 24 saved TiMBL predictions on December 12, 2026. Reversing the
context order matched only one. Conversion kept all 13,281,195 nodes.
We used Clang, Python 3.12 and Transformers 5.8.1 on macOS arm64.
From the preceding working directory, set `src` to the linked author checkout
and run:

```sh
python "$src/scripts/ibase_to_gguf.py" base --tokenizer ./tokenizer --output eurlex.gguf
c++ -O2 -std=c++17 "$src/native/igtree_predict.cpp" -o predict
python - <<'PY'
from pathlib import Path
import subprocess
from transformers import AutoTokenizer

vocab = AutoTokenizer.from_pretrained("tokenizer", local_files_only=True).get_vocab()
rows = [r.split() for r in Path("cases.pred").read_text().splitlines()]
assert len(rows) == 24 and all(len(r) == 6 and r[4] == "?" for r in rows)
for step, expected in [(1, 24), (-1, 1)]:
    text = "".join(" ".join(str(vocab[w]) for w in r[:4][::step]) + "\n" for r in rows)
    pred = subprocess.check_output(["./predict", "eurlex.gguf"], input=text, text=True)
    tokens = [int(line.split()[0]) for line in pred.splitlines()]
    assert len(tokens) == 24
    assert sum(t == vocab[r[5]] for t, r in zip(tokens, rows)) == expected
PY
```

The standalone reader test does not exercise the llama.cpp patch, a real
target, cache rollback, latency or other published bases.

## Sources and redistribution

The [upstream comparison](https://github.com/antalvdb/olifant-speculative/compare/6d7d17fe37bbfca6e4f0c1e2ca6f8f4c0d853ab8...8ff4e94613197b259bdb5576f1b7a441c731e04c) includes new native and benchmark code. The window script at both revisions has the SHA-256 shown above. The diagnostics did not exercise the new native path.

The [source license](https://github.com/antalvdb/olifant-speculative/blob/6d7d17fe37bbfca6e4f0c1e2ca6f8f4c0d853ab8/LICENSE) is Apache-2.0.
The [author model repository](https://huggingface.co/antalvdb/olifant-speculative-ibases/tree/17fe65882f5149b8be73bb2cdc3a943ce6ff0a06) lists four instance bases and declares Apache-2.0.
Its EurLex config selects `mistralai/Mistral-7B-v0.1`, a four-piece window, `a1` and no class distributions.
The generation adapter uses a separate timblserver process, greedy decoding and batch size one.
[TiMBL](https://github.com/LanguageMachines/timbl/tree/a6883c3a5c468f0a353e4a796097734a5596a130) and [timblserver](https://github.com/LanguageMachines/timblserver/tree/7c1dfd3173acd2141a782a2c2b63b92cc49bb8ef) declare GPL-3.0.
Check each corpus and artifact’s terms before redistribution. This investigation ships no upstream code, model, dependency or training data.
