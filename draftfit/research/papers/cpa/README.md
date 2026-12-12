# Corrective Prefix Attention: can a separate head replay a real block?

**Yes, for one CPU block and an initialized head.** The published compiled selector and an independent direct implementation chose the same four tokens. Two differed from the unary choices. This demonstrates that the history scorer can change decisions; it does not show that the changes help.

[Moradi et al., arXiv:2611.31112v1](https://arxiv.org/html/2611.31112v1) use a parallel drafter to propose shortlists. The compiled variant adds an immediate-predecessor score and an attention readout over older choices. It prepares pair tables once, then walks them in order. The paper also describes training with an auxiliary causal loss. This investigation runs inference math only.

## What the comparison fixes

The public [Qwen3-4B target](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) supplies frozen embedding rows, hidden features and the output projection. The [trained DFlash-b16 drafter](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16/tree/b74e3a329c4d963783143b1e970d95b002be72bd) supplies proposal features. Neither artifact contains the tested CPA head. The probe validates file digests before loading either model.

1. Run the target on the fixed token IDs `[9707, 11, 1879, 374, 264, 1296, 30]`. Its greedy next ID is the anchor. Pass target decoder layers 1, 9, 17, 25 and 33 (zero-based) to DFlash.
2. Run a full eager BF16 draft block on CPU with the anchor and 15 masks. Use the first four proposal states and the frozen target output weights in FP32 for unary logits.
3. Attach the author's one-layer compiled selector **separately**. Seed 261131112 initializes a rank-16, two-head fixture with nonzero local and history terms. The target embedding stays outside its state dict. The experiment uses three candidates per position; the paper uses 16.
4. Compare FP32 tables against a [direct FP64 reference](reference.py). The reference sorts the full logits independently. It normalizes projections and scans only the chosen prefix. The immediate predecessor supplies the local term. For each older token, bounded energy determines its exponential weight. A unit null weight enters the denominator.
5. Save only the head to safetensors. Reopen a new instance, checking the digest, scorer type, model revisions, layout, dtype, keys and shapes. Recompute the tables.

| Preregistered CPU gate | Result on macOS arm64, Python 3.12.8, Torch 2.11.0, Transformers 5.12.1 |
| --- | --- |
| Same ordered shortlists; exact greedy choices | Anchor 220. Candidates: `18/16/17; 64/13/15; 220/264/320; 220/9707/264`. Compiled and direct: `18,13,320,220`. Unary: `18,64,220,220`. |
| All scores on the greedy path and two forced paths: maximum absolute error ≤ 1e-4 | 3.30e-6 or less across 36 entries, including repeated prefixes. |
| Reloaded compiled scores and choices identical | Exact on all 12 greedy-path scores and four choices. |
| Change only the first choice, keeping the second fixed | Third-position score changed by 0.39414 (threshold > 1e-5). |
| Reject corrupted artifacts and misbound embeddings | Missing key, unexpected key, wrong type, wrong target and one flipped payload bit rejected. Swapping two embedding rows in the reference broke parity (maximum difference 0.75907). |

## Reproduce from the installed wheel

From this checkout, prepare the [locked CPU environment and wheel](https://github.com/JayYun98/Draftfit/blob/1d7484841f917654b7deb73044e87f2c1af6c8b1/docs/ENVIRONMENT.md#cpu-preparation-and-contributor-checks). Activate that environment. In an empty directory, run the commands below. Allow about 10 GB for model downloads and enough RAM for both models and FP32 projections; the recorded machine had 64 GiB. No tokenizer, private prompt, GPU or remote model code is needed. The two pinned selector modules are executed locally after SHA-256 verification.

```sh
set -eu
snapshot() {
  python -c 'from huggingface_hub import snapshot_download as get; import sys; print(get(sys.argv[1], revision=sys.argv[2], allow_patterns=sys.argv[3:]))' "$@"
}
target=$(snapshot Qwen/Qwen3-4B 1cfa9a7208912126459214e8b04321603b3df60c \
  config.json model.safetensors.index.json 'model-*.safetensors')
draft=$(snapshot z-lab/Qwen3-4B-DFlash-b16 b74e3a329c4d963783143b1e970d95b002be72bd \
  config.json model.safetensors)
src=https://raw.githubusercontent.com/MohammadMahdi1375/speculators/68ca545434a6345edc6cd60b92ec7a0c0959ecaa
mkdir -p author
for name in selector_v2.py compiled_selector.py; do
  curl -fsSL "$src/src/speculators/models/dflash_prefix/$name" -o "author/$name"
done
curl -fsSL "$src/LICENSE" -o author/LICENSE
draftfit research cpa-probe --target "$target" --draft "$draft" --author author
```

## Rights, blocker and next test

The [submission record](https://arxiv.org/abs/2611.31112) listed v1 with CC BY 4.0 and no withdrawal on December 10, 2026. The paper-linked [author repository](https://github.com/MohammadMahdi1375/vLLM_NPU/tree/41ba1956dce74a402d8363c39a463267e036381c) pins the [selector source](https://github.com/MohammadMahdi1375/speculators/tree/68ca545434a6345edc6cd60b92ec7a0c0959ecaa/src/speculators/models/dflash_prefix) under [Apache-2.0](https://github.com/MohammadMahdi1375/speculators/blob/68ca545434a6345edc6cd60b92ec7a0c0959ecaa/LICENSE). No root license was identified for the parent. The target card specifies Apache-2.0; the DFlash card specifies MIT. The package redistributes neither upstream source nor weights for this probe.

A previous strict transfer from the Draftfit DFlash2 selector failed: ten missing keys and two unexpected keys. The separate head resolves the type and embedding boundary on the captured block. It does not recover trained CPA weights. The author launcher requires a local compiled-prefix checkpoint; the checked repository releases and public model listings did not identify a downloadable trained one.

**Next test:** obtain a versioned, licensed trained `compiled_prefix_v3` artifact. Set `trained` to its directory and keep `target` and `src` from above. Run the author's metadata gate:

```sh
curl -fsSL "$src/scripts/dflash_prefix_compiled/check_checkpoint.py" -o check_checkpoint.py
python check_checkpoint.py --draft "${trained:?set trained to the released CPA checkpoint}" --target "$target"
```

The checker must reject the plain DFlash directory and accept the released CPA layout with top-16 candidates. It checks metadata and file presence only. Then strictly load the actual selector dimensions and weights with its matching drafter, compare full-block direct and compiled results, and test accelerator and target-verifier parity. Training, held-out acceptance, target-only generation equality, serving and speed remain untested. This probe does not add a Draftfit training method or inference backend.

## Small-model controls

The separate [training experiment](controls.py) checks whether a compiled
selector improves a frozen parallel draft. It uses the author's zero-initialized
correction and history terms, not the perturbed one-block fixture above. In the
[earlier Qwen pilot](https://github.com/JayYun98/Draftfit/pull/30#issuecomment-7604904835)
only 31 training labels were reachable. The fitted top-three head matched two
test tokens against ten for unary selection. We changed the target, drafter,
shortlist and data size together. This experiment cannot attribute the change
between pilots to any single factor.

Use Python 3.12, Torch 2.11.0, Transformers 5.8.1 and PyArrow on CPU.
Supply the two pinned author files from the preceding recipe, a local
[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)
snapshot, and the [WikiText-2 raw directory](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)
with all three parquet splits. From the project root:

```sh
python -m draftfit.research.papers.cpa.controls \
  --author author --model "$smol" --dataset "$wikitext" \
  --indices docs/research/results/causal-losses-20261212-rows.json > counts.jsonl
```

The target supplies three greedy labels after a committed anchor. Each
count stops at the first mismatch or EOS. The anchor and any bonus are
excluded. The width-144 [NarrowSpec](../narrowspec/README.md) draft trains
for 576 updates on 384 prefixes, then freezes. The rank-16, two-head selectors
train for 192 updates each on 1,536 other prefixes (1,464 reachable labels).
Only positions reachable via top-16 choices contribute to cross-entropy.
Every selector passed strict reload and compiled walk vs teacher-prefix
comparison (maximum absolute error 3.82e-6 or less).

| Split (prefixes) | Unary | CPA | History disabled at evaluation | Trained without history | Shortlist ceiling |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development (384) | 126 | 150 / 157 / 142 | 143 / 155 / 132 | 138 / 152 / 139 | 359 |
| Test (512) | 128 | 205 / 198 / 194 | 201 / 193 / 186 | 200 / 196 / 187 | 483 |
| Confirmation (512) | 172 | 236 / 240 / 248 | 223 / 227 / 237 | 216 / 232 / 238 | 548 |

Columns report totals in selector seed order 17, 29, 43. The three heads share
one draft (seed 17). The second test panel uses the next 512 distinct prefixes
with unchanged settings. All 16 previous pilot test rows were excluded.
Average each paired difference over the three seeds, then resample prompts
10,000 times with replacement (NumPy default RNG seed 31112) for a 95% percentile interval.
The gain over unary was 0.139 [0.094, 0.186] and 0.135 [0.085, 0.186]
tokens per prefix. Against the independently trained local head it was 0.009
[-0.005, 0.024] and 0.025 [0.005, 0.046]. Most of the gain came from learning
a correction. Evidence for the additional history term was mixed. These are
single-block measurements on short WikiText contexts, not a replication of the
paper's model scale, full training procedure, or device throughput.
