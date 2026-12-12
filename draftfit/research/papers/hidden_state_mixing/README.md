# Hidden state mixing: alignment and matched training

**Research only.** The EAGLE3 training loop advances the target position at each step.
Mixing states from different steps at the same column can select states for different targets.
A circular shift can also carry the last token into the first position.
These are risks in porting the method to Draftfit.

The [prototype](alignment.py) tests one replacement step on a fixed token grid.
It accepts the previous draft state only when both adjacent tokens belong to the same document.
It keeps the teacher state at document starts, padding and unselected positions.
Callers can supply a replacement mask or use [uniform history sampling](#uniform-history-and-recurrent-gradient-control).

Run the CPU reproducer from the checkout:

    python -m unittest -v draftfit.research.tests.test_hsm_alignment

The tests compare outputs and input gradients against explicit token replacements on packed and padded rows.
A tiny causal decoder exposes the circular-shift failure when its final input changes.
The candidate must preserve the earlier readouts exactly.

## Three-step draft alignment

Run the opt-in experiment with a tiny random Draftfit EAGLE3 backbone and supplied teacher features:

    python -m unittest -v draftfit.research.tests.test_hsm_recurrence
    DRAFTFIT_HSM_CUDA=1 python -m unittest -v draftfit.research.tests.test_hsm_recurrence

Each replacement uses the previous step at the preceding token. Each attention call starts without a cache.
For a packed row, the mask admits only earlier tokens and the current token in the same contiguous document.
Rotary positions restart at each document. Padding has no supervised outputs.

At each of three steps, the test compares valid logits, teacher-feature gradients and model parameter gradients
with four separate CPU document runs. The oracle uses explicit token replacements and the backbone's native causal mask.
FP32 tolerances are atol 1e-5 and rtol 1e-4. Changing the final valid teacher feature must leave earlier logits exactly unchanged.
This check passed on CPU and an RTX 3080 (Torch 2.11.0+cu128, Transformers 5.12.1, eager execution).

## Which token does the offline trainer supervise?

The [label probe](../../tests/test_hsm_trainer_labels.py) captures three layers with
`OfflineTransformersCapture`, normalizes and collates one document per row, and calls
`Eagle3TrainStrategy.forward_loss` with the real target output head and dense SDPA trainer.
It records the actual step views, recurrent readouts and inputs to the cache-free backbone.
Run from the checkout:

    python -m unittest -v draftfit.research.tests.test_hsm_trainer_labels
    TORCH_COMPILE_DISABLE=1 python -m draftfit.research.tests.test_hsm_trainer_labels /path/to/local/SmolLM2-135M

Number steps from 1 and tokens from 0. At trainer anchor `c` and step `d`, the destination
input state represents teacher column `j = c+d-1`: it predicts the token embedded at `j+1`.
A depth-`r` trainer source for that token has anchor `j-r` in the same document.
On the [fixed grid](probe.py), choose teacher column `j` or the previous output at `j-1`.
After consuming the embedding, the draft is supervised by the **distribution** at teacher
column `j+1`; its observed next-token ID, when present, is at `j+2`. Teacher argmax is a
prediction and can repeat even when the observed IDs differ.

Example from SmolLM2, first document (IDs 5 through 12), trainer anchor 0:

| Step | Selected source (depth, fixed-grid column) | Destination column | Source predicts / destination consumes | Observed next ID | Teacher argmax |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | teacher, 0 | 0 | 6 | 7 | 30 |
| 2 | 1, 0 | 1 | 7 | 8 | 28 |
| 3 | 2, 1 | 2 | 8 | 9 | 28 |

The FP32 CPU trace used [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2),
taps 0/15/29, documents of lengths 8 and 6, full vocabulary, and alternating selections.
All 12/10/8 active distributions at steps 1/2/3 matched independent causal LM forwards
(atol 1e-5, rtol 1e-4); selected states and embedding IDs matched exactly.
Only 10/8/6 positions had observed successors. Each document's last teacher distribution
is valid for distillation but predicts beyond the supplied IDs. The research mask excludes
these two positions per depth for observed-token comparisons. Padding is never supervised.
The separate packed fixture checks adjacent boundaries, repeated span labels and padding;
the production collator itself does not pack these documents.

## Uniform history and recurrent gradient control

[ModelOpt's updated EAGLE code](https://github.com/NVIDIA/Model-Optimizer/blob/2be754f91b8ac22d3754f7d2cfb28c1c771d0580/modelopt/torch/speculative/plugins/hf_eagle.py#L852) now pads instead of wrapping the previous output. Its [uniform sampler](https://github.com/NVIDIA/Model-Optimizer/blob/2be754f91b8ac22d3754f7d2cfb28c1c771d0580/modelopt/torch/speculative/eagle/eagle_model.py) selects a whole vector per token. [Megatron-LM](https://github.com/NVIDIA/Megatron-LM/blob/9ee27ab1961aa47cd3751d45744b9fe7cb1af7aa/megatron/core/transformer/multi_token_prediction.py#L108) also samples across prior layers.

This independent [fixed-grid implementation](probe.py) draws uniformly from the projected teacher at column j and **all** earlier pass outputs at j−1. Each pass consumes the same shifted token sequence. A second shift for an older pass would misalign the labels. The first column of every contiguous document and padding use the teacher, including cases where a document ID repeats after a gap. Set `detach_history=True` to stop gradients through prior draft outputs only. The current call and the projected teacher remain differentiable. The target and embedding table were frozen in the experiment.

Run the [history tests](../../tests/test_hsm_history.py) with `python -m unittest draftfit.research.tests.test_hsm_history`. They compare vector selection and input gradients against explicit indexing, then check that detaching changes gradient paths without changing forward values.

### Compare on a collated EAGLE3 batch

Use the full-width draft, frozen target head, collator and observed loss mask in the calibration example below. This example takes a batch's tensor dictionary and document IDs. Seed the generator once per training run. The native comparator calls the existing strategy separately.

```python
import torch
from draftfit.research.papers.hidden_state_mixing.probe import (
    fixed_grid_states, history_states,
)


def grid_loss(draft, head, tensors, docs, rng, *, uniform, detach):
    args = draft, tensors["input_ids"], tensors["hidden_state"], docs
    if uniform:
        outputs = history_states(*args, steps=3, generator=rng, detach_history=detach)
    else:
        outputs = fixed_grid_states(*args, [docs >= 0] * 2, detach_history=detach)
    active = tensors["loss_mask"][:, :-1].bool()
    if not active.any():
        raise ValueError("No observed anchor")
    target = head.fc(tensors["target"][:, 1:][active]).float().softmax(-1).detach()
    return sum(
        0.8**i * torch.nn.functional.cross_entropy(
            draft.compute_logits(h[:, :-1][active]).float(), target
        )
        for i, h in enumerate(outputs)
    )
```

### Two evaluation cohorts

At the same 96 updates, increasing the natural training set from 48 repeated paragraphs to 192 unique ones still gave 9 / 0 / 0 on the 64 calibration prefixes. Completing each 12-token training prefix greedily with SmolLM2-135M gave 7 / 1 / 0 at step 48 and **16 / 3 / 0 at step 96**, with three different documents reaching the second proposal. This passed the existing minimum of two documents. We then froze the training set and update count.

| Training path | Accepted, seeds 29 / 17 / 43 | Total over 576 blocks | Accepted, seeds 71 / 83 / 97 | Total over 768 blocks |
| --- | ---: | ---: | ---: | ---: |
| Native cached TTT | 45 / 52 / 48 | 145 | 70 / 75 / 73 | 218 |
| Latest pass only | 48 / 47 / 53 | 148 | 85 / 77 / 72 | 234 |
| Latest pass, stop gradient | Not run | — | 77 / 78 / 75 | 230 |
| Uniform history | 53 / 52 / 52 | 157 | 74 / 81 / 73 | 228 |
| Uniform history, stop gradient | 55 / 52 / 63 | 170 | 69 / 63 / 66 | 198 |

Count correct greedy proposals through the first mismatch (exclusive) or EOS (inclusive), at most three, excluding the target bonus. Both cohorts use four prefix lengths per paragraph (8, 12, 16, 20). The same prefixes repeat across seeds. We added the latest-pass stop control in the second cohort to isolate mixing from gradient truncation. In that cohort stopping gradients hurt uniform history at every seed. Both seeds and documents changed between cohorts, so the reversal cannot be attributed to either alone. The cache-free arms isolate the two switches; native TTT also changes the cache and anchor layout. No variant consistently improved on native TTT and the latest-pass control without losing first-position matches. No serving test ran.

On CPU (Torch 2.11.0, Transformers 5.8.1), all 27 runs took 96 finite AdamW updates at 0.001 with batch two, a frozen full-width readout and embeddings, and the same training order. The initial losses matched exactly for each pair differing only in detachment. Use the full-greedy setup below. Set the generator seed to the run seed plus 500. For seed 29 preserve the calibration initialization; for the other seeds set the seed immediately before draft construction. The following zero-based WikiText2 raw indices fix training order and cohort membership. Keep training text unstripped and strip validation paragraphs before tokenization.

<details><summary>Training and validation rows</summary>

Training

```text
22431 27248 4872 21181 20899 28209 17870 4224 466 31911 32379 24767
32986 22152 36492 23123 31116 26432 19132 1192 11316 1168 17598 4252
31763 1680 28148 17835 14404 171 11034 9574 27344 23578 9386 14591
4232 667 26189 26221 26254 4317 9636 13959 19915 19513 31086 35631
3232 4711 31040 18053 20605 33404 15351 27129 23596 10423 15713 21704
29071 26688 2429 26084 8874 24469 15923 16002 24155 30465 14284 10490
24725 17456 11562 34888 15374 5795 2516 16608 30419 28867 12785 17087
35750 25976 24120 1687 7363 35370 24880 3547 30005 7400 35007 6328
28512 36232 6422 11443 32000 12585 7220 19626 4201 13724 14710 16508
17968 28866 35430 2757 9068 12914 25676 35109 33361 30859 31830 7664
16924 29423 373 719 6809 26012 9608 32639 6546 28665 27010 17009
19559 12960 24216 10232 24147 13000 25039 11521 19974 24900 30440 18424
25154 24213 27442 19039 6681 3237 16017 8714 3131 9812 11774 7028
8140 33602 20150 3187 4630 11063 11784 5786 32977 17164 26256 1252
3592 30126 15300 24027 10866 11271 15269 35697 18011 6270 15870 7209
111 4272 10211 23732 11743 570 13073 2830 21354 21909 22256 33315
```

Validation, first cohort

```text
830 1117 2216 117 2268 1599 769 3055 1879 1806 247 3378
2354 2141 3380 2452 3522 3131 1391 3132 2157 1242 900 705
3024 1198 2409 3516 999 203 3257 1912 567 189 1900 2960
135 2054 1678 3447 2486 721 1397 919 1578 1379 3438 2603
```

Validation, second cohort

```text
2461 1582 1494 1076 725 2394 805 3694 1253 2198 2823 1121
857 1030 2145 763 2191 2052 1403 3234 3227 1637 723 204
2434 775 2261 666 1668 464 416 852 2827 1048 3215 3685
551 3645 3286 3023 2861 2792 2775 3640 2969 3569 3054 1856
3607 1360 738 1307 2613 2047 3584 1768 1904 2323 3500 1430
69 1347 1721 1711
```

</details>

## Original matched acceptance check

The predeclared promotion criterion was a strictly higher mean accepted length with no
first-position regression. **Neither arm won.** Both accepted one first proposal across
32 prefixes, and no second or third proposals (mean 0.03125, excluding the target bonus).
All 32 paired lengths were identical. This workload has too few accepted tails to distinguish
the methods at later positions.

Both arms started from the same 32-wide one-layer draft, frozen random token embeddings
and full vocabulary. Each took 16 finite AdamW updates (lr 0.001, batch 2, seed 29) on
the same first 32 archived WikiText-2 train rows, 24 tokens per row. The reference used
unchanged cached SDPA TTT. The candidate used cache-free teacher/previous-step mixing
with replacement probability 0.5. Both supervised the same observed anchors with depth
weights 1/0.8/0.64. This compares two training recipes, not the isolated effect of mixing
or the paper's uniform sampler over all depths.

The private CPU evaluator used the first 32 disjoint natural-validation rows of the
[archived split](../../../../docs/research/results/paper-components-small100-20261113.md),
12-token prefixes and a target-greedy bonus. Each draft proposed greedily with its own
accepted tail; scoring stopped at the first mismatch or EOS, up to three proposals.
Single seed, Python 3.12.8, Torch 2.11.0, Transformers 5.12.1, eager FP32.
Default training, capture storage, export and serving were unchanged. No GPU run for
this label or acceptance check, no timing comparison and no deployment claim.

## Can the baseline reach the second proposal?

On December 6 we screened a stronger EAGLE3 TTT control on the **training split only**. The rule required two accepted proposals on at least two distinct calibration documents. We checked after 48 updates, then after 96 if needed. Neither budget met the rule. No HSM arm or new held-out evaluation ran in this experiment.

Each count is the number of prefixes that accepted at least that many consecutive proposals. The denominator is 64 prefixes from 16 documents (four prefix lengths per document). The initial target bonus does not count.

| CPU control | First | Second | Third | Documents reaching second |
| --- | ---: | ---: | ---: | ---: |
| EAGLE3 TTT, 48 updates | 4 | 0 | 0 | 0 |
| EAGLE3 TTT, 96 updates | 2 | 0 | 0 | 0 |
| First 4 pretrained target layers | 3 | 0 | 0 | 0 |
| First 8 pretrained target layers | 3 | 0 | 0 | 0 |
| First 16 pretrained target layers | 10 | 3 | 0 | 3 |
| First 24 pretrained target layers | 20 | 6 | 0 | 6 |
| Full 30-layer target (identity check) | 64 | 64 | 64 | 16 |

The TTT draft used a 96-wide hidden state. Its frozen token embeddings and output head came from projecting the teacher weights onto the leading 96 eigenvectors of the output head's uncentered Gram matrix. The final teacher tap initialized the input projection in the same basis. Training used 48 paragraphs, 24 tokens each, batch size two, AdamW at 0.001 and seed 29. Calibration used 16 other training paragraphs at prefix lengths 8, 12, 16 and 20.

The pretrained layer controls use the original decoder, final norm and readout. They show that the cohort can distinguish a second match, but they do not test the EAGLE3 or HSM architecture. The small difference between 48 and 96 updates is descriptive. It does not establish a regression or an HSM effect.

The [full-width follow-up](#does-full-width-or-a-greedy-training-path-help) tested this baseline on training data only. No CUDA, throughput or serving test was run for this calibration.

<details>
<summary>Reproduce the CPU controls</summary>

From the source checkout, save the block as `calibration.py`. Run `PYTHONPATH=. python calibration.py MODEL_DIR TRAIN_PARQUET`. Use the [pinned SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) files and the [WikiText-2 raw training parquet](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet). Each line prints the update count or layer depth, the number of distinct documents reaching proposal two, and the cumulative first/second/third prefix counts. The run used PyTorch 2.11.0 and Transformers 5.12.1 on macOS CPU.

```python
import sys

if not __debug__:
    raise SystemExit("Calibration checks require assertions; run without Python optimization.")

import pyarrow.parquet as pq
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, LlamaConfig
from draftfit.research.tests.test_hsm_trainer_labels import (
    OfflineTransformersCapture,
    OnlineEagle3Model,
    Eagle3TrainStrategy,
    TargetHead,
    TrainBatch,
    build_offline_collator,
    capture_row,
    LlamaForCausalLMEagle3,
    observed_loss_mask,
)

torch.manual_seed(29)
torch.set_num_threads(2)
if len(sys.argv) not in (3, 4):
    raise SystemExit("Usage: calibration.py MODEL_DIR TRAIN_PARQUET [full-natural|full-greedy]")
mode = sys.argv[3] if len(sys.argv) == 4 else "narrow"
if mode not in {"narrow", "full-natural", "full-greedy"}:
    raise SystemExit("Unknown calibration mode")
path = Path(sys.argv[1])
texts = pq.read_table(sys.argv[2], columns=["text"])["text"]
indices = [
    int(n)
    for n in """
22431 27248 4872 21181 20899 28209 17870 4224 466 31911 32379 24767
32986 22152 36492 23123 31116 26432 19132 1192 11316 1168 17598 4252
31763 1680 28148 17835 14404 171 11034 9574 27344 23578 9386 14591
4232 667 26189 26221 26254 4317 9636 13959 19915 19513 31086 35631
11783 20230 2226 20893 35464 33521 26017 6411 8681 26559 35255 22726
7395 19920 17727 1075
""".split()
]
all_rows = [dict(id=f"train:{i}", text=texts[i].as_py()) for i in indices]
train, cal = all_rows[:48], all_rows[48:]
assert len({r["text"] for r in train + cal}) == 64
tok = AutoTokenizer.from_pretrained(path, local_files_only=True)


def tokens(text):
    return tok.encode(text, add_special_tokens=False)


teacher = (
    AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, local_files_only=True, attn_implementation="eager"
    )
    .eval()
    .requires_grad_(False)
)
cap = OfflineTransformersCapture(teacher)
cap.set_capture_layers([0, 15, 29])
head = TargetHead(path)
head.fc = teacher.get_output_embeddings()
v = teacher.config.vocab_size
h = teacher.config.hidden_size
k = 96 if mode == "narrow" else h
draft = LlamaForCausalLMEagle3(
    LlamaConfig(
        hidden_size=k,
        intermediate_size=192,
        num_attention_heads=6,
        num_key_value_heads=2,
        num_hidden_layers=1,
        vocab_size=v,
        draft_vocab_size=v,
        target_hidden_size=h,
    )
)
with torch.no_grad():
    readout = head.fc.weight
    if mode == "narrow":
        _, basis = torch.linalg.eigh(readout.T @ readout)
        basis = basis[:, -k:]
        basis = basis * basis[basis.abs().argmax(0), torch.arange(k)].sign()
        draft.embed_tokens.weight.copy_(teacher.get_input_embeddings().weight @ basis)
        draft.lm_head.weight.copy_(readout @ basis)
    else:
        basis = torch.eye(h)
        draft.embed_tokens.weight.copy_(teacher.get_input_embeddings().weight)
        draft.lm_head.weight.copy_(readout)
    draft.fc.weight.zero_()
    draft.fc.weight[:, -h:].copy_(basis.T)
draft.embed_tokens.weight.requires_grad_(False)
draft.lm_head.weight.requires_grad_(False)


def trainable(model):
    return [x for x in model.parameters() if x.requires_grad]


strategy = Eagle3TrainStrategy(OnlineEagle3Model(draft, length=3), target_head=head)
pairs = []
for i in range(0, len(train), 2):
    xx = [torch.tensor(tokens(row["text"])[:24]) for row in train[i : i + 2]]
    assert all(len(x) == 24 for x in xx)
    if mode == "full-greedy":
        with torch.no_grad():
            for j, original in enumerate(xx):
                seq = original[:12][None]
                while seq.size(1) < 24:
                    nxt = teacher(seq, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
                    seq = torch.cat([seq, nxt], 1)
                    if nxt.item() == tok.eos_token_id:
                        break
                xx[j] = seq[0]
    t = build_offline_collator()([capture_row(cap, x) for x in xx])
    docs = torch.zeros_like(t["input_ids"]).masked_fill(~t["attention_mask"].bool(), -1)
    t["loss_mask"] = observed_loss_mask(docs, t["loss_mask"])
    pairs.append(
        (
            TrainBatch(
                [r["id"] for r in train[i : i + 2]],
                "eagle3",
                t,
                {"target_repr": "hidden_state"},
            ),
            docs,
        )
    )


@torch.no_grad()
def case(row, length):
    prefix = tokens(row["text"])[:length]
    assert len(prefix) == length
    x = torch.tensor(prefix)[None]
    aux = capture_row(cap, x[0])["hidden_state"]
    seq = x
    for _ in range(4):
        nxt = teacher(seq, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
        seq = torch.cat([seq, nxt], 1)
    return (row["id"], length, aux, seq)


@torch.no_grad()
def score(model, c, *, force_tokens=False):
    _, length, aux, seq = c
    if int(seq[0, length]) == tok.eos_token_id:
        return [] if force_tokens else 0
    state = model.project_hidden_states(aux)
    count = 0
    hits = []
    for j in range(3):
        inputs = seq[:, 1 : length + 1 + j]
        res = model.backbone(
            model.embed_input_ids(inputs),
            state,
            None,
            None,
            torch.arange(inputs.size(1))[None],
        )
        guess = int(model.compute_logits(res[:, -1]).argmax(-1))
        actual = int(seq[0, length + 1 + j])
        hits.append(guess == actual)
        if not force_tokens and guess != actual:
            break
        count += 1
        if actual == tok.eos_token_id:
            break
        state = torch.cat([state, res[:, -1:]], 1)
    return hits if force_tokens else count


cases = [case(row, length) for row in cal for length in [8, 12, 16, 20]]
opt = torch.optim.AdamW(trainable(draft), lr=0.001)
for i in range(96):
    batch, _ = pairs[i % len(pairs)]
    opt.zero_grad()
    loss = strategy.forward_loss(batch).loss
    loss.backward()
    assert torch.isfinite(loss)
    opt.step()
    if i + 1 in (48, 96):
        values = [(c[0], score(draft, c)) for c in cases]
        tails = len({r[0] for r in values if r[1] >= 2})
        print("TTT", i + 1, tails, [sum(r[1] >= j for r in values) for j in (1, 2, 3)])
        if tails >= 2:
            break

if mode != "narrow":
    if tails < 2:
        familiar = [(r["id"], score(draft, case(r, length))) for r in train[:16]
                    for length in (8, 12, 16, 20)]
        print("familiar", len({rid for rid, n in familiar if n >= 2}),
              [sum(n >= j for _, n in familiar) for j in (1, 2, 3)])
        if mode == "full-greedy":
            hits = [score(draft, c, force_tokens=True) for c in cases]
            print("forced hits / eligible", [(sum(row[j] for row in hits if len(row) > j),
                                              sum(len(row) > j for row in hits)) for j in range(3)])
    sys.exit(0)

# The diagnostic below never updates the target and reads only calibration inputs.
original = teacher.model.layers
with torch.no_grad():
    for depth in (4, 8, 16, 24, 30):
        teacher.model.layers = original[:depth]
        teacher.config.num_hidden_layers = depth
        matches = []
        for rid, length, _, seq in cases:
            expected = seq[0, length + 1 :].tolist()
            limit = 0 if seq[0, length] == tok.eos_token_id else 3
            if tok.eos_token_id in expected:
                limit = min(limit, expected.index(tok.eos_token_id) + 1)
            pred = (
                teacher(seq[:, :-1], use_cache=False)
                .logits[0, length : length + 3]
                .argmax(-1)
                .tolist()
            )
            hits = [a == b for a, b in zip(pred[:limit], expected[:limit])]
            count = next((i for i, h in enumerate(hits) if not h), len(hits))
            if depth == 30:
                assert count == limit
            matches.append((rid, count))
        tails = len({rid for rid, count in matches if count >= 2})
        print("layers", depth, tails, [sum(c >= j for _, c in matches) for j in (1, 2, 3)])
```

</details>

## Does full width or a greedy training path help?

The native EAGLE3 baseline still missed the requirement: two consecutive matches in **two distinct calibration documents**. We kept the 48 training paragraphs, 16 calibration paragraphs, four prefix lengths, seed, optimizer and update budgets from the screen above. Both full-width runs used the original frozen 576-wide token embeddings and readout, with an identity block for the final teacher tap. Changing width also changes capacity and initialization.

| Training sequence | Updates | Prefixes reaching proposal 1 / 2 / 3 (out of 64) | Documents reaching proposal 2 |
| --- | ---: | --- | ---: |
| Natural text | 48 | 9 / 0 / 0 | 0 |
| Natural text | 96 | 9 / 0 / 0 | 0 |
| Target-greedy continuation | 48 | 5 / 0 / 0 | 0 |
| Target-greedy continuation | 96 | 14 / 1 / 0 | 1 |

For the greedy runs, keep the first 12 natural training tokens and let the frozen target complete each row to 24 tokens or EOS. All 48 rows reached length 24. Calibration always uses natural prefixes followed by target-greedy continuations.

- On the first 16 **training** paragraphs, the same screen after 96 updates gave 11 / 0 / 0 for natural text and 8 / 1 / 0 for greedy continuations. Familiar contexts did not remove the shortage of second matches.
- As a diagnostic, continue with the target token even after a wrong proposal. The greedy-trained model then matched 14 / 7 / 4 tokens in positions 1 / 2 / 3, each out of 64 eligible positions. Only one second-position match followed a correct first proposal. These forced counts do not measure speculative acceptance.

To reproduce, run the calibration block above once per full-width mode: `python calibration.py MODEL_DIR TRAIN_PARQUET full-natural` and `python calibration.py MODEL_DIR TRAIN_PARQUET full-greedy`. Omit the mode to reproduce the earlier 96-wide experiment.

The [expanded training comparison](#two-evaluation-cohorts) above follows this earlier screen. The original plan was to run the paired HSM comparison on fresh validation only if the native baseline qualifies.

## Sources

- [Paper, section 4.4](https://arxiv.org/html/2611.34092v1)
- [ModelOpt EAGLE implementation](https://github.com/NVIDIA/Model-Optimizer/blob/27a504479bc0a615fadade6e8a9759041d778f0b/modelopt/torch/speculative/plugins/hf_eagle.py#L819), Apache-2.0.
- [Megatron-LM implementation](https://github.com/NVIDIA/Megatron-LM/blob/af8eef5e3e3fc3698b062162ca7356f825c99c8f/megatron/core/transformer/multi_token_prediction.py#L107), BSD three-clause terms for this file.

The core prototype and default unit tests use no external weights. The optional local-target trace and matched check used the pinned pretrained target above. The arXiv submission history was rechecked on December 12, 2026: v1 (November 25) was still the latest version.
