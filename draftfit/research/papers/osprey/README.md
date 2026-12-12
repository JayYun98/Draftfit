# Osprey: convert a pretrained backbone into a draft

[Conversion](method.py) retains a prefix of a local, unquantized Qwen3 or Llama
checkpoint. The new draft initially reproduces that prefix's logits: the
converted attention projections ignore the added target features until training.
The source must use bias-free full attention and supported RoPE (default, or
Llama3 scaling for Llama).

Use the [Osprey recipe example](../../../../docs/specs/research-methods.md#osprey-conversion-and-training)
with `python -m draftfit.research -c recipe.json`. Set the number of retained
layers, target hidden size, three ascending target layer IDs, and a fresh output
directory. If the target uses another vocabulary, set `model.target_tokenizer`.
[Alignment](tokenizer_alignment.py) copies matching embedding and head rows,
averages source rows for tokens that decompose, and leaves unmapped rows zero.
It also updates the vocabulary buffers and special token IDs. Source-logit
preservation applies before this optional alignment.

Both the converter and recipe require ascending taps. A missing language
model head is valid only if the source declares tied word embeddings.
Per-layer attention types are truncated to the retained depth.

The recipe writes a loadable draft and `adaptation.json`. For training, point
`model.draft_model_config` and `model.draft_checkpoint_path` at the converted
directory and set `model.load_target_embedding=false`. The registered
[`osprey` strategy](../../../algorithms/osprey/providers.py) owns training and
checkpoint behavior. The [Qwen3](../../../modeling/draft/osprey_qwen3.py) and
[Llama](../../../modeling/draft/osprey_llama.py) draft classes remain registered
under their original architecture names.

The [source catalog](../../catalog.py) pins LeanModels/Osprey. See the
[source notice](../../NOTICE.md#osprey) for licensing.

The [regression tests](../../tests/test_research_methods.py) cover conversion, tokenizer alignment, and training. The [MIT license](LICENSE) is included with this package.

## Two-layer CPU check

On 2026-12-12 we converted SmolLM2-135M with taps 0, 15 and 29 and reloaded
all 26 tensors strictly. Against the source truncated to two layers, all
2,048 greedy token IDs on the 128 validation prefixes agreed in FP32.
Maximum absolute logit error was 7.63e-5. Negating random target features
had no effect at initialization.

We then trained only Q/K/V projections to predict the full teacher's
next-token argmax after each 16-token prefix. Compare zeros to target
hidden states (indices 1, 16, 30 in the returned tuple) shifted right by
one with a leading zero. The draft never sees the last teacher state.
Use the 384 [CPA training prefixes](../cpa/controls.py), AdamW (peak
0.0002, weight decay 0.01), batches of four, clip norm 1, linear warmup over
1/24 of the steps and cosine decay to zero. Shuffle every epoch with
matching CPU generator seeds 17, 29, 43. Restart from conversion per arm.

| Steps | Evaluation | Initial matches | Zeros | Shifted features |
| ---: | --- | ---: | --- | --- |
| 192 | 128 validation | 3 | 10, 10, 10 | 11, 8, 12 |
| 384 | First 512 test | 40 | 46, 48, 46 | 66, 64, 71 |

Shifted features reduced teacher-label cross entropy in all six pairs.
The shorter run had mixed changes in top-one matches. Both training length
and evaluation split changed, so these results do not isolate the effect
of duration. This single-step control does not measure multi-step
acceptance, full training or throughput.
