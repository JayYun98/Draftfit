# Target shift source notes

The [recipe](recipe.yaml) pins public dataset revisions, source roles and
licenses as listed by their publishers. The reference builder verifies the
bytes of the two sources it reads. The other entries identify inputs for
manual review or separate evaluations.

## What the Inkling releases establish

The publishers' [original card](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF)
and [modified card](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF)
describe their packaged targets and drafter. The modified card discusses prompt
use for target edits and evaluation. This is not evidence that those prompts
were used to train the packaged draft.

Both pinned releases identify the same `dspark-Inkling-2-Mini-Q8_0.gguf` blob,
503,857,696 bytes, with LFS SHA-256
`f51f32d3fb4dca9ca2f094e447b80741caac0a3445ec02af02a8cc3c86e45992`.

| Release | Revision |
| --- | --- |
| [Original](https://huggingface.co/api/models/AtomicChat/Inkling-2-Mini-GGUF/revision/c598e1f549dbd06b8a5bb3141ca82db88258cfc5?blobs=true) | `c598e1f549dbd06b8a5bb3141ca82db88258cfc5` |
| [Modified](https://huggingface.co/api/models/AtomicChat/Inkling-2-Mini-Uncensored-GGUF/revision/08c8d66f208fc48bb0d801cd5374e38fc691cfd3?blobs=true) | `08c8d66f208fc48bb0d801cd5374e38fc691cfd3` |

The modified card reports a small benchmark and notes that greedy output can
differ with speculation in its runtime. Neither observation proves long-context
parity or that a compatible trainable D0 checkpoint is available.

## Read adaptation measurements with the right baseline

The [Huihui DFlash2 experiment](https://huggingface.co/icharle/Huihui-Qwen3.8-27B-abliterated-DFlash2)
reports lower validation loss after adaptation and no decode improvement against
the official draft. The [Qwen3.5-9B report](https://huggingface.co/guglxni/Qwen3.5-9B-abliterated-DFlash)
compares with target-only and reports workload-dependent results. These reports
do not establish how a different target or workload will behave. Test the
existing and adapted drafts on the same T1.
