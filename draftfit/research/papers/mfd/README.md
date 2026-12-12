# Multi-Future Drafting

[`method.py`](method.py) ranks distinct token prefixes by their best score
across draft modes, using probability tables supplied by the caller.

- [CPU recipe](../../../../examples/configs/research/mfd-prefix-tree.yaml)
- [Selector and CLI tests](../../tests/test_mfd_prefix_tree.py)
- [Algorithm contract and limits](../../../../docs/specs/mfd-prefix-tree.md)
- [Source attribution and upstream licenses](NOTICE.md)

## Author replay

On 2026-12-12 the local selector matched all 4,224 ordered nodes (token,
depth and parent) from the pinned Python `build_mixture_tree`. We isolated
the author function, disabled fused logits and C++ construction, and replaced
CUDA timers with CPU timers. With a CPU PyTorch generator seeded at 23835,
for i = 0…255 draw standard normal logits of shape
`[1 + i % 4, 1 + i % 5, 32]`, then one logit per mode. Pass log-softmax
priors and raw logits to the upstream function, binary64 softmax priors
and distributions to the local selector, and use budget `1 + i % 32`.
This checks continuous inputs. Exact tie ordering and sensitivity to
rounding remain implementation dependent. No trained mode or GPU result.
