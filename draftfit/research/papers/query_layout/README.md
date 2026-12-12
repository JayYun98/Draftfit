# Phase-scoped query layouts (PQ/QB)

[method.py](method.py) compares two ways of computing grouped-query attention:
packing queries into one sequence or treating occupied queries as a batch.
Each query retains its additive mask. The diagnostic reports both outputs and
their maximum absolute difference, or why the role, phase or query count was
not admitted. Supply numeric additive biases, with zero for a visible key and
negative infinity for an excluded key in a tensor. A boolean visibility mask
would change scores by zero or one instead, so the diagnostic rejects it.
All attention arithmetic uses FP32, including biases supplied in FP64.

## Run

From the repository root, run the [recipe](../../../../examples/configs/research/query-layout.yaml)
against its [tensor fixture](../../../../examples/configs/research/data/query-layout.json):

```sh
python -m draftfit.research -c examples/configs/research/query-layout.yaml
```

The [layout tests](../../tests/test_latest_control.py) compare
against per-head attention and cover noncontiguous tensors, masked keys, phase
admission and the CLI.

## Source and limits

The [v8 paper](https://arxiv.org/abs/2610.03228v8) now links to
[RefBound](https://github.com/leecdiang/RefBound/tree/de2192a57149150f4fea6811db2c3e8781563e2c). Its
[graph builder](https://github.com/leecdiang/RefBound/blob/de2192a57149150f4fea6811db2c3e8781563e2c/runtime/backend/src/llama-graph.cpp#L2748)
views two to four queries and their masks as batches. Draftfit independently
compares the floating-point layouts and keeps one query as an identity control.
It does not implement GGML quantization, graph reuse or endpoint token parity.
See the [source notice](../../NOTICE.md).

### Recheck the public evidence

Run these commands from the pinned RefBound checkout with NumPy 2.3.5,
Python 3.12 and a C++17 compiler:

```sh
python verify.py
python reproduce/scripts/reproduce.py
out=$(mktemp -d)
for name in transaction draft_work; do
    c++ -std=c++17 -O2 -Iruntime/frontend "runtime/frontend/test_$name.cpp" -o "$out/$name"
    "$out/$name"
done
```

On December 12, 2026 the integrity check passed for all 1,743 files.
Recomputing the saved A5000, RTX, M1 and prior measurements gave a maximum
absolute difference of 1.25e-14 or less from the published statistics.
Both standalone CPU tests passed, including 257,082 draft state transitions.
These checks used no model or GPU. They did not build a worker or measure
fresh latency.
