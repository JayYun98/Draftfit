# SSP prefill routing

Replay the training-free verification score and exit rule in
[Zhang et al., SSP, equations 9–10](https://arxiv.org/html/2612.33266v1#S4.SS2).
This is an independent CPU implementation using synthetic inputs. No author
code or model weights are included.

```sh
python -m draftfit.research -c examples/configs/research/ssp-prefill.yaml --plan
python -m draftfit.research -c examples/configs/research/ssp-prefill.yaml
python -m draftfit.research -c examples/configs/research/ssp-prefill.yaml threshold=0 output_dir=outputs/ssp-control
```

Provide one layer per entry in the verification band starting at anchor
depth a. Verification ends at v = a + number of entries. Choose conservative
depth c and full depth L so that a < v <= c < L.

- Native and draft keys and values use [KV head, token, feature] order. They
  must share a shape and position convention. Supply all tokens, including
  the last one, for native RMS normalization.
- Attention uses [query head, query in the final window, visible key].
  Query heads form equal contiguous groups per KV head. For n prompt tokens
  and W queries per head, supply causal rows of lengths n-W+1 through n.
  Each row must sum to one within 1e-6. No padding or sliding window.
- The score adds the key and value error norms divided by their respective
  native RMS (epsilon inside the square root), weights by attention times
  visible length and takes the maximum over layers, queries and heads.

The example yields nonfinal scores near 0.75 and 1.5. Scores at or below the
threshold exit at v, higher scores continue to c, and the final token always
runs to L. The example exits at [3, 5, 8]; threshold zero gives [5, 5, 8].

This diagnostic requires already aligned traces. It does not fit a KV map,
construct or update a cache, run a model, or establish output parity or latency.
