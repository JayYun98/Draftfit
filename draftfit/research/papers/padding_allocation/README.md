# Allocate spare target rows

Run `python -m draftfit.research -c examples/configs/research/padding-allocation.yaml`.
Each input row holds one request's conditional acceptance estimates at successive positions. The shared row width is the draft depth. Reserve one target row per request. Give each remaining slot to the request with the largest probability of accepting its next **entire prefix**, breaking ties by request index. Leave slots unused once no positive marginal gain remains.

In the included example two requests share five target rows. The first request's three prefix probabilities (0.9, 0.81 and 0.729) each exceed the other request's first probability (0.6). The result assigns lengths [3, 0], with 2.439 expected accepted draft tokens. This estimate excludes anchors. It is not an observed token count.

This is an independent CPU implementation of the fixed-depth allocation in [Park, Lee and Han, arXiv:2612.31105v1, §3.3](https://arxiv.org/html/2612.31105v1#S3.SS3). No upstream code or weights are used. TableTune selects a shared length from offline profiles; this recipe distributes slots among individual requests at an already chosen depth. Predictor fitting, depth extension, runtime packing, KV commitment and serving determinism are outside this component.
