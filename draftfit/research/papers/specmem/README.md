# SpecMem

[SpecMem §3.3](https://arxiv.org/html/2610.31840v2#S3.SS3) describes retrieval for speculative
tool use. This [independent
implementation](../../NOTICE.md#independently-implemented-published-algorithms)
retrieves by cosine similarity from a user's bounded history, then tries explicitly
supplied shared seeds and schema tokens. The target verifies every proposed token.

**Run.** Set a local dense target and JSONL input in the
[recipe](../../../../examples/configs/research/specmem.yaml). Each row supplies
`input_ids`, a `user_id`, and a finite nonzero `query_embedding` with the same dimension
as other entries. From the repository root:

```sh
python -m draftfit.research -c examples/configs/research/specmem.yaml --plan
```

Remove `--plan` to execute. The [memory runner](../../memory_runner.py) writes back
locally verified output according to `memory.writeback_mode`. It consumes supplied
embeddings and does not execute tools or validate their schemas.

The runner keys entries by embedding, independent of optional query text.
Writing a new verified sequence for the same normalized vector replaces the
earlier call before eviction. Older snapshots still load. If several stored
labels map to the same vector, the last one in saved LRU order wins. This
order records usage; it cannot reconstruct historical write timestamps.

The default `eos` mode treats the stop token as evidence of a complete call.
Set `verified_sequence` to store even capped output. Neither mode requires a
successful proposal before writing back. The paper uses verified tool calls;
these are token-level controls with an additional bound on the user count.

**Tests.** [Memory regressions](../../tests/test_latest_research.py)
exercise user isolation, seed and schema fallback, eviction, state reload, and verified
writeback.
