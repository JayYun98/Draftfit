# Langfuse ingestion to local training

On 2026-12-01, the working trace modules at base `ac44576` trained from a disposable Langfuse 3.130.0 project on macOS arm64. Ingestion and collection used real HTTP. FastAPI TestClient drove the workspace API in process.

| Check | Observed result |
| --- | --- |
| Native ingestion | Basic-authenticated POST to `/api/public/ingestion`: four trace-create and four generation-create events, HTTP 207, eight successes, zero errors. Two traces shared a session; two others had distinct sessions. |
| API contract | The original collector got 404 on v2. The v1 observations endpoint returned 401 with invalid credentials and 200 with the test project key. Generation rows contained input and output. The session ID was on the parent trace. |
| Scheduled import | Registered a managed source, enabled the tiny CPU schedule and moved its saved deadline into the past. The scheduler launched the batch subprocess. Its snapshot matched all four synthetic prompts and replies and their three expected session IDs. |
| Training | One session each in train, eval and test. One optimizer step, train loss 0.649412, eval loss 0.641797. The trainer reloaded its saved weights. |
| Incremental update | One native generation-update (207, one success) corrected an existing answer. The next managed run used its checkpoint without explicit backfill. It retained the same four spool filenames and split, and the corrected answer appeared in the snapshot. Snapshot SHA-256 changed from `4a074cec3266` to `8fc00b26f6f0` (prefixes). The correction was in the test session; train/eval losses and weights stayed the same. |
| Replay | A third managed run returned `unchanged` and reused the checkpoint (SHA-256 prefix `be8d2ba01e24`). |

## Impact on existing flows

Both managed and standalone sync now switch to numbered v1 pages at the configured origin if the first v2 request returns 404. The collector reads the parent trace to recover the session ID. Both paths use the same upsert identity and checkpoint window. Older updates outside the overlap require explicit backfill.

The real service exercised one v1 page. The four-test collector suite (`python -m unittest tests.test_agent_trace_collector`) covers v2 cursor recovery, v1 multi-page traversal, failed parent reads and authentication failures using HTTP fixtures. No hosted service, live v2 endpoint, native Pi/Hermes plugin or GPU was tested.

Only the web service published a port, assigned randomly on loopback. The producer and workspace used a private temporary home, clean process environments and disposable project credentials. No personal traces or external keys were used. After teardown, the Compose project label matched zero containers, networks or volumes.
