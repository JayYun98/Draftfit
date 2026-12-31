# Short Budget: benchmark evidence

The [comparison table](README.md#head-to-head-at-the-same-output-limits) ranks only rows run under the same local protocol. [Per-case results](short_budget_results.json) include case IDs, both score criteria, stop state, and paired wins and losses. The profile and the checkpoints have separate provenance.

## What ran

All arms used the same [Qwen4-35B-A3B MLX 4-bit revision](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text/tree/a273992c21ffb7ce7fdfd67c360a6497d5bb364f) on an Apple M5 Pro (64 GiB unified memory). The runner uses greedy decoding, the same chat template with `reasoning_effort=low`, and one completion per case. It uses the pinned dependencies in [requirements.txt](requirements.txt). There was no training or GPU rental in this evaluation.

| Task | Locked workload | Score | Profile |
| --- | --- | --- | --- |
| MATH-500 | 24 scalar problems: eight each at levels 3, 4, and 5 | Exact final boxed scalar, closed thought, natural stop | 640 tokens. If still thinking at 512, close thought and open the boxed answer. |
| LiveCodeBench v6 | 24 problems: six in each platform × difficulty group, using AtCoder, LeetCode, medium and hard | Official Python tester, all public and private cases, closed thought, natural stop | 1,280 tokens. If still thinking at 896, close thought and open a Python fence. |

The two confirmation sets used different problems from the development sets. The `reserve` policies include their injected tokens in the same output limit. They receive the task type and do not receive reference answers, test cases, or judge feedback during generation. Runs check natural EOS separately from correctness; the results include both measures. With content-only scoring, T=3+LoopCD passes three LiveCodeBench tasks; one of those outputs reaches the cap without EOS.

The strongest T=3 comparison was T=3+LoopCD on math and plain T=3 on code. The math result gained three cases and lost two against T=3+LoopCD. The coding result gained one case and lost none against plain T=3. In each task, the net difference is one case over the strongest T=3 control. The sample cannot establish a general accuracy advantage.

The [published Titus T=2 sidecar](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/tree/7b08957d6bf36562a825e3c248285c37f6c361b6/mlx/default_t2) and this release's Cold T=2 overlay were then run on the same locked cases, prompts, caps, and graders. Both use plain greedy decoding. Both score 19/24 on math, tying Short Budget. The tied scores include different solves: Short Budget gains and loses four cases against Cold T=2 and two each against Titus T=2. Both T=2 controls score 3/24 on code; Short Budget gains two cases and loses one against each. These additional controls did not change the selected Short Budget settings or the confirmation cases.

The JSON receipt reports measured token counts and model time for these runs. Model time excludes load, warmup, and grading. For Short Budget, it includes the time of any shared baseline prefix once per completion.

## Independent verification

A separate review agent reconstructed the frozen cohorts, regraded all 144 archived completions across the three T=3 rows, and obtained the same per-case outcomes. On a local Apple M5 Pro it regenerated `test/algebra/2277.json` and `atcoder:abc396_g` for plain T=3 and Short Budget. Token IDs, EOS, and cutoff flags matched the archive. It also ran the release CLI for those Short Budget cases using the populated Hub cache for math and the standalone bundle path for code. Those outputs matched the archive as well. The fresh runs are targeted replication checks from the existing cohort.

The reviewer separately regraded the 96 supplementary outputs across the two T=2 rows. Both per-case score receipts matched. The reviewer also checked the Cold T=2 overlay digest and verified that the additional runs used the frozen cohorts and the same stop and answer criteria.

## Reproduce the shipped profiles

1. Use the [setup commands](README.md#run-short-budget-on-apple-silicon). Use the pinned data and case IDs in the JSON receipt.
2. For math, append `Put the final number in \boxed{...}.` to the original problem on a new line. Select `--profile math`.
3. For code, prefix each prompt with `Solve the competitive programming problem. Return the complete Python 3 solution in one fenced Python code block.` followed by a blank line. Append the original problem with leading and trailing whitespace removed, followed by a blank line. For an entry point, append `Use the exact starter signature and do not read standard input.`, a blank line, and the original starter code. Otherwise append `Read from standard input and write the required output to standard output.` Select `--profile code`.
4. Use `--json` to capture the generated token IDs, reasoning stop, and EOS. Choose `--policy reserve` (the default), `titus-t3`, `titus-t3-cd`, `titus-t2`, or `cold-t2`. Only the reserve policy inserts an answer cue. LoopCD uses 0.15 at the final T=3 readout.
5. Score the last numeric box after the thinking section as an exact fraction. For code, extract the text between the last two fence lines after thinking and run all public and private cases with the [pinned LiveCodeBench tester](https://github.com/LiveCodeBench/LiveCodeBench/tree/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24). The runs used a networkless Linux container, a six second timeout for each runtime test, and a 25 second outer limit per completion. Apply the same thought closure and EOS criteria to both tasks.

Sources: [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be), [LiveCodeBench code generation](https://huggingface.co/datasets/livecodebench/code_generation_lite/tree/0fe84c3912ea0c4d4a78037083943e8f0c4dd505), and the [Titus MLX adapter revision](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/tree/7b08957d6bf36562a825e3c248285c37f6c361b6). No reference answers, hidden test inputs, or generated reasoning traces are redistributed here.

The [Titus FP8 scorecard](https://github.com/jasontitus/loopedqwen/blob/33bc0dacf2509f761767db10661c7701b78a5907/runs/qwen4_35b_v41/SCORECARD_QWEN4_35B.md) used a different harness and output limit. Stage 2 and Strata are listed for orientation and were not run on these cohorts. Results do not establish support on 3-bit, 6-bit, CUDA, vLLM, or SGLang for Short Budget.
