# Balanced-20 evaluation: 256-token plan

The full-reasoning, released LLMLingua-2, and programming-adapted LLMLingua-2 Qwen3.5-9B generator adapters were evaluated on the same [balanced 20 problems](../../datasets/livecodebench-balanced20/). The set contains 10 easy, 5 medium, and 5 hard problems, split evenly between LeetCode and AtCoder. These are pilot results on a repeatedly examined set, not an untouched final test.

| Generator training target | Pass@1 | Clean completions | Output-cap hits | Mean generated tokens | Mean total tokens | Mean generation latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Programming-adapted LLMLingua-2 | 11/20 (55%) | 13/20 | 5/20 | 1,506.60 | 2,776.35 | 99.65 s |
| Full reasoning | 10/20 (50%) | 14/20 | 5/20 | 1,691.85 | 2,961.60 | 109.08 s |
| Released LLMLingua-2 | 9/20 (45%) | 15/20 | 5/20 | 1,546.10 | 2,812.90 | 104.03 s |

Each problem received one sampled response. The first call requested an algorithm plan with a 256-token cap and no code. The second call supplied that plan and requested the final Python code, stopping at the closing code fence. The combined generation cap was 4,096 tokens. Sampling used temperature 0.7, top-p 0.8, top-k 20, and problem seeds 577–596. **Mean generated tokens include the plan and code calls. Mean total tokens include the input prompts for both calls**, including the plan repeated in the code prompt. Mean latency excludes queue time and grading.

The [project scorer](../../scripts/evaluate_livecodebench.py) used the official LiveCodeBench grader pinned at commit `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24`, the pinned source tests, and a six-second per-test timeout. Pass@1 requires all tests for a problem to pass. Clean completion requires an uncapped stop and syntax-valid final Python. The cap-hit count is the number of responses stopped at the 4,096-token output limit. The score reports retain each problem's outcome and benchmark manifest.

[Machine-readable summary](summary.json) · [Per-problem scores](scores/) · [Saved generations](generations/) · [Generator](../../scripts/generate_qwen35_bounded_plan_eval50.py) · [Full-reasoning generation job](../../jobs/n500/qwen35_lcb_full256_generate.sbatch) · [Full-reasoning scoring job](../../jobs/n500/qwen35_lcb_full256_score.sbatch)

The three pass counts differ by at most two of 20 problems. They do not establish a stable model ranking.
