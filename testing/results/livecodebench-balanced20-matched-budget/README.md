# Balanced-20 evaluation: matched training budget

The two separately trained Qwen3.5-9B adapters were evaluated on the same [balanced 20 problems](../../datasets/livecodebench-balanced20/) with the same `ratio60` prompt. During training, the code-grounded and adapted-compressor-pruned targets had equal reasoning-token lengths per problem; see the [training and 50-problem comparison](../qwen35-matched-budget/). The inference prompt **requests** 60% reasoning retention but does not enforce a 60% output limit. These are pilot results on a repeatedly examined set, not an untouched final test.

| Generator training target | Pass@1 | Clean completions | Output-cap hits | Mean generated tokens | Mean total tokens | Mean generation latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pruned-matched reasoning | 11/20 (55%) | 15/20 | 5/20 | 1,811.00 | 2,299.90 | 118.75 s |
| Code-grounded reasoning | 9/20 (45%) | 20/20 | 0/20 | 421.20 | 910.10 | 28.63 s |

Each problem received one sampled response, with temperature 0.7, top-p 0.8, top-k 20, seeds 577–596, and a 4,096-token output cap. Mean generated tokens count the answer; mean total tokens add the input prompt. Mean latency excludes queue time and grading. The [project scorer](../../scripts/evaluate_livecodebench.py) used the official LiveCodeBench grader pinned at commit `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24`, the pinned source tests, and a six-second per-test timeout. Pass@1 requires all tests for a problem to pass. Clean completion requires an uncapped stop and syntax-valid final Python.

[Machine-readable summary](summary.json) · [Per-problem scores](scores/) · [Saved generations](generations/) · [Generation job](../../jobs/n500/qwen35_lcb_balanced20_matched_generate.sbatch) · [Scoring job](../../jobs/n500/qwen35_lcb_balanced20_matched_score.sbatch)

Pruned-matched solved three problems that code-grounded missed; code-grounded solved one that pruned-matched missed. The two-pass difference is preliminary on 20 problems. Pruned-matched generated about 4.3 times as many tokens on average and had five output-cap hits, while code-grounded had none.
