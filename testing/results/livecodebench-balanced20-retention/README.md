# LiveCodeBench balanced 20 retention results

We evaluated the frozen and programming-adapted LLMLingua-2 Qwen3.5-9B generator adapters at 60% and 80% requested reasoning retention. All four conditions used the same [balanced 20](../../datasets/livecodebench-balanced20/) in GitHub order, as published in commit `47205eb35468955e3a40d558d60de8d8cec429de`. This set has 10 LeetCode and 10 AtCoder problems, with 10 easy, 5 medium, and 5 hard problems overall.

| Training target | Evaluation retention | Pass@1 | Mean generated tokens | Mean total tokens | Cap hits |
| --- | --- | ---: | ---: | ---: | ---: |
| Frozen LLMLingua-2 | 60% | 10/20 (50%) | 2,217.25 | 2,706.15 | 9/20 |
| Programming-adapted LLMLingua-2 | 60% | 4/20 (20%) | 2,875.60 | 3,364.50 | 11/20 |
| Frozen LLMLingua-2 | 80% | 9/20 (45%) | 2,423.90 | 2,912.80 | 9/20 |
| Programming-adapted LLMLingua-2 | 80% | 5/20 (25%) | 2,726.90 | 3,215.80 | 9/20 |

The frozen 60% condition had the highest pass@1 and the lowest mean token count on this panel. At each retention setting, every problem solved by the adapted adapter also passed with the frozen adapter. The frozen adapter solved six additional problems at 60% and four at 80%. All passes came from the easy and medium groups. This is a 20-problem, one-sample-per-condition comparison.

## Evaluation setup

- **Model.** The pinned Qwen3.5-9B base at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, loaded in 4-bit NF4 with bfloat16 compute, plus the published [generic and adapted-qwen35 adapters](../../../adapters/qwen35-n500/).
- **Generation.** One response per problem using the shared reasoning-and-code prompt, thinking disabled, temperature 0.7, top-p 0.8, top-k 20, seeds 577–596 in the pinned order, and a 4,096-new-token cap. Mean total tokens include the input prompt and generated answer.
- **Scoring.** The [project scorer](../../scripts/evaluate_livecodebench.py) uses the official LiveCodeBench implementation pinned at commit `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24`, with the official test payloads and a six-second per-test timeout. It scores the first complete Python block or eligible bare Python. All 20 problems count toward pass@1.

The [machine-readable summary](summary.json), [per-problem scores](scores/), and [saved generations](generations/) cover all 80 responses. The score reports include the complete benchmark manifest and per-problem outcomes.
