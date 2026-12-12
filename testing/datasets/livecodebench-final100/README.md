# LiveCodeBench final 100

This directory fixes one 100-problem test set for every generator comparison. Use the same `question_id` order and the same prompt text for every model.

The selected 100 prompt rows and corresponding official test rows are included in this repository. They come from the [pinned upstream LiveCodeBench `test6.jsonl`](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test6.jsonl), revision `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`. The full upstream dataset is not mirrored here. See the [dataset overview](../README.md) for the two selected slices.

The [balanced 20-problem subset](../livecodebench-balanced20/README.md) is now placed at the top of both 100-row files: 10 easy, 5 medium, 5 hard, with 10 LeetCode and 10 AtCoder problems. The other 80 retain their previous relative order. `testing/scripts/reorder_livecodebench_balanced20.py` records the deterministic reordering rule.

| File | Purpose |
| --- | --- |
| `prompts.jsonl` | 100 prompt-only rows (`question_id`, `question`) for inference. |
| `test.jsonl` | The corresponding 100 original LiveCodeBench rows, including official test payloads, for scoring. Git LFS stores this 67 MB file. |
| `../../testing/configs/livecodebench-final100.json` | Pinned row IDs, per-row SHA-256 hashes, source revision, grader commit, and selection details. |
| `../../testing/results/livecodebench-final100-overlap.json` | Audit against the exact n=500 generator training split. |

After cloning, run `git lfs pull --include="testing/datasets/livecodebench-final100/test.jsonl,testing/datasets/livecodebench-balanced20/test.jsonl"` and check that `test.jsonl` is about 67 MB, rather than an LFS pointer. Generate one response per line for each of the 100 IDs. The repository's `testing/scripts/evaluate_livecodebench.py` accepts these files through `--manifest testing/configs/livecodebench-final100.json --dataset testing/datasets/livecodebench-final100/test.jsonl --generations YOUR_GENERATIONS.jsonl --output YOUR_SCORES.jsonl`. The grader requires the [LiveCodeBench implementation](https://github.com/LiveCodeBench/LiveCodeBench) at commit `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24` on `PYTHONPATH`, plus its dependencies. Do not put test payloads in model prompts.

Selection uses the `release_v6` problems in that pinned `test6.jsonl`. A fixed hash seed (577) selected 50 AtCoder and 50 LeetCode problems, with 14 easy, 18 medium, and 18 hard per platform. The set excludes the previous smoke and integration IDs; all 100 official test payloads decode, totaling 4,023 cases. The exact n=500 training statements yielded no overlap flags under the project's statement/ID/source-URL checks.

**Evaluation history:** These problems are disjoint from the n=500 training split, but all 100 also appeared in earlier LiveCodeBench short-trace pilot pools (50 in the first pool, 50 in the remaining pool). They are therefore a matched final test set for the current Qwen3.5 generators, not a never-before-used project holdout.
