# Balanced 20-problem LiveCodeBench set

This subset contains **10 easy, 5 medium, and 5 hard** problems selected from the pinned 100. It also contains 10 LeetCode and 10 AtCoder problems. Within each platform/difficulty group, the selector takes the earliest problem in the original pinned 100 prompt order; no model score was used to choose a problem.

The selected prompt rows and official test rows are included here. Their source is the [pinned LiveCodeBench `test6.jsonl`](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test6.jsonl); the full upstream dataset is not mirrored. The test file uses Git LFS, so obtain its contents with `git lfs pull` after cloning.

The 20 problems are the **first 20 rows** of `../livecodebench-final100/prompts.jsonl` and `../livecodebench-final100/test.jsonl`. The remaining 80 retain their prior relative order. Use `prompts.jsonl` for inference, `test.jsonl` for the official grader, and `../../testing/configs/livecodebench-balanced20.json` to verify exact row hashes. After cloning, run `git lfs pull` to obtain both test files.

To score one saved generation per problem with the project's grader, use:

```bash
PYTHONPATH=/path/to/LiveCodeBench:$PWD/training/scripts:$PWD/testing/scripts python testing/scripts/evaluate_livecodebench.py \
  --manifest testing/configs/livecodebench-balanced20.json \
  --dataset testing/datasets/livecodebench-balanced20/test.jsonl \
  --generations YOUR_GENERATIONS.jsonl \
  --output YOUR_SCORES.json
```

Pin the upstream LiveCodeBench grader at commit `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24`. The [100-problem runbook](../livecodebench-final100/README.md) records the source dataset and revision.

The earlier 20-problem adapted-compressor score used the *former* first 20 IDs. It is **not** a score on this balanced subset. Regenerate and rescore models on this exact subset for a matched comparison.
