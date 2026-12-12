# Evaluation datasets

This repository includes the selected [final 100](livecodebench-final100/README.md) and [balanced 20](livecodebench-balanced20/README.md) LiveCodeBench rows. Each directory has prompt-only rows for inference and official test rows for scoring. The test files use Git LFS; run `git lfs pull` after cloning and check that they contain JSONL rows rather than LFS pointer text.

Both selections come from the [pinned upstream LiveCodeBench `test6.jsonl`](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test6.jsonl). The full upstream dataset is not stored here. The separate Nemotron training source is described in the [training manifest notes](../../training/manifests/README.md).
