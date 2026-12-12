# Adapters and validation

- [Qwen2.5-Coder-3B-Instruct](qwen2.5-coder-3b/) contains the four earlier generator adapters.
- [Qwen3.5-9B](qwen3.5-9b/) contains the six generator adapters used in the newer comparisons.
- [Compressors](compressors/) contains the LLMLingua-2 checkpoints trained with Qwen2.5 and Qwen3.5 labels. These are not Qwen generator adapters.
- [Validation](validation/) contains compressor labeling validation. Generator benchmark scores and outputs are under [testing/results](../testing/results/).

Large checkpoints use Git LFS; run `git lfs pull` after cloning.
