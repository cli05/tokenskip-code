# Run a saved Qwen generator on another dataset (Scholar)

The n=500 pilot trained four LoRA adapters (`code`, `full`, `generic`, `adapted`) against the same 4-bit Qwen2.5-Coder-3B-Instruct base. `base` uses the base checkpoint without an adapter. The training and preparation source is in `jobs/n500/` and `scripts/`. The weights and validation data are on Scholar scratch, **not in Git**. Obtain read access to `/scratch/scholar/bhowmik1/tokenskip-n500/adapters/` and `/scratch/scholar/bhowmik1/tokenskip-debug/qwen-mlx-4bit`, or copy those folders into your own Scholar scratch space.

Create one JSONL row per programming problem. Each row needs a unique `question_id` and a `question` string; additional fields are ignored. For example:

```json
{"question_id":"sample-1","question":"Read an integer n and print n squared."}
```

On Scholar, clone this repository and submit from its root:

```bash
sbatch jobs/scholar_generate_qwen.sbatch \
  /scratch/scholar/$USER/my-eval/problems.jsonl \
  /scratch/scholar/bhowmik1/tokenskip-debug/qwen-mlx-4bit \
  /scratch/scholar/bhowmik1/tokenskip-n500/adapters/code \
  code \
  /scratch/scholar/$USER/my-eval/code-generations.jsonl
```

For the base model, use `none` in the adapter position. For reasoning adapters, use `full`, `generic`, or `adapted` in the adapter path. The prompt position is `code` (shared code-only prompt) or `ratio60` (shared 60% reasoning-retention prompt). The optional final argument changes the 4,096-token generation cap. The script uses greedy decoding and flushes each response as JSONL, so rerunning with the same settings resumes after completed rows. Use different output files for different model/prompt settings. It requires an A30 GPU because the currently installed MLX runtime failed to compile its decoding kernel on Scholar's V100 nodes.

The output contains generated text and token counts, **not correctness scores**. Score code only against a dataset's own tests. The n=500 dev split contains 100 problems, but released stdin/stdout source tests were recovered for only 56 of them; correctness coverage and original-code verification are still being checked. Do not present a raw 100-problem pass@1 from those incomplete tests.
