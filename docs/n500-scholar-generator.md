# Run a saved Qwen generator on another dataset (Scholar)

The n=500 pilot trained four LoRA adapters (`code`, `full`, `generic`, `adapted`) against the same 4-bit Qwen2.5-Coder-3B-Instruct base. `base` uses the base checkpoint without an adapter. The **four final adapters are in `models/n500/` in Git**, approximately 6.3 MB each. The 1.7 GB 4-bit base checkpoint is not in Git. Obtain the pinned public Qwen checkpoint and convert it using the command in the repository README, or use an existing copy of the same 4-bit base on Scholar. The training and preparation source is in `jobs/n500/` and `scripts/`.

Create one JSONL row per programming problem. Each row needs a unique `question_id` and a `question` string; additional fields are ignored. For example:

```json
{"question_id":"sample-1","question":"Read an integer n and print n squared."}
```

On Scholar, clone this repository and submit from its root:

```bash
sbatch jobs/scholar_generate_qwen.sbatch \
  /scratch/scholar/$USER/my-eval/problems.jsonl \
  /scratch/scholar/$USER/models/qwen-mlx-4bit \
  "$PWD/models/n500/code" \
  code \
  /scratch/scholar/$USER/my-eval/code-generations.jsonl
```

For the base model, use `none` in the adapter position. For reasoning adapters, use `"$PWD/models/n500/full"`, `"$PWD/models/n500/generic"`, or `"$PWD/models/n500/adapted"`. The prompt position is `code` (shared code-only prompt) or `ratio60` (shared 60% reasoning-retention prompt). The optional final argument changes the 4,096-token generation cap. The script uses greedy decoding and flushes each response as JSONL, so rerunning with the same settings resumes after completed rows. Use different output files for different model/prompt settings. It requires an A30 GPU because the currently installed MLX runtime failed to compile its decoding kernel on Scholar's V100 nodes.

The Slurm job defaults to the project's Apptainer/MLX runtime at `/scratch/scholar/bhowmik1/tokenskip-debug/runtime`. That account's scratch directory is private. Set `TOKENSKIP_RUNTIME_ROOT` to your own equivalent runtime directory when submitting from another account, and ensure it contains `python312-bookworm.sif`, `mlx-env/`, `cuda-12.9/`, and `tmp/`.

The output contains generated text and token counts, **not correctness scores**. Score code only against a dataset's own tests. The n=500 dev split contains 100 problems, but released stdin/stdout source tests were recovered for only 56 of them; correctness coverage and original-code verification are still being checked. Do not present a raw 100-problem pass@1 from those incomplete tests.
