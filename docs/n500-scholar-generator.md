# Run a saved Qwen generator on another dataset (Scholar)

The n=500 pilot trained four LoRA adapters (`code`, `full`, `generic`, `adapted`) against the same 4-bit Qwen2.5-Coder-3B-Instruct base. `base` uses the base checkpoint without an adapter. The **four final adapters are in `adapters/qwen2.5-coder-3b/` in Git**, approximately 6.3 MB each. The 1.7 GB 4-bit base checkpoint is not in Git. Obtain the pinned public Qwen checkpoint and convert it using the command in the repository README, or use an existing copy of the same 4-bit base on Scholar. The training and preparation source is under `training/` and `testing/`.

Create one JSONL row per programming problem. Each row needs a unique `question_id` and a `question` string; additional fields are ignored. For example:

```json
{"question_id":"sample-1","question":"Read an integer n and print n squared."}
```

On Scholar, clone this repository and submit from its root:

```bash
sbatch training/jobs/scholar_generate_qwen.sbatch \
  /scratch/scholar/$USER/my-eval/problems.jsonl \
  /scratch/scholar/$USER/models/qwen-mlx-4bit \
  "$PWD/adapters/qwen2.5-coder-3b/code" \
  code \
  /scratch/scholar/$USER/my-eval/code-generations.jsonl
```

For the base model, use `none` in the adapter position. For reasoning adapters, use `"$PWD/adapters/qwen2.5-coder-3b/full"`, `"$PWD/adapters/qwen2.5-coder-3b/generic"`, or `"$PWD/adapters/qwen2.5-coder-3b/adapted"`. The prompt position accepts `code` (shared code-only prompt), `ratio60`, `ratio100`, or `codefirst`. The last mode asks for code before any explanation and stops at the closing code fence; it is an output-recovery experiment, not a reasoning-retention condition.

After the output path, optional arguments are `[CAP] [TEMPERATURE] [TOP_P] [TOP_K] [SEED]`. Defaults are `4096 0 0 0 577`, which gives greedy decoding. A seeded sampling example is:

```bash
sbatch training/jobs/scholar_generate_qwen.sbatch \
  /scratch/scholar/$USER/my-eval/problems.jsonl \
  /scratch/scholar/$USER/models/qwen-mlx-4bit \
  "$PWD/adapters/qwen2.5-coder-3b/generic" ratio100 \
  /scratch/scholar/$USER/my-eval/generic-ratio100-sampled.jsonl \
  4096 0.7 0.8 20 577
```

The script flushes each answer as JSONL and checks the prompt, cap, and decoding settings before resuming. Sampling reseeds each batch from its starting row index so the same completed batch can be repeated. Keep a separate output file for each model, prompt, and decoding setting. The default job requests an A30 GPU; the runtime has also worked on an A40. Its decoding kernel failed on the V100 nodes used in this project.

The Slurm job defaults to the project's Apptainer/MLX runtime at `/scratch/scholar/bhowmik1/tokenskip-debug/runtime`. That account's scratch directory is private. Set `TOKENSKIP_RUNTIME_ROOT` to your own equivalent runtime directory when submitting from another account, and ensure it contains `python312-bookworm.sif`, `mlx-env/`, `cuda-12.9/`, and `tmp/`.

Each output row includes the problem ID, generated text and token IDs, prompt and generated token counts, batch timing, finish reason, cap, and decoding settings. It contains **no correctness score**. The original 100-problem dev split was not uniformly scorable with the recovered source tests. The project therefore selected 50 disjoint held-out problems whose original solutions passed every supported case; the selector and source-test scorer are in `testing/scripts/select_n500_verified_candidates.py`, `testing/scripts/choose_verified_eval.py`, and `testing/scripts/score_n500_dev.py`. The selector depends on the original n=500 training JSONL and source caches, which are not in Git. For a teammate's own dataset, use its own tests and keep the pass@1 denominator equal to all selected problems, including outputs without code. The official LiveCodeBench path in the README supports function-call problems.
