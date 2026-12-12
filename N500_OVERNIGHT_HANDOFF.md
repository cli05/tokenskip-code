# Overnight Nemotron n=500 handoff

Historical snapshot from December 6, 2026. For completed Qwen3.5-9B results, see [the five-condition evaluation](testing/results/qwen35-eval50/README.md).

As of December 6, 2026, about 3:17 a.m. Eastern, the independent Slurm jobs below were submitted on Purdue Scholar as user `bhowmik1`. They run on Scholar after the laptop disconnects. The common scratch root is `/scratch/scholar/bhowmik1/tokenskip-n500`; job logs are in `logs/` there. The source snapshot used by the jobs is in `source/` there. The local source and Slurm scripts are under `training/` and `testing/` in this checkout. These new local files were not committed or pushed at handoff time.

## Shared data and conditions

- Job **499961** completed successfully in 5m42s. It selected exactly **500 train** and **100 dev** unique Nemotron problems with seed 577. All have parsed Python code, pass Python syntax, fit the 8,192-token Qwen training context, and have upstream training-split provenance. Source tests were **not run**. This is an exploratory, unverified split, not the earlier 61/14 verified pilot. The split and hashes are in `data/selection-summary.json` on Scholar.
- Every Qwen condition uses the same 500 training problem IDs, original final code, 100 dev IDs, 4-bit Qwen2.5-Coder-3B-Instruct base, rank-16 LoRA settings, seed 577, one pass of **500 updates**, and 8,192-token training context. New reasoning SFT targets and prompts are tagless. Code-only remains code-only. New generation defaults to a **4,096-token** cap.
- `full`: original Nemotron reasoning and code. `generic`: reasoning pruned by unchanged released LLMLingua-2 and code. `code`: final code only. `adapted`: reasoning pruned by the newly fine-tuned LLMLingua-2 and code. The generic and adapted Qwen preparation scripts assign the same 40/60/80/100 retention ratios to the same problem IDs using seed 577.
- For this pilot, the compressor labeling teacher is the available **Qwen2.5-Coder-3B-Instruct**. It selects approximately 60% of numbered 20-word reasoning blocks using the problem and final code. The teacher parser records fallbacks and requires at least 80% parse-valid groups; otherwise the adapted dependency chain stops. Replace this provisional teacher with a stronger teacher in a later experiment.

## Slurm dependency chain

| Job | Stage | Depends on | Output |
| --- | --- | --- | --- |
| 499961 | Select common 500/100 split | none; **completed** | `data/` |
| 499963 | Prepare full, generic, code-only SFT | 499961 | `sft/full`, `sft/generic`, `sft/code` |
| 499964 | Qwen teacher keep/drop labels | 499961 | `teacher/` |
| 499965 | Train code-only Qwen | 499963 | `adapters/code/` |
| 499966 | Train full-reasoning Qwen | 499963 | `adapters/full/` |
| 499967 | Train frozen-LLMLingua-2-pruned Qwen | 499963 | `adapters/generic/` |
| 499968 | Fine-tune adapted LLMLingua-2 | 499964 | `compressor/model/` |
| 499969 | Prune shared 500 with adapted LLMLingua-2 | 499968 | `sft/adapted/` |
| 499970 | Train adapted-pruned Qwen | 499969 | `adapters/adapted/` |

Jobs 499963 and 499964 were running at the last check; all downstream jobs were accepted as `PENDING (Dependency)`. The preparation log had already confirmed 500 full-reasoning and 500 code-only training examples. The teacher had labeled at least 10/500. Each job has its **own** four-hour Slurm limit; the whole dependency chain can take longer than four hours. At a five-minute check, SFT preparation had reached 80/500 and Qwen teacher labeling 90/500, so those stages were on pace to finish well within the limit. Each Qwen run saves LoRA adapters every 100 updates. The adapted compressor trainer, updated before job 499968 starts, saves model checkpoints every 100 steps and after each epoch under `compressor/model/epoch-*`. A timeout leaves those partial weights but marks the job failed; Slurm does not automatically resume it, and `afterok` children will not start until a successful resubmission. The data selector and teacher labeler do not save per-example checkpoints, but the selector already completed and the teacher was progressing quickly. A failed dependency never silently trains a substitute condition.

## Morning check

Log into Scholar and run:

```bash
root=/scratch/scholar/bhowmik1/tokenskip-n500
squeue -u bhowmik1 -o '%i %T %M %l %j %R'
sacct -j 499961,499963,499964,499965,499966,499967,499968,499969,499970 \
  --format=JobID,JobName,State,Elapsed,ExitCode -n
ls -lh "$root"/adapters/*/adapters.safetensors "$root"/compressor/model/model.safetensors 2>/dev/null
cat "$root"/data/selection-summary.json
cat "$root"/teacher/teacher-summary.json "$root"/compressor/model/training-summary.json 2>/dev/null
```

Inspect a failed stage with `tail -100 "$root/logs/<job-name>-<job-id>.log"`. The Slurm scripts under `training/jobs/n500/` and `testing/jobs/n500/` show the exact commands and paths. Training logs report loss and trained tokens; successful Qwen jobs save `adapters.safetensors`. **No LiveCodeBench run, source-test pass@1, or dev generation was queued yet.** Those evaluations, achieved output lengths, loop/cap-hit rates, and latency should be assessed after the adapters finish. Do not interpret training loss as code correctness.

The Scholar login session is only needed to inspect or change jobs. Slurm owns the submitted jobs, their logs, and outputs, so Wi-Fi or laptop shutdown does not stop them.
