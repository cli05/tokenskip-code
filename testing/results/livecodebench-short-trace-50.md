# Short-trace Qwen on 50 held-out LiveCodeBench problems

The benchmark uses 25 AtCoder and 25 LeetCode problems from the pinned release-v6 increment. Each platform contributes nine easy, eight medium, and eight hard problems. The slice includes 25 stdin tasks and 25 function-call tasks. It excludes all eleven IDs used in the previous smoke and eight-problem integration runs. The [manifest](../configs/livecodebench-short-trace-50.json) pins the dataset revision, grader commit, selection seed, and hash of each benchmark row.

## Training overlap

The audit verified the original full and frozen adapters' exact 35-example training and nine-example validation files against the SFT hashes from the short-trace pilot. It screened 164 eligible benchmark candidates against all 61 source problems, including the train and validation examples. The checks compared IDs, normalized text, AtCoder source URLs where present, and five-word Jaccard similarity at a threshold of 0.35. None of the 50 selected problems was flagged. The highest observed similarity among the selected problems was 0.0412. The A40 frozen rerun reused the same frozen SFT files, and the adapted export uses identical question prompts and final Python. The adapted compressor's original label-training split and Qwen's pretraining data were unavailable for auditing. [Overlap audit](livecodebench-short-trace-50-overlap.json)

## Evaluation settings

Scholar generated one greedy response per problem using the pinned 4-bit Qwen2.5-Coder-3B-Instruct checkpoint, batch size eight, and a 4,096-new-token cap. Every prompt left room for the full cap within the 8,192-token context limit. The full adapter used the short 100% prompt and both compressor variants used the short 60% prompt, matching their training. Base Qwen received both prompts. The adapted checkpoint was pinned to Advait's Git LFS commit and verified by SHA-256. The adapted and matched frozen Qwen adapters each ran 35 LoRA updates on the same A40 node with the same training settings. Their paired targets differed in the selected reasoning tokens. [Adapted checkpoint](https://github.com/cli05/tokenskip-code/commit/f62b87f6723d3f778589cc0f19933523f35c2ae9)

The pinned LiveCodeBench grader ran in an offline Docker container. Code pass@1 scores the first extractable, syntax-valid program against the full released public and private suites. Clean completion requires a natural stop and syntax-valid final code. Cap hits come from the generator's finish reason. Reasoning length uses Qwen token counts from the evaluator's reasoning extraction, including unfinished reasoning when an output hits the cap. The slice contains 2,055 test cases, ranging from 33 to 44 per problem.

## Scholar A40 results

| Condition | Code pass@1 | Clean completion | Cap hits | Mean reasoning tokens | Median reasoning tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base Qwen, short 100% prompt | 8/50 (16%) | 49/50 | 0/50 | 241.9 | 219.5 |
| Full short-trace adapter, short 100% prompt | 6/50 (12%) | 47/50 | 2/50 | 199.3 | 117.0 |
| Base Qwen, short 60% prompt | 7/50 (14%) | 49/50 | 0/50 | 234.8 | 216.0 |
| Frozen LLMLingua-2, original Apple Metal training | 3/50 (6%) | 45/50 | 5/50 | 488.1 | 86.5 |
| Frozen LLMLingua-2, matched Scholar A40 training | 4/50 (8%) | 47/50 | 3/50 | 324.4 | 79.0 |
| Programming-adapted LLMLingua-2, Scholar A40 training | 6/50 (12%) | 49/50 | 0/50 | 97.7 | 96.5 |

Relative to the frozen adapter trained on the same A40 node, the programming-adapted adapter reduced mean reasoning tokens by 70% and mean total output tokens by 45%. The adapted adapter solved three problems the frozen adapter missed and missed one the frozen adapter solved. The paired pass@1 difference was four percentage points with a 95% paired bootstrap interval of −4 to +12 points. The frozen adapter's median reasoning was shorter, and its three capped responses drove up the mean. Base Qwen at the matched short 60% prompt solved seven problems and averaged 235 reasoning tokens. No condition solved a hard problem.

The initial base generations ran on A30 GPUs. Their pass counts were 8/50 under the 100% prompt and 5/50 under the 60% prompt. Both prompts were repeated on A40s to match the adapters, and the table uses those same-GPU comparisons. The [results JSON](livecodebench-short-trace-50-results.json) records both GPU types, job IDs, model and generation hashes, per-problem grades, subgroup totals, and paired comparisons.

## Reproduction

Use the pinned LiveCodeBench shard and the original short-trace SFT artifacts. Recreate the slice and prompts with the following commands from the repository root.

```bash
run=runs/short-trace-lcb50
manifest=testing/configs/livecodebench-short-trace-50.json
python testing/scripts/pin_short_trace_livecodebench.py --dataset /path/to/test6.jsonl \
  --train-pool data/nemotron-pilot/train.jsonl \
  --sft-dir runs/short-trace-pilot/sft-verified-explanations \
  --training-report testing/results/short-trace-qwen-pilot-results.json \
  --pilot-manifest testing/configs/livecodebench-n500-pilot.json \
  --smoke-manifest testing/configs/livecodebench-smoke.json \
  --manifest "$manifest" --slice "$run/rows.jsonl" \
  --audit testing/results/livecodebench-short-trace-50-overlap.json
python testing/scripts/export_livecodebench_problems.py --manifest "$manifest" \
  --dataset "$run/rows.jsonl" --output "$run/questions.jsonl"
```

To regenerate the adapted targets, obtain the LFS checkpoint from the pinned commit and use `training/scripts/prepare_short_trace_pilot.py` as described in the [short-trace report](short-trace-qwen-pilot.md). Train both compressor conditions with `training/jobs/scholar_train_short_trace.sbatch` and `training/configs/short-trace-qwen-pilot.yaml`.

On Scholar, submit `training/jobs/scholar_generate_qwen.sbatch` with the exported question file, the base checkpoint directory, the adapter directory or `none`, the corresponding prompt, a separate output file per condition, and cap `4096`. Use `--constraint=a40` for the matched comparison. Score each output with `testing/scripts/score_livecodebench_docker.sh` using the selected rows and the pinned Qwen tokenizer. The existing [Scholar generator guide](../../docs/n500-scholar-generator.md) covers model and runtime staging. The original run is in `~/CS577/tokenskip-short-trace-lcb50.stPSxs`. The adapted and matched frozen control runs are in `~/CS577/tokenskip-forced-code-dev.lmhBNc`.
