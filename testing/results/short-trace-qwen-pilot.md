# Short-trace Qwen pilot

This pilot checks whether short supervised reasoning targets help Qwen finish its answer on the same eight pinned LiveCodeBench problems. All conditions use one greedy sample and a 4,096-token generation cap. The evaluator scores the first extractable Python program independently of the finish reason. Clean completion requires a natural stop and syntax-valid final code.

## Training targets

The candidate pool is the 61 previously verified Nemotron training problems. The original 14 development problems were held out. For the fallback pilot, base Qwen explained the original verified Python solutions. The filter kept 44 explanations within 256 Qwen reasoning tokens and reran the released source tests for each paired solution. Seventeen explanations exceeded the budget. Verification applies to the code. The explanations were filtered for length, repetition, and output format. The source tests comprise 673 cases across the 44 kept problems, with a single case on 16 problems.

The retained examples were split by a seeded hash of problem ID into 35 training and nine validation examples. The full and frozen LLMLingua-2 exports contain identical problems and final Python. Median training reasoning lengths are 119 tokens before pruning and 70 tokens at 60% retention. Both adapters used the pinned 4-bit Qwen2.5-Coder-3B-Instruct base and 35 rank-16 LoRA updates with the same hyperparameters. The full adapter uses the short-reasoning prompt at 100% retention and the frozen-compressor adapter uses the same format at 60%.

The direct-generation pilot used the same initial 61 questions and withheld their reference solutions from Qwen. Thirteen outputs yielded passing Python paired with reasoning within the 256-token budget. The filter removed prose after the single Python block from these 13 naturally stopped responses so that the supervised target ends after the code. The 48 rejected outputs included 28 wrong answers, eight runtime failures, one syntax error, one cap hit, and ten reasoning-budget failures. This yielded ten training and three validation examples. Training reasoning medians were 155 tokens before pruning and 90.5 tokens at 60% retention. Each direct-generation adapter ran ten updates. The two trace recipes used different accepted problems, code, and training exposure, so their score differences do not isolate trace source.

The Scholar A40 rerun of direct generation (job `500238`) produced 15 eligible examples, including all 13 problem IDs retained on Apple Metal. It used the same checkpoint and source tests. The direct-generation benchmark rows below use the 13-example Apple Metal dataset.

## LiveCodeBench results

| Condition | Code pass@1 | Clean completions | Cap hits | Mean reasoning tokens | Mean output tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Verified-code explanation, full adapter, short 100% prompt | 3/8 | 8/8 | 0/8 | 105.0 | 213.1 |
| Verified-code explanation, frozen-compressor adapter, short 60% prompt | 3/8 | 8/8 | 0/8 | 70.5 | 191.5 |
| Matched original Nemotron reasoning, full adapter, short 100% prompt | 0/8 | 0/8 | 8/8 | 4,096.0 | 4,096.0 |
| Direct-generation full adapter, short 100% prompt | 3/8 | 8/8 | 0/8 | 153.6 | 305.1 |
| Direct-generation frozen-compressor adapter, short 60% prompt | 3/8 | 8/8 | 0/8 | 186.5 | 400.6 |
| Base Qwen, short 100% prompt | 3/8 | 8/8 | 0/8 | 161.8 | 422.9 |
| Base Qwen, short 60% prompt | 3/8 | 8/8 | 0/8 | 163.5 | 432.4 |
| Saved n=500 full-reasoning adapter, code-only prompt | 2/8 | 3/8 | 5/8 | 2,075.0 | 2,597.1 |
| Saved n=500 frozen-compressor adapter, code-only prompt | 3/8 | 6/8 | 2/8 | 1,052.3 | 1,141.4 |
| Saved n=500 adapted-compressor adapter, code-only prompt | 0/8 | 0/8 | 8/8 | 4,096.0 | 4,096.0 |
| Saved n=500 full-reasoning adapter, original 100% prompt | 2/8 | 2/8 | 6/8 | 3,191.8 | 3,223.0 |

All four retrained adapters completed all eight problems, hit the cap zero times, and passed the same three problems as base Qwen. For the verified-code explanations, the frozen-compressor adapter used about 33% fewer reasoning tokens than the corresponding full adapter. For the ten-example direct-generation pilot, the frozen-compressor adapter generated about 21% more reasoning tokens than its full adapter despite using shorter training targets. These are exploratory results from Apple Metal with isolated Docker scoring. The [earlier n=500 study](https://github.com/cli05/tokenskip-code/pull/4) ran on Scholar and used different training data, training exposure, and prompt wording. The change tests the short-trace recipe as a whole.

The matched Nemotron control used the same 35 training examples, final Python, chat prompt, LoRA settings, update count, and evaluation backend as the full adapter trained on Qwen explanations of verified code. It changed the reasoning targets from short explanations to the original Nemotron traces. Median training reasoning length increased from 119 to 2,106 tokens. All eight outputs hit the cap and none produced a valid program. This implicates the supervision used for reasoning. Trace source, length, and style varied together in this control.

[Per-problem results, training manifest, and adapter hashes](short-trace-qwen-pilot-results.json)

## Scholar A40 confirmation

| Condition | Code pass@1 | Clean completions | Cap hits | Mean reasoning tokens | Mean output tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Verified-code explanation, full adapter, short 100% prompt | 3/8 | 8/8 | 0/8 | 107.3 | 217.8 |
| Verified-code explanation, frozen-compressor adapter, short 60% prompt | 3/8 | 8/8 | 0/8 | 70.5 | 193.1 |
| Base Qwen, short 100% prompt | 3/8 | 8/8 | 0/8 | 159.6 | 411.6 |
| Base Qwen, short 60% prompt | 3/8 | 8/8 | 0/8 | 161.4 | 420.0 |
| Saved n=500 full-reasoning adapter, code-only prompt | 2/8 | 4/8 | 4/8 | 1,230.5 | 2,244.3 |
| Saved n=500 frozen-compressor adapter, code-only prompt | 3/8 | 6/8 | 2/8 | 1,052.3 | 1,141.4 |
| Saved n=500 adapted-compressor adapter, code-only prompt | 1/8 | 1/8 | 7/8 | 3,614.5 | 3,625.4 |
| Saved n=500 full-reasoning adapter, original 100% prompt | 2/8 | 2/8 | 6/8 | 3,195.4 | 3,218.6 |

The same two verified-code explanation adapters were evaluated using the copied weights. Both finished every response and matched the base's three passes. The frozen-compressor adapter used 34% fewer reasoning tokens than the full adapter. Code-only prompting improved completion by varying amounts for the saved 500-example adapters. The 100% prompt still left six responses capped.

## Reproduction

Use the pinned Qwen checkpoint, the frozen LLMLingua-2 checkpoint, and the original verified Nemotron split documented in the repository README. Export `question_id` and `question` from `data/nemotron-pilot/train.jsonl` to generate attempts from the problem alone with `--prompt short-trace`. For the fallback used here, include `code` in the export and use `--prompt explain-verified-code`. Put the saved completions in `runs/short-trace-pilot/candidates.jsonl`.

```bash
out=runs/short-trace-pilot/sft-verified-explanations
model=.audit/models/qwen-mlx-4bit
python training/scripts/prepare_short_trace_pilot.py --model "$model" --out "$out" verify \
  --problems data/nemotron-pilot/train.jsonl \
  --generations runs/short-trace-pilot/candidates.jsonl \
  --cache .audit --prompt explain-verified-code
python training/scripts/prepare_short_trace_pilot.py --model "$model" --out "$out" export --condition full
python training/scripts/prepare_short_trace_pilot.py --model "$model" --out "$out" export \
  --condition generic --compressor .audit/models/llmlingua2
```

For the direct-generation dataset, verify its own saved completions in a separate output directory and pass `--prompt short-trace` to the verification command. In both datasets the source tests run in the existing network-disabled Docker grader.

To compare original Nemotron reasoning with Qwen's explanations of verified code, copy the verified train and validation JSONL files to a separate output directory. Export with `--condition full --nemotron-traces data/nemotron-pilot/train.jsonl`. Evaluate both adapters using `short-ratio100`.

Use `--condition adapted --compressor /path/to/programming-adapted-llmlingua2` for the adapted export. Train each condition with `training/configs/short-trace-qwen-pilot.yaml`. The `training/jobs/scholar_train_short_trace.sbatch` wrapper runs one pass over the exported training examples. Set `TOKENSKIP_RUNTIME_ROOT` to the Scholar MLX runtime and pass the base model directory, condition's SFT directory, adapter output directory, and training config as absolute paths. Generate from the pinned LiveCodeBench questions with `training/jobs/scholar_generate_qwen.sbatch`, choose `short-ratio100` for the full adapter or `short-ratio60` for either compressed adapter, and use the same prompts for base-model controls. Score each run with the repository's isolated LiveCodeBench evaluator.
