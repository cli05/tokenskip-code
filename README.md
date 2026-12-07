# TokenSkip for Python code generation

CS 577 project by Caleb Li and Advait Bhowmik. We test whether adapting LLMLingua-2 to programming reasoning improves the pass@1 versus generated-token tradeoff. A second experiment compares dataset and generator-produced traces as compressor supervision while both compressors prune the same dataset-derived generator training corpus.

**Built with Qwen.**

[Start with the CS 577 handoff](HANDOFF.md) for current results, a Scholar runbook, and the remaining experiments. [Read the completed 200-record audit](reports/nemotron-200.md).

## LiveCodeBench evaluator

The evaluator scores one saved Python response per question with the official LiveCodeBench code-generation grader. [The smoke manifest](configs/livecodebench-smoke.json) pins three problems from the release-v6 increment, including stdin and function-call tasks. All three assertions passed on Scholar in CPU job `500111`. The final benchmark slice and training-overlap check are separate from this smoke test. [Scholar results](reports/livecodebench-scholar-smoke-results.json) · [Local results](reports/livecodebench-smoke-results.json)

### Stage the pinned smoke inputs

Run the following from the repository root. It stages the official grader and the selected dataset rows under the ignored `runs/` directory. Use the tokenizer from the Qwen pilot checkpoint.

```bash
stage="$PWD/runs/livecodebench-smoke"
mkdir -p "$stage/scripts" "$stage/configs" "$stage/upstream" "$stage/logs"
cp scripts/{evaluate_livecodebench,smoke_livecodebench,pilot_completion,nemotron_records}.py "$stage/scripts/"
cp scripts/scholar_livecodebench_smoke.sbatch requirements-livecodebench.txt "$stage/"
cp configs/livecodebench-smoke.json "$stage/configs/"
cp .audit/models/qwen-mlx-4bit/tokenizer.json "$stage/"
python3 - "$stage" <<'PY'
import json
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

stage = Path(sys.argv[1])
manifest = json.loads((stage / "configs/livecodebench-smoke.json").read_text())
grader = f"https://codeload.github.com/LiveCodeBench/LiveCodeBench/tar.gz/{manifest['grader_commit']}"
with urlopen(grader, timeout=60) as source:
    subprocess.run(["tar", "-xz", "--strip-components=1", "-C", str(stage / "upstream")],
                   input=source.read(), check=True)
dataset = (f"https://huggingface.co/datasets/{manifest['dataset']}/resolve/"
           f"{manifest['dataset_revision']}/{manifest['shard']}")
with urlopen(dataset, timeout=120) as source, (stage / "test6.jsonl").open("wb") as output:
    for line in source:
        if str(json.loads(line)["question_id"]) in manifest["problems"]:
            output.write(line)
PY
```

Transfer the staged directory to Scholar. From that directory, run `sbatch scholar_livecodebench_smoke.sbatch`. The job uses the CPU partition and writes `results/<job-id>/smoke-results.json`. It checks a correct stdin solution, an incorrect stdin solution that stops cleanly, and a correct function-call solution whose response reaches the cap after the code block. [Scholar job documentation](https://docs.rcac.purdue.edu/userguides/scholar/run_jobs/)

### Score saved generations

In a Python 3.12 environment, install `requirements-livecodebench.txt` and point `PYTHONPATH` at the pinned upstream checkout. Supply either token IDs and `--tokenizer`, or raw `text` and `generated_tokens`, along with `question_id`, `finish_reason` (`stop` or `length`), and `cap` for each JSONL row. The input must contain exactly one response for every pinned ID. A response without valid code remains in the pass@1 denominator. Use the official starter signatures for function-call tasks when prompting the generator.

```bash
PYTHONPATH=/path/to/pinned/LiveCodeBench python scripts/evaluate_livecodebench.py \
  --manifest configs/livecodebench-smoke.json --dataset /path/to/test6.jsonl \
  --generations /path/to/generations.jsonl --tokenizer /path/to/tokenizer.json \
  --output runs/livecodebench-summary.json
```

Use an isolated CPU environment for model-generated submissions. The grader runs the first complete Python block, or syntax-valid bare Python, against the released public and private tests. Clean completion requires an uncapped stop with syntax-valid final code. It is measured separately from execution correctness. The output includes both metrics, cap hits, token counts, and per-problem scores.

### Generate and score the n=500 integration pilot

The [eight-problem manifest](configs/livecodebench-n500-pilot.json) pins a March 2025 exploratory slice. It is balanced across easy and medium AtCoder and LeetCode problems. The training overlap audit requires the exact n=500 training manifest. [Six-condition comparison](reports/livecodebench-n500-pilot.md) · [Base-model integration check](reports/livecodebench-generator-smoke-results.json)

Screen the pinned problems using the original `train.jsonl` and `train_sha256` from the n=500 training run. The script reports matching IDs, normalized statements, and candidates for manual near-duplicate review. Review the candidates before freezing the final benchmark slice.

```bash
python scripts/audit_livecodebench_overlap.py \
  --manifest configs/livecodebench-n500-pilot.json --dataset /path/to/test6.jsonl \
  --train /path/to/n500/train.jsonl --train-sha256 "$TRAIN_SHA256" \
  --output runs/livecodebench-overlap.json
```

Export the questions from the pinned dataset shard. The export gives Scholar each problem statement and its invocation instructions, including the starter signature for function-call tasks.

```bash
python scripts/export_livecodebench_problems.py \
  --manifest configs/livecodebench-n500-pilot.json --dataset /path/to/test6.jsonl \
  --output runs/livecodebench-pilot-questions.jsonl
```

Use the exported JSONL as the input to the [Scholar generator](docs/n500-scholar-generator.md). Use `code` for the code-only comparison and `ratio60` for the tagless reasoning comparison. Run the base under both prompts, the code-only adapter under `code`, and the full, frozen-compressor, and adapted-compressor adapters under `ratio60`. All runs use one greedy response per problem with a 4,096-token cap.

For isolated grading, use the same Python image pinned in the Nemotron audit below. Install the evaluator's requirements into a directory from that image so the binary wheels match its Python and architecture. The scorer mounts that directory and the input files read-only and disables the container's network.

```bash
mkdir -p "$PWD/runs/livecodebench-deps"
image='python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016'
docker run --rm \
  --mount "type=bind,src=$PWD/requirements-livecodebench.txt,dst=/requirements.txt,readonly" \
  --mount "type=bind,src=$PWD/runs/livecodebench-deps,dst=/deps" \
  "$image" python -m pip install --target /deps -r /requirements.txt
bash scripts/score_livecodebench_docker.sh /path/to/pinned/LiveCodeBench runs/livecodebench-deps \
  configs/livecodebench-n500-pilot.json /path/to/test6.jsonl /path/to/generations.jsonl \
  .audit/models/qwen-mlx-4bit/tokenizer.json > runs/livecodebench-pilot-score.json
```

## Reproduce the 200-record Nemotron audit

Requires Python 3.10+ and Docker for the execution stage. Run from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-audit.txt
python scripts/sample_nemotron.py --seed 577 --out .audit/nemotron-200.jsonl
docker pull python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
python scripts/audit_nemotron.py --input .audit/nemotron-200.jsonl --out reports --execute
```

Omit `--execute` for a structural audit and test lookup only. Add `--include-apps` to stream APPS source splits as well. This optional lookup can exceed 1 GB. The default run uses TACO when it can match the same problem. Public source data is read as JSONL or projected Parquet columns with revision pins. A cache next to the input makes reruns faster. Delete the ignored `.audit/` cache to repeat source downloads.

Each execution checks up to five deduplicated cases. The runner supports standard input and output with whitespace-token comparison. It skips Codeforces cases marked as interactive, file-based, or requiring a custom checker. Function-call problems and unsupported test encodings also remain unscored. Containers run without networking or host mounts under resource limits. A sampled pass is a screening result, and output mismatches can include valid outputs requiring a different checker.

The raw traces, tokenizer, recovered source tests, and checkpoints are ignored by Git. The committed report files contain counts, lengths, provenance, sample offsets, hashes, and outcomes.

## Project sequence

1. Audit Nemotron, choose a length budget, and prepare problem-disjoint splits.
2. Verify the execution harness and run a small generic-compression generator pilot.
3. Pilot keep/drop annotation, then fine-tune the programming compressor.
4. Train full-reasoning, generic-pruned, adapted-pruned, and code-only generator variants.
5. Run the matched trace-source comparison and measure pass@1, generated tokens, and latency on held-out benchmarks.

## Reproduce the 8,192-token pilot

[Read the pilot results and difficulty breakdown](reports/nemotron-pilot.md).

Set up the environment and obtain `.audit/nemotron-200.jsonl` and the Docker image using the commands above. Then run:

```sh
TOKENIZERS_PARALLELISM=false python scripts/select_nemotron_pilot.py --seed 577
python scripts/build_nemotron_pilot.py --seed 577 --include-apps
```

The selector scans distributed windows and two windows at the Python shard boundary. The boundary windows deliberately increase short-trace yield. The selector renders the pinned Qwen chat template with the full problem, 100% retention instruction, reasoning tags, code fence, and final code. Only examples at or below 8,192 tokens advance.

The build requires training-only provenance references. It selects a statement-matched upstream suite and requires every supported case in that suite to pass. It uses the same execution isolation, timeout, and stdin/stdout rules as the audit. The build saves train and development JSONL, plus a per-candidate verification manifest, under `data/nemotron-pilot/`. Each training row includes `messages` for SFT and separate `question`, `reasoning`, and `code` fields for pruning. The difficulty labels are retained as published and grouped into broad descriptive bins for comparison.

## Run the frozen LLMLingua-2 training pilot on Apple Silicon

[Read the dev results for the completed pilot](reports/llmlingua2-qwen-pilot.md).

Use Python 3.12 and install `requirements-training-pilot.txt` in a separate environment. Prepare the pilot data and source-test cache as above. Download the official checkpoints to these local paths:

| Checkpoint | Hugging Face revision | Local path |
| --- | --- | --- |
| `Qwen/Qwen2.5-Coder-3B-Instruct` | `488639f1ff808d1d3d0ba301aef8c11461451ec5` | `.audit/models/qwen-original` |
| `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank` | `5f0c82792b7ea14c6484e015b6a072009496b7f2` | `.audit/models/llmlingua2` |

```sh
hf download Qwen/Qwen2.5-Coder-3B-Instruct --revision 488639f1ff808d1d3d0ba301aef8c11461451ec5 \
  --include '*.json' '*.safetensors' merges.txt --local-dir .audit/models/qwen-original
hf download microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank \
  --revision 5f0c82792b7ea14c6484e015b6a072009496b7f2 --include '*.json' '*.safetensors' vocab.txt \
  --local-dir .audit/models/llmlingua2
python -m mlx_lm convert --hf-path .audit/models/qwen-original \
  --mlx-path .audit/models/qwen-mlx-4bit --quantize --q-bits 4 --q-group-size 64
python scripts/prepare_pruning_pilot.py --legacy-tagged --compressor .audit/models/llmlingua2 \
  --out runs/llmlingua2-qwen-pilot/sft
python -m mlx_lm lora --config configs/llmlingua2-qwen-pilot.yaml
python scripts/evaluate_pruning_pilot.py --legacy-tagged-prompt --retentions 60 \
  --out runs/llmlingua2-qwen-pilot/base
python scripts/evaluate_pruning_pilot.py --legacy-tagged-prompt --retentions 60 100 \
  --adapter runs/llmlingua2-qwen-pilot/adapters --out runs/llmlingua2-qwen-pilot/tuned
```

The pruning script ranks whitespace-delimited spans using class-1 scores from the released compressor, averages scores across overlaps and BERT subtokens, then restores the selected spans in source order. Retention budgets use the Qwen tokenizer. Each source training problem contributes one target. The two models in the 60% evaluation share the same 4-bit base and prompt. Pass@1 counts one greedy program per development problem. A pass requires all supported cases from the same source suite used to verify that problem during data preparation.

## Run the matched full-reasoning control

[Read the matched dev comparison](reports/full-reasoning-qwen-pilot.md).

Use the same pilot dataset, 4-bit Qwen base, and Apple Silicon environment as above.

```sh
python scripts/prepare_full_reasoning_pilot.py --legacy-tagged
python -m mlx_lm lora --config configs/full-reasoning-qwen-pilot.yaml
python scripts/evaluate_pruning_pilot.py --legacy-tagged-prompt --retentions 100 60 \
  --adapter runs/full-reasoning-qwen-pilot/adapters --out runs/full-reasoning-qwen-pilot/eval
```

The full-reasoning condition uses each original 100%-retention training chat once. Both fine-tunes start from the same base and use identical optimizer, adapter, context, seed, and update-count settings. Full-reasoning targets expose the model to more tokens. Both evaluations use the existing dev split, source test suites, and 2,048-new-token cap. The primary comparison uses the shared 100% prompt, with 60% as a prompt sensitivity check.

## Current pilot inference prompt

[Read the completion diagnostic](reports/repetition-diagnostic.md). New dev evaluations and Scholar prompt exports default to the same prompt: `Solve this programming problem in Python. Reasoning retention: N%. Briefly explain the algorithm, then give one final Python code block and stop.` The prompt omits `<reasoning>` tags. `N` can be 40, 60, 80, or 100; it is still explicit in the input. New full-reasoning and pruned-reasoning SFT exports use this same input prompt and an untagged reasoning-then-code target by default. Previously trained adapters remain unchanged; the code-only target remains code-only. Use `--legacy-tagged` with the two reasoning SFT preparation scripts to reproduce their older targets. Use `--legacy-tagged-prompt` with `evaluate_pruning_pilot.py` or `--legacy-tagged` with `export_pilot_prompts.py` to reproduce the earlier tagged runs. Save new evaluations to a fresh output directory rather than resuming an older prompt style.

For Scholar generation, run `python scripts/export_pilot_prompts.py --retentions 60 100 --out dev-prompts.json`, then pass that file to `generate_pilot_dev.py`. The standard generation cap is 4,096 for local and Scholar evaluation. `generate_pilot_dev.py` also defaults to 4,096. Older 2,048-token comparisons require an explicit cap argument. The evaluator now reports natural, syntax-valid completions and repeated reasoning alongside pass@1 and cap hits. The 14-problem completion diagnostic measured the new inference prompt with the older tagged-trained adapters. The newly aligned SFT format has not yet been trained or evaluated; final LiveCodeBench pass@1 and whether the model follows the requested retention are still unmeasured. Full-reasoning targets may still exceed the 4,096-token generation cap, so cap hits remain a measured outcome.
