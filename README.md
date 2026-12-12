# TokenSkip for Python code generation

CS 577 project by Caleb Li and Advait Bhowmik. We test whether adapting LLMLingua-2 to programming reasoning improves the pass@1 versus generated-token tradeoff. A second experiment compares dataset and generator-produced traces as compressor supervision while both compressors prune the same dataset-derived generator training corpus.

**Built with Qwen.**

The completed five-condition Qwen3.5-9B, 50-problem source-test comparison is in [testing/results/qwen35-eval50/README.md](testing/results/qwen35-eval50/README.md). Its four trained adapters are in [`adapters/qwen3.5-9b/`](adapters/qwen3.5-9b/) through Git LFS; the public base model is downloaded separately. This experiment uses the same 500 training problem IDs and the Qwen3.5-labeled programming-adapted LLMLingua-2 compressor published in this repository.

The [matched-budget comparison](testing/results/qwen35-matched-budget/) trains Qwen3.5-9B on code-grounded explanations and on adapted LLMLingua-2 traces of exactly the same per-problem length. It records the 50-problem source-test scores, token usage, and both trained adapters.

The balanced-20 pilot results have two separate evaluation setups: the [256-token plan comparison](testing/results/livecodebench-balanced20-256-plan/) covers adapted, full-reasoning, and released-LLMLingua generators; the [matched-budget comparison](testing/results/livecodebench-balanced20-matched-budget/) covers code-grounded and pruned-matched generators under the 60% prompt. The [compressor validation results](adapters/validation/) and [checkpoint training summary](adapters/compressors/adapted-compressor-qwen35/training-summary.json) are published separately.

## Repository layout

- `training/` holds Nemotron loading, preprocessing, compressor and generator training scripts, training jobs, configs, and split manifests.
- `adapters/` holds the trained model adapters, compressor checkpoints, and their validation artifacts.
- `testing/` holds LiveCodeBench datasets, evaluation scripts and jobs, pinned benchmark configs, and published results.

Run commands from the repository root. `setup.sh` creates the CUDA Python environment with `uv`; the older MLX pilot requires its separate Apple Silicon dependencies.

## Datasets

The **Nemotron training records are not stored in this repository**. The [n=500 split manifest](training/manifests/n500-problem-ids.json) records IDs and hashes, but not the problem text or reasoning traces. Recover the selected records from the [pinned NVIDIA Nemotron Python shards](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Competitive-Programming-v2/tree/778afc98a9e027e10b3cd78020c120e93e142ef2/data) using the [training scripts](training/scripts/) and the [manifest notes](training/manifests/README.md). `setup.sh` installs dependencies; it does not download the training records.

The selected LiveCodeBench [100-problem](testing/datasets/livecodebench-final100/README.md) and [balanced 20-problem](testing/datasets/livecodebench-balanced20/README.md) evaluation sets **are stored here**. Their prompt rows are ordinary Git files; their official test rows use Git LFS. Both were selected from the [pinned upstream `test6.jsonl`](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test6.jsonl). Run `git lfs pull` after cloning, and confirm the test files contain JSONL rows before making a submission ZIP.

## Current handoff

The programming-adapted LLMLingua-2 checkpoint trained with Qwen3.5-9B labels is available through Git LFS. The 500/100 Nemotron split hashes match the original split. The checkpoint and validation results are complete, and the published Qwen3.5-9B experiments use this compressor. [Checkpoint](adapters/compressors/adapted-compressor-qwen35/) · [Handoff and export instructions](docs/qwen35-compressor-handoff.md)

The earlier short-trace generators were evaluated on 50 and 114 pinned LiveCodeBench problems. The prior adapted compressor reduced capped generations relative to frozen LLMLingua-2, while the accuracy difference was uncertain. [50-problem evaluation](testing/results/livecodebench-short-trace-50.md) · [114-problem holdout](testing/results/livecodebench-short-trace-remaining.md)

## Earlier n=500 generator handoff

The generator base for this run was the pinned `Qwen/Qwen2.5-Coder-3B-Instruct` revision below, converted to 4-bit MLX. Four rank-16 LoRA adapters were trained on the same 500 Nemotron training problem IDs for 500 updates and an 8,192-token context. The [ordered 500-train/100-dev ID manifest](training/manifests/n500-problem-ids.json) lets collaborators recover the original problems from the pinned Nemotron revision without sharing their text or reasoning. It includes IDs, UUIDs, question hashes, and the SHA-256 values of the saved Scholar split files. The initial 100-problem dev split was not uniformly executable with the recovered stdin/stdout tests, so the source-test evaluation uses the first 50 disjoint held-out problems whose original solutions pass every supported case. The selection and scoring code is in `testing/scripts/select_n500_verified_candidates.py`, `testing/scripts/choose_verified_eval.py`, and `testing/scripts/score_n500_dev.py`. These published source tests are distinct from the official LiveCodeBench grader below.

| Generator condition | Training target | Checkpoint in Git |
| --- | --- | --- |
| `base` | No fine-tuning | Download and convert pinned public Qwen weights |
| `code` | Final Python code only | `adapters/qwen2.5-coder-3b/code/` |
| `full` | Original Nemotron reasoning, then final code | `adapters/qwen2.5-coder-3b/full/` |
| `generic` | Reasoning pruned by frozen LLMLingua-2, then final code | `adapters/qwen2.5-coder-3b/generic/` |
| `adapted` | Reasoning pruned by the programming-adapted LLMLingua-2, then final code | `adapters/qwen2.5-coder-3b/adapted/` |

The `generic` and `adapted` training sets each assign 125 problems to each requested reasoning retention of 40%, 60%, 80%, and 100%; the final code is always retained. The adapted compressor was fine-tuned for two epochs using keep/drop labels from the same Qwen2.5-Coder-3B-Instruct model as a provisional teacher. Its checkpoint is `adapters/compressors/adapted-compressor/` and its 677 MB weight file uses Git LFS (`git lfs pull` after cloning). The 4-bit Qwen base, raw Nemotron traces, training/development JSONL, source tests, and generation streams are not stored in Git. The training recipe is in `training/jobs/n500/` and `testing/jobs/n500/` and the original Scholar outputs are under `/scratch/scholar/bhowmik1/tokenskip-n500` for accounts with access.

To run any saved generator on a new JSONL dataset, start with [the Scholar generator guide](docs/n500-scholar-generator.md). It covers the input schema, model and adapter paths, runtime, prompts, decoding settings, and output fields. For source-test scoring, use `testing/scripts/score_n500_dev.py` with its `--dev`, `--tests`, `--verification`, `--generation`, `--image`, and `--out` arguments. The source-test harness accepts supported stdin/stdout suites; function-call and custom-checker problems require the LiveCodeBench workflow. The [pinned eight-problem LiveCodeBench integration slice](testing/configs/livecodebench-n500-pilot.json) can be exported with `testing/scripts/export_livecodebench_problems.py`; run `testing/scripts/audit_livecodebench_overlap.py` against the exact n=500 training JSONL before treating that slice as held out. Use `testing/scripts/score_livecodebench_docker.sh` for isolated official grading.

**Next work:** resolve repeated reasoning and cap hits before interpreting compressor comparisons; check complete-code rate alongside pass@1, generated tokens, and latency; freeze an overlap-audited benchmark; then run the planned trace-source comparison. The `codefirst` generation mode is an output-recovery experiment and does not measure the requested reasoning retention. [The earlier 61-train/14-dev pilot handoff](HANDOFF.md) and [the 200-record audit](testing/results/nemotron-200.md) are historical context.

## LiveCodeBench evaluator

The evaluator scores one saved Python response per question with the official LiveCodeBench code-generation grader. [The smoke manifest](testing/configs/livecodebench-smoke.json) pins three problems from the release-v6 increment, including stdin and function-call tasks. All three assertions passed on Scholar in CPU job `500111`. The final benchmark slice and training-overlap check are separate from this smoke test. [Scholar results](testing/results/livecodebench-scholar-smoke-results.json) · [Local results](testing/results/livecodebench-smoke-results.json)

### Stage the pinned smoke inputs

Run the following from the repository root. It stages the official grader and the selected dataset rows under the ignored `runs/` directory. Use the tokenizer from the Qwen pilot checkpoint.

```bash
stage="$PWD/runs/livecodebench-smoke"
mkdir -p "$stage/scripts" "$stage/configs" "$stage/upstream" "$stage/logs"
cp testing/scripts/{evaluate_livecodebench,smoke_livecodebench,pilot_completion}.py "$stage/scripts/"
cp training/scripts/nemotron_records.py "$stage/scripts/"
cp testing/scripts/scholar_livecodebench_smoke.sbatch requirements-livecodebench.txt "$stage/"
cp testing/configs/livecodebench-smoke.json "$stage/configs/"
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
PYTHONPATH=/path/to/pinned/LiveCodeBench python testing/scripts/evaluate_livecodebench.py \
  --manifest testing/configs/livecodebench-smoke.json --dataset /path/to/test6.jsonl \
  --generations /path/to/generations.jsonl --tokenizer /path/to/tokenizer.json \
  --output runs/livecodebench-summary.json
```

Use an isolated CPU environment for model-generated submissions. The grader runs the first complete Python block, or syntax-valid bare Python, against the released public and private tests. Clean completion requires an uncapped stop with syntax-valid final code. It is measured separately from execution correctness. The output includes both metrics, cap hits, token counts, and per-problem scores.

## Reproduce the 200-record Nemotron audit

Requires Python 3.10+ and Docker for the execution stage. Run from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-audit.txt
python training/scripts/sample_nemotron.py --seed 577 --out .audit/nemotron-200.jsonl
docker pull python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
python training/scripts/audit_nemotron.py --input .audit/nemotron-200.jsonl --out testing/results --execute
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

[Read the pilot results and difficulty breakdown](testing/results/nemotron-pilot.md).

Set up the environment and obtain `.audit/nemotron-200.jsonl` and the Docker image using the commands above. Then run:

```sh
TOKENIZERS_PARALLELISM=false python training/scripts/select_nemotron_pilot.py --seed 577
python training/scripts/build_nemotron_pilot.py --seed 577 --include-apps
```

The selector scans distributed windows and two windows at the Python shard boundary. The boundary windows deliberately increase short-trace yield. The selector renders the pinned Qwen chat template with the full problem, 100% retention instruction, reasoning tags, code fence, and final code. Only examples at or below 8,192 tokens advance.

The build requires training-only provenance references. It selects a statement-matched upstream suite and requires every supported case in that suite to pass. It uses the same execution isolation, timeout, and stdin/stdout rules as the audit. The build saves train and development JSONL, plus a per-candidate verification manifest, under `data/nemotron-pilot/`. Each training row includes `messages` for SFT and separate `question`, `reasoning`, and `code` fields for pruning. The difficulty labels are retained as published and grouped into broad descriptive bins for comparison.

## Run the frozen LLMLingua-2 training pilot on Apple Silicon

[Read the dev results for the completed pilot](testing/results/llmlingua2-qwen-pilot.md).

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
python training/scripts/prepare_pruning_pilot.py --legacy-tagged --compressor .audit/models/llmlingua2 \
  --out runs/llmlingua2-qwen-pilot/sft
python -m mlx_lm lora --config training/configs/llmlingua2-qwen-pilot.yaml
python testing/scripts/evaluate_pruning_pilot.py --legacy-tagged-prompt --retentions 60 \
  --out runs/llmlingua2-qwen-pilot/base
python testing/scripts/evaluate_pruning_pilot.py --legacy-tagged-prompt --retentions 60 100 \
  --adapter runs/llmlingua2-qwen-pilot/adapters --out runs/llmlingua2-qwen-pilot/tuned
```

The pruning script ranks whitespace-delimited spans using class-1 scores from the released compressor, averages scores across overlaps and BERT subtokens, then restores the selected spans in source order. Retention budgets use the Qwen tokenizer. Each source training problem contributes one target. The two models in the 60% evaluation share the same 4-bit base and prompt. Pass@1 counts one greedy program per development problem. A pass requires all supported cases from the same source suite used to verify that problem during data preparation.

## Run the matched full-reasoning control

[Read the matched dev comparison](testing/results/full-reasoning-qwen-pilot.md).

Use the same pilot dataset, 4-bit Qwen base, and Apple Silicon environment as above.

```sh
python training/scripts/prepare_full_reasoning_pilot.py --legacy-tagged
python -m mlx_lm lora --config training/configs/full-reasoning-qwen-pilot.yaml
python testing/scripts/evaluate_pruning_pilot.py --legacy-tagged-prompt --retentions 100 60 \
  --adapter runs/full-reasoning-qwen-pilot/adapters --out runs/full-reasoning-qwen-pilot/eval
```

The full-reasoning condition uses each original 100%-retention training chat once. Both fine-tunes start from the same base and use identical optimizer, adapter, context, seed, and update-count settings. Full-reasoning targets expose the model to more tokens. Both evaluations use the existing dev split, source test suites, and 2,048-new-token cap. The primary comparison uses the shared 100% prompt, with 60% as a prompt sensitivity check.

## Current pilot inference prompt

[Read the completion diagnostic](testing/results/repetition-diagnostic.md). New dev evaluations and Scholar prompt exports default to the same prompt: `Solve this programming problem in Python. Reasoning retention: N%. Briefly explain the algorithm, then give one final Python code block and stop.` The prompt omits `<reasoning>` tags. `N` can be 40, 60, 80, or 100; it is still explicit in the input. New full-reasoning and pruned-reasoning SFT exports use this same input prompt and an untagged reasoning-then-code target by default. Previously trained adapters remain unchanged; the code-only target remains code-only. Use `--legacy-tagged` with the two reasoning SFT preparation scripts to reproduce their older targets. Use `--legacy-tagged-prompt` with `evaluate_pruning_pilot.py` or `--legacy-tagged` with `export_pilot_prompts.py` to reproduce the earlier tagged runs. Save new evaluations to a fresh output directory rather than resuming an older prompt style.

For the historical 61/14 pilot, run `python testing/scripts/export_pilot_prompts.py --retentions 60 100 --out dev-prompts.json`, then pass that file to `generate_pilot_dev.py`. Its standard generation cap is 4,096; older 2,048-token comparisons require an explicit cap argument. The 14-problem completion diagnostic used the then-new tagless inference prompt with older tagged-trained adapters. The later n=500 adapters use tagless training targets and are described at the top of this README. Keep cap hits and complete-code rate in every comparison because reasoning targets can consume the output budget before final code appears.
