# CS 577 TokenSkip project handoff

Caleb Li and Advait Bhowmik · December 5, 2026 · Built with Qwen

**Research question.** Does adapting LLMLingua-2 to programming reasoning improve the trade-off between executable correctness and generated tokens? The secondary experiment compares dataset-provided and Qwen-generated reasoning as sources for **compressor training**. In that experiment, both compressors prune the same fixed generator-training corpus. See the [project proposal](https://www.overleaf.com/project/6ad64a06794aad91af05095d).

## What we have done

| Milestone | Result |
| --- | --- |
| Nemotron audit | 200 Python records, 152 scored with supported source tests, and 93 passed the sampled cases. Only three passed and fit within 8,192 tokens before chat formatting. [Audit](testing/results/nemotron-200.md) |
| Verified short-trace dataset | 75 distinct problems with passing source solutions. The split has 61 train and 14 dev problems. Short-trace selection favors easier problems, and the dev split has no hard or 1600+ rated problems. [Dataset report](testing/results/nemotron-pilot.md) · [Split manifest](testing/results/nemotron-pilot-split.json) |
| Matched Qwen pilots | Trained rank-16 LoRA adapters from the same 4-bit Qwen2.5-Coder-3B-Instruct base on full and frozen-LLMLingua-2-pruned reasoning. Both used the same 61 problems, final solutions, and optimizer settings. At the matched 60% reasoning prompt and 2,048-token cap, both passed 0/14, and the base passed 2/14. [Matched pilot](testing/results/full-reasoning-qwen-pilot.md) |
| Longer-budget diagnostic | Reran the two saved adapters at 60% and 100% on Scholar. At 4,096 tokens, all four conditions still passed 0/14 under the original capped-response rule. Of 51 capped responses, 46 repeated a 12-word span at least four times after token 2,048. [Cap comparison](testing/results/qwen-cap-4096.md) |
| Code-only training and prompt controls | Trained a third adapter on the same 61 final Python solutions without reasoning targets. Evaluated all four conditions with a code-only prompt, and then tested a concise-reasoning prompt with base and both reasoning adapters. [Prompt comparison](testing/results/qwen-prompt-pilot.md) |

The latest Scholar comparison uses code pass@1 for the first complete program and clean completion for an uncapped stop with syntax-valid final Python. The earlier cap experiment counted capped outputs as failures. These metrics answer different questions, so use the prompt comparison when comparing the latest runs.

| Model | Code-only prompt pass / clean | Code-only mean output tokens | Concise prompt pass / clean | Concise mean output tokens |
| --- | ---: | ---: | ---: | ---: |
| Base Qwen | 5/14 · 14/14 | 302 | 3/14 · 14/14 | 280 |
| Full-reasoning adapter | 5/14 · 14/14 | 172 | 1/14 · 1/14 | 3,818 |
| Frozen LLMLingua-2 adapter | 4/14 · 14/14 | 151 | 3/14 · 5/14 | 2,701 |
| Code-only adapter | 3/14 · 14/14 | 148 | — | — |

**What changes for the project.** Keep a code-only prompt and explicit completion metrics in the benchmark protocol. Both reasoning adapters completed every response with the code-only prompt, and a three-sentence reasoning instruction brought back truncation and repetition. The full-reasoning adapter matched the base's pass count under code-only prompting with 43% fewer generated tokens on average. The sample has 14 problems, six with only one source test, so accuracy differences are preliminary. The programming-adapted compressor has yet to be trained.

## Reproduce the pilot

### Prepare data and weights on a workstation

1. Rebuild the verified split using the [README data instructions](README.md#reproduce-the-8192-token-pilot) and seed 577. The [split manifest](testing/results/nemotron-pilot-split.json) records IDs, pinned test references, and SHA-256 values for `train.jsonl` and `dev.jsonl`. Keep the resulting `.audit` test cache to score the same suites. Use Docker with the pinned image from the README for testcase execution.
2. Download and quantize Qwen using the [pinned checkpoint and conversion commands](README.md#run-the-frozen-llmlingua-2-training-pilot-on-apple-silicon). The recorded `model.safetensors` SHA-256 is `b3ed65ffabe70cedc7bf0fe73633f485a00efb4439bde4bf1795d67b8e1621f4`. Use MLX 0.32.5, MLX-LM 0.31.3, 4-bit affine quantization, and group size 64. Prefer a copy of the verified checkpoint for a byte-identical rerun. Record the hash if you rebuild it because a conversion can serialize weights differently across environments.
3. Download the [pilot adapter bundle](https://github.com/cli05/tokenskip-code/releases/tag/cs577-pilot-adapters-v1) from the private repo. Extract it and run `sha256sum -c SHA256SUMS` from its root. macOS can use `shasum -a 256 -c SHA256SUMS`. The bundle has the final weights and configuration for each of the three LoRA adapters. The original training runs for the two reasoning adapters are reproducible with the [README](README.md#run-the-matched-full-reasoning-control).

With the training-pilot Python environment active and the extracted bundle at `../tokenskip-pilot-adapters-v1`, build two fresh staging folders from the repository root:

```bash
mkdir -p runs
stage=$(mktemp -d "$PWD/runs/scholar-handoff.XXXXXX")
cap="$stage/tokenskip-qwen-cap4096"
code="$stage/tokenskip-code-only-pilot"
bundle=../tokenskip-pilot-adapters-v1
mkdir -p "$cap/logs" "$code/logs" "$code/adapters"
cp -R .audit/models/qwen-mlx-4bit "$cap/model"
cp -R "$bundle/adapters" "$cap/"
cp -R "$bundle/adapters/code-only" "$code/adapters/"
cp testing/scripts/generate_pilot_dev.py testing/scripts/pilot_decode.py "$cap/"
cp testing/scripts/generate_pilot_dev.py testing/scripts/pilot_decode.py "$code/"
cp training/scripts/scholar_cap4096.sbatch "$cap/"
cp training/scripts/scholar_requirements.txt "$cap/requirements.txt"
cp training/scripts/scholar_code_only_pilot.sbatch "$code/"
cp training/configs/code-only-qwen-pilot.yaml "$code/code-only.yaml"
python testing/scripts/export_pilot_prompts.py --legacy-tagged --out "$cap/dev-prompts.json"
python training/scripts/prepare_code_only_pilot.py --out "$code/sft"
python testing/scripts/export_pilot_prompts.py --concise --out "$code/concise-prompts.json"
```

### Submit jobs on Scholar

Transfer the two staging directories as siblings under your own `~/CS577` on Scholar. Use full A30 GPUs for the closest match to the recorded CUDA runs. The `gpu` partition supports A30 and A40 requests, and the scripts use the `scholar` allocation. Generation and training run in Slurm. Source-test scoring runs in the existing local Docker harness. [Scholar GPU documentation](https://docs.rcac.purdue.edu/userguides/scholar/run_jobs/gpu/)

```bash
cd ~/CS577/tokenskip-qwen-cap4096
slist
sinfo -p gpu -o '%G %N'
cap_job=$(sbatch --parsable --gres=gpu:nvidia_a30:1 --time=02:00:00 scholar_cap4096.sbatch)
squeue -j "$cap_job"
```

The first job creates the Apptainer image and pinned CUDA MLX environment in your Scholar scratch directory. It runs an eight-token probe before the four retention batches. The extended time request leaves headroom over the recorded 74-minute run. If the job stops after writing its probe, pass its job ID as the script argument to resume only missing batches. The outputs are under `results/<job-id>/` and the logs are under `logs/`.

After the runtime is set up, run the code-only and concise prompt comparisons. The commands below use the released adapter. To reproduce code-only training, run the optional `train` submission first, after saving the released weights to another path, and wait for it to complete before evaluating it.

```bash
cd ~/CS577/tokenskip-code-only-pilot
# Optional training replication using the same 61 rows and 61 updates
# sbatch --gres=gpu:nvidia_a30:1 scholar_code_only_pilot.sbatch train
sbatch --array=0-2%2 --gres=gpu:nvidia_a30:1 scholar_code_only_pilot.sbatch eval
sbatch --gres=gpu:nvidia_a30:1 scholar_code_only_pilot.sbatch eval code-only
sbatch --array=0-2%2 --gres=gpu:nvidia_a30:1 scholar_code_only_pilot.sbatch concise
```

Copy `results/` and `results-concise/` from the second Scholar folder into a workstation directory, for example `runs/scholar-pulled/`. Score all conditions using the original dev split and source tests:

```bash
python testing/scripts/score_code_only_pilot.py --generations runs/scholar-pulled/results \
  --out runs/code-only-qwen-pilot/eval
python testing/scripts/score_code_only_pilot.py --generations runs/scholar-pulled/results-concise \
  --conditions base full-reasoning llmlingua2 --out runs/concise-qwen-pilot/eval
python testing/scripts/compare_pilot_prompts.py --code-only runs/code-only-qwen-pilot/eval \
  --concise runs/concise-qwen-pilot/eval --out runs/concise-qwen-pilot/comparison.json
```

For the older cap diagnostic, copy the first Scholar folder's `results/<job-id>/` to `runs/scholar-pulled/cap4096/` and score the full streams and their 2,048-token prefixes:

```bash
for adapter in full-reasoning-qwen-pilot llmlingua2-qwen-pilot; do
  raw="runs/scholar-pulled/cap4096/$adapter"
  prefix="runs/scholar-pulled/prefix-tokens/$adapter"
  python testing/scripts/evaluate_pruning_pilot.py --generations "$raw" \
    --adapter "runs/$adapter/adapters" --retentions 100 60 --max-new-tokens 4096 \
    --out "runs/qwen-cap-4096/$adapter"
  python testing/scripts/prefix_pilot_generations.py --from-generations "$raw" --cap 2048 --out "$prefix"
  python testing/scripts/evaluate_pruning_pilot.py --generations "$prefix" \
    --adapter "runs/$adapter/adapters" --retentions 100 60 --max-new-tokens 2048 \
    --out "runs/scholar-pulled/prefix-evals/$adapter"
done
python testing/scripts/compare_pilot_caps.py --prefix-evals runs/scholar-pulled/prefix-evals \
  --output runs/scholar-pulled/cap-comparison.json
```

Historical Scholar jobs were `499668` for the long-cap diagnostic, `499807` for code-only training, `499808` and `499809` for code-only evaluation, and `499818` for concise evaluation. Raw token streams and logs stay in the respective Scholar run folders. The results in `testing/results/` carry the per-problem scores and settings needed to interpret them.

## Remaining plan

1. **Freeze the evaluation and enlarge the verified corpus.** Pin a dated LiveCodeBench code-generation slice as the primary test. Pin EvalPlus HumanEval+ and MBPP+ for transfer. Group by problem and audit exact and near-duplicate overlap across training, development, and benchmarks. Record splits, provenance, difficulty, test-suite coverage, and the shift caused by the length filter. The proposal targets about 2,000 verified training and 200 dev problems. Report the attainable counts and fix them before comparing training variants.
2. **Pilot teacher keep/drop annotation.** Choose and pin the labeling teacher. Give it the problem and indexed reasoning spans, ask it to select original indices at approximately 60% retention, and convert selections to binary labels. Validate range, ordering, and achieved budget. Manually review up to 50 labeled examples for lost negation, bounds, variable dependencies, and algorithmic steps. Keep teacher prompts, settings, annotation yield, and costs. Raw Nemotron reasoning supplies the inputs for this stage. The keep/drop labels are new work.
3. **Train and check the programming compressor.** Start from the released multilingual BERT LLMLingua-2 checkpoint. Fine-tune the token-classification head and encoder on the training labels, with a separate problem-disjoint diagnostic split. Compare keep-label precision, recall, and F1 to the frozen compressor. Use the same lexical spans, Qwen token budget, and reasoning-only inputs for both compressor variants. Record achieved retention and preserve the final code in every generator target.
4. **Run the main generator comparison.** Train matched Qwen runs on full reasoning, frozen-compressor-pruned reasoning, adapted-compressor-pruned reasoning, and code-only solutions. Include untuned Qwen, the code-only prompt, and a concise-prompt control. Hold initialization, problem set, final code, optimizer settings, and example exposure fixed. Train the pruned conditions over 40%, 60%, 80%, and 100% retention. Record supervised token counts and runtime. Use dev results for checkpoint selection. Evaluate each frozen condition on the benchmarks without using their hidden tests during development.
5. **Measure correctness and cost.** Report code pass@1, clean completion, cap hits, reasoning and total output tokens, and warmed-up batch-one latency on fixed hardware. Pair comparisons by problem and include difficulty and source-test coverage where available. Use paired bootstrap intervals for key deltas and replicate training seeds where feasible. Compare accuracy at comparable output lengths and analyze discordant problems for missing constraints, algorithmic steps, invalid code, or repetition.
6. **Run the secondary trace-source experiment after the main comparison.** Generate reasoning and code with unmodified Qwen on training problems and verify the proposed code with training tests. Match tasks for which both dataset and Qwen traces are available. Label both sources with the same teacher, retention target, and comparable annotation budgets. Train the two compressor copies independently and have both prune the same fixed dataset-derived corpus for generator training. Measure downstream correctness and tokens, and report the trace-generation yield and difficulty shift caused by matching. Prioritize the primary comparison if time is limited.

Suggested ownership for the next work block is for **Advait** to set up the pinned benchmarks and overlap audit, while **Caleb** prepares the annotation pilot and Scholar training. Review split eligibility and the teacher's examples together before spending compute on the main sweep.
