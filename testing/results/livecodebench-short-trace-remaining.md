# Short-trace adapters on the remaining LiveCodeBench problems

The confirmation set uses all 114 unused problems from the same pinned release-v6 increment, after excluding the 61 distinct IDs used by the smoke test, eight-problem integration pilot, and 50-problem comparison. It contains 18 easy, 32 medium, and 64 hard problems, with 81 stdin and 33 function-call tasks. The released test suites contain 4,500 cases. The set preserves the remaining shard's difficulty mix, which is harder than the 50-problem pilot. [Pinned manifest](../configs/livecodebench-short-trace-remaining.json)

## Training overlap

The training-data audit verified the original full and frozen SFT file hashes and checked the 114 candidates against the entire 61-problem source pool, which includes the 35 generator training and nine validation examples. The adapted and matched frozen targets share those questions and final code. The audit checked IDs, normalized statements, AtCoder URLs when present, and five-word Jaccard similarity at a 0.35 near-duplicate threshold. It flagged zero candidates. The highest similarity was 0.0468. Exact normalized statements were also distinct from those of the previously used benchmark problems. The adapted compressor's own source-label manifest was unavailable, as was the base model's pretraining corpus. [Overlap audit](livecodebench-short-trace-remaining-overlap.json)

## Evaluation settings

The base Qwen2.5-Coder-3B-Instruct model and both previously matched A40-trained compressor adapters generated one greedy solution per problem on Scholar A40 GPUs. All three conditions used the same short 60% prompt, batch size eight, and 4,096-token generation cap. Every question left room for the full cap. The saved checkpoints and the prompt were fixed before this confirmation run. The forced-transition intervention was disabled.

The pinned LiveCodeBench grader ran in a network-disabled Docker container with its six-second per-test timeout. Code pass@1 scores the first extractable program against the released tests, including any extractable program from a capped response. A clean completion requires a natural stop with syntax-valid final Python. The reasoning-token mean and median include all outputs, including capped and wrong answers.

Python rejected a frozen-adapter response with a parser stack overflow. The scorer handled it as invalid Python. Two submissions exhausted the container's 2 GiB memory budget, base `3783` and frozen `abc400_e`. Each memory kill was reproduced in a separate container and confirmed using the cgroup's OOM counter. Both count as failed submissions in the original 114-problem denominator. The results JSON records the exact token hashes of the two confirmed failures.

## Scholar A40 results by difficulty

| Difficulty | Model | Code pass@1 | Clean completions | Cap hits | Reasoning tokens, mean / median |
| --- | --- | ---: | ---: | ---: | ---: |
| Easy | Base Qwen | 9/18 (50.0%) | 17/18 | 0 | 178.8 / 166.0 |
| Easy | Frozen | 9/18 (50.0%) | 18/18 | 0 | 66.7 / 64.0 |
| Easy | Adapted | 10/18 (55.6%) | 17/18 | 1 | 76.8 / 72.0 |
| Medium | Base Qwen | 1/32 (3.1%) | 32/32 | 0 | 218.5 / 224.5 |
| Medium | Frozen | 2/32 (6.3%) | 28/32 | 3 | 454.6 / 79.5 |
| Medium | Adapted | 2/32 (6.3%) | 29/32 | 0 | 94.9 / 96.5 |
| Hard | Base Qwen | 1/64 (1.6%) | 62/64 | 1 | 257.1 / 248.0 |
| Hard | Frozen | 0/64 (0.0%) | 54/64 | 8 | 596.4 / 95.0 |
| Hard | Adapted | 0/64 (0.0%) | 61/64 | 2 | 105.0 / 98.5 |
| Overall | Base Qwen | 11/114 (9.6%) | 111/114 | 1 | 233.9 / 227.5 |
| Overall | Frozen | 11/114 (9.6%) | 100/114 | 11 | 473.0 / 85.5 |
| Overall | Adapted | 12/114 (10.5%) | 107/114 | 3 | 97.7 / 95.5 |

The adapted adapter used 79% fewer mean reasoning tokens than the frozen control and reduced cap hits from 11 to three. Most of that reduction came from medium and hard tasks, which accounted for all 11 frozen cap hits. Its median was slightly longer than the frozen control's median. Adapted pass@1 was one problem higher than each comparator. The paired 95% bootstrap interval against either comparator was −2.6 to +4.4 percentage points. Neither adapter solved a hard problem. [Per-problem results and paired intervals](livecodebench-short-trace-remaining-results.json)

## Reproduction

Use the same inputs as the [50-problem run](livecodebench-short-trace-50.md), with `--remaining-after testing/configs/livecodebench-short-trace-50.json` when running `testing/scripts/pin_short_trace_livecodebench.py`. Write the new manifest, selected rows, and overlap report to distinct paths. Export the questions with `testing/scripts/export_livecodebench_problems.py`. Generate on Scholar with `training/jobs/scholar_generate_qwen.sbatch`, passing `short-ratio60` and `4096` for all three checkpoints, with no reasoning-budget argument. Score using `testing/scripts/score_livecodebench_docker.sh` and the same pinned LiveCodeBench grader and Qwen tokenizer as the 50-problem experiment. The Scholar run is in `~/CS577/tokenskip-lcb-remaining.7p6B54`.
