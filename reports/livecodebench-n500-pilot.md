# LiveCodeBench n=500 integration pilot

The Scholar generator and official LiveCodeBench grader ran end to end. Base Qwen passed 2 of 3 on the original smoke slice and stopped cleanly on all three. The function-call response was graded and failed its tests. [Integration smoke result](livecodebench-generator-smoke-results.json)

The comparison uses eight separate problems pinned by ID and dataset-row hash. The March 2025 slice has two problems per platform and difficulty bucket across AtCoder and LeetCode and easy and medium. It includes four stdin and four function-call problems. The overlap audit is pending the original n=500 training JSONL and its recorded SHA-256. These are exploratory integration results. [Pinned comparison slice](../configs/livecodebench-n500-pilot.json)

| Checkpoint | Prompt | Code pass@1 | Clean completions | Hit cap | Mean reasoning tokens | Mean output tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Base Qwen | Code only | 3/8 | 8/8 | 0/8 | 0.0 | 113.5 |
| Code-only adapter | Code only | 3/8 | 8/8 | 0/8 | 0.0 | 144.8 |
| Base Qwen | Tagless 60% | 3/8 | 8/8 | 0/8 | 168.6 | 459.0 |
| Full-reasoning adapter | Tagless 60% | 0/8 | 0/8 | 8/8 | 3,203.4 | 4,096.0 |
| Frozen LLMLingua-2 adapter | Tagless 60% | 0/8 | 0/8 | 8/8 | 4,095.9 | 4,096.0 |
| Adapted LLMLingua-2 adapter | Tagless 60% | 0/8 | 0/8 | 8/8 | 4,096.0 | 4,096.0 |

All 24 capped adapter outputs repeated a 12-word span at least four times. The grader extracted one syntax-valid first program from the full-reasoning adapter and zero from either compressor adapter. The one program failed its tests. Both code-only conditions solved the same three problems. With the tagless 60% prompt, both compressor adapters exhausted the budget before delivering a usable program. This run measures that failure under the current training and decoding setup. It leaves the relative accuracy of the two compressors when their generators finish unresolved.

Each condition used the same 4-bit Qwen base, one greedy response per question, batch size eight, and a 4,096-token cap. The two compressor conditions ran on the same A40 node. The official LiveCodeBench grader ran in a network-disabled Docker container. Code pass@1 scores the first complete program independently of the finish reason. Clean completion requires a natural stop and syntax-valid final code. The results record the exact job IDs, hashes, test types, and per-problem outcomes. [Machine-readable comparison](livecodebench-n500-pilot-results.json)
