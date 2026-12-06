# Qwen development pilot at a 4,096-token output cap

We reran the saved full-reasoning and LLMLingua-2 adapters on the original 14 development problems at the 100% and 60% retention prompts. Scholar job `499668` used an NVIDIA A30 with MLX CUDA. The earlier 2,048-token runs used Apple Metal. Checkpoint and development-data hashes match. Both runs used the same greedy decoding settings, an 8,192-token context ceiling, and the same output parser and pinned source tests.

| Adapter | Requested retention | Output cap | Pass@1 | Mean reasoning tokens | Median reasoning tokens | Hit cap | Programs scored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full reasoning | 100% | 2,048 | 0/14 (0.0%) | 1,757.2 | 2,044.0 | 13/14 | 1/14 |
| Full reasoning | 100% | 4,096 | 0/14 (0.0%) | 3,246.4 | 4,092.0 | 13/14 | 1/14 |
| LLMLingua-2 | 100% | 2,048 | 0/14 (0.0%) | 1,804.3 | 2,044.0 | 12/14 | 2/14 |
| LLMLingua-2 | 100% | 4,096 | 0/14 (0.0%) | 3,559.7 | 4,092.0 | 12/14 | 2/14 |
| Full reasoning | 60% | 2,048 | 0/14 (0.0%) | 1,490.6 | 2,044.0 | 13/14 | 1/14 |
| Full reasoning | 60% | 4,096 | 0/14 (0.0%) | 3,514.1 | 4,092.0 | 13/14 | 1/14 |
| LLMLingua-2 | 60% | 2,048 | 0/14 (0.0%) | 1,920.4 | 2,044.0 | 13/14 | 0/14 |
| LLMLingua-2 | 60% | 4,096 | 0/14 (0.0%) | 3,822.1 | 4,092.0 | 13/14 | 0/14 |

A pass requires an uncapped, extractable Python program that passes all supported source tests. Programs scored are uncapped, syntax-valid outputs sent to the test runner. Reasoning lengths include all responses, and capped responses only show the observed portion.

## What the extra tokens produced on Scholar

We also scored each Scholar generation at its first 2,048 tokens to control for the GPU backend. Those scores come from slicing the saved greedy token streams. The longer generation can therefore be inspected directly beyond token 2,048.

| Adapter | Prompt | Scholar prefix pass@1 | Mean prefix reasoning tokens | Prefix hit cap | Prefix programs scored |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full reasoning | 100% | 0/14 | 1,647.5 | 13/14 | 1/14 |
| LLMLingua-2 | 100% | 0/14 | 1,804.3 | 12/14 | 2/14 |
| Full reasoning | 60% | 0/14 | 1,758.4 | 13/14 | 1/14 |
| LLMLingua-2 | 60% | 0/14 | 1,920.4 | 13/14 | 0/14 |

| Adapter | Prompt | Capped at 2,048 | Also capped at 4,096 | Previously capped, now scored | Previously capped, now passed | Both capped, exact text prefix | Both capped, repeated added text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full reasoning | 100% | 13 | 13 | 0 | 0 | 13 | 12 |
| LLMLingua-2 | 100% | 12 | 12 | 0 | 0 | 12 | 11 |
| Full reasoning | 60% | 13 | 13 | 0 | 0 | 13 | 13 |
| LLMLingua-2 | 60% | 13 | 13 | 0 | 0 | 13 | 10 |

Repeated added text means an exact 12-word span appears at least four times in the text beyond the original completion. We only count this when the decoded 4,096-token response begins with the exact original decoded text. Counts are per adapter/problem/prompt, so the same dev problem can appear in multiple rows.

| Adapter | Prompt | Capped outputs with extractable syntax-valid Python at 4,096 | Capped outputs with repeated reasoning at 4,096 |
| --- | ---: | ---: | ---: |
| Full reasoning | 100% | 2 | 10 |
| LLMLingua-2 | 100% | 0 | 11 |
| Full reasoning | 60% | 2 | 12 |
| LLMLingua-2 | 60% | 0 | 10 |

Extractable code in a capped response is a parsing diagnostic. It counts as a truncation in pass@1. The repetition count is based on the same 12-word heuristic applied within the parsed reasoning.

[Per-problem metrics and paired outcomes](qwen-cap-4096-results.json)

[Per-problem comparison using Scholar prefixes](qwen-cap-4096-scholar-prefix-results.json)
