# Qwen pilot repetition diagnostic

This is a prompt-selection diagnostic on the existing 14-problem Nemotron development split, not a final benchmark result. It measures whether generation stops naturally with syntax-valid Python. The responses were not run against source tests or LiveCodeBench, so these counts are not pass@1.

| Adapter and generation prompt | Cap | Natural stops | Clean completions | Repeated reasoning | Mean output tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen LLMLingua-2 60% target, original tagged prompt | 4,096 | 0/14 | 0/14 | 13/14 | 4,096 |
| Frozen LLMLingua-2 60% target, no tags and ratio 60% | 2,048 | 12/14 | 11/14 | 2/14 | 735 |
| Full reasoning target, no tags and ratio 100% | 2,048 | 13/14 | 13/14 | 1/14 | 595 |

A clean completion means natural stop plus syntax-valid final Python code. Repetition means a 12-word span appears at least four times. On the 60% adapter, a further matched-prompt control at cap 2,048 added a request for `<reasoning>` tags to the no-tags instruction. It yielded 5/14 natural stops and 9/14 repeated responses. This supports removing the tag request as a practical way to reduce loops; the diagnostic does not isolate every difference between the older tagged and newer prompts.

The default pilot inference prompt now asks for a brief algorithm explanation, then one Python code block, and includes the requested retention percentage. The training data and model weights still use the original format, and no generator has been retrained for this prompt. Prompting with a percentage does not establish that the output has that retention ratio; output length and correctness need separate measurement. In particular, the 60% adapter was trained on 60% reasoning targets, whereas the full-reasoning adapter was trained on 100% targets. The 40% and 80% prompt settings are supported in code but were not measured in this diagnostic.

The development examples are small and source-specific. A final benchmark evaluation should report pass@1, latency, output tokens, natural stop and cap-hit rates, and achieved reasoning length for each condition. Historical tagged results remain reproducible through the explicit legacy prompt flags.
