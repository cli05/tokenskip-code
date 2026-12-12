# Matched full-reasoning Qwen pilot

Both adapters started from the same 4-bit Qwen2.5-Coder-3B-Instruct weights, trained on the same 61 questions and final Python solutions, and were evaluated on the same 14 development problems. The full-reasoning model saw the original traces with a 100% retention instruction. The LLMLingua-2 model saw the previously prepared mix of 40%, 60%, 80%, and 100% retention targets.

| Training condition | Requested retention | Dev pass@1 | Mean reasoning tokens | Median reasoning tokens | Truncated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full-reasoning fine-tune | 100% | 0/14 (0.0%) | 1,757.2 | 2,044.0 | 13/14 |
| LLMLingua-2 fine-tune | 100% | 0/14 (0.0%) | 1,804.3 | 2,044.0 | 12/14 |
| Full-reasoning fine-tune | 60% | 0/14 (0.0%) | 1,490.6 | 2,044.0 | 13/14 |
| LLMLingua-2 fine-tune | 60% | 0/14 (0.0%) | 1,920.4 | 2,044.0 | 13/14 |
| Untuned Qwen | 60% | 2/14 (14.3%) | 240.8 | 242.0 | 0/14 |

The 100% rows provide the primary shared-prompt comparison. The 60% rows check sensitivity to the same shorter-reasoning prompt. The full-reasoning adapter was trained only with 100% prompts.

Both fine-tunes reached the 2,048-token cap on the same 12 questions at 100%. The full-reasoning model also truncated on a thirteenth question. Its lower mean reasoning count at 60% came with the same 13 capped responses and the same mean total output length of 1,915 tokens as its own 100% condition. The runs establish that the completion failure can occur with either training condition in this pilot.

## Paired outcomes

| Requested retention | Both solved | Full only solved | LLMLingua-2 only solved | Both truncated | Full only truncated | LLMLingua-2 only truncated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100% | 0 | 0 | 0 | 12 | 1 | 0 |
| 60% | 0 | 0 | 0 | 12 | 1 | 1 |

## Run controls

- The full-reasoning run finished all 61 updates. It processed 206,874 supervised tokens versus 145,120 in the pruning run. The two runs used identical training configurations except for the dataset and adapter paths. The trainer sorts examples by length before shuffling batches, so the matched example set and seed can still produce different update orders.
- Inference used greedy decoding, an 8,192-token context ceiling, and a shared cap of 2,048 new tokens. Truncated outputs counted as failures. The same source test suites and output parser were used in both runs.
- Reasoning lengths include failed and truncated outputs. Truncated traces show only the portion produced before the cap. Six of 14 problems have a single supported test case.

[Run configuration](../../training/configs/full-reasoning-qwen-pilot.yaml) · [Per-problem metrics](full-reasoning-qwen-pilot-results.json)
