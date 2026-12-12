# Frozen LLMLingua-2 and Qwen training pilot

The fine-tuned Qwen solved **0 of 14** development problems at both requested retention levels. With the same 60% prompt, untuned Qwen solved **2 of 14**.

| Model | Requested retention | Dev pass@1 | Mean reasoning tokens | Median reasoning tokens | Mean output tokens | Hit output cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Untuned Qwen | 60% | 14.3% (2/14) | 241 | 242 | 570 | 0/14 |
| Qwen + LoRA trained on LLMLingua-2 targets | 60% | 0.0% (0/14) | 1,920 | 2,044 | 1,925 | 13/14 |
| Qwen + LoRA trained on LLMLingua-2 targets | 100% | 0.0% (0/14) | 1,804 | 2,044 | 1,824 | 12/14 |

At 60%, none of the tuned model's responses yielded extractable final code. At 100%, it produced two final programs. One mismatched the expected output and the other had a runtime error. Many capped traces repeated earlier reasoning. Seven of the 14 tuned outputs were identical across the two retention prompts. The cap censors the reasoning lengths of incomplete responses.

## Method

- Data came from the verified 8,192-token Nemotron pilot. All 61 training problems were used once, and all 14 development problems received one greedy completion per condition. Two dev examples supplied logged validation loss during training. The run evaluated the fixed final adapter after step 61.
- The unchanged multilingual BERT LLMLingua-2 scored reasoning tokens in overlapping windows of up to 510 BERT subtokens plus special tokens. The run averaged overlapping scores and then averaged by whitespace-delimited span. It selected high-scoring spans in source order and counted the result with the Qwen tokenizer. There were 15 examples each at requested retention of 40%, 60%, and 80%, and 16 unpruned examples at 100%. Across all 61 examples, reasoning targets fell from 194,906 to 133,132 tokens. All final code snippets were preserved.
- The Qwen2.5-Coder-3B-Instruct checkpoint was converted locally to 4-bit MLX weights with group size 64. The same quantized base was used in all three conditions. The run used rank-16 LoRA on the Q and V projections in the last 16 layers, AdamW at 0.0001, batch size 1, and assistant-only loss. The final training log recorded 145,120 supervised tokens and peak MLX memory of 8.006 GB.
- Each evaluation used the same held-out prompts, common cap of 2,048 new tokens, and 8,192-token context ceiling. Pass@1 requires a complete, extractable program that passes every supported case in the pinned source suite. The 14 suites account for 332 eligible cases. Six problems have one supported case each. Reasoning means and medians cover every response, including failures. The evaluator measures text within reasoning tags when a closing tag exists, prose before the code fence otherwise, or the entire unfinished reasoning segment when final code is missing.

The pilot establishes a decoding failure on this small dev split with the specified training and generation settings. A matched full-reasoning fine-tune would help establish whether pruning contributes to the failure.

[Run config](../../training/configs/llmlingua2-qwen-pilot.yaml) | [Machine-readable results](llmlingua2-qwen-pilot-results.json) | [Reproduction commands](../../README.md)
