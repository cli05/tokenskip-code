# Qwen code-only and concise-prompt pilot

Run on the same 14 verified development problems with Qwen2.5-Coder-3B-Instruct, the same 4-bit weights, NVIDIA A30, greedy decoding, batch size eight, and a 4,096-token output cap. Code pass@1 scores one output per problem, using the first closed Python block or syntax-valid unfenced Python. Clean completion counts a natural stop with extractable final Python that parses. A test failure can still be a clean completion.

| Adapter | Prompt | Code pass@1 | Clean completion | Hit cap | Mean reasoning tokens | Mean output tokens | Median output tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Qwen | Code-only | 5/14 | 14/14 | 0/14 | 72.9 | 301.7 | 257.0 |
| Full reasoning | Code-only | 5/14 | 14/14 | 0/14 | 0.0 | 171.9 | 155.5 |
| Frozen LLMLingua-2 | Code-only | 4/14 | 14/14 | 0/14 | 0.0 | 150.5 | 126.0 |
| Code-only | Code-only | 3/14 | 14/14 | 0/14 | 0.0 | 147.8 | 130.5 |
| Base Qwen | Concise reasoning | 3/14 | 14/14 | 0/14 | 121.3 | 279.9 | 231.5 |
| Full reasoning | Concise reasoning | 1/14 | 1/14 | 13/14 | 3,748.6 | 3,817.8 | 4,096.0 |
| Frozen LLMLingua-2 | Concise reasoning | 3/14 | 5/14 | 9/14 | 2,373.7 | 2,701.4 | 4,096.0 |

The three-sentence instruction caused both reasoning adapters to produce frequent long, repetitive outputs. Each capped output repeated a 12-word span at least four times. The full-reasoning adapter's one test-passing concise answer came from a capped response. Its code-only prompt matched the base's pass count with 43% fewer output tokens on average. All three code-only adapter passes were on problems with a single supported test case. The small split and limited tests make accuracy deltas preliminary.

The code-only adapter saw the same 61 problems and final Python solutions as the other adapters. Training used 61 optimizer updates, rank-16 LoRA on the Q and V projections in the last 16 layers, AdamW at 0.0001 with weight decay 0.01, batch size one, and prompt masking. The median code-only target length was 162 tokens before trainer padding. The code-only adapter was evaluated with its matching code-only prompt.

The prompts request either only a final Python block or at most three sentences on the algorithm and its time complexity inside `<reasoning>` tags followed by one Python block. The exact wording is in the [code-only formatter](../../training/scripts/prepare_code_only_pilot.py) and [concise prompt exporter](../scripts/export_pilot_prompts.py). Reasoning token counts include the observed prose in capped outputs. Base Qwen sometimes emitted prose under the code-only prompt.

[Per-problem scores, exact concise prompt, and paired outcomes](qwen-prompt-pilot-results.json) · [Scholar reproduction](../../HANDOFF.md#reproduce-the-pilot)
