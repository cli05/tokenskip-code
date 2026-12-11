# Qwen3.5-9B n=500 generator adapters

These 4-bit QLoRA adapters were trained from the public `Qwen/Qwen3.5-9B` base on the same 500 programming problems. `code`, `full`, and `generic` are the code-only, full-reasoning, and released-LLMLingua-2 reasoning conditions. `adapted-qwen35` uses reasoning compressed by the [Qwen3.5-labeled programming-adapted LLMLingua-2 checkpoint](../n500/adapted-compressor-qwen35/). The base condition needs no adapter. See the [five-condition results](../../reports/qwen35-eval50/README.md).

The [matched-budget comparison](../../reports/qwen35-matched-budget/) adds `code-grounded`, trained on explanations written from reference code, and `pruned-matched`, trained on adapted LLMLingua-2 traces with identical per-problem reasoning lengths.

Fetch the checkpoint files with `git lfs pull --include="models/qwen35-n500/*/adapter_model.safetensors" --exclude=""` and verify them from the repository root with `shasum -a 256 -c models/qwen35-n500/SHA256SUMS`. Load the public Qwen3.5-9B base model in 4-bit NF4 with bfloat16 compute, then load one of these directories with `PeftModel.from_pretrained(base, adapter_directory, is_trainable=False)`. The project generation code and Scholar job files show the exact settings. The adapter config records the base model path from Scholar, so supply your own local path when loading the public base model.
