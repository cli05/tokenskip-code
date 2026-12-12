# Qwen3.5-labeled compressor handoff

The new programming-adapted LLMLingua-2 checkpoint was used to train and evaluate a Qwen3.5-9B generator on the fixed n=500 split. The completed five-condition comparison is in [the evaluation report](../testing/results/qwen35-eval50/README.md). The older programming-adapted checkpoint, trained with Qwen2.5-Coder-3B labels, remains available as a separate control. [New compressor](../adapters/compressors/adapted-compressor-qwen35/) · [Earlier compressor](../adapters/compressors/adapted-compressor/)

## Results so far

- On the 40-trace labeler pilot, both teachers had the same keep count in each group and differed on 198 of 3,887 blocks. In the 174-block blind review set, 43 of 87 Qwen3.5-only selections and 20 of 87 Qwen2.5-only selections contained important reasoning according to a single reviewer. [Pilot results and rubric](../adapters/validation/qwen35-labeling-pilot-results.json)
- The new compressor starts from the released multilingual BERT LLMLingua-2 checkpoint and trains for two epochs. Qwen3.5-9B labeled 3,574 groups across 500 training and 100 validation traces with constrained greedy decoding and thinking disabled. The two reconstructed split checksums match the original archives. Selection verified Python syntax and source provenance. [Original split manifest](../training/manifests/n500-problem-ids.json) · [Training summary](../adapters/compressors/adapted-compressor-qwen35/training-summary.json)
- On the held-out Qwen3.5 labels, the released and retrained classifiers scored 0.642 and 0.779 keep F1, 0.357 and 0.290 drop F1, and 50.1% and 57.1% balanced accuracy. These metrics describe label agreement. The downstream generator passed 27/50 source-tested problems versus 32/50 for the released-compressor generator under the same 100% retention evaluation prompt. [Training summary](../adapters/compressors/adapted-compressor-qwen35/training-summary.json) · [Generator results](../testing/results/qwen35-eval50/README.md)
- The completed short-trace evaluations used Qwen2.5-Coder-3B generators. On the 114-problem holdout, base, frozen-compressor, and earlier adapted-compressor generators solved 11, 11, and 12 problems. The earlier adapted variant cut mean reasoning tokens from 473.0 to 97.7 and cap hits from 11 to 3 relative to the frozen-compressor variant. [Short-trace recipe](../testing/results/short-trace-qwen-pilot.md) · [50-problem results](../testing/results/livecodebench-short-trace-50.md) · [114-problem results](../testing/results/livecodebench-short-trace-remaining.md)

## Fetch and verify the checkpoints

From the repository root, with Git LFS installed:

```bash
old=adapters/compressors/adapted-compressor
new=adapters/compressors/adapted-compressor-qwen35
git lfs pull --include="$old/model.safetensors,$new/model.safetensors" --exclude=""
(cd "$new" && sha256sum -c SHA256SUMS)
```

On macOS, `shasum -a 256 -c SHA256SUMS` is an alternative. The new model uses the same `AutoModelForTokenClassification` and `AutoTokenizer` interfaces as the earlier checkpoint. The pruning script ranks words by class-1 keep probability and enforces the budget using the generator tokenizer.

## Prepare the matched Qwen3.5-9B generator targets

Set `model` to a local Qwen3.5-9B checkpoint or its tokenizer directory. The labeling run pinned revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`. Use the same revision and chat template for both generator conditions. [Qwen3.5-9B model card](https://huggingface.co/Qwen/Qwen3.5-9B)

Set `traces` to the working directory containing `verified-train.jsonl` and `verified-valid.jsonl` from the short-trace pilot. The files contain 35 and nine verified examples, respectively. The manifest records both file hashes, problem order, and code hashes. To regenerate the dataset, reconstruct the source-tested 61-problem pool, export `question_id`, `question`, and `code` for each row, generate with base Qwen2.5-Coder-3B under `explain-verified-code`, and use the source-test verification procedure in the short-trace report. Use the same verified exports for both new generator conditions. [Short-trace split manifest](../training/manifests/short-trace-verified-explanations.json) · [Reproduction steps](../testing/results/short-trace-qwen-pilot.md)

With the dependencies in `requirements-training-pilot.txt` installed:

```bash
python training/scripts/prepare_short_trace_pilot.py --model "$model" --out "$traces" \
  export --condition adapted --compressor "$old"
python training/scripts/prepare_short_trace_pilot.py --model "$model" --out "$traces" \
  export --condition adapted-qwen35 --compressor "$new"
```

The two commands write `train.jsonl` and `valid.jsonl` under `$traces/adapted/` and `$traces/adapted-qwen35/`. Both use a 60% reasoning-token budget and preserve the same questions and final Python. The exporter checks the chat-template prefix and assistant end-of-turn token.

For the next pilot, start both LoRA runs from the same Qwen3.5-9B base and keep the SFT settings and decoding budget matched. Include untuned Qwen3.5-9B. Use development problems to verify code completion, then compare held-out pass@1, achieved reasoning length, complete-code rate, and cap hits. The two compressor versions differ in teacher and label decoding, so this test compares the published checkpoints as implemented.
