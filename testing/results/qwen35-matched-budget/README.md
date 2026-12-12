# Code-grounded explanations versus length-matched pruning

We trained two Qwen3.5-9B adapters on the same 500 Nemotron problems and final Python solutions. Each problem had exactly the same number of reasoning tokens in both conditions. The experiment measures how the source of the explanation affects pass@1 and generation length at a fixed training budget.

| Training target | Pass@1 | Mean generated tokens | Mean total tokens | 4,096-token cap hits |
| --- | ---: | ---: | ---: | ---: |
| Code-grounded explanations | 24/50 (48%) | 426.90 | 876.64 | 0 |
| Length-matched adapted LLMLingua-2 | 30/50 (60%) | 1,565.90 | 2,015.64 | 6 |
| Earlier frozen LLMLingua-2 at 60% | 26/50 (52%) | 1,737.40 | 2,187.14 | 10 |
| Earlier adapted LLMLingua-2 at 60% | 30/50 (60%) | 2,734.96 | 3,184.70 | 16 |

The code-grounded adapter generated 73% fewer tokens than the length-matched control and passed six fewer problems. Seven problems passed only with code-grounded explanations and thirteen passed only with length-matched pruning. The paired exact McNemar p-value is 0.263. The length-matched pruned adapter reached the same aggregate pass count as the earlier adapted adapter with 43% fewer generated tokens. These results describe one sampled answer per condition on 50 problems.

On the 45 problems where both new adapters produced a complete Python block, the code-grounded adapter averaged approximately 176 generated tokens before its first block, compared with 1,040 for length-matched pruning. Those counts measure the visible pre-code text. On all 13 problems solved only by length-matched pruning, the code-grounded answer produced an output mismatch.

## Training and evaluation

- **Code-grounded.** The base Qwen3.5-9B teacher saw each problem and its original reference Python. It drafted a concise explanation of the supplied implementation and checked the draft against the code. The draft budget was the smaller of 256 tokens and the original adapted-pruned target’s token count. The teacher process accepted 493 drafts. Seven explanations were written and checked directly against their reference code after the automated retries. The student’s prompt contained the problem and original retention label. The original Python followed the new explanation in its target.
- **Length-matched pruning.** The same [Qwen3.5-labeled adapted LLMLingua-2 checkpoint](../../../adapters/compressors/adapted-compressor-qwen35/) ranked the original Nemotron spans. The retained text matched the paired explanation’s length under the Qwen3.5 tokenizer. All 500 pairs matched exactly, with a mean of 157.936 and a median of 153 reasoning tokens. The earlier adapted training targets averaged 2,023.724 reasoning tokens. The four original retention labels were retained in both arms, with 125 problems per label.
- **Shared recipe.** Both rank-16 QLoRA adapters used the fixed [n500 split](../../../training/manifests/n500-problem-ids.json), pinned base model `Qwen/Qwen3.5-9B` at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, 4-bit NF4 with bfloat16 compute, seed 577, and one epoch of 500 optimizer updates. The [training script](../../../training/scripts/train_qwen35_generic_qlora.py) uses 4,096-token windows with overlap.
- **Evaluation.** All four rows use the same 50 held-out problems as the [original source-test evaluation](../qwen35-eval50/) and the published 60% prompt. Each problem received one sampled response with temperature 0.7, top-p 0.8, top-k 20, per-problem seeds 577–626, and a 4,096-new-token cap. The [scorer](../../scripts/score_n500_dev.py) tests the last complete Python block or syntax-valid bare Python. All 50 problems count toward pass@1. Total tokens include the prompt.

## Artifacts and reproduction

- [Summary](summary.json), [new scores](scores/), [new generated answers](generations/), and [earlier 60% comparison scores](baselines/ratio60/scores/).
- [Accepted explanations](explanations/) with problem IDs and provenance, [paired lengths and final-code hashes](sft/budgets.jsonl), [length summary](sft/summary.json), and [SFT export hashes](sft/training-files.sha256). The explanations are in two 250-row shards.
- [Code-grounded adapter](../../../adapters/qwen3.5-9b/code-grounded/) and [length-matched adapter](../../../adapters/qwen3.5-9b/pruned-matched/) through Git LFS. The [model README](../../../adapters/qwen3.5-9b/) has loading and integrity checks.
- [Explanation generation and review](../../../training/scripts/generate_grounded_explanations.py) records the teacher prompts and sampling. The released explanation shards preserve the actual accepted drafts, including the seven direct code reviews.

To rebuild the two training files, recover the pinned Nemotron split using the [n500 handoff](../../../docs/qwen35-compressor-handoff.md) and use the published explanation shards. The Scholar run used Python 3.12, PyTorch 2.9.1+cu128, and Transformers 5.26.0. The data scripts also need PyArrow and the tokenizer dependencies from the n500 workflow. Run these commands from the repository root with `TRAIN`, `CACHE`, `MODEL`, and `COMPRESSOR` set to the recovered training JSONL, tokenizer cache, pinned Qwen model directory, and adapted LLMLingua-2 directory.

```bash
run="$PWD/runs/qwen35-matched-budget"
report="$PWD/testing/results/qwen35-matched-budget"
mkdir -p "$run/budgets"

for part in 0 1; do
  python training/scripts/grounded_pruning.py \
    --train "$TRAIN" --manifest training/manifests/n500-problem-ids.json \
    --old-cache "$CACHE" --student-model "$MODEL" --compressor "$COMPRESSOR" \
    --parts 2 --part "$part" --out "$run/budgets/$part.jsonl"
done

python training/scripts/export_grounded_pair.py \
  --train "$TRAIN" --manifest training/manifests/n500-problem-ids.json \
  --budgets "$run/budgets" --explanations "$report/explanations" \
  --model "$MODEL" --out "$run/sft"

(cd "$run" && sha256sum -c "$report/sft/training-files.sha256")
```

Use `training/scripts/train_qwen35_generic_qlora.py` with the pinned base and the chosen `sft/<condition>/train.jsonl` to retrain. The generator accepts `--prompt ratio60 --seed 577 --cap 4096` with either published adapter. The [source-test workflow](../qwen35-eval50/) identifies the panel and scorer. To rebuild this report from the published scores, run:

```bash
python training/scripts/summarize_grounded_pair.py \
  testing/results/qwen35-matched-budget testing/results/qwen35-matched-budget/baselines/ratio60
```
