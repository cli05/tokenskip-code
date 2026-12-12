"""Export the same 500 SFT examples with budget-matched reasoning targets."""

# Allow direct execution from either source directory.
import sys as _tokenskip_sys
from pathlib import Path as _tokenskip_path
_tokenskip_root = _tokenskip_path(__file__).resolve().parents[2]
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "training" / "scripts"))
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "testing" / "scripts"))

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean, median
import sys

if deps := os.environ.get("GROUNDED_DATA_DEPS"):
    sys.path.append(deps)

from grounded_pruning import count_tokens, read_jsonl, select_ranked_prefix
from pilot_inference_prompt import no_tags_training_messages
from prepare_pruning_pilot import spans_for
from select_nemotron_pilot import write_jsonl
from tokenizers import Tokenizer
from transformers import AutoTokenizer


def load_parts(directory, train):
    rows = sorted((row for path in sorted(directory.glob("*.jsonl"))
                   for row in read_jsonl(path)), key=lambda row: row["index"])
    if [row["index"] for row in rows] != list(range(500)):
        raise ValueError(f"Expected all 500 unique indices in {directory}")
    if [row["question_id"] for row in rows] != [row["question_id"] for row in train]:
        raise ValueError(f"Problem IDs differ in {directory}")
    return rows


def verified_messages(row, reasoning, retention, tokenizer):
    messages = no_tags_training_messages(row["question"], reasoning, row["code"], retention)
    prefix = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    full = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)
    if not full.startswith(prefix):
        raise ValueError("Training chat format does not preserve the inference prompt")
    if full[len(prefix):].count(tokenizer.eos_token) != 1:
        raise ValueError("Expected exactly one end-of-turn marker in the target")
    return {"messages": messages}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--budgets", type=Path, required=True)
    parser.add_argument("--explanations", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    train = read_jsonl(args.train)
    manifest = json.loads(args.manifest.read_text())
    if len(train) != 500 or sha256(args.train.read_bytes()).hexdigest() != manifest["source_jsonl_sha256"]["train"]:
        raise ValueError("The original 500 Nemotron rows must match the published hash")
    budgets, drafts = (load_parts(path, train) for path in (args.budgets, args.explanations))
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    chat_tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)

    conditions = {"code-grounded": [], "pruned-matched": []}
    records = []
    for row, budget, draft in zip(train, budgets, drafts, strict=True):
        retention = budget["retention"]
        explanation = draft["reasoning"]
        n = count_tokens(tokenizer, explanation)
        if n != draft["reasoning_tokens"] or not 0 < n <= min(256, budget["original_pruned_qwen35_tokens"]):
            raise ValueError(f'Explanation token count changed for {row["question_id"]}')
        if draft["review"] != "accepted":
            raise ValueError("Every explanation must pass the teacher review")
        trace = row["reasoning"]
        spans = list(spans_for(trace))
        control = select_ranked_prefix(
            trace, spans, budget["ranked_word_indices"], tokenizer, n, fill_budget=True
        )
        matched = count_tokens(tokenizer, control)
        if not 0 < matched <= n:
            raise ValueError(f'Invalid matched pruning for {row["question_id"]}')
        for condition, reasoning in (("code-grounded", explanation), ("pruned-matched", control)):
            conditions[condition].append(verified_messages(row, reasoning, retention, chat_tokenizer))
        records.append({
            "question_id": row["question_id"], "retention": retention,
            "original_pruned_tokens": budget["original_pruned_qwen35_tokens"],
            "code_grounded_tokens": n, "pruned_matched_tokens": matched,
            "code_sha256": sha256(row["code"].rstrip().encode()).hexdigest(),
            "teacher_attempt": draft["attempt"],
            "review_method": draft.get("review_method", "teacher_review"),
        })

    def summarize(rows):
        fields = ("original_pruned_tokens", "code_grounded_tokens", "pruned_matched_tokens")
        return {field: {
            "mean": round(mean(row[field] for row in rows), 3),
            "median": median(row[field] for row in rows),
            "min": min(row[field] for row in rows), "max": max(row[field] for row in rows),
        } for field in fields}

    if Counter(row["retention"] for row in records) != {40: 125, 60: 125, 80: 125, 100: 125}:
        raise ValueError("Retention assignments differ from the original experiment")
    summary = {
        "n": len(records),
        "review_methods": dict(Counter(r["review_method"] for r in records)),
        "all_targets": summarize(records),
        "by_retention": {str(ratio): summarize([row for row in records if row["retention"] == ratio])
                         for ratio in (40, 60, 80, 100)},
        "exact_length_matches": sum(r["code_grounded_tokens"] == r["pruned_matched_tokens"] for r in records),
        "max_absolute_length_difference": max(r["code_grounded_tokens"] - r["pruned_matched_tokens"] for r in records),
        "total_token_difference": sum(r["code_grounded_tokens"] - r["pruned_matched_tokens"] for r in records),
    }
    for condition, examples in conditions.items():
        directory = args.out / condition
        directory.mkdir(parents=True, exist_ok=True)
        write_jsonl(directory / "train.jsonl", examples)
    write_jsonl(args.out / "budgets.jsonl", records)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
