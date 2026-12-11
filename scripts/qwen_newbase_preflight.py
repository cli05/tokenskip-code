"""Check that the fixed generic SFT rows fit a candidate Qwen tokenizer."""

import argparse
import json
from pathlib import Path
import statistics

import numpy as np
from transformers import AutoTokenizer


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=8192)
    args = parser.parse_args()
    train = rows(args.data / "train.jsonl")
    valid = rows(args.data / "valid.jsonl")
    manifest = rows(args.manifest)
    eval_rows = rows(args.eval)
    assert len(train) == len(manifest) == 500
    assert len(valid) == 100
    assert len(eval_rows) == 50
    assert not ({x["question_id"] for x in manifest} &
                {x["question_id"] for x in eval_rows})
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    lengths = []
    mismatches = 0
    first_mismatch = None
    for item in train:
        messages = item["messages"]
        whole = tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=False
        )
        prefix = tokenizer.apply_chat_template(
            messages[:-1], tokenize=True, add_generation_prompt=True,
            return_dict=False,
        )
        lengths.append(len(whole))
        if whole[:len(prefix)] != prefix:
            mismatches += 1
            if first_mismatch is None:
                whole_text = tokenizer.apply_chat_template(
                    messages, tokenize=False
                )
                prefix_text = tokenizer.apply_chat_template(
                    messages[:-1], tokenize=False,
                    add_generation_prompt=True,
                )
                first_mismatch = {
                    "text_prefix_matches": whole_text.startswith(prefix_text),
                    "prefix_tail": repr(prefix_text[-50:]),
                    "whole_boundary": repr(whole_text[len(prefix_text)-20:len(prefix_text)+50]),
                    "prefix_token_count": len(prefix),
                }
    result = {
        "model": str(args.model), "training_rows": len(train),
        "validation_rows": len(valid), "verified_test_rows": len(eval_rows),
        "median_train_tokens": statistics.median(lengths),
        "max_train_tokens": max(lengths),
        "rows_over_max_length": sum(n > args.max_length for n in lengths),
        "chat_template_prefix_mismatches": mismatches,
        "first_prefix_mismatch": first_mismatch,
    }
    np.random.seed(577)
    np.random.permutation(len(valid))  # initial validation consumes one permutation
    sorted_indices = sorted(range(len(train)), key=lambda i: lengths[i])
    result["first_shuffled_train_lengths"] = [
        lengths[sorted_indices[i]] for i in np.random.permutation(len(train))[:25]
    ]
    print(json.dumps(result, indent=2), flush=True)
    if result["rows_over_max_length"] or (mismatches and not first_mismatch["text_prefix_matches"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
