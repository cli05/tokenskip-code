"""Reproduce the original n500 pruning choices and record ranked spans for matching."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys

if deps := os.environ.get("GROUNDED_DATA_DEPS"):
    sys.path.append(deps)

from prepare_pruning_pilot import FrozenScorer, RETENTIONS, spans_for
from select_nemotron_pilot import load_chat_format, write_jsonl
from tokenizers import Tokenizer


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def count_tokens(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def select_ranked_prefix(text, spans, ranks, tokenizer, budget, *, fill_budget=False):
    def selected(indices):
        return "".join(text[spans[i][0]:spans[i][2]] for i in sorted(indices)).strip()

    lo, hi = 0, len(ranks)
    best, size, best_count = "", 0, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = selected(ranks[:mid])
        n = count_tokens(tokenizer, candidate)
        if n <= budget:
            best, size, best_count = candidate, mid, n
            lo = mid + 1
        else:
            hi = mid - 1
    if fill_budget and best_count < budget:
        indices = list(ranks[:size])
        for index in ranks[size:size + 64]:
            candidate = selected([*indices, index])
            n = count_tokens(tokenizer, candidate)
            if best_count < n <= budget:
                indices.append(index)
                best, best_count = candidate, n
            if best_count == budget:
                break
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--old-cache", type=Path, required=True)
    parser.add_argument("--student-model", type=Path, required=True)
    parser.add_argument("--compressor", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parts", type=int, required=True)
    parser.add_argument("--part", type=int, required=True)
    args = parser.parse_args()

    train = read_jsonl(args.train)
    manifest = json.loads(args.manifest.read_text())
    if len(train) != 500 or sha256(args.train.read_bytes()).hexdigest() != manifest["source_jsonl_sha256"]["train"]:
        raise ValueError("The training data differ from the published fixed 500")
    if [row["question_id"] for row in train] != [row["question_id"] for row in manifest["train"]]:
        raise ValueError("Training problem order differs from the published split")

    original_tokenizer, _ = load_chat_format(args.old_cache)
    student_tokenizer = Tokenizer.from_file(str(args.student_model / "tokenizer.json"))
    scorer = FrozenScorer(args.compressor, use_kernels=False)
    assignments = [RETENTIONS[i % len(RETENTIONS)] for i in range(len(train))]
    random.Random(577).shuffle(assignments)
    prepared = []
    for index in range(args.part, len(train), args.parts):
        row = train[index]
        retention = assignments[index]
        reasoning = row["reasoning"]
        spans = list(spans_for(reasoning))
        ranks = scorer.ranks(reasoning, spans)
        if retention == 100:
            pruned = reasoning
        else:
            budget = max(1, count_tokens(original_tokenizer, reasoning) * retention // 100)
            pruned = select_ranked_prefix(reasoning, spans, ranks, original_tokenizer, budget)
        budget = count_tokens(student_tokenizer, pruned.strip())
        if budget < 1:
            raise ValueError(f'Empty original pruned target for {row["question_id"]}')
        prepared.append({
            "index": index, "question_id": row["question_id"], "retention": retention,
            "original_pruned_qwen35_tokens": budget, "ranked_word_indices": ranks,
        })
        if len(prepared) % 10 == 0:
            print(f"Prepared {len(prepared)} rows in part {args.part}", flush=True)
    write_jsonl(args.out, prepared)


if __name__ == "__main__":
    main()
