"""Compare pinned LiveCodeBench statements with the exact Nemotron training JSONL."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from evaluate_livecodebench import load_problems


def words(text):
    return re.findall(r"\w+", text.casefold())


def shingles(tokens, width=5):
    return {tuple(tokens[i:i + width]) for i in range(len(tokens) - width + 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True, help="Original n=500 train.jsonl from Scholar")
    parser.add_argument("--train-sha256", required=True, help="Training run's recorded train_sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = args.train.read_bytes()
    digest = sha256(data).hexdigest()
    if digest != args.train_sha256:
        raise ValueError(f"Training SHA-256 mismatch: {digest}")
    train = [json.loads(line) for line in data.splitlines() if line.strip()]
    if len(train) != 500 or len({row["question_id"] for row in train}) != 500:
        raise ValueError("Expected the original 500 unique training problems")

    manifest = json.loads(args.manifest.read_text())
    problems = load_problems(args.dataset, manifest["problems"])
    indexed = [(row, tokens, shingles(tokens)) for row in train if (tokens := words(row["question"]))]
    records = []
    for key, problem in sorted(problems.items()):
        query = words(problem["question_content"])
        query_shingles = shingles(query)
        matches = []
        for row, tokens, train_shingles in indexed:
            union = query_shingles | train_shingles
            similarity = len(query_shingles & train_shingles) / len(union) if union else 0.0
            same_statement = query == tokens
            same_id = key.casefold() == str(row["question_id"]).casefold()
            if same_statement or same_id or similarity >= 0.35:
                matches.append({
                    "train_question_id": row["question_id"], "train_platform": row["platform"],
                    "train_source_refs": row["source_refs"], "normalized_statement_match": same_statement,
                    "id_match": same_id, "five_word_jaccard": round(similarity, 4),
                })
        matches.sort(key=lambda item: (item["normalized_statement_match"], item["id_match"],
                                       item["five_word_jaccard"]), reverse=True)
        records.append({"question_id": key, "platform": problem["platform"], "matches": matches})

    result = {
        "train_sha256": digest, "train_size": len(train), "benchmark": manifest,
        "near_duplicate_candidate_threshold": 0.35,
        "benchmark_problems_with_candidates": sum(bool(row["matches"]) for row in records),
        "per_problem": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Flagged {result['benchmark_problems_with_candidates']}/{len(records)} problems for review.")


if __name__ == "__main__":
    main()
