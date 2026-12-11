"""Pin 100 source-disjoint LiveCodeBench v6 problems for matched generator tests."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from audit_livecodebench_overlap import shingles, words
from evaluate_livecodebench import evaluation_sample
from pin_short_trace_livecodebench import overlap


SEED = 577
QUOTAS = {"easy": 14, "medium": 18, "hard": 18}
PLATFORMS = ("atcoder", "leetcode")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    with path.open("rb") as stream:
        return [(line.rstrip(b"\r\n"), json.loads(line)) for line in stream if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "train", "train-manifest", "reference-manifest",
                 "smoke-manifest", "integration-manifest", "manifest", "slice", "audit"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()

    reference = json.loads(args.reference_manifest.read_text())
    train_manifest = json.loads(args.train_manifest.read_text())
    expected_shard = reference["selection"]["source_shard_sha256"]
    expected_train = train_manifest["source_jsonl_sha256"]["train"]
    if digest(args.dataset) != expected_shard or digest(args.train) != expected_train:
        raise ValueError("Pinned LiveCodeBench shard or exact n=500 training split changed")

    source_rows = read_jsonl(args.dataset)
    train_rows = [row for _, row in read_jsonl(args.train)]
    if len(source_rows) != 175 or len(train_rows) != 500:
        raise ValueError("Expected 175 pinned benchmark and 500 training rows")
    if len({str(row["question_id"]) for _, row in source_rows}) != 175:
        raise ValueError("Duplicate benchmark question ID")
    if len({str(row["question_id"]) for row in train_rows}) != 500:
        raise ValueError("Duplicate training question ID")

    excluded = set(json.loads(args.smoke_manifest.read_text())["problems"])
    excluded.update(json.loads(args.integration_manifest.read_text())["problems"])
    training = [(row, tokens, shingles(tokens)) for row in train_rows
                if (tokens := words(row["question"]))]
    excluded_statements = {tuple(words(row["question_content"])) for _, row in source_rows
                           if str(row["question_id"]) in excluded}
    candidates = []
    flagged = []
    for line, row in source_rows:
        key = str(row["question_id"])
        if key in excluded or row["platform"] not in PLATFORMS or row["difficulty"] not in QUOTAS:
            continue
        check = overlap(row, training)
        if check["matches"]:
            flagged.append(check)
            continue
        _, case_count, test_type = evaluation_sample(row)
        candidates.append((sha256(f"{SEED}:{key}".encode()).hexdigest(), key,
                           line, row, check, case_count, test_type))

    selected = []
    slots = Counter()
    seen_statements = set(excluded_statements)
    duplicate_statements = []
    for item in sorted(candidates, key=lambda x: (x[0], x[1])):
        _, key, _, row, _, _, _ = item
        bucket = row["platform"], row["difficulty"]
        statement = tuple(words(row["question_content"]))
        if statement in seen_statements:
            duplicate_statements.append(key)
            continue
        if slots[bucket] >= QUOTAS[bucket[1]]:
            continue
        selected.append(item)
        seen_statements.add(statement)
        slots[bucket] += 1
    if len(selected) != 100 or any(slots[p, d] != n for p in PLATFORMS for d, n in QUOTAS.items()):
        raise ValueError(f"Could not fill 100 balanced slots: {dict(slots)}")
    selected.sort(key=lambda item: item[1])

    problems = {key: sha256(line).hexdigest() for _, key, line, *_ in selected}
    case_total = sum(item[5] for item in selected)
    test_types = dict(Counter(item[6] for item in selected))
    dates = [item[3]["contest_date"] for item in selected]
    metadata = {key: reference[key] for key in
                ("grader_commit", "dataset", "dataset_revision", "release", "shard")}
    manifest = {**metadata, "problems": problems, "selection": {
        "seed": SEED,
        "rule": "Lowest SHA-256(seed:question_id) per platform/difficulty after overlap and duplicate screening",
        "quota_per_platform": QUOTAS,
        "platforms": list(PLATFORMS),
        "excluded_smoke_and_integration_ids": sorted(excluded),
        "source_shard_sha256": expected_shard,
        "n500_train_sha256": expected_train,
        "eligible_candidates_screened": len(candidates) + len(flagged),
        "training_overlap_candidates_excluded": len(flagged),
        "exact_statement_duplicates_excluded": len(duplicate_statements),
        "test_types": test_types,
        "official_test_cases": case_total,
        "start_date": min(dates)[:10],
        "end_date": max(dates)[:10],
    }}
    audit = {
        "source_shard_sha256": expected_shard,
        "n500_train_sha256": expected_train,
        "near_duplicate_jaccard_threshold": 0.35,
        "excluded_training_overlap_candidates": flagged,
        "excluded_exact_statement_duplicates": sorted(duplicate_statements),
        "selected_problems_with_overlap_flags": sum(bool(item[4]["matches"]) for item in selected),
        "selected_problems": [item[4] for item in selected],
    }
    for path in (args.manifest, args.slice, args.audit):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    args.slice.write_bytes(b"".join(item[2] + b"\n" for item in selected))
    args.audit.write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Pinned {len(selected)} problems: {dict(slots)}; {test_types}; {case_total} official tests")


if __name__ == "__main__":
    main()
