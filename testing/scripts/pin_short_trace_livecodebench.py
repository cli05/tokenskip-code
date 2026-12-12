"""Pin a fresh LiveCodeBench slice against the short-trace pilot's training pool."""

import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re

from audit_livecodebench_overlap import shingles, words


SEED = 577
THRESHOLD = 0.35
COUNTS = {"easy": 9, "medium": 8, "hard": 8}
PLATFORMS = ("atcoder", "leetcode")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def verify_training(pool_path, sft_dir, pilot):
    pool = jsonl(pool_path)
    by_id = {row["question_id"]: row for row in pool}
    if digest(pool_path) != pilot["source_sha256"] or len(by_id) != len(pool):
        raise ValueError("Training pool hash or unique IDs do not match the pilot")
    for condition in ("full", "generic"):
        for split in ("train", "valid"):
            path = sft_dir / condition / f"{split}.jsonl"
            if digest(path) != pilot["sft_sha256"][condition][split]:
                raise ValueError(f"SFT hash does not match the pilot: {path}")
            for record, chat in zip(pilot["splits"][split], jsonl(path), strict=True):
                row = by_id[record["question_id"]]
                _, question = chat["messages"][0]["content"].split("\n\n", 1)
                _, code = chat["messages"][1]["content"].rsplit("\n\n```python\n", 1)
                if question != row["question"] or code != f"{row['code'].rstrip()}\n```":
                    raise ValueError(f"SFT question or solution differs for {record['question_id']}")
    return pool


def overlap(problem, training):
    key = str(problem["question_id"]).casefold()
    statement = words(problem["question_content"])
    query = shingles(statement)
    top_id, top_score, matches = None, 0.0, []
    for row, tokens, grams in training:
        source_id = str(row["question_id"]).casefold()
        # AtCoder identifiers can also appear in a source question's URL.
        source_link = problem["platform"] == "atcoder" and bool(re.search(
            rf"https?://atcoder\.jp/contests/[^/\s]+/tasks/{re.escape(key)}(?![\w])", row["question"], re.I
        ))
        union = query | grams
        similarity = len(query & grams) / len(union) if union else 0.0
        if similarity > top_score:
            top_id, top_score = source_id, similarity
        if key == source_id or statement == tokens or source_link or similarity >= THRESHOLD:
            matches.append({"training_id": source_id, "id_match": key == source_id,
                            "statement_match": statement == tokens, "source_url_match": source_link,
                            "five_word_jaccard": round(similarity, 6)})
    return {"question_id": key, "nearest_training_id": top_id,
            "max_five_word_jaccard": round(top_score, 6), "matches": matches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "train-pool", "sft-dir", "training-report", "pilot-manifest",
                 "smoke-manifest", "manifest", "slice", "audit"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--remaining-after", type=Path, action="append", default=[], metavar="MANIFEST",
                        help="Exclude these additional problems and retain all remaining screened candidates")
    args = parser.parse_args()
    pilot = json.loads(args.training_report.read_text())["training"]["verified_code_explanations"]
    pool = verify_training(args.train_pool, args.sft_dir, pilot)
    training = [(row, statement, shingles(statement)) for row in pool if (statement := words(row["question"]))]
    old = json.loads(args.pilot_manifest.read_text())
    seen_ids = set(old["problems"]) | set(json.loads(args.smoke_manifest.read_text())["problems"])
    for previous in args.remaining_after:
        seen_ids.update(json.loads(previous.read_text())["problems"])
    metadata = {key: old[key] for key in ("grader_commit", "dataset", "dataset_revision", "release", "shard")}
    candidates, flagged, checked = [], [], 0
    used_statements = set()
    with args.dataset.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            key = str(row["question_id"])
            if key in seen_ids:
                if args.remaining_after:
                    used_statements.add(tuple(words(row["question_content"])))
                continue
            if row["platform"] not in PLATFORMS or row["difficulty"] not in COUNTS:
                continue
            checked += 1
            check = overlap(row, training)
            if check["matches"]:
                flagged.append(check)
            else:
                candidates.append((sha256(f"{SEED}:{key}".encode()).hexdigest(), key, row, line, check))

    slots, selected, lines, checks, cohorts = Counter(), {}, [], [], []
    statements, duplicate_ids = set(), []
    for _, key, row, line, check in sorted(candidates, key=lambda item: item[:2]):
        bucket = row["platform"], row["difficulty"]
        statement = tuple(words(row["question_content"]))
        if statement in used_statements:
            duplicate_ids.append(key)
            continue
        if (not args.remaining_after and slots[bucket] >= COUNTS[bucket[1]]) or key in selected or statement in statements:
            continue
        slots[bucket] += 1
        statements.add(statement)
        selected[key] = sha256(line.rstrip(b"\r\n")).hexdigest()
        lines.append(line.rstrip(b"\r\n") + b"\n")
        checks.append(check)
        cohorts.append({"question_id": key, "platform": bucket[0], "difficulty": bucket[1],
                        "contest_date": row["contest_date"][:10]})
    if not args.remaining_after and any(slots[p, d] != count for p in PLATFORMS for d, count in COUNTS.items()):
        raise ValueError(f"Could not fill all six strata: {slots}")
    if not selected:
        raise ValueError("No eligible benchmark problems remain")
    selection = {"seed": SEED, "rule": "SHA-256 of seed:question_id within each stratum after screening",
                 "count_per_platform_by_difficulty": COUNTS, "platforms": PLATFORMS,
                 "excluded_previous_ids": sorted(seen_ids), "source_shard_sha256": digest(args.dataset),
                 "start_date": min(row["contest_date"] for row in cohorts),
                 "end_date": max(row["contest_date"] for row in cohorts)}
    if args.remaining_after:
        selection["rule"] = "All unused problems after training-overlap and exact statement duplicate screening"
        selection["count_per_platform_by_difficulty"] = {
            platform: {difficulty: slots[platform, difficulty] for difficulty in COUNTS}
            for platform in PLATFORMS
        }
    audit = {"screened_training_pool_sha256": pilot["source_sha256"], "training_pool_size": len(pool),
             "verified_sft_sha256": pilot["sft_sha256"], "sft_train_size": len(pilot["splits"]["train"]),
             "sft_validation_size": len(pilot["splits"]["valid"]), "eligible_candidates_screened": checked,
             "near_duplicate_jaccard_threshold": THRESHOLD, "excluded_training_overlap_candidates": flagged,
             "selected_problems_with_overlap_flags": sum(bool(check["matches"]) for check in checks),
             "selected_problems": sorted(checks, key=lambda item: item["question_id"])}
    if args.remaining_after:
        audit["excluded_exact_duplicates_of_prior_benchmark_statements"] = sorted(duplicate_ids)
        audit["unavailable_training_manifests"] = ["programming-adapted compressor upstream label-training split",
                                                   "base Qwen pretraining corpus"]
    for path in (args.manifest, args.audit, args.slice):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps({**metadata, "problems": dict(sorted(selected.items())),
                                         "selection": selection}, indent=2) + "\n")
    args.slice.write_bytes(b"".join(lines))
    args.audit.write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Pinned {len(selected)} problems. Screened {checked} candidates and excluded {len(flagged)} overlap flags.")


if __name__ == "__main__":
    main()
