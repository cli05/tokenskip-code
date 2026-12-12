"""Verify short Nemotron records against their supported source suites."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import statistics
import subprocess

from audit_nemotron import IMAGE, choose_tests, container_run, source_tests
from hf_sources import SOURCES, TOKENIZER, TOKENIZER_REVISION, load_sources
from sample_nemotron import DATASET, REVISION
from select_nemotron_pilot import TOKEN_LIMIT, write_jsonl

BATCH_SIZE = 8
SOURCE_TEST_DESCRIPTION = {
    "open-r1/codeforces": "available official tests",
    "code_contests": "public and private tests",
    "taco": "released input/output tests",
    "apps": "released input/output tests",
}


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def difficulty_group(raw):
    label = str(raw or "").upper()
    if label in {"INTRODUCTORY", "EASY", "VERY_EASY"}:
        return "introductory_or_easy"
    if label in {"INTERVIEW", "MEDIUM", "MEDIUM_HARD"}:
        return "interview_or_medium"
    if label in {"COMPETITION", "HARD", "VERY_HARD"}:
        return "hard_or_competition"
    if label.isdecimal():
        value = int(label)
        if value >= 800:
            return "rating_800_to_1599" if value < 1600 else "rating_1600_plus"
        return "other_numeric"
    return "unknown"


def training_provenance(row):
    refs = row["source_refs"]
    return bool(refs) and all(source in SOURCES and split == "train" for source, split, _ in refs)


def all_tests(code, cases):
    count = 0
    for start in range(0, len(cases), BATCH_SIZE):
        result = container_run(code, cases[start:start + BATCH_SIZE])
        if result["cases_run"] is None:
            return "runner_error", count
        count += result["cases_run"]
        if result["outcome"] != "pass_sampled_tests":
            return result["outcome"], count
    return "passed_source_tests", count


def verify(row, sources):
    record = {key: row[key] for key in (
        "uuid", "question_id", "platform", "difficulty", "question_sha256",
        "formatted_tokens", "shard", "offset",
    )}
    if not training_provenance(row):
        return {**record, "outcome": "excluded_provenance", "cases_run": 0}, None
    checks, _, _ = choose_tests(row["source_refs"], row["question"], sources)
    eligible = [item for item in checks if item["status"] == "eligible"]
    if not eligible:
        return {**record, "outcome": "no_supported_tests", "source_checks": checks, "cases_run": 0}, None
    # An explicitly incomplete Codeforces suite ranks below released suites with unknown completeness.
    selected = max(eligible, key=lambda item: (
        {False: 0, None: 1, True: 2}[item["official_tests_complete"]], item["eligible_tests"]
    ))
    key = (selected["source"], selected["split"], selected["index"])
    cases, _ = source_tests(selected["source"], sources[key])
    outcome, count = all_tests(row["code"], cases)
    test_result = {
        **selected, "test_scope": SOURCE_TEST_DESCRIPTION[selected["source"]],
        "eligible_case_count": len(cases), "cases_run": count, "outcome": outcome,
    }
    record.update(outcome=outcome, source_checks=checks, verification=test_result, cases_run=count)
    return record, {**row, "verification": test_result} if outcome == "passed_source_tests" else None


def split_samples(rows, seed):
    # Prefer shorter duplicates and split by normalized statement, problem ID, and source keys.
    picked = []
    hashes, problem_ids, refs = set(), set(), set()
    for row in sorted(rows, key=lambda item: (item["formatted_tokens"], item["uuid"])):
        keys = set(map(tuple, row["source_refs"]))
        if row["question_sha256"] in hashes or row["question_id"] in problem_ids or keys & refs:
            continue
        picked.append(row)
        hashes.add(row["question_sha256"])
        problem_ids.add(row["question_id"])
        refs.update(keys)

    grouped = defaultdict(list)
    for row in picked:
        grouped[difficulty_group(row["difficulty"])].append(row)
    train, dev = [], []
    for group, members in sorted(grouped.items()):
        members.sort(key=lambda row: sha256(f'{seed}:{row["question_id"]}'.encode()).digest())
        hold_out = max(1, round(len(members) / 5)) if len(members) >= 3 else 0
        dev.extend(members[:hold_out])
        train.extend(members[hold_out:])
    return train, dev


def composition(rows):
    lengths = [r["formatted_tokens"] for r in rows if "formatted_tokens" in r]
    return {
        "count": len(rows),
        "difficulty_groups": dict(Counter(difficulty_group(r["difficulty"]) for r in rows)),
        "raw_difficulty": dict(Counter(str(r["difficulty"]) for r in rows)),
        "platform": dict(Counter(str(r["platform"]) for r in rows)),
        "median_formatted_tokens": statistics.median(lengths) if lengths else None,
        "max_formatted_tokens": max(lengths, default=None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".audit"))
    parser.add_argument("--report", type=Path, default=Path("testing/results/nemotron-pilot-summary.json"))
    parser.add_argument("--out", type=Path, default=Path("data/nemotron-pilot"))
    parser.add_argument("--seed", type=int, default=577)
    parser.add_argument("--include-apps", action="store_true",
                        help="Also retrieve APPS training tests for provenance-eligible candidates.")
    args = parser.parse_args()

    candidates = read_jsonl(args.cache / "pilot-candidates.jsonl")
    scan = read_jsonl(args.cache / "pilot-scan.jsonl")
    baseline = [r["record"] for r in read_jsonl(args.cache / "nemotron-200.jsonl")]
    baseline = [{"platform": r.get("source"), "difficulty": r.get("difficulty")} for r in baseline]
    eligible = [row for row in candidates if training_provenance(row)]
    refs = {tuple(ref) for row in eligible for ref in row["source_refs"]
            if ref[0] != "apps" or args.include_apps}

    subprocess.run(["docker", "image", "inspect", IMAGE], stdout=subprocess.DEVNULL, check=True)
    sources, errors = load_sources(refs, args.cache)
    if errors or set(sources) != refs:
        missing = sorted(refs - set(sources))
        raise RuntimeError(f"Incomplete pinned source lookup ({len(missing)} missing): {errors} {missing[:8]}")

    results, passed = [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, (record, row) in enumerate(pool.map(lambda item: verify(item, sources), candidates), 1):
            results.append(record)
            if row:
                passed.append(row)
            if i % 100 == 0:
                print(f"Reviewed {i}/{len(candidates)} short candidates; {len(passed)} passed.", flush=True)

    train, dev = split_samples(passed, args.seed)
    final = train + dev
    args.out.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("train.jsonl", train), ("dev.jsonl", dev), ("verification.jsonl", results)):
        write_jsonl(args.out / filename, rows)

    summary = {
        "dataset": DATASET, "dataset_revision": REVISION,
        "tokenizer": TOKENIZER, "tokenizer_revision": TOKENIZER_REVISION,
        "source_revisions": {source: info[1] for source, info in SOURCES.items()},
        "token_limit": TOKEN_LIMIT, "split_seed": args.seed, "container_image": IMAGE,
        "include_apps": args.include_apps,
        "scan_stages": dict(Counter(r["stage"] for r in scan)),
        "short_candidate_outcomes": dict(Counter(r["outcome"] for r in results)),
        "cases_run": sum(r["cases_run"] for r in results),
        "kept_test_sources": dict(Counter(r["verification"]["source"] for r in final)),
        "kept_source_case_counts": {
            "min": min((r["verification"]["cases_run"] for r in final), default=None),
            "median": statistics.median(r["verification"]["cases_run"] for r in final) if final else None,
            "max": max((r["verification"]["cases_run"] for r in final), default=None),
            "total": sum(r["verification"]["cases_run"] for r in final),
        },
        "kept_codeforces_incomplete_suites": sum(
            r["verification"]["official_tests_complete"] is False for r in final
        ),
        "scan_by_window_strategy": {
            category: composition([r for r in scan if r["window"].startswith(category)])
            for category in ("boundary", "distributed")
        },
        "composition_by_stage": {name: composition(rows) for name, rows in (
            ("original_audit", baseline), ("pilot_scan", scan), ("fits_8192", candidates),
            ("all_train_refs", eligible), ("passed", final), ("train", train), ("dev", dev),
        )},
    }
    args.report.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"Kept {len(final)} unique passing examples: {len(train)} train, {len(dev)} dev.",
          f"See {args.report}.", flush=True)


if __name__ == "__main__":
    main()
