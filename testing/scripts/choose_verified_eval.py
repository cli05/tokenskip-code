"""Take the first N disjoint candidates passing every supported source test."""

import argparse
from collections import Counter
import json
from pathlib import Path

from score_n500_dev import execute, read


def write_jsonl(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=50)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    candidates = read(args.candidates)
    args.out.mkdir(parents=True, exist_ok=True)
    runner = (Path(__file__).resolve().parents[2] / "training/scripts/run_case_batch_scholar.py").read_text()
    selected, suites, verified, audits, counts = [], [], [], [], Counter()
    for item in candidates:
        row, cases = item["row"], item["cases"]
        if not cases:
            result = {"outcome": "no_supported_tests", "cases_run": 0}
        else:
            result = execute(args.image, runner, row["code"], cases)
        counts[result["outcome"]] += 1
        audits.append({"candidate_index": item["candidate_index"],
                       "question_id": row["question_id"],
                       "source_case_count": len(cases), **result})
        if result["outcome"] == "pass_source_tests":
            selected.append(row)
            suites.append({"question_id": row["question_id"],
                           "selected_source": item["selected_source"], "cases": cases})
            verified.append({"question_id": row["question_id"],
                             "source_case_count": len(cases), **result})
        print(f"Checked {len(audits)}/{len(candidates)}; verified={len(selected)}/{args.count}; {result['outcome']}", flush=True)
        if len(selected) == args.count:
            break
    write_jsonl(args.out / "eval.jsonl", selected)
    write_jsonl(args.out / "source-tests.jsonl", suites)
    write_jsonl(args.out / "reference-verification.jsonl", verified)
    write_jsonl(args.out / "selection-audit.jsonl", audits)
    (args.out / "summary.json").write_text(json.dumps({
        "requested": args.count, "selected": len(selected),
        "candidates_checked": len(audits), "outcomes": counts,
        "rule": "first passing source suite in fixed SHA-256 seeded order after 500 training rows",
    }, default=dict, indent=2) + "\n")
    if len(selected) < args.count:
        raise RuntimeError(f"Found only {len(selected)} verified problems")


if __name__ == "__main__":
    main()
