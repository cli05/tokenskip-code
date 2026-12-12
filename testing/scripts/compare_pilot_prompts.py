"""Build a compact, paired report from the code-only and concise prompt scores."""

# Allow direct execution from either source directory.
import sys as _tokenskip_sys
from pathlib import Path as _tokenskip_path
_tokenskip_root = _tokenskip_path(__file__).resolve().parents[2]
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "training" / "scripts"))
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "testing" / "scripts"))

import argparse
from hashlib import sha256
import json
from pathlib import Path

from build_nemotron_pilot import read_jsonl
from compare_pilot_caps import max_span_repeats
from export_pilot_prompts import CONCISE_INSTRUCTION

CONDITIONS = ("base", "full-reasoning", "llmlingua2")


def load_evaluation(path, conditions, dev_ids):
    summary = json.loads((path / "summary.json").read_text())
    if summary["results"].keys() != set(conditions):
        raise ValueError(f"Unexpected evaluation conditions in {path}")
    per_problem = {}
    for condition in conditions:
        rows = read_jsonl(path / f"predictions-{condition}.jsonl")
        aggregate = summary["results"][condition]
        if [row["question_id"] for row in rows] != dev_ids or aggregate["n"] != len(rows):
            raise ValueError(f"Unexpected development problems in {path} for {condition}")
        if (aggregate["passed"], aggregate["clean_completions"], aggregate["length_stops"]) != (
            sum(row["outcome"] == "passed_source_tests" for row in rows),
            sum(row["clean_completion"] for row in rows),
            sum(row["finish_reason"] == "length" for row in rows),
        ):
            raise ValueError(f"Scores disagree with predictions in {path} for {condition}")
        per_problem[condition] = []
        for row in rows:
            text = row.pop("text")
            row["has_reasoning_tags"] = "<reasoning>" in text and "</reasoning>" in text
            row["repeats_12_word_span_four_times"] = max_span_repeats(text) >= 4
            per_problem[condition].append(row)
    return {**summary, "per_problem": per_problem}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, default=Path("data/nemotron-pilot/dev.jsonl"))
    parser.add_argument("--code-only", type=Path, required=True)
    parser.add_argument("--concise", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dev_ids = [row["question_id"] for row in read_jsonl(args.dev)]
    if len(dev_ids) != 14 or len(set(dev_ids)) != len(dev_ids):
        raise ValueError("Expected the 14 original development problems")
    code = load_evaluation(args.code_only, (*CONDITIONS, "code-only"), dev_ids)
    concise = load_evaluation(args.concise, CONDITIONS, dev_ids)
    for key in ("cap", "greedy", "batch_size"):
        if code[key] != concise[key]:
            raise ValueError(f"Decode setting differs across prompts: {key}")

    paired = {}
    for condition in CONDITIONS:
        before = {row["question_id"] for row in code["per_problem"][condition]
                  if row["outcome"] == "passed_source_tests"}
        after = {row["question_id"] for row in concise["per_problem"][condition]
                 if row["outcome"] == "passed_source_tests"}
        paired[condition] = {
            "passed_under_both": sorted(before & after),
            "passed_only_with_code_only_prompt": sorted(before - after),
            "passed_only_with_concise_prompt": sorted(after - before),
        }
    result = {
        "dev_sha256": sha256(args.dev.read_bytes()).hexdigest(),
        "concise_instruction": CONCISE_INSTRUCTION,
        "code_only_prompt": code,
        "concise_prompt": concise,
        "paired": paired,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
