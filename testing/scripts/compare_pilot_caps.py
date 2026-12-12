"""Compare the two saved pilot adapters across generation budgets."""

# Allow direct execution from either source directory.
import sys as _tokenskip_sys
from pathlib import Path as _tokenskip_path
_tokenskip_root = _tokenskip_path(__file__).resolve().parents[2]
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "training" / "scripts"))
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "testing" / "scripts"))

import argparse
from collections import Counter
import json
from pathlib import Path

from audit_nemotron import syntax_passes
from build_nemotron_pilot import read_jsonl
from evaluate_pruning_pilot import parse_completion

CONDITIONS = {
    "full_reasoning": ("full-reasoning-qwen-pilot", "eval"),
    "llmlingua2": ("llmlingua2-qwen-pilot", "tuned"),
}
RETENTIONS = (100, 60)
OLD_CAP = 2048
NEW_CAP = 4096


def max_span_repeats(text, width=12):
    words = text.split()
    spans = (tuple(words[i:i + width]) for i in range(len(words) - width + 1))
    return max(Counter(spans).values(), default=0)


def capped(row):
    return row["finish_reason"] == "length"


def counted_code(row):
    return row["cases_run"] > 0


def passed(row):
    return row["outcome"] == "passed_source_tests"


def diagnostic(row):
    reasoning, code, _ = parse_completion(row["text"])
    return {
        "capped": capped(row),
        "reached_execution": counted_code(row),
        "passed_source_tests": passed(row),
        "extractable_syntax_valid_python": code is not None and syntax_passes(code),
        "max_repeated_reasoning_span": max_span_repeats(reasoning),
        "max_repeated_response_span": max_span_repeats(row["text"]),
        "reasoning_tokens": row["reasoning_tokens"],
        "generated_tokens": row["generated_tokens"],
        "outcome": row["outcome"],
    }


def assess_pairs(before, after, dev):
    results = []
    for a, b, task in zip(before, after, dev, strict=True):
        if not a["question_id"] == b["question_id"] == task["question_id"]:
            raise ValueError("Problem IDs or order differ")
        if not a["cases_available"] == b["cases_available"] == task["verification"]["eligible_case_count"]:
            raise ValueError(f"Source case counts differ for {task['question_id']}")
        if a["retention_percent"] != b["retention_percent"]:
            raise ValueError("Retention prompts differ")
        prefix = capped(a) and b["text"].startswith(a["text"])
        suffix_repeats = max_span_repeats(b["text"][len(a["text"]):]) if prefix else None
        results.append({
            "question_id": task["question_id"],
            "platform": task["platform"],
            "retention_percent": a["retention_percent"],
            "before": diagnostic(a),
            "after": diagnostic(b),
            "extends_old_capped_text": prefix,
            "max_repeated_added_span": suffix_repeats,
        })
    return results


def cap_metrics(summary, rows, phase):
    measurements = [r[phase] for r in rows]
    reaches = sum(r["reached_execution"] for r in measurements)
    return {
        **summary,
        "complete_syntax_valid_programs_scored": reaches,
        "capped_with_extractable_syntax_valid_python": sum(
            r["capped"] and r["extractable_syntax_valid_python"] for r in measurements
        ),
        "capped_with_repeated_reasoning": sum(
            r["capped"] and r["max_repeated_reasoning_span"] >= 4 for r in measurements
        ),
        "capped_with_repeated_response": sum(
            r["capped"] and r["max_repeated_response_span"] >= 4 for r in measurements
        ),
    }


def paired_metrics(rows):
    old_capped = [r for r in rows if r["before"]["capped"]]
    both_capped = [r for r in old_capped if r["after"]["capped"]]
    return {
        "old_capped": len(old_capped),
        "still_capped": len(both_capped),
        "old_capped_now_reached_execution": sum(r["after"]["reached_execution"] for r in old_capped),
        "old_capped_now_passed": sum(r["after"]["passed_source_tests"] for r in old_capped),
        "both_capped_extends_old_prefix": sum(r["extends_old_capped_text"] for r in both_capped),
        "both_capped_repeated_added_text": sum(
            (r["max_repeated_added_span"] or 0) >= 4 for r in both_capped
        ),
        "both_capped_continued_repetition_from_prefix": sum(
            r["before"]["max_repeated_response_span"] >= 4 and
            (r["max_repeated_added_span"] or 0) >= 4 for r in both_capped
        ),
        "old_capped_repeated_added_text": sum(
            (r["max_repeated_added_span"] or 0) >= 4 for r in old_capped
        ),
    }


def load_evaluation(path, cap, dev):
    result = json.loads((path / "summary.json").read_text())
    if (result["max_new_tokens"], result["batch_size"], result["greedy"]) != (cap, 8, True):
        raise ValueError(f"Unexpected decode settings in {path}")
    by_retention = {}
    for entry in result["results"]:
        ret = entry["retention_percent"]
        rows = read_jsonl(path / f"predictions-{ret}.jsonl")
        if len(rows) != len(dev) or entry["n"] != len(dev):
            raise ValueError(f"Incomplete evaluation in {path}")
        if not all(r["retention_percent"] == ret and r["generated_tokens"] <= cap for r in rows):
            raise ValueError(f"Unexpected predictions in {path}")
        if sum(capped(r) for r in rows) != entry["length_stops"] or sum(passed(r) for r in rows) != entry["passed"]:
            raise ValueError(f"Prediction counts disagree with summary in {path}")
        by_retention[ret] = (entry, rows)
    if by_retention.keys() != set(RETENTIONS):
        raise ValueError(f"Incomplete retention sweep in {path}")
    return result, by_retention


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--prefix-evals", type=Path, help="Read the lower-cap scores from this directory")
    p.add_argument("--dev", type=Path, default=Path("data/nemotron-pilot/dev.jsonl"))
    p.add_argument("--output", type=Path, default=Path("testing/results/qwen-cap-4096-results.json"))
    args = p.parse_args()
    dev = read_jsonl(args.dev)
    if len(dev) != 14:
        raise ValueError("Expected the original 14 development problems")

    results = {}
    for name, (folder, eval_dir) in CONDITIONS.items():
        old_dir = args.prefix_evals / folder if args.prefix_evals else args.runs / folder / eval_dir
        old_cfg, before = load_evaluation(old_dir, OLD_CAP, dev)
        new_cfg, after = load_evaluation(args.runs / "qwen-cap-4096" / folder, NEW_CAP, dev)
        if any(old_cfg[k] != new_cfg[k] for k in ("model", "adapter")):
            raise ValueError(f"Model paths changed for {name}")
        condition = {}
        for ret in RETENTIONS:
            old, a = before[ret]
            new, b = after[ret]
            rows = assess_pairs(a, b, dev)
            condition[str(ret)] = {
                "2048": cap_metrics(old, rows, "before"),
                "4096": cap_metrics(new, rows, "after"),
                "paired": paired_metrics(rows),
                "per_problem": rows,
            }
        results[name] = condition

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    for name, conditions in results.items():
        for ret, r in conditions.items():
            print(name, ret, {k: v for k, v in r.items() if k != "per_problem"})


if __name__ == "__main__":
    main()
