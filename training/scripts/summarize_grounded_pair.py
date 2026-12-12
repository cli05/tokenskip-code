"""Summarize the paired code-grounded and pruned-control evaluation."""

# Allow direct execution from either source directory.
import sys as _tokenskip_sys
from pathlib import Path as _tokenskip_path
_tokenskip_root = _tokenskip_path(__file__).resolve().parents[2]
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "training" / "scripts"))
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "testing" / "scripts"))

from collections import Counter
import json
from math import comb
from pathlib import Path
from statistics import mean
import sys

from score_n500_dev import read

PASS = "pass_source_tests"


def summarize(rows):
    if len(rows) != 50 or any(r["outcome"] in {"runner_error", "unscorable_reference"} for r in rows):
        raise ValueError("Expected 50 independently scored outcomes")
    return {
        "n": len(rows),
        "passed": sum(r["outcome"] == PASS for r in rows),
        "mean_generated_tokens": round(mean(r["generated_tokens"] for r in rows), 2),
        "mean_total_tokens": round(mean(r["total_tokens"] for r in rows), 2),
        "cap_hits": sum(r["finish_reason"] == "length" for r in rows),
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
    }


def main(experiment, prior):
    scores = experiment / "scores"
    conditions = {
        "code-grounded": read(scores / "code-grounded.jsonl"),
        "pruned-matched": read(scores / "pruned-matched.jsonl"),
        "original-frozen-at-60": read(prior / "scores/generic.jsonl"),
        "original-adapted-at-60": read(prior / "scores/adapted-qwen35.jsonl"),
    }

    def pairs(rows):
        return [(r["question_id"], r["source_case_count"]) for r in rows]

    grounded, matched = conditions["code-grounded"], conditions["pruned-matched"]
    if any(pairs(rows) != pairs(grounded) for rows in conditions.values()):
        raise ValueError("Problem order or source suites differ across conditions")
    grounded_only = [g["question_id"] for g, m in zip(grounded, matched)
                     if g["outcome"] == PASS and m["outcome"] != PASS]
    matched_only = [m["question_id"] for g, m in zip(grounded, matched)
                    if m["outcome"] == PASS and g["outcome"] != PASS]
    discordant = len(grounded_only) + len(matched_only)
    tail = sum(comb(discordant, i) for i in range(min(len(grounded_only), len(matched_only)) + 1))
    report = {
        "sft_budgets": json.loads((experiment / "sft/summary.json").read_text()),
        "conditions": {name: summarize(rows) for name, rows in conditions.items()},
        "paired_comparison": {
            "code_grounded_only_passed": grounded_only,
            "pruned_matched_only_passed": matched_only,
            "exact_mcnemar_p": min(1, 2 * tail / 2 ** discordant),
        },
    }
    (experiment / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
