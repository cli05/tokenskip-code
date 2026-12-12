"""Recover pinned upstream tests for the n=500 pilot's 100 dev problems."""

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

from audit_nemotron import choose_tests, source_tests
from hf_sources import load_sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.dev.read_text().splitlines() if line.strip()]
    if len(rows) != 100 or len({row["question_id"] for row in rows}) != 100:
        raise ValueError("Expected 100 distinct development problems")
    args.cache.mkdir(parents=True, exist_ok=True)
    refs = {tuple(ref) for row in rows for ref in row["source_refs"]}
    sources, errors = load_sources(refs, args.cache)
    counts = Counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as stream:
        for row in rows:
            checks, _, _ = choose_tests(row["source_refs"], row["question"], sources)
            eligible = [item for item in checks if item["status"] == "eligible"]
            if eligible:
                selected = max(eligible, key=lambda item: (
                    {False: 0, None: 1, True: 2}[item["official_tests_complete"]],
                    item["eligible_tests"],
                ))
                key = (selected["source"], selected["split"], selected["index"])
                cases, _ = source_tests(selected["source"], sources[key])
                counts["eligible"] += 1
            else:
                selected, cases = None, []
                counts["no_eligible_source"] += 1
            stream.write(json.dumps({
                "question_id": row["question_id"],
                "source_checks": checks,
                "selected_source": selected,
                "cases": cases,
            }) + "\n")
            stream.flush()
    print(json.dumps({"counts": counts, "source_errors": {str(k): v for k, v in errors.items()}}, default=dict), flush=True)


if __name__ == "__main__":
    main()
