"""Reconstruct the fixed n=500 candidate order and recover source suites."""

# Allow direct execution from either source directory.
import sys as _tokenskip_sys
from pathlib import Path as _tokenskip_path
_tokenskip_root = _tokenskip_path(__file__).resolve().parents[2]
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "training" / "scripts"))
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "testing" / "scripts"))

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from audit_nemotron import choose_tests, source_tests
from hf_sources import load_sources
from prepare_n500_sample import scan, windows
from select_nemotron_pilot import load_chat_format


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=577)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tokenizer, template = load_chat_format(args.cache)
    jobs = list(windows(args.seed))
    candidates, counts = [], Counter()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, (rows, subtotal) in enumerate(pool.map(lambda job: scan(job, tokenizer, template), jobs), 1):
            candidates.extend(rows)
            counts.update(subtotal)
            print(f"Scanned {i}/{len(jobs)} windows; candidates={len(candidates)}", flush=True)
    picked, ids, hashes, refs = [], set(), set(), set()
    for row in sorted(candidates, key=lambda x: (x["formatted_tokens"], str(x["uuid"]))):
        keys = set(map(tuple, row["source_refs"]))
        if row["question_id"] in ids or row["question_sha256"] in hashes or keys & refs:
            continue
        picked.append(row)
        ids.add(row["question_id"])
        hashes.add(row["question_sha256"])
        refs.update(keys)
    picked.sort(key=lambda row: sha256(f'{args.seed}:{row["question_id"]}'.encode()).digest())
    train = [json.loads(line) for line in args.train.read_text().splitlines()]
    if [row["question_id"] for row in picked[:500]] != [row["question_id"] for row in train]:
        raise ValueError("Reconstructed candidates do not match the saved 500 training IDs")
    heldout = picked[500:]
    print(f"Reconstructed {len(picked)} unique candidates; {len(heldout)} disjoint held-out", flush=True)
    source_rows, errors = load_sources({tuple(ref) for row in heldout for ref in row["source_refs"]}, args.cache)
    if errors:
        raise RuntimeError(f"Source downloads failed: {errors}")
    eligible = 0
    with args.out.open("w") as stream:
        for index, row in enumerate(heldout):
            checks, _, _ = choose_tests(row["source_refs"], row["question"], source_rows)
            supported = [item for item in checks if item["status"] == "eligible"]
            if supported:
                selected = max(supported, key=lambda item: (
                    {False: 0, None: 1, True: 2}[item["official_tests_complete"]],
                    item["eligible_tests"],
                ))
                key = selected["source"], selected["split"], selected["index"]
                cases, _ = source_tests(selected["source"], source_rows[key])
                eligible += 1
            else:
                selected, cases = None, []
            stream.write(json.dumps({"candidate_index": index, "row": row,
                                     "selected_source": selected, "cases": cases}) + "\n")
            stream.flush()
    print(json.dumps({"heldout_candidates": len(heldout), "supported_suites": eligible,
                      "scan_counts": counts}, default=dict), flush=True)


if __name__ == "__main__":
    main()
