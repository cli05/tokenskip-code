"""Select 500 training and 100 development Nemotron problems for an exploratory SFT run.

This stage checks parsing, Python syntax, 8,192-token context, training-only source
provenance, and duplicate IDs/statements/source references. Source tests are not run;
the manifest labels the split as unverified, so it must not be confused with the
previous 61/14 verified pilot.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random

from audit_nemotron import normalize, syntax_passes
from build_nemotron_pilot import training_provenance
from nemotron_records import extract, references
from select_nemotron_pilot import (SHARDS, TOKEN_LIMIT, formatted_tokens,
                                   load_chat_format, read_window, write_jsonl)
from select_nemotron_pilot import chat_messages


def windows(seed, bytes_per_window=12 * 1024 * 1024):
    rng = random.Random(seed)
    for shard, size in enumerate(SHARDS):
        for stratum in range(16):
            low = size * stratum // 16
            high = size * (stratum + 1) // 16 - bytes_per_window
            for repeat in range(2):
                start = rng.randrange(low, high + 1)
                yield shard, f"n500-{stratum:02d}-{repeat}", start, start + bytes_per_window - 1


def scan(job, tokenizer, template):
    rows = []
    counts = Counter()
    for shard, window, offset, raw in read_window(job):
        counts["seen"] += 1
        _, question, reasoning, code, status = extract(raw)
        if status != "parsed" or not syntax_passes(code):
            continue
        counts["parsed_and_syntax_valid"] += 1
        refs = references(raw)
        if not training_provenance({"source_refs": refs}):
            continue
        counts["training_source_only"] += 1
        messages = chat_messages(question, reasoning, code)
        length = formatted_tokens(tokenizer, template, messages)
        if length > TOKEN_LIMIT:
            continue
        counts["within_context"] += 1
        rows.append({
            "uuid": raw.get("uuid"), "question_id": raw.get("question_id"),
            "platform": raw.get("source"), "difficulty": raw.get("difficulty"),
            "license": raw.get("license"),
            "question_sha256": sha256(normalize(question).encode()).hexdigest(),
            "formatted_tokens": length, "shard": shard, "window": window,
            "offset": offset, "source_refs": refs, "question": question,
            "reasoning": reasoning, "code": code, "messages": messages,
            "verification_status": "source_tests_not_run",
        })
    return rows, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=577)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer, template = load_chat_format(args.cache)
    candidates, counts = [], Counter()
    jobs = list(windows(args.seed))
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, (rows, subtotal) in enumerate(pool.map(lambda job: scan(job, tokenizer, template), jobs), 1):
            candidates.extend(rows)
            counts.update(subtotal)
            print(f"Scanned {i}/{len(jobs)} windows; {len(candidates)} candidates", flush=True)
    picked = []
    ids, hashes, refs = set(), set(), set()
    for row in sorted(candidates, key=lambda x: (x["formatted_tokens"], str(x["uuid"]))):
        keys = set(map(tuple, row["source_refs"]))
        if row["question_id"] in ids or row["question_sha256"] in hashes or keys & refs:
            continue
        picked.append(row)
        ids.add(row["question_id"])
        hashes.add(row["question_sha256"])
        refs.update(keys)
    if len(picked) < 600:
        raise RuntimeError(f"Only {len(picked)} unique eligible problems; need 600")
    picked.sort(key=lambda row: sha256(f'{args.seed}:{row["question_id"]}'.encode()).digest())
    train, dev = picked[:500], picked[500:600]
    write_jsonl(args.out / "train.jsonl", train)
    write_jsonl(args.out / "dev.jsonl", dev)
    summary = {
        "seed": args.seed, "train": len(train), "dev": len(dev),
        "verification_status": "source_tests_not_run",
        "selection_counts": dict(counts), "eligible_unique": len(picked),
        "train_sha256": sha256((args.out / "train.jsonl").read_bytes()).hexdigest(),
        "dev_sha256": sha256((args.out / "dev.jsonl").read_bytes()).hexdigest(),
    }
    (args.out / "selection-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
