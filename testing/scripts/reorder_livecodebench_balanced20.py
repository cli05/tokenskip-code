"""Put a 10-easy/5-medium/5-hard subset first in the pinned 100-problem set."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path


QUOTAS = {
    "easy": {"leetcode": 5, "atcoder": 5},
    "medium": {"leetcode": 3, "atcoder": 2},
    "hard": {"leetcode": 2, "atcoder": 3},
}


def read_jsonl(path):
    with path.open("rb") as stream:
        return [(line.rstrip(b"\r\n"), json.loads(line)) for line in stream if line.strip()]


def write_bytes_atomic(path, content):
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(content)
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.repo
    manifest_path = root / "testing/configs/livecodebench-final100.json"
    all_dir = root / "testing/datasets/livecodebench-final100"
    subset_dir = root / "testing/datasets/livecodebench-balanced20"
    subset_manifest_path = root / "testing/configs/livecodebench-balanced20.json"
    manifest = json.loads(manifest_path.read_text())
    prompts = read_jsonl(all_dir / "prompts.jsonl")
    tests = read_jsonl(all_dir / "test.jsonl")
    if len(prompts) != 100 or len(tests) != 100 or len(manifest["problems"]) != 100:
        raise ValueError("Expected exactly 100 pinned prompts, tests, and hashes")
    ids = [str(row["question_id"]) for _, row in prompts]
    if len(set(ids)) != 100 or set(ids) != set(manifest["problems"]):
        raise ValueError("Prompt IDs differ from pinned manifest")
    rows = {}
    for line, row in tests:
        key = str(row["question_id"])
        if key in rows or sha256(line).hexdigest() != manifest["problems"].get(key):
            raise ValueError(f"Duplicate or changed official test row: {key}")
        rows[key] = (line, row)
    if set(rows) != set(ids):
        raise ValueError("Test IDs differ from pinned manifest")
    prompts_by_id = {str(row["question_id"]): line for line, row in prompts}
    chosen = [key for difficulty, platform_counts in QUOTAS.items()
              for platform, count in platform_counts.items()
              for key in [key for key in ids if rows[key][1]["difficulty"] == difficulty
                          and rows[key][1]["platform"] == platform][:count]]
    if (len(chosen) != 20
            or Counter(rows[key][1]["difficulty"] for key in chosen) !=
            {difficulty: sum(counts.values()) for difficulty, counts in QUOTAS.items()}
            or Counter(rows[key][1]["platform"] for key in chosen) !=
            {"leetcode": 10, "atcoder": 10}):
        raise ValueError("Unable to fill the requested difficulty quotas")
    ordered = chosen + [key for key in ids if key not in set(chosen)]
    manifest["problems"] = {key: manifest["problems"][key] for key in ordered}
    manifest["selection"]["presentation_order"] = "Balanced 20 first; remaining 80 retain prior relative order"
    manifest["selection"]["balanced_first20_ids"] = chosen
    subset_manifest = {key: manifest[key] for key in
                       ("grader_commit", "dataset", "dataset_revision", "release", "shard")}
    subset_manifest["problems"] = {key: manifest["problems"][key] for key in chosen}
    subset_manifest["subset"] = {
        "source_manifest": "testing/configs/livecodebench-final100.json",
        "rule": "First IDs in each platform/difficulty stratum of the pinned 100 prompt order",
        "difficulty_counts": {difficulty: sum(counts.values()) for difficulty, counts in QUOTAS.items()},
        "platform_difficulty_counts": QUOTAS,
        "question_ids": chosen,
    }
    subset_dir.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(manifest_path, (json.dumps(manifest, indent=2) + "\n").encode())
    write_bytes_atomic(all_dir / "prompts.jsonl", b"".join(prompts_by_id[key] + b"\n" for key in ordered))
    write_bytes_atomic(all_dir / "test.jsonl", b"".join(rows[key][0] + b"\n" for key in ordered))
    subset_manifest_path.write_text(json.dumps(subset_manifest, indent=2) + "\n")
    (subset_dir / "prompts.jsonl").write_bytes(
        b"".join(prompts_by_id[key] + b"\n" for key in chosen))
    (subset_dir / "test.jsonl").write_bytes(
        b"".join(rows[key][0] + b"\n" for key in chosen))
    print("Balanced first 20:", ",".join(chosen))


if __name__ == "__main__":
    main()
