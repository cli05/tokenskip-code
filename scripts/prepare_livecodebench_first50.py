"""Pin the first N prompts and exact matching official test rows from final100."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    stage = args.stage
    if not 1 <= args.count <= 100:
        raise ValueError("Count must be 1 through 100")
    manifest = json.loads((stage / "manifest.json").read_text())
    prompts = [json.loads(line) for line in (stage / "prompts.jsonl").read_text().splitlines()]
    if len(prompts) != 100 or len({str(row["question_id"]) for row in prompts}) != 100:
        raise ValueError("Expected 100 unique prompts")
    ids = [str(row["question_id"]) for row in prompts[:args.count]]
    if set(ids) != set(list(manifest["problems"])[:args.count]):
        raise ValueError("Prompt order differs from pinned manifest")
    selected = {}
    with (stage / "test.jsonl").open("rb") as stream:
        for line in stream:
            key = str(json.loads(line)["question_id"])
            if key in ids:
                if key in selected or sha256(line.rstrip(b"\r\n")).hexdigest() != manifest["problems"][key]:
                    raise ValueError(f"Duplicate or changed official test row: {key}")
                selected[key] = line
    if set(selected) != set(ids):
        raise ValueError("Missing official test rows")
    subset = stage / f"first{args.count}"
    subset.mkdir(exist_ok=True)
    manifest["problems"] = {key: manifest["problems"][key] for key in ids}
    manifest["subset"] = f"First {args.count} prompts of the pinned final100 order"
    (subset / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (subset / "test.jsonl").open("wb") as stream:
        for key in ids:
            stream.write(selected[key])
    with (subset / "prompts.jsonl").open("w", encoding="utf-8") as stream:
        for row in prompts[:args.count]:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Pinned first {len(ids)} IDs and official test rows in {subset}")


if __name__ == "__main__":
    main()
