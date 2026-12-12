"""Recover a shorter greedy budget from the same GPU's saved token stream."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-generations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cap", type=int, required=True,
                        help="Historical prefix budget; pass 2048 explicitly for the old comparison")
    args = parser.parse_args()
    if args.cap < 1:
        parser.error("--cap must be positive")
    args.out.mkdir(parents=True, exist_ok=True)

    for retention in (100, 60):
        filename = f"generations-{retention}.jsonl"
        records = [json.loads(line) for line in (args.from_generations / filename).read_text().splitlines()]
        if len(records) != 14:
            raise ValueError(f"Expected 14 complete records in {filename}")
        for record in records:
            if record["cap"] <= args.cap or record["retention"] != retention:
                raise ValueError(f"Unexpected budget or retention in {filename}")
            record["cap"] = args.cap
            if len(record["token_ids"]) >= args.cap:
                record["token_ids"] = record["token_ids"][:args.cap]
                record["finish_reason"] = "length"
        (args.out / filename).write_text("".join(json.dumps(record) + "\n" for record in records))


if __name__ == "__main__":
    main()
