"""Exercise the full LiveCodeBench path with three hand-written responses."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from tokenizers import Tokenizer

FIXTURES = {
    "abc392_a": ("a, b, c = sorted(map(int, input().split()))\nprint('Yes' if a * b == c else 'No')", "stop"),
    "abc399_a": ("print(0)", "stop"),
    "3704": ("class Solution:\n    def countPartitions(self, nums):\n"
             "        return len(nums) - 1 if sum(nums) % 2 == 0 else 0", "length"),
}
EXPECTED = {
    "abc392_a": (True, True),
    "abc399_a": (False, True),
    "3704": (True, False),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("testing/configs/livecodebench-smoke.json"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    generations = args.out / "smoke-generations.jsonl"
    report = args.out / "smoke-results.json"
    cap = 256
    with generations.open("w", encoding="utf-8") as stream:
        for question_id, (code, finish_reason) in FIXTURES.items():
            text = f"```python\n{code}\n```\n"
            if finish_reason == "length":
                text += "The solution above works by parity.\n" * cap
            ids = tokenizer.encode(text, add_special_tokens=False).ids[:cap]
            if (len(ids) == cap) != (finish_reason == "length"):
                raise ValueError(f"Fixture budget mismatch for {question_id}")
            stream.write(json.dumps({
                "question_id": question_id, "token_ids": ids,
                "cap": cap, "finish_reason": finish_reason,
            }) + "\n")

    subprocess.run([
        sys.executable, str(Path(__file__).with_name("evaluate_livecodebench.py")),
        "--manifest", str(args.manifest), "--dataset", str(args.dataset),
        "--generations", str(generations), "--tokenizer", str(args.tokenizer), "--output", str(report),
    ], check=True)
    result = json.loads(report.read_text())
    observed = {row["question_id"]: (row["passed"], row["clean_completion"]) for row in result["per_problem"]}
    if observed != EXPECTED:
        raise RuntimeError(f"Unexpected smoke results: {observed}")
    for question_id, (passed, clean) in observed.items():
        print(f"{question_id}: passed={passed}, clean_completion={clean}")
    print("All three LiveCodeBench smoke checks passed.")


if __name__ == "__main__":
    main()
