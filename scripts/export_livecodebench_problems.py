"""Export prompt-only questions for Scholar from a pinned LiveCodeBench slice."""

import argparse
import json
from pathlib import Path

from evaluate_livecodebench import load_problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    problems = load_problems(args.dataset, manifest["problems"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for key in manifest["problems"]:
            row = problems[key]
            question = row["question_content"].rstrip()
            if row["starter_code"].strip():
                question += "\n\nComplete the following Python starter code. Keep its class and method signature.\n\n"
                question += f"```python\n{row['starter_code'].rstrip()}\n```"
            else:
                question += "\n\nRead input from standard input and write the answer to standard output."
            stream.write(json.dumps({"question_id": key, "question": question}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
