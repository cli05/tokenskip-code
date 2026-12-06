"""Export the exact Qwen dev prompts for generation on Scholar."""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from build_nemotron_pilot import read_jsonl
from prepare_pruning_pilot import messages_at

CONCISE_INSTRUCTION = (
    "Solve this programming problem in Python. Briefly state the algorithm and its time complexity "
    "in at most three sentences inside <reasoning> tags. Then give one final Python code block and stop. "
    "Put any code only in the final block."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, default=Path("data/nemotron-pilot/dev.jsonl"))
    parser.add_argument("--model", type=Path, default=Path(".audit/models/qwen-mlx-4bit"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--concise", action="store_true", help="Export the shared concise reasoning prompt")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rows = read_jsonl(args.dev)
    if len(rows) != 14 or len({row["question_id"] for row in rows}) != 14:
        raise ValueError("Expected the original 14 unique dev problems")
    prompts = {}
    for retention in ((0,) if args.concise else (60, 100)):
        examples = []
        for row in rows:
            if args.concise:
                messages = [{"role": "user", "content": CONCISE_INSTRUCTION + "\n\n" + row["question"]}]
            else:
                messages = messages_at(row, "", retention)[:1]
            examples.append({
                "question_id": row["question_id"],
                "prompt_ids": tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    return_dict=False, enable_thinking=False,
                ),
            })
        prompts[retention] = examples
    args.out.write_text(json.dumps(prompts, indent=2) + "\n")


if __name__ == "__main__":
    main()
