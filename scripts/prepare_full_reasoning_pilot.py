"""Extract the original 100%-retention chat messages for the matched Qwen pilot."""

import argparse
from pathlib import Path

from build_nemotron_pilot import read_jsonl
from select_nemotron_pilot import TOKEN_LIMIT, formatted_tokens, load_chat_format, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/nemotron-pilot"))
    parser.add_argument("--cache", type=Path, default=Path(".audit"))
    parser.add_argument("--out", type=Path, default=Path("runs/full-reasoning-qwen-pilot/sft"))
    args = parser.parse_args()

    train = read_jsonl(args.data / "train.jsonl")
    dev = read_jsonl(args.data / "dev.jsonl")
    if len(train) != 61 or len(dev) != 14:
        raise ValueError("Expected the original 61 training and 14 development examples")
    if {row["question_id"] for row in train} & {row["question_id"] for row in dev}:
        raise ValueError("Training and development problem IDs overlap")

    tokenizer, template = load_chat_format(args.cache)
    lengths = []
    for row in train + dev:
        messages = row["messages"]
        length = formatted_tokens(tokenizer, template, messages)
        if "Reasoning retention: 100%." not in messages[0]["content"]:
            raise ValueError(f"Expected the 100% retention prompt for {row['question_id']}")
        if length != row["formatted_tokens"] or length > TOKEN_LIMIT:
            raise ValueError(f"Unexpected formatted length for {row['question_id']}: {length}")
        lengths.append(length)

    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "train.jsonl", ({"messages": row["messages"]} for row in train))
    write_jsonl(args.out / "valid.jsonl", ({"messages": row["messages"]} for row in dev))
    print(f"Prepared {len(train)} training examples and {len(dev)} validation examples.")
    print(f"Formatted training tokens: {sum(lengths[:len(train)]):,}.")


if __name__ == "__main__":
    main()
