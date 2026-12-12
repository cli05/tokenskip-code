"""Prepare full-reasoning SFT with the default tagless generation format."""

# Allow direct execution from either source directory.
import sys as _tokenskip_sys
from pathlib import Path as _tokenskip_path
_tokenskip_root = _tokenskip_path(__file__).resolve().parents[2]
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "training" / "scripts"))
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "testing" / "scripts"))

import argparse
from pathlib import Path

from build_nemotron_pilot import read_jsonl
from pilot_inference_prompt import no_tags_training_messages
from select_nemotron_pilot import TOKEN_LIMIT, formatted_tokens, load_chat_format, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/nemotron-pilot"))
    parser.add_argument("--cache", type=Path, default=Path(".audit"))
    parser.add_argument("--out", type=Path, default=Path("runs/full-reasoning-qwen-pilot/sft"))
    parser.add_argument("--legacy-tagged", action="store_true",
                        help="Reproduce the original tagged training targets")
    args = parser.parse_args()

    train = read_jsonl(args.data / "train.jsonl")
    dev = read_jsonl(args.data / "dev.jsonl")
    if not train or not dev or len({row["question_id"] for row in train}) != len(train) or \
            len({row["question_id"] for row in dev}) != len(dev):
        raise ValueError("Expected nonempty splits with unique problem IDs")
    if {row["question_id"] for row in train} & {row["question_id"] for row in dev}:
        raise ValueError("Training and development problem IDs overlap")

    tokenizer, template = load_chat_format(args.cache)
    prepared = []
    lengths = []
    for row in train + dev:
        original = row["messages"]
        original_length = formatted_tokens(tokenizer, template, original)
        if "Reasoning retention: 100%." not in original[0]["content"]:
            raise ValueError(f"Expected the 100% retention source prompt for {row['question_id']}")
        if original_length != row["formatted_tokens"] or original_length > TOKEN_LIMIT:
            raise ValueError(f"Unexpected source length for {row['question_id']}: {original_length}")
        messages = original if args.legacy_tagged else no_tags_training_messages(
            row["question"], row["reasoning"], row["code"], 100
        )
        length = formatted_tokens(tokenizer, template, messages)
        if length > TOKEN_LIMIT:
            raise ValueError(f"Training format exceeds context for {row['question_id']}: {length}")
        prepared.append({"messages": messages})
        lengths.append(length)

    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "train.jsonl", prepared[:len(train)])
    write_jsonl(args.out / "valid.jsonl", prepared[len(train):])
    print(f"Prepared {len(train)} training examples and {len(dev)} validation examples.")
    print(f"Formatted training tokens: {sum(lengths[:len(train)]):,}.")


if __name__ == "__main__":
    main()
