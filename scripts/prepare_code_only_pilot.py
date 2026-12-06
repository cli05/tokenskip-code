"""Render code-only targets and matching prompts for the existing Nemotron split."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import statistics

from transformers import AutoTokenizer

from build_nemotron_pilot import read_jsonl
from select_nemotron_pilot import TOKEN_LIMIT, write_jsonl


def code_chat(row):
    return [
        {
            "role": "user",
            "content": "Solve this programming problem in Python. Return only the final Python code block.\n\n" + row["question"],
        },
        {"role": "assistant", "content": f"```python\n{row['code'].rstrip()}\n```"},
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/nemotron-pilot"))
    parser.add_argument("--model", type=Path, default=Path(".audit/models/qwen-mlx-4bit"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    args.out.mkdir(parents=True, exist_ok=True)
    splits = {"train": args.data / "train.jsonl", "valid": args.data / "dev.jsonl"}
    ids, manifest = {}, {}
    for split, path in splits.items():
        rows = read_jsonl(path)
        ids[split] = {row["question_id"] for row in rows}
        expected = {"train": 61, "valid": 14}[split]
        if len(rows) != expected or len(ids[split]) != expected:
            raise ValueError(f"Expected {expected} unique {split} problems")
        examples, prompts, lengths = [], [], []
        for row in rows:
            messages = code_chat(row)
            prompt = tokenizer.apply_chat_template(messages[:1], tokenize=True, add_generation_prompt=True, return_dict=False)
            full = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False)
            target = full[len(prompt):]
            if full[:len(prompt)] != prompt or target.count(tokenizer.eos_token_id) != 1 or len(full) > TOKEN_LIMIT:
                raise ValueError(f"Invalid code-only target for {row['question_id']}")
            lengths.append(len(target))
            examples.append({"messages": messages})
            prompts.append({"question_id": row["question_id"], "prompt_ids": prompt})
        write_jsonl(args.out / f"{split}.jsonl", examples)
        manifest[split] = {
            "source_sha256": sha256(path.read_bytes()).hexdigest(), "n": expected,
            "target_tokens": sum(lengths), "median_target_tokens": statistics.median(lengths),
            "max_target_tokens": max(lengths),
        }
        if split == "valid":
            (args.out / "code-prompts.json").write_text(json.dumps({"0": prompts}) + "\n")
    if ids["train"] & ids["valid"]:
        raise ValueError("Training and development problem IDs overlap")
    (args.out / "data-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
