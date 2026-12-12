"""Make provisional code-aware keep/drop labels with the frozen Qwen 3B model.

The teacher chooses 20-word reasoning blocks to keep using the problem and final
code. Labels are exploratory and later replaceable with a stronger teacher.
"""

# Allow direct execution from either source directory.
import sys as _tokenskip_sys
from pathlib import Path as _tokenskip_path
_tokenskip_root = _tokenskip_path(__file__).resolve().parents[2]
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "training" / "scripts"))
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "testing" / "scripts"))

import argparse
import json
from pathlib import Path
import re

from pilot_decode import greedy_batch


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def spans_for(text):
    start = 0
    for word in re.finditer(r"\S+", text):
        yield start, word.start(), word.end()
        start = word.end()

BLOCK_WORDS = 20
GROUP_BLOCKS = 16


def blocks_for(text):
    words = list(spans_for(text))
    blocks = []
    for start in range(0, len(words), BLOCK_WORDS):
        subset = words[start:start + BLOCK_WORDS]
        blocks.append(text[subset[0][0]:subset[-1][2]].strip())
    return words, blocks


def prompt(row, group):
    indexed = "\n".join(f"{i}: {value}" for i, value in enumerate(group))
    return [{"role": "user", "content": (
        "Select the reasoning blocks most necessary to preserve the algorithm, constraints, "
        "variable dependencies, and edge cases that support the final code. "
        f"Keep about {round(len(group) * 0.6)} of the {len(group)} blocks. "
        "Reply with ONLY their comma-separated integer indices (0-based), no other text.\n\n"
        f"Problem:\n{row['question']}\n\nFinal Python code:\n{row['code']}\n\n"
        f"Reasoning blocks:\n{indexed}"
    )}]


def fallback_order(group, row):
    important = set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", row["question"] + " " + row["code"]))
    return sorted(range(len(group)), key=lambda i: (
        -len(set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", group[i])) & important), i
    ))


def choose(text, group, row):
    seen = []
    for token in re.findall(r"\b\d+\b", text):
        value = int(token)
        if 0 <= value < len(group) and value not in seen:
            seen.append(value)
    valid = bool(seen)
    target = max(1, round(len(group) * 0.6))
    order = seen + [i for i in fallback_order(group, row) if i not in seen]
    return set(order[:target]), valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import mlx.core as mx
    from mlx_lm import load
    if not mx.is_available(mx.gpu):
        raise RuntimeError("Qwen labeling requires a GPU")
    mx.set_default_device(mx.gpu)
    model, tokenizer = load(str(args.model))
    model.eval()
    args.out.mkdir(parents=True, exist_ok=True)
    counts = {"groups": 0, "teacher_parse_valid": 0, "teacher_parse_fallback": 0}
    for split, filename in (("train", "train.jsonl"), ("dev", "dev.jsonl")):
        rows = read_jsonl(args.data / filename)
        output = []
        for index, row in enumerate(rows, 1):
            words, blocks = blocks_for(row["reasoning"])
            if not words or not blocks:
                raise ValueError(f"Empty reasoning: {row['question_id']}")
            groups = [blocks[i:i + GROUP_BLOCKS] for i in range(0, len(blocks), GROUP_BLOCKS)]
            prompts = [tokenizer.apply_chat_template(prompt(row, group), tokenize=True,
                       add_generation_prompt=True, return_dict=False, enable_thinking=False)
                       for group in groups]
            if max(map(len, prompts)) > 16384:
                raise ValueError(f"Teacher prompt exceeds 16,384 tokens: {row['question_id']}")
            generated = []
            for start in range(0, len(prompts), 4):
                generated.extend(greedy_batch(model, tokenizer, prompts[start:start + 4],
                                              [256] * len(prompts[start:start + 4]), 4))
            selected = set()
            for group_index, (group, (tokens, _)) in enumerate(zip(groups, generated, strict=True)):
                picked, valid = choose(tokenizer.decode(tokens), group, row)
                counts["groups"] += 1
                counts["teacher_parse_valid" if valid else "teacher_parse_fallback"] += 1
                selected.update(group_index * GROUP_BLOCKS + i for i in picked)
            keep = [int(i // BLOCK_WORDS in selected) for i in range(len(words))]
            output.append({"question_id": row["question_id"], "reasoning": row["reasoning"],
                           "keep_words": keep, "teacher": "Qwen/Qwen2.5-Coder-3B-Instruct",
                           "block_words": BLOCK_WORDS, "target_retention": 0.6})
            if index % 10 == 0 or index == len(rows):
                print(f"{split}: labeled {index}/{len(rows)}", flush=True)
        write_jsonl(args.out / f"{split}-labels.jsonl", output)
    counts["valid_parse_fraction"] = counts["teacher_parse_valid"] / counts["groups"]
    (args.out / "teacher-summary.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts, indent=2), flush=True)
    if counts["valid_parse_fraction"] < 0.8:
        raise RuntimeError("Too many Qwen labels needed fallback; adapted training stopped")


if __name__ == "__main__":
    main()
