"""Create assistant-masked SFT targets with the frozen LLMLingua-2 scorer."""

# Allow direct execution from either source directory.
import sys as _tokenskip_sys
from pathlib import Path as _tokenskip_path
_tokenskip_root = _tokenskip_path(__file__).resolve().parents[2]
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "training" / "scripts"))
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "testing" / "scripts"))

import argparse
from bisect import bisect_right
from collections import Counter
import json
from math import floor, isfinite
from pathlib import Path
import random
import re
import statistics

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from build_nemotron_pilot import read_jsonl
from pilot_inference_prompt import no_tags_training_messages
from select_nemotron_pilot import chat_messages, load_chat_format, formatted_tokens, write_jsonl

RETENTIONS = (100, 80, 60, 40)
PIECE = re.compile(r"\S+")


def spans_for(text):
    words = list(PIECE.finditer(text))
    # Leading whitespace belongs to each word so the result is an ordered subsequence.
    start = 0
    for word in words:
        yield start, word.start(), word.end()
        start = word.end()


class FrozenScorer:
    def __init__(self, path, **model_kwargs):
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        torch.set_num_threads(4)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
        self.model = AutoModelForTokenClassification.from_pretrained(
            path, local_files_only=True, **model_kwargs
        )
        self.model.eval().to(self.device)

    @torch.inference_mode()
    def ranks(self, text, spans):
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                                 verbose=False)
        ids = encoded["input_ids"]
        width = self.model.config.max_position_embeddings - 2
        stride = width - 64
        starts = list(range(0, max(len(ids) - width + 1, 1), stride))
        if starts[-1] + width < len(ids):
            starts.append(len(ids) - width)

        scores = [0.0] * len(ids)
        coverage = [0] * len(ids)
        for i in range(0, len(starts), 8):
            batch_starts = starts[i:i + 8]
            windows = [[self.tokenizer.cls_token_id, *ids[s:s + width], self.tokenizer.sep_token_id]
                       for s in batch_starts]
            batch = self.tokenizer.pad({"input_ids": windows}, return_tensors="pt").to(self.device)
            # LLMLingua-2 uses the softmax probability of class 1 as keep score.
            keep = self.model(**batch).logits.float().softmax(dim=-1)[:, :, 1].cpu().tolist()
            for start, window, probabilities in zip(batch_starts, windows, keep, strict=True):
                for j, p in enumerate(probabilities[1:len(window) - 1], start):
                    if not isfinite(p):
                        raise ValueError("Nonfinite compressor score")
                    scores[j] += p
                    coverage[j] += 1

        ends = [end for _, _, end in spans]
        means = [[] for _ in spans]
        for (begin, end), score, count in zip(encoded["offset_mapping"], scores, coverage, strict=True):
            word = bisect_right(ends, begin)
            if word < len(spans) and end > spans[word][1] and count:
                means[word].append(score / count)
        return sorted(range(len(spans)), key=lambda i: (-(statistics.mean(means[i]) if means[i] else 0), i))


def prune(text, scorer, generator, retention):
    def count(value):
        return len(generator.encode(value, add_special_tokens=False).ids)

    original = count(text)
    if retention == 100:
        return text, original, original

    spans = list(spans_for(text))
    rank = scorer.ranks(text, spans)
    target = max(1, floor(original * retention / 100))

    def build(n):
        return "".join(text[spans[i][0]:spans[i][2]] for i in sorted(rank[:n])).strip()

    # Measure the actual reconstructed string, since pruning changes BPE boundaries.
    lo, hi = 0, len(rank)
    result, length = "", 0
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = build(mid)
        n = count(candidate)
        if n <= target:
            result, length = candidate, n
            lo = mid + 1
        else:
            hi = mid - 1
    if not result or length > target:
        raise ValueError(f"Unable to fit nonempty pruned reasoning under {target} tokens")
    return result, original, length


def messages_at(row, reasoning, retention):
    messages = chat_messages(row["question"], reasoning, row["code"])
    messages[0]["content"] = messages[0]["content"].replace(
        "Reasoning retention: 100%.", f"Reasoning retention: {retention}%.", 1
    )
    return messages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/nemotron-pilot"))
    parser.add_argument("--cache", type=Path, default=Path(".audit"))
    parser.add_argument("--compressor", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=577)
    parser.add_argument("--legacy-tagged", action="store_true",
                        help="Reproduce the original tagged training targets")
    args = parser.parse_args()
    train, dev = (read_jsonl(args.data / f"{split}.jsonl") for split in ("train", "dev"))
    if {r["question_id"] for r in train} & {r["question_id"] for r in dev}:
        raise ValueError("Training and development problems overlap")
    scorer = FrozenScorer(args.compressor)
    tokenizer, template = load_chat_format(args.cache)
    ratios = [RETENTIONS[i % len(RETENTIONS)] for i in range(len(train))]
    random.Random(args.seed).shuffle(ratios)
    out, stats = [], []
    for i, (row, retention) in enumerate(zip(train, ratios, strict=True), 1):
        reasoning, original, retained = prune(row["reasoning"], scorer, tokenizer, retention)
        if "<|im_" in reasoning or "<reasoning>" in reasoning or "</reasoning>" in reasoning:
            raise ValueError(f"Training trace contains reserved tags: {row['question_id']}")
        messages = (messages_at(row, reasoning, retention) if args.legacy_tagged else
                    no_tags_training_messages(row["question"], reasoning, row["code"], retention))
        length = formatted_tokens(tokenizer, template, messages)
        if length > 8192:
            raise ValueError(f"Pruned row exceeds context: {row['question_id']}")
        out.append({"messages": messages})
        stats.append({
            "question_id": row["question_id"], "requested_retention": retention,
            "original_reasoning_tokens": original, "retained_reasoning_tokens": retained,
            "formatted_tokens": length,
        })
        if i % 10 == 0 or i == len(train):
            print(f"Formatted {i}/{len(train)} training traces", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "train.jsonl", out)
    valid = []
    for row in dev:
        messages = row["messages"] if args.legacy_tagged else no_tags_training_messages(
            row["question"], row["reasoning"], row["code"], 100
        )
        if formatted_tokens(tokenizer, template, messages) > 8192:
            raise ValueError(f"Validation row exceeds context: {row['question_id']}")
        valid.append({"messages": messages})
    write_jsonl(args.out / "valid.jsonl", valid)
    write_jsonl(args.out / "pruning-manifest.jsonl", stats)
    summary = {
        "checkpoint": str(args.compressor), "device": scorer.device, "seed": args.seed,
        "prompt_style": "legacy_tagged" if args.legacy_tagged else "no_tags",
        "train": len(train), "dev": len(dev), "counts": dict(Counter(ratios)),
        "max_formatted_train_tokens": max(x["formatted_tokens"] for x in stats),
        "train_formatted_tokens": sum(x["formatted_tokens"] for x in stats),
        "pruned_only_mean_actual_retention": statistics.mean(
            x["retained_reasoning_tokens"] / x["original_reasoning_tokens"]
            for x in stats if x["requested_retention"] != 100
        ),
    }
    (args.out / "pruning-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
