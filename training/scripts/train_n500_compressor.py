"""Fine-tune LLMLingua-2's keep/drop classifier on provisional Qwen labels."""

import argparse
from bisect import bisect_right
import json
from pathlib import Path
import random

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from build_nemotron_pilot import read_jsonl
from prepare_pruning_pilot import spans_for


def windows(path, tokenizer):
    result = []
    for row in read_jsonl(path):
        words = list(spans_for(row["reasoning"]))
        labels = row["keep_words"]
        if len(words) != len(labels) or not all(value in (0, 1) for value in labels):
            raise ValueError(f"Invalid keep labels for {row['question_id']}")
        ends = [item[2] for item in words]
        encoded = tokenizer(row["reasoning"], add_special_tokens=True,
                            return_offsets_mapping=True, return_overflowing_tokens=True,
                            truncation=True, max_length=512, stride=64)
        for ids, mask, offsets in zip(encoded["input_ids"], encoded["attention_mask"],
                                      encoded["offset_mapping"], strict=True):
            target = []
            for begin, end in offsets:
                index = bisect_right(ends, begin)
                if begin == end or index >= len(words) or end <= words[index][1]:
                    target.append(-100)
                else:
                    target.append(labels[index])
            result.append((ids, mask, target))
    if not result:
        raise ValueError(f"No labeled windows in {path}")
    return result


def batches(items, batch_size, tokenizer, device):
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        width = max(len(item[0]) for item in chunk)
        ids = [x[0] + [tokenizer.pad_token_id] * (width - len(x[0])) for x in chunk]
        masks = [x[1] + [0] * (width - len(x[1])) for x in chunk]
        labels = [x[2] + [-100] * (width - len(x[2])) for x in chunk]
        yield (torch.tensor(ids, device=device), torch.tensor(masks, device=device),
               torch.tensor(labels, device=device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(577)
    random.seed(577)
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(args.base, local_files_only=True)
    if model.config.num_labels != 2:
        raise ValueError("Expected binary keep/drop checkpoint")
    train = windows(args.labels / "train-labels.jsonl", tokenizer)
    dev = windows(args.labels / "dev-labels.jsonl", tokenizer)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    summary = {"teacher": "Qwen/Qwen2.5-Coder-3B-Instruct", "train_windows": len(train),
               "dev_windows": len(dev), "epochs": 2, "batch_size": 8, "device": device}
    for epoch in range(2):
        random.Random(577 + epoch).shuffle(train)
        model.train()
        losses = []
        for step, (ids, mask, labels) in enumerate(batches(train, 8, tokenizer, device), 1):
            optimizer.zero_grad(set_to_none=True)
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            if step % 100 == 0:
                checkpoint = args.out / f"epoch-{epoch+1}-step-{step}"
                checkpoint.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(checkpoint, safe_serialization=True)
                tokenizer.save_pretrained(checkpoint)
                print(f"Saved intermediate compressor checkpoint: {checkpoint}", flush=True)
            if step % 50 == 0:
                print(f"epoch {epoch+1} step {step} loss {sum(losses[-50:])/min(50,len(losses)):.4f}", flush=True)
        summary[f"epoch_{epoch+1}_mean_loss"] = sum(losses) / len(losses)
        checkpoint = args.out / f"epoch-{epoch+1}-complete"
        checkpoint.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(checkpoint, safe_serialization=True)
        tokenizer.save_pretrained(checkpoint)
        print(f"Saved completed epoch checkpoint: {checkpoint}", flush=True)
    model.eval()
    tp = fp = fn = 0
    with torch.inference_mode():
        for ids, mask, labels in batches(dev, 8, tokenizer, device):
            pred = model(input_ids=ids, attention_mask=mask).logits.argmax(-1)
            valid = labels >= 0
            tp += ((pred == 1) & (labels == 1) & valid).sum().item()
            fp += ((pred == 1) & (labels == 0) & valid).sum().item()
            fn += ((pred == 0) & (labels == 1) & valid).sum().item()
    summary["dev_keep_precision"] = tp / (tp + fp) if tp + fp else 0
    summary["dev_keep_recall"] = tp / (tp + fn) if tp + fn else 0
    summary["dev_keep_f1"] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out, safe_serialization=True)
    tokenizer.save_pretrained(args.out)
    (args.out / "training-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
