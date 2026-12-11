"""Train Qwen3.5-9B on a fixed 500-example chat SFT condition."""

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def prepare_examples(rows, tokenizer):
    examples = []
    for row in rows:
        messages = row["messages"]
        full = tokenizer.apply_chat_template(
            messages, tokenize=False, enable_thinking=False
        )
        prefix = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        if not full.startswith(prefix):
            raise ValueError("Training prompt is not a prefix of its target")
        encoded = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        labels = [
            -100 if start < len(prefix) else token
            for token, (start, _end) in zip(ids, encoded["offset_mapping"], strict=True)
        ]
        if not any(x != -100 for x in labels):
            raise ValueError("Empty assistant target")
        examples.append((ids, labels))
    return examples


def training_windows(ids, labels, window_size, overlap=512):
    """Cover every assistant target token once with bounded-context windows."""
    if len(ids) <= window_size:
        return [(ids, labels)]
    windows = []
    start = 0
    previous_end = 0
    while start < len(ids):
        end = min(start + window_size, len(ids))
        chunk_labels = labels[start:end].copy()
        if start < previous_end:
            chunk_labels[: previous_end - start] = [-100] * (previous_end - start)
        if any(label != -100 for label in chunk_labels):
            windows.append((ids[start:end], chunk_labels))
        if end == len(ids):
            break
        previous_end = end
        start = end - overlap
    if sum(label != -100 for _, chunk in windows for label in chunk) != sum(label != -100 for label in labels):
        raise ValueError("Target tokens were lost or duplicated during windowing")
    return windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=577)
    parser.add_argument("--smoke-longest", action="store_true")
    parser.add_argument("--max-window", type=int, default=4096)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    rows = read_jsonl(args.data)
    if len(rows) != 500:
        raise ValueError("Expected exactly the fixed 500 training examples")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    examples = prepare_examples(rows, tokenizer)
    windowed = [training_windows(ids, labels, args.max_window) for ids, labels in examples]
    order = list(range(len(examples)))
    random.Random(args.seed).shuffle(order)
    if args.smoke_longest:
        order = [max(order, key=lambda i: max(len(x[0]) for x in windowed[i]))]
        windowed[order[0]] = [max(windowed[order[0]], key=lambda x: len(x[0]))]
    print("Examples:", len(examples), "max_original_tokens:", max(len(x[0]) for x in examples),
          "max_window_tokens:", max(len(ids) for group in windowed for ids, _ in group), flush=True)

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, quantization_config=quant, device_map={"": 0},
        dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True,
        use_kernels=False,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    target_suffixes = (
        "self_attn.q_proj", "self_attn.v_proj",
        "linear_attn.in_proj_qkv", "linear_attn.out_proj",
    )
    targets = []
    for name, _module in model.named_modules():
        if not name.startswith("model.language_model.layers."):
            continue
        layer = int(name.split(".")[3])
        if layer >= 16 and name.endswith(target_suffixes):
            targets.append(name)
    if len(targets) != 32:
        raise ValueError(f"Expected 32 LoRA modules in the last 16 layers, got {len(targets)}")
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=targets,
    ))
    model.print_trainable_parameters()
    model.train()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=1e-4, weight_decay=0.01,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for step, index in enumerate(order, 1):
        windows = windowed[index]
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        losses = []
        for ids, labels in windows:
            batch = {
                "input_ids": torch.tensor([ids], dtype=torch.long, device="cuda"),
                "attention_mask": torch.ones((1, len(ids)), dtype=torch.long, device="cuda"),
                "labels": torch.tensor([labels], dtype=torch.long, device="cuda"),
            }
            loss = model(**batch, use_cache=False).loss
            (loss / len(windows)).backward()
            losses.append(loss.item())
            del batch, loss
            torch.cuda.empty_cache()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        print(json.dumps({
            "step": step, "row": index, "tokens": len(examples[index][0]),
            "windows": len(windows), "target_tokens": sum(x != -100 for x in examples[index][1]),
            "loss": round(sum(losses) / len(losses), 5),
            "seconds": round(time.monotonic() - started, 2),
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        }), flush=True)
        torch.cuda.empty_cache()
        if not args.smoke_longest and step % 50 == 0:
            model.save_pretrained(args.out / f"checkpoint-{step}")
    if not args.smoke_longest:
        model.save_pretrained(args.out / "final")


if __name__ == "__main__":
    main()
