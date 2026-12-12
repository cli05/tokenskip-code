"""Generate one seeded sampled Qwen3.5 answer for each fixed eval50 problem."""

import argparse
import json
from pathlib import Path
import time

import torch
from peft import PeftModel
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

from pilot_inference_prompt import no_tags_messages


def code_messages(question):
    return [{"role": "user", "content": (
        "Solve this programming problem in Python. Return only the final Python code block.\n\n"
        + question
    )}]


def read(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--prompt", choices=("code", "ratio40", "ratio60", "ratio80", "ratio100"), default="ratio100")
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=577)
    parser.add_argument("--cap", type=int, default=4096)
    parser.add_argument("--expected-problems", type=int, default=50)
    parser.add_argument("--max-problems", type=int)
    args = parser.parse_args()
    rows = read(args.dev)
    if len(rows) != args.expected_problems or len({r["question_id"] for r in rows}) != args.expected_problems:
        raise ValueError(f"Expected {args.expected_problems} unique test problems")
    if args.max_problems is None:
        args.max_problems = args.expected_problems
    if not 1 <= args.max_problems <= args.expected_problems:
        raise ValueError(f"Expected 1 to {args.expected_problems} problems")
    rows = rows[:args.max_problems]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        device_map={"": 0}, dtype=torch.bfloat16, low_cpu_mem_usage=True,
        local_files_only=True, use_kernels=False,
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    model.eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    existing = read(args.out) if args.out.exists() else []
    if [r["question_id"] for r in existing] != [r["question_id"] for r in rows[:len(existing)]]:
        raise ValueError("Resume file has a different problem order")
    if any(r["prompt"] != args.prompt or r["cap"] != args.cap or r["seed"] != args.seed + i
           for i, r in enumerate(existing)):
        raise ValueError("Resume file has different prompt, cap, or seed settings")
    print(f"Resuming {len(existing)}/{len(rows)}", flush=True)
    eos = tokenizer.eos_token_id
    with args.out.open("a", encoding="utf-8") as stream:
        for index, row in enumerate(rows[len(existing):], start=len(existing)):
            rendered = tokenizer.apply_chat_template(
                code_messages(row["question"]) if args.prompt == "code"
                else no_tags_messages(row["question"], int(args.prompt.removeprefix("ratio"))), tokenize=False,
                add_generation_prompt=True, enable_thinking=False,
            )
            prompt = tokenizer(rendered, add_special_tokens=False)["input_ids"]
            inputs = torch.tensor([prompt], dtype=torch.long, device="cuda")
            torch.manual_seed(args.seed + index)
            torch.cuda.manual_seed_all(args.seed + index)
            torch.cuda.synchronize()
            started = time.monotonic()
            with torch.inference_mode():
                output = model.generate(
                    inputs, do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                    max_new_tokens=args.cap, eos_token_id=eos,
                    pad_token_id=tokenizer.pad_token_id or eos,
                    use_cache=True,
                )
            torch.cuda.synchronize()
            seconds = time.monotonic() - started
            tokens = output[0, len(prompt):].tolist()
            record = {
                "question_id": row["question_id"], "prompt": args.prompt,
                "cap": args.cap, "effective_limit": args.cap,
                "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                "seed": args.seed + index,
                "prompt_tokens": len(prompt), "generated_tokens": len(tokens),
                "total_tokens": len(prompt) + len(tokens),
                "latency_seconds": seconds, "amortized_seconds_per_problem": seconds,
                "finish_reason": "stop" if tokens and tokens[-1] == eos else "length",
                "text": tokenizer.decode(tokens, skip_special_tokens=True),
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"Saved {index + 1}/{len(rows)} tokens={len(tokens)} seconds={seconds:.1f}", flush=True)


if __name__ == "__main__":
    main()
