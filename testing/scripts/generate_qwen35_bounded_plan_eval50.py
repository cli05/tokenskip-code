"""Evaluate one Qwen3.5 code answer after a 256-token plan call."""

import argparse
import json
from pathlib import Path
import time

import torch
from peft import PeftModel
from transformers import (
    AutoTokenizer,
    BitsAndBytesConfig,
    Qwen3_5ForConditionalGeneration,
    StoppingCriteria,
    StoppingCriteriaList,
)


class ClosedPythonFence(StoppingCriteria):
    """Stop the code call when it closes its prefilled Python fence."""

    def __init__(self, tokenizer, prompt_length):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores, **kwargs):
        tail = self.tokenizer.decode(
            input_ids[0, max(self.prompt_length, input_ids.shape[-1] - 32):],
            skip_special_tokens=True,
        )
        return "\n```" in tail


def read(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def render(tokenizer, messages, *, code_prefix=False):
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )
    if code_prefix:
        text += "```python\n"
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def generate(model, tokenizer, prompt, *, seed, limit, stop_on_fence=False):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    inputs = torch.tensor([prompt], dtype=torch.long, device="cuda")
    torch.cuda.synchronize()
    started = time.monotonic()
    options = dict(
        do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
        max_new_tokens=limit, eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        use_cache=True,
    )
    if stop_on_fence:
        options["stopping_criteria"] = StoppingCriteriaList(
            [ClosedPythonFence(tokenizer, len(prompt))]
        )
    with torch.inference_mode():
        output = model.generate(inputs, **options)
    torch.cuda.synchronize()
    seconds = time.monotonic() - started
    tokens = output[0, len(prompt):].tolist()
    return tokens, seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=577)
    parser.add_argument("--plan-cap", type=int, default=256)
    parser.add_argument("--cap", type=int, default=4096)
    parser.add_argument("--expected-problems", type=int, default=50)
    parser.add_argument("--max-problems", type=int)
    args = parser.parse_args()
    if not 0 < args.plan_cap < args.cap:
        raise ValueError("Plan cap must be positive and below the total generation cap")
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
    if args.adapter is not None:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    model.eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    existing = read(args.out) if args.out.exists() else []
    if [r["question_id"] for r in existing] != [r["question_id"] for r in rows[:len(existing)]]:
        raise ValueError("Resume file has a different problem order")
    if any(r["plan_cap"] != args.plan_cap or r["cap"] != args.cap or r["seed"] != args.seed + i
           for i, r in enumerate(existing)):
        raise ValueError("Resume file has different plan cap, total cap, or seed")
    print(f"Resuming {len(existing)}/{len(rows)}", flush=True)
    with args.out.open("a", encoding="utf-8") as stream:
        for index, row in enumerate(rows[len(existing):], start=len(existing)):
            question = row["question"]
            plan_messages = [{"role": "user", "content": (
                "Solve this programming problem in Python. Write only a concise algorithm plan; "
                "do not write code. Limit the plan to 256 tokens.\n\n" + question
            )}]
            plan_prompt = render(tokenizer, plan_messages)
            plan_tokens, plan_seconds = generate(
                model, tokenizer, plan_prompt, seed=args.seed + index,
                limit=args.plan_cap,
            )
            plan = tokenizer.decode(plan_tokens, skip_special_tokens=True).strip()
            code_messages = [
                *plan_messages,
                {"role": "assistant", "content": plan},
                {"role": "user", "content": (
                    "Using that plan, output only the final Python solution code. "
                    "Continue the Python code block that has already begun; close it and stop."
                )},
            ]
            code_prompt = render(tokenizer, code_messages, code_prefix=True)
            code_limit = args.cap - len(plan_tokens)
            code_tokens, code_seconds = generate(
                model, tokenizer, code_prompt, seed=args.seed + 10000 + index,
                limit=code_limit, stop_on_fence=True,
            )
            code_tail = tokenizer.decode(code_tokens, skip_special_tokens=True)
            code_text = "```python\n" + code_tail
            code_closed = "\n```" in code_tail
            record = {
                "question_id": row["question_id"], "prompt": "bounded-plan-256-code",
                "cap": args.cap, "effective_limit": args.cap, "plan_cap": args.plan_cap,
                "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                "seed": args.seed + index, "code_seed": args.seed + 10000 + index,
                "plan_prompt_tokens": len(plan_prompt), "code_prompt_tokens": len(code_prompt),
                "plan_generated_tokens": len(plan_tokens), "code_generated_tokens": len(code_tokens),
                "prompt_tokens": len(plan_prompt) + len(code_prompt),
                "generated_tokens": len(plan_tokens) + len(code_tokens),
                "total_tokens": len(plan_prompt) + len(code_prompt) + len(plan_tokens) + len(code_tokens),
                "plan_latency_seconds": plan_seconds, "code_latency_seconds": code_seconds,
                "latency_seconds": plan_seconds + code_seconds,
                "amortized_seconds_per_problem": plan_seconds + code_seconds,
                "plan_finish_reason": "length" if len(plan_tokens) == args.plan_cap else "stop",
                "finish_reason": "length" if len(code_tokens) == code_limit and not code_closed else "stop",
                "code_fence_closed": code_closed,
                "plan_text": plan, "text": code_text,
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"Saved {index + 1}/{len(rows)} plan={len(plan_tokens)} code={len(code_tokens)} "
                  f"closed={code_closed} seconds={plan_seconds + code_seconds:.1f}", flush=True)


if __name__ == "__main__":
    main()
