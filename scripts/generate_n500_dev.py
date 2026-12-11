"""Save one Qwen response per JSONL programming problem.

Rows are flushed individually so an interrupted Slurm job can resume safely.
Input rows need unique ``question_id`` values and a ``question`` string.
"""

import argparse
import json
from pathlib import Path
import time

from pilot_inference_prompt import explain_verified_code_messages, no_tags_messages, short_trace_messages


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def code_messages(row):
    return [{
        "role": "user",
        "content": "Solve this programming problem in Python. Return only the final Python code block.\n\n" + row["question"],
    }]


def code_first_messages(row):
    return [{
        "role": "user",
        "content": (
            "Solve this programming problem in Python. Give the complete final "
            "Python code block first. Put any explanation after the code block.\n\n"
            + row["question"]
        ),
    }]


def prompt_messages(row, prompt):
    if prompt == "code":
        return code_messages(row)
    if prompt == "codefirst":
        return code_first_messages(row)
    if prompt == "explain-verified-code":
        return explain_verified_code_messages(row["question"], row["code"])
    if prompt == "short-trace":
        return short_trace_messages(row["question"])
    if prompt.startswith("short-ratio"):
        return short_trace_messages(row["question"], int(prompt.removeprefix("short-ratio")))
    return no_tags_messages(row["question"], int(prompt.removeprefix("ratio")))


def timed_generate_batch(model, tokenizer, prompts, limits, batch_size, temperature,
                         top_p, top_k, stop_at_code_fence=False):
    """Return tokens, stop reason, and wall latency for each batched request."""
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.sample_utils import make_sampler

    fence_ids = tokenizer.encode("\n```", add_special_tokens=False) if stop_at_code_fence else []
    stops = [[token] for token in tokenizer.eos_token_ids]
    if fence_ids:
        stops.append(fence_ids)
    generator = BatchGenerator(
        model, sampler=make_sampler(temp=temperature, top_p=top_p, top_k=top_k),
        stop_tokens=stops,
        completion_batch_size=batch_size, prefill_batch_size=min(batch_size, 4),
        prefill_step_size=512,
    )
    started = time.monotonic()
    ids = generator.insert(prompts, max_tokens=limits)
    tokens, results = {uid: [] for uid in ids}, {}
    try:
        while responses := generator.next_generated():
            now = time.monotonic()
            for response in responses:
                uid = response.uid
                if response.finish_reason != "stop":
                    tokens[uid].append(response.token)
                if response.finish_reason:
                    finish = response.finish_reason
                    matched = getattr(response, "match_sequence", None)
                    if fence_ids and matched is not None and list(matched) == fence_ids:
                        if len(fence_ids) > 1:
                            del tokens[uid][-(len(fence_ids) - 1):]
                        tokens[uid].extend(fence_ids)
                        finish = "code_fence_stop"
                    results[uid] = (tokens[uid], finish, now - started)
    finally:
        generator.close()
    return [results[uid] for uid in ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--prompt", required=True, choices=(
        "code", "ratio60", "ratio100", "codefirst", "short-trace",
        "short-ratio60", "short-ratio100", "explain-verified-code",
    ))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cap", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=577)
    args = parser.parse_args()
    if not 0 < args.cap <= 8192:
        parser.error("--cap must be between 1 and 8192")
    if not 0 <= args.temperature <= 2 or not 0 <= args.top_p <= 1 or args.top_k < 0:
        parser.error("Expected 0 <= temperature <= 2, 0 <= top-p <= 1, and top-k >= 0")

    import mlx.core as mx
    from mlx_lm import load

    if not mx.is_available(mx.gpu):
        raise RuntimeError("GPU required for generation")
    mx.set_default_device(mx.gpu)
    rows = read_jsonl(args.dev)
    ids = [row["question_id"] for row in rows]
    if not rows or len(set(ids)) != len(rows):
        raise ValueError("Expected nonempty data with unique question_id values")
    if any(not isinstance(row.get("question"), str) for row in rows):
        raise ValueError("Every row needs a question string")
    if args.prompt == "explain-verified-code" and any(
        not isinstance(row.get("code"), str) or not row["code"].strip() for row in rows
    ):
        raise ValueError("Explanation prompts require verified Python in the code field")
    model, tokenizer = load(str(args.model), adapter_path=str(args.adapter) if args.adapter else None)
    model.eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    existing = read_jsonl(args.out) if args.out.exists() else []
    if [r["question_id"] for r in existing] != ids[: len(existing)]:
        raise ValueError("Resume file has different problem order")
    if any(
        r["prompt"] != args.prompt or r["cap"] != args.cap
        or r.get("temperature", 0.0) != args.temperature
        or r.get("top_p", 0.0) != args.top_p
        or r.get("top_k", 0) != args.top_k
        or r.get("seed", 577) != args.seed
        for r in existing
    ):
        raise ValueError("Resume file has different settings")
    print(f"Resuming {args.out}: {len(existing)}/{len(rows)} complete", flush=True)

    with args.out.open("a", encoding="utf-8") as stream:
        for start in range(len(existing), len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            messages = [prompt_messages(row, args.prompt) for row in batch]
            prompts = [
                tokenizer.apply_chat_template(
                    m, tokenize=True, add_generation_prompt=True,
                    return_dict=False, enable_thinking=False,
                )
                for m in messages
            ]
            if args.prompt == "codefirst":
                prefix_ids = tokenizer.encode("```python\n", add_special_tokens=False)
                prompts = [prompt + prefix_ids for prompt in prompts]
            limits = [min(args.cap, 8192 - len(prompt)) for prompt in prompts]
            if min(limits) < 1:
                raise ValueError("A prompt leaves no room for generation")
            started = time.monotonic()
            mx.random.seed(args.seed + start)
            outputs = timed_generate_batch(
                model, tokenizer, prompts, limits, args.batch_size,
                args.temperature, args.top_p, args.top_k,
                stop_at_code_fence=args.prompt == "codefirst",
            )
            seconds = time.monotonic() - started
            for row, prompt, limit, (tokens, finish, latency) in zip(batch, prompts, limits, outputs, strict=True):
                stream.write(json.dumps({
                    "question_id": row["question_id"], "prompt": args.prompt,
                    "cap": args.cap, "effective_limit": limit,
                    "temperature": args.temperature, "top_p": args.top_p,
                    "top_k": args.top_k, "seed": args.seed,
                    "prompt_tokens": len(prompt), "generated_tokens": len(tokens),
                    "total_tokens": len(prompt) + len(tokens),
                    "latency_seconds": latency,
                    "batch_wall_seconds": seconds,
                    "amortized_seconds_per_problem": seconds / len(batch),
                    "finish_reason": finish, "token_ids": tokens,
                    "text": ("```python\n" if args.prompt == "codefirst" else "") + tokenizer.decode(tokens),
                }, ensure_ascii=False) + "\n")
                stream.flush()
            print(f"Saved {start + len(batch)}/{len(rows)}, batch seconds={seconds:.1f}", flush=True)


if __name__ == "__main__":
    main()
