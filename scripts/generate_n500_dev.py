"""Save one greedy Qwen response per JSONL programming problem.

Rows are flushed individually so an interrupted Slurm job can resume safely.
Input rows need unique ``question_id`` values and a ``question`` string.
"""

import argparse
import json
from pathlib import Path
import time

from pilot_decode import greedy_batch
from pilot_inference_prompt import no_tags_messages


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def code_messages(row):
    return [{
        "role": "user",
        "content": "Solve this programming problem in Python. Return only the final Python code block.\n\n" + row["question"],
    }]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--prompt", choices=("code", "ratio60"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cap", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if not 0 < args.cap <= 8192:
        parser.error("--cap must be between 1 and 8192")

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
    model, tokenizer = load(str(args.model), adapter_path=str(args.adapter) if args.adapter else None)
    model.eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    existing = read_jsonl(args.out) if args.out.exists() else []
    if [r["question_id"] for r in existing] != ids[: len(existing)]:
        raise ValueError("Resume file has different problem order")
    if any(r["prompt"] != args.prompt or r["cap"] != args.cap for r in existing):
        raise ValueError("Resume file has different settings")
    print(f"Resuming {args.out}: {len(existing)}/{len(rows)} complete", flush=True)

    with args.out.open("a", encoding="utf-8") as stream:
        for start in range(len(existing), len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            messages = [
                code_messages(row) if args.prompt == "code"
                else no_tags_messages(row["question"], 60)
                for row in batch
            ]
            prompts = [
                tokenizer.apply_chat_template(
                    m, tokenize=True, add_generation_prompt=True,
                    return_dict=False, enable_thinking=False,
                )
                for m in messages
            ]
            limits = [min(args.cap, 8192 - len(prompt)) for prompt in prompts]
            if min(limits) < 1:
                raise ValueError("A prompt leaves no room for generation")
            started = time.monotonic()
            outputs = greedy_batch(model, tokenizer, prompts, limits, args.batch_size)
            seconds = time.monotonic() - started
            for row, prompt, limit, (tokens, finish) in zip(batch, prompts, limits, outputs, strict=True):
                stream.write(json.dumps({
                    "question_id": row["question_id"], "prompt": args.prompt,
                    "cap": args.cap, "effective_limit": limit,
                    "prompt_tokens": len(prompt), "generated_tokens": len(tokens),
                    "finish_reason": finish, "token_ids": tokens,
                    "text": tokenizer.decode(tokens),
                }, ensure_ascii=False) + "\n")
                stream.flush()
            print(f"Saved {start + len(batch)}/{len(rows)}, batch seconds={seconds:.1f}", flush=True)


if __name__ == "__main__":
    main()
