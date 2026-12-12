"""Decode the saved Qwen adapters on an MLX GPU without executing responses."""

import argparse
import json
from pathlib import Path
import time

from pilot_decode import greedy_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("model"))
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--prompts", type=Path, default=Path("dev-prompts.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--retention", type=int, choices=(0, 40, 60, 80, 100), required=True,
                        help="Prompt key, where 0 selects the shared code-only or concise prompt")
    parser.add_argument("--cap", type=int, default=4096)
    parser.add_argument("--probe", action="store_true", help="Decode eight tokens from one prompt")
    args = parser.parse_args()
    if not 0 < args.cap <= 8192:
        parser.error("--cap must be between 1 and 8192")

    import mlx.core as mx
    from mlx_lm import load

    if not mx.is_available(mx.gpu):
        raise RuntimeError("This runner requires a CUDA-enabled MLX installation and an allocated GPU")
    mx.set_default_device(mx.gpu)

    rows = json.loads(args.prompts.read_text())[str(args.retention)]
    if len(rows) != 14 or len({row["question_id"] for row in rows}) != 14:
        raise ValueError("Expected the original 14 unique dev problems")
    batch_size = 8
    rows = rows[:1] if args.probe else rows
    cap = 8 if args.probe else args.cap
    prompts = [row["prompt_ids"] for row in rows]
    limits = [min(cap, 8192 - len(prompt)) for prompt in prompts]
    if min(limits) < 1:
        raise ValueError("A prompt leaves no room for generation at context length 8192")
    model, tokenizer = load(str(args.model), adapter_path=str(args.adapter) if args.adapter else None)
    model.eval()
    started = time.monotonic()
    generations = greedy_batch(model, tokenizer, prompts, limits, batch_size)

    args.out.mkdir(parents=True, exist_ok=True)
    prefix = "probe" if args.probe else "generations"
    path = args.out / f"{prefix}-{args.retention}.jsonl"
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row, (tokens, finish_reason) in zip(rows, generations, strict=True):
            stream.write(json.dumps({
                "question_id": row["question_id"], "retention": args.retention,
                "cap": cap, "batch_size": batch_size, "finish_reason": finish_reason,
                "token_ids": tokens,
            }) + "\n")
    temporary.replace(path)
    print(f"Wrote {len(rows)} completions to {path} in {time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
