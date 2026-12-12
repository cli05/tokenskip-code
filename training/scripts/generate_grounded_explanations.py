"""Generate checked explanations from the original reference Python on Scholar."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import torch
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def base_text(row):
    return f'Problem statement:\n{row["question"]}\n\nReference Python:\n```python\n{row["code"]}\n```'


def teacher_prompt(row, budget, attempt, repair=False, feedback=None):
    retry = ""
    if attempt:
        retry = (
            "Keep the explanation tighter. Check each claim against the supplied code, especially "
            "initialization, update order, and edge cases. "
        )
    if repair:
        retry = (
            "Describe only the main steps actually performed by the code. In two to five sentences, "
            "specify the key state or update in words a reader could implement. Omit optional "
            "complexity claims or edge cases unless directly evident. "
        )
    if feedback:
        retry += f"A previous draft was flagged for this issue. {feedback} Address it directly. "
    return (
        "Explain the supplied Python solution. Describe the algorithm as implemented, the "
        "essential state or invariant, and any important boundary case the code handles. "
        "Give its time and space complexity only when you can infer it from the code. "
        f"Use at most {budget} tokens. Use a compact paragraph. "
        "Output the explanation only, with no code block or headings. "
        f"{retry}\n\n{base_text(row)}"
    )


def review_prompt(row, draft):
    return (
        "Check whether the explanation accurately describes the reference Python solution. "
        "An explanation may omit minor details. Reject it if it materially misstates the "
        "algorithm, an important condition, or the complexity, or if it is unfinished. "
        "Reply with A if acceptable, or B if it needs correction.\n\n"
        f"{base_text(row)}\n\nExplanation:\n{draft}\n\nReply A or B."
    )


def encode_requests(tokenizer, prompts):
    texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        for prompt in prompts
    ]
    return tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")


def screen(tokenizer, draft, budget):
    if not draft or "```" in draft or re.search(r"<[/|]?(?:think|reasoning|im_)", draft, re.I):
        return None, "format"
    size = len(tokenizer(draft, add_special_tokens=False)["input_ids"])
    if not 0 < size <= budget:
        return None, "length"
    words = re.findall(r"\S+", draft.lower())
    spans = [tuple(words[i:i + 10]) for i in range(len(words) - 9)]
    if any(n >= 3 for n in Counter(spans).values()):
        return None, "repetition"
    return size, None


def load_model(path):
    return Qwen3_5ForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
        use_kernels=False, low_cpu_mem_usage=True,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    ).eval()


@torch.inference_mode()
def generate_batch(model, tokenizer, work, stream, seed, repair=False, failures=None):
    choices = [tokenizer.convert_tokens_to_ids(label) for label in ("A", "B")]
    rejected = Counter()
    pending = work
    feedback = {}
    for attempt in range(12 if repair else 6):
        if not pending:
            return
        requests = encode_requests(tokenizer, [
            teacher_prompt(row, info["teacher_budget"], attempt, repair, feedback.get(row["question_id"]))
            for row, info in pending
        ])
        torch.manual_seed(seed + attempt)
        torch.cuda.manual_seed_all(seed + attempt)
        options = {"do_sample": False}
        if attempt:
            options = {"do_sample": True, "temperature": 0.65 if repair else 0.55,
                       "top_p": 0.9, "top_k": 20}
        generated = model.generate(
            **requests, **options,
            max_new_tokens=max(info["teacher_budget"] for _, info in pending) + 12,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
            use_cache=True,
        )
        completion = generated[:, requests.input_ids.size(1):].tolist()
        next_pending, candidates = [], []
        for (row, info), ids in zip(pending, completion, strict=True):
            draft = tokenizer.decode(ids, skip_special_tokens=True).strip()
            size, failure = screen(tokenizer, draft, info["teacher_budget"])
            if failure is None and tokenizer.eos_token_id not in ids:
                failure = "unfinished"
            if failure:
                rejected[failure] += 1
                next_pending.append((row, info))
            else:
                candidates.append((row, info, draft, size))
        if candidates:
            inputs = encode_requests(tokenizer, [review_prompt(row, draft)
                                                  for row, _, draft, _ in candidates])
            verification = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, choices]
            needs_critique = []
            for (row, info, draft, size), accepted in zip(
                candidates, verification.argmax(dim=-1).tolist(), strict=True
            ):
                if accepted != 0:
                    rejected["code_fidelity"] += 1
                    next_pending.append((row, info))
                    if repair:
                        needs_critique.append((row, draft))
                        failures[row["question_id"]] = draft
                    continue
                stream.write(json.dumps({
                    "index": info["index"], "question_id": row["question_id"],
                    "reasoning": draft, "reasoning_tokens": size, "attempt": attempt + 1,
                    "teacher_budget": info["teacher_budget"], "review": "accepted",
                }, ensure_ascii=False) + "\n")
                stream.flush()
            if needs_critique:
                critique = encode_requests(tokenizer, [
                    "Compare the draft with the exact Python implementation. Name only the most "
                    "important inaccurate claim or omission in one sentence. "
                    "If the draft is accurate, say it is accurate.\n\n"
                    f"{base_text(row)}\n\nDraft:\n{draft}"
                    for row, draft in needs_critique
                ])
                notes = model.generate(
                    **critique, do_sample=False, max_new_tokens=64,
                    eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )[:, critique.input_ids.size(1):]
                feedback.update({
                    row["question_id"]: tokenizer.decode(note, skip_special_tokens=True).strip()
                    for (row, _), note in zip(needs_critique, notes, strict=True)
                })
        pending = next_pending
    if pending:
        print(json.dumps({"pending": [row["question_id"] for row, _ in pending],
                          "rejections": rejected}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--budgets", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--repair", action="store_true")
    args = parser.parse_args()

    train, budgets = read(args.train), read(args.budgets)
    if len(train) != 500 or len(budgets) != 250:
        raise ValueError("Expected the fixed 500 and a shard of 250 budgets")
    previous = read(args.out) if args.out.exists() else []
    seen = {row["question_id"] for row in previous}
    if len(seen) != len(previous) or not seen <= {row["question_id"] for row in budgets}:
        raise ValueError("Invalid resume file")
    work = []
    for info in budgets:
        row = train[info["index"]]
        if info["question_id"] != row["question_id"]:
            raise ValueError("Training problem order differs from the budget manifest")
        if row["question_id"] not in seen:
            info["teacher_budget"] = min(info["original_pruned_qwen35_tokens"], 256)
            work.append((row, info))
    if not work:
        return
    work.sort(key=lambda pair: (pair[1]["teacher_budget"], len(pair[0]["question"]) + len(pair[0]["code"])))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    tokenizer.padding_side = "left"
    model = load_model(args.model)
    failures = {}
    with args.out.open("a", encoding="utf-8") as stream:
        for start in range(0, len(work), args.batch_size):
            batch = work[start:start + args.batch_size]
            generate_batch(
                model, tokenizer, batch, stream, args.seed + 10 * batch[0][1]["index"],
                repair=args.repair, failures=failures,
            )
            completed = len(read(args.out))
            print(f"Saved {completed}/{len(budgets)} checked explanations", flush=True)
    if len(read(args.out)) != len(budgets):
        if failures:
            accepted = {row["question_id"] for row in read(args.out)}
            rejected = {key: value for key, value in failures.items() if key not in accepted}
            args.out.with_suffix(".rejected.json").write_text(json.dumps(rejected, indent=2) + "\n")
        raise RuntimeError("Some explanations still need an accepted draft")


if __name__ == "__main__":
    main()
