"""Greedy dev evaluation for the Qwen pilot, using the pinned source suites."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import statistics
import time

from audit_nemotron import same_problem, source_tests, syntax_passes
from build_nemotron_pilot import all_tests, read_jsonl
from hf_sources import load_sources
from nemotron_records import PYTHON_BLOCK
from pilot_decode import greedy_batch
from pilot_inference_prompt import RETENTIONS, no_tags_messages
from prepare_pruning_pilot import messages_at

CODE_OPEN = re.compile(r"(?im)^```(?:python|py)[ \t]*\r?\n")


def repeated_span(text, width=12, count=4):
    words = text.split()
    spans = Counter(tuple(words[i:i + width]) for i in range(len(words) - width + 1))
    return max(spans.values(), default=0) >= count


def parse_completion(text):
    """Prefer the final Python fence outside reasoning; accept unfenced valid Python."""
    close = text.rfind("</reasoning>")
    if close >= 0:
        prefix = text[:close]
        think = prefix.split("<reasoning>", 1)[-1].strip()
        tail = text[close + len("</reasoning>"):]
        if blocks := PYTHON_BLOCK.findall(tail):
            return think, blocks[-1], "reasoning_tags_and_fence"
        if tail.strip() and syntax_passes(tail.strip()):
            return think, tail.strip(), "reasoning_tags_and_plain_code"
        return think, None, "missing_final_code"

    openings = list(CODE_OPEN.finditer(text))
    if openings:
        blocks = list(PYTHON_BLOCK.finditer(text))
        if blocks and blocks[-1].start() == openings[-1].start():
            block = blocks[-1]
            return text[:block.start()].replace("<reasoning>", "", 1).strip(), block[1], "fence_only"
        return text[:openings[-1].start()].replace("<reasoning>", "", 1).strip(), None, "unclosed_fence"
    if text.strip() and syntax_passes(text.strip()):
        return "", text.strip(), "plain_code"
    return text.replace("<reasoning>", "", 1).strip(), None, "missing_final_code"


def matches_suite(row, source_rows):
    original = row["verification"]
    key = (original["source"], original["split"], original["index"])
    source = source_rows[key]
    if not same_problem(row["question"], source, key[0]):
        raise ValueError(f"Dev question no longer matches source {key}")
    cases, status = source_tests(key[0], source)
    if status != "eligible" or len(cases) != original["eligible_case_count"]:
        raise ValueError(f"Dev suite changed for source {key}")
    return cases


def run(args):
    rows = read_jsonl(args.dev)
    dev_refs = {tuple(row["verification"][key] for key in ("source", "split", "index")) for row in rows}
    sources, errors = load_sources(dev_refs, args.cache)
    if errors or sources.keys() != dev_refs:
        raise ValueError(f"Missing pinned dev test suites: {errors}")
    tests = [matches_suite(row, sources) for row in rows]

    if args.generations:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    else:
        from mlx_lm import load
        model, tokenizer = load(str(args.model), adapter_path=str(args.adapter) if args.adapter else None)
        model.eval()
    args.out.mkdir(parents=True, exist_ok=True)

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    prompt_style = "saved_generations" if args.generations else (
        "legacy_tagged" if args.legacy_tagged_prompt else "no_tags"
    )
    summary = []
    for retention in args.retentions:
        path = args.out / f"predictions-{retention}.jsonl"
        records = []
        if args.resume and path.exists():
            records = read_jsonl(path)
            expected = [row["question_id"] for row in rows[:len(records)]]
            if [record["question_id"] for record in records] != expected:
                raise ValueError(f"Unexpected records in resume file: {path}")
            if any(record.get("prompt_style") != prompt_style for record in records):
                raise ValueError(f"Cannot mix prompt styles while resuming {path}")
        else:
            path.write_text("")
        todo = list(zip(rows, tests, strict=True))[len(records):]
        started = time.perf_counter()
        if args.generations:
            saved = read_jsonl(args.generations / f"generations-{retention}.jsonl")
            if [r["question_id"] for r in saved] != [row["question_id"] for row in rows]:
                raise ValueError(f"Generated problems differ from the dev split for retention {retention}")
            for item in saved:
                if (item["cap"], item["retention"], item["batch_size"]) != (
                    args.max_new_tokens, retention, args.batch_size
                ):
                    raise ValueError(f"Unexpected saved decode settings for {item['question_id']}")
                if item["finish_reason"] not in {"length", "stop"} or len(item["token_ids"]) > args.max_new_tokens:
                    raise ValueError(f"Invalid completion in saved generations for {item['question_id']}")
            generations = [(r["token_ids"], r["finish_reason"]) for r in saved[len(records):]]
        else:
            prompts = [
                tokenizer.apply_chat_template(
                    messages_at(row, "", retention)[:1] if args.legacy_tagged_prompt
                    else no_tags_messages(row["question"], retention),
                    tokenize=True, add_generation_prompt=True, return_dict=False,
                    enable_thinking=False,
                )
                for row, _ in todo
            ]
            limits = [min(args.max_new_tokens, 8192 - len(ids)) for ids in prompts]
            generations = greedy_batch(model, tokenizer, prompts, limits, args.batch_size) if prompts else []
        seconds = time.perf_counter() - started
        if generations:
            print(f"{retention}% loaded or decoded {len(generations)} completions in {seconds:.1f}s", flush=True)
        with path.open("a", encoding="utf-8") as stream:
            for (row, cases), (tokens, finish_reason) in zip(todo, generations, strict=True):
                text, generated = tokenizer.decode(tokens), len(tokens)
                reasoning, code, kind = parse_completion(text)
                outcome, cases_run = "missing_final_code", 0
                if finish_reason == "length":
                    outcome = "length_limit"
                elif code is not None:
                    outcome, cases_run = (all_tests(code, cases) if syntax_passes(code) else ("syntax_error", 0))
                if outcome == "runner_error":
                    raise RuntimeError(f"Execution runner failed for {row['question_id']}")

                record = {
                    "question_id": row["question_id"], "platform": row["platform"],
                    "difficulty": row["difficulty"], "retention_percent": retention,
                    "prompt_style": prompt_style,
                    "finish_reason": finish_reason, "parse": kind, "outcome": outcome,
                    "cases_run": cases_run, "cases_available": len(cases),
                    "reasoning_tokens": count(reasoning), "generated_tokens": generated,
                    "clean_completion": finish_reason == "stop" and code is not None and syntax_passes(code),
                    "repeated_reasoning": repeated_span(reasoning), "text": text,
                }
                records.append(record)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                print(f"{retention:3d}% {len(records):2d}/{len(rows)} {outcome:24s} "
                      f"reasoning={record['reasoning_tokens']:4d} total={record['generated_tokens']:4d} "
                      f"cases={cases_run}/{len(cases)}", flush=True)

        lengths = [item["reasoning_tokens"] for item in records]
        passed = sum(item["outcome"] == "passed_source_tests" for item in records)
        summary.append({
            "retention_percent": retention, "n": len(records), "passed": passed,
            "pass_at_1": passed / len(records),
            "mean_reasoning_tokens": statistics.mean(lengths),
            "median_reasoning_tokens": statistics.median(lengths),
            "mean_output_tokens": statistics.mean(x["generated_tokens"] for x in records),
            "outcomes": dict(Counter(x["outcome"] for x in records)),
            "length_stops": sum(x["finish_reason"] == "length" for x in records),
            "clean_completions": sum(x["clean_completion"] for x in records),
            "repeated_reasoning": sum(x["repeated_reasoning"] for x in records),
        })
        result = {
            "model": str(args.model), "adapter": str(args.adapter) if args.adapter else None,
            "greedy": True, "max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size,
            "prompt_style": prompt_style,
            "results": summary,
        }
        (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(summary[-1], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, default=Path("data/nemotron-pilot/dev.jsonl"))
    parser.add_argument("--cache", type=Path, default=Path(".audit"))
    parser.add_argument("--model", type=Path, default=Path(".audit/models/qwen-mlx-4bit"))
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--retentions", type=int, nargs="+", choices=RETENTIONS, default=[60, 100])
    parser.add_argument("--legacy-tagged-prompt", action="store_true",
                        help="Reproduce the original tagged generation prompt")
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--generations", type=Path, help="Score saved generation token IDs instead of running MLX inference")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 0 < args.max_new_tokens <= 8192:
        parser.error("--max-new-tokens must be between 1 and 8192")
    run(args)


if __name__ == "__main__":
    main()
