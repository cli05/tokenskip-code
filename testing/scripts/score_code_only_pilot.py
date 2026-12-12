"""Score first-program correctness and clean completion on the same 14 tasks."""

# Allow direct execution from either source directory.
import sys as _tokenskip_sys
from pathlib import Path as _tokenskip_path
_tokenskip_root = _tokenskip_path(__file__).resolve().parents[2]
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "training" / "scripts"))
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "testing" / "scripts"))

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import mean, median

from transformers import AutoTokenizer

from build_nemotron_pilot import all_tests, read_jsonl
from evaluate_pruning_pilot import matches_suite
from hf_sources import load_sources
from pilot_completion import first_program, parse_completion, syntax_passes

CONDITIONS = ("base", "full-reasoning", "llmlingua2", "code-only")


def score(row, generated, cases, tokenizer, cap):
    tokens = generated["token_ids"]
    stop = generated["finish_reason"]
    if (generated["cap"], generated["retention"], generated["batch_size"]) != (cap, 0, 8):
        raise ValueError(f"Unexpected decode settings for {row['question_id']}")
    if stop not in {"length", "stop"} or len(tokens) > cap:
        raise ValueError(f"Invalid decode for {row['question_id']}")
    text = tokenizer.decode(tokens)
    candidate, block_count = first_program(text)
    reasoning, final_code, _ = parse_completion(text)
    valid_candidate = bool(candidate) and syntax_passes(candidate)
    outcome, cases_run = "missing_code", 0
    if valid_candidate:
        outcome, cases_run = all_tests(candidate, cases)
        if outcome == "runner_error":
            raise RuntimeError(f"Execution runner failed for {row['question_id']}")
    elif block_count:
        outcome = "syntax_error"
    return {
        "question_id": row["question_id"],
        "outcome": outcome,
        "clean_completion": stop == "stop" and final_code is not None and syntax_passes(final_code),
        "finish_reason": stop,
        "complete_python_blocks": block_count,
        "valid_first_program": valid_candidate,
        "cases_run": cases_run,
        "cases_available": len(cases),
        "generated_tokens": len(tokens),
        "reasoning_tokens": len(tokenizer.encode(reasoning, add_special_tokens=False)),
        "text": text,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, default=Path("data/nemotron-pilot/dev.jsonl"))
    parser.add_argument("--cache", type=Path, default=Path(".audit"))
    parser.add_argument("--model", type=Path, default=Path(".audit/models/qwen-mlx-4bit"))
    parser.add_argument("--generations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    parser.add_argument("--cap", type=int, default=4096)
    args = parser.parse_args()
    dev = read_jsonl(args.dev)
    expected = [row["question_id"] for row in dev]
    if len(expected) != 14 or len(set(expected)) != 14:
        raise ValueError("Expected the 14 unique development problems")
    refs = {tuple(row["verification"][key] for key in ("source", "split", "index")) for row in dev}
    sources, errors = load_sources(refs, args.cache)
    if errors or sources.keys() != refs:
        raise ValueError(f"Missing pinned dev test suites: {errors}")
    tests = [matches_suite(row, sources) for row in dev]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"cap": args.cap, "greedy": True, "batch_size": 8, "results": {}}
    with ThreadPoolExecutor(max_workers=4) as executor:
        for condition in args.conditions:
            generated = read_jsonl(args.generations / condition / "generations-0.jsonl")
            if [row["question_id"] for row in generated] != expected:
                raise ValueError(f"Problem IDs or order changed for {condition}")
            scored = list(executor.map(
                lambda item: score(*item, tokenizer, args.cap), zip(dev, generated, tests, strict=True)
            ))
            passed = sum(row["outcome"] == "passed_source_tests" for row in scored)
            clean = sum(row["clean_completion"] for row in scored)
            summary["results"][condition] = {
                "n": len(scored), "passed": passed, "code_pass_at_1": passed / len(scored),
                "clean_completions": clean, "clean_completion_rate": clean / len(scored),
                "length_stops": sum(row["finish_reason"] == "length" for row in scored),
                "valid_first_programs": sum(row["valid_first_program"] for row in scored),
                "mean_reasoning_tokens": mean(row["reasoning_tokens"] for row in scored),
                "mean_output_tokens": mean(row["generated_tokens"] for row in scored),
                "median_output_tokens": median(row["generated_tokens"] for row in scored),
                "outcomes": dict(Counter(row["outcome"] for row in scored)),
            }
            (args.out / f"predictions-{condition}.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in scored)
            )
            print(condition, json.dumps(summary["results"][condition]), flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
