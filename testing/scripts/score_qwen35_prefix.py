"""Score the currently completed prefix of the fixed 50 Qwen3.5 answers."""

import argparse
from pathlib import Path

from score_n500_dev import __file__ as scorer_path
from score_n500_dev import append, check_prefix, execute, extract_code, read, valid_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dev", "tests", "verification", "generation", "image", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    rows, suites, verified = read(args.dev), read(args.tests), read(args.verification)
    generations = read(args.generation)
    ids = [row["question_id"] for row in rows]
    if len(rows) != 50 or len(suites) != 50 or len(verified) != 50:
        raise ValueError("Expected the same fixed 50 test cases")
    check_prefix(generations, ids)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scored = read(args.out) if args.out.exists() else []
    check_prefix(scored, ids)
    if len(scored) > len(generations):
        raise ValueError("More scores than generations")
    runner = (Path(scorer_path).resolve().parents[2] / "training/scripts/run_case_batch_scholar.py").read_text()
    for row, suite, verification, generation in zip(
        rows[len(scored):len(generations)],
        suites[len(scored):len(generations)],
        verified[len(scored):len(generations)],
        generations[len(scored):],
    ):
        code, parse_status = extract_code(generation["text"])
        if verification["outcome"] != "pass_source_tests":
            result = {"outcome": "unscorable_reference", "cases_run": 0}
        elif code is None:
            result = {"outcome": "missing_final_code", "cases_run": 0}
        elif not valid_code(code):
            result = {"outcome": "syntax_error", "cases_run": 0}
        else:
            result = execute(args.image, runner, code, suite["cases"])
        append(args.out, {
            "question_id": row["question_id"], "parse_status": parse_status,
            "finish_reason": generation["finish_reason"],
            "prompt_tokens": generation["prompt_tokens"],
            "generated_tokens": generation["generated_tokens"],
            "total_tokens": generation["total_tokens"],
            "latency_seconds": generation["latency_seconds"],
            "amortized_seconds_per_problem": generation["amortized_seconds_per_problem"],
            "source_case_count": len(suite["cases"]), **result,
        })
        print(f"Scored {row['question_id']}: {result['outcome']}", flush=True)
    print(f"Scored prefix {len(generations)}/50", flush=True)


if __name__ == "__main__":
    main()
