"""Verify dev reference solutions and score one generated program per problem."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess

PYTHON_BLOCK = re.compile(r"```(?:python|py)\s*\n(.*?)\n```", re.I | re.S)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def valid_code(code):
    try:
        compile(code, "<candidate>", "exec")
        return True
    except (SyntaxError, ValueError):
        return False


def extract_code(text):
    tail = text.rsplit("</reasoning>", 1)[-1]
    blocks = PYTHON_BLOCK.findall(tail)
    if blocks:
        return blocks[-1].strip(), "python_fence"
    if valid_code(tail.strip()):
        return tail.strip(), "plain_code"
    return None, "missing_final_code"


def execute(image, runner, code, cases):
    command = [
        "apptainer", "exec", "--cleanenv", "--containall", "--net", "--network", "none",
        "--no-home", "--pwd", "/", str(image), "python3", "-I", "-B", "-c", runner,
    ]
    try:
        result = subprocess.run(command, input=json.dumps({"code": code, "tests": cases}),
                                capture_output=True, text=True, timeout=3 * len(cases) + 45,
                                check=True)
        parsed = json.loads(result.stdout)
        if parsed.get("outcome") not in {"pass_source_tests", "timeout", "runtime_error", "output_mismatch"}:
            raise ValueError("Unexpected runner outcome")
        return parsed
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return {"outcome": "runner_error", "cases_run": 0, "error": str(error)[:250]}


def append(path, record):
    with path.open("a") as output:
        output.write(json.dumps(record) + "\n")
        output.flush()


def check_prefix(records, ids):
    if [record["question_id"] for record in records] != ids[:len(records)]:
        raise ValueError("Output file does not match development problem order")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--tests", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--generation", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if bool(args.generation) != bool(args.out):
        parser.error("--generation and --out must be given together")
    rows, suites = read(args.dev), read(args.tests)
    ids = [row["question_id"] for row in rows]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected nonempty development data with distinct problems")
    if [suite["question_id"] for suite in suites] != ids:
        raise ValueError("Source suites do not match development problem order")
    runner = (Path(__file__).resolve().parents[2] / "training/scripts/run_case_batch_scholar.py").read_text()
    args.verification.parent.mkdir(parents=True, exist_ok=True)
    verified = read(args.verification) if args.verification.exists() else []
    check_prefix(verified, ids)
    if not args.generation:
        for row, suite in zip(rows[len(verified):], suites[len(verified):]):
            cases = suite["cases"]
            result = execute(args.image, runner, row["code"], cases) if cases else {
                "outcome": "no_supported_tests", "cases_run": 0,
            }
            append(args.verification, {"question_id": row["question_id"],
                                       "source_case_count": len(cases), **result})
            verified.append(result)
            print(f"Verified {len(verified)}/{len(ids)}: {result['outcome']}", flush=True)
        print(json.dumps(Counter(record["outcome"] for record in verified)), flush=True)
        return

    if len(verified) != len(ids):
        raise ValueError("Original-code verification must finish first")
    generations = read(args.generation)
    if [record["question_id"] for record in generations] != ids:
        raise ValueError("Expected one generation for each dev problem in order")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scored = read(args.out) if args.out.exists() else []
    check_prefix(scored, ids)
    for row, suite, verification, generation in zip(
        rows[len(scored):], suites[len(scored):], verified[len(scored):], generations[len(scored):]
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
        append(args.out, {"question_id": row["question_id"], "parse_status": parse_status,
                          "finish_reason": generation["finish_reason"],
                          "prompt_tokens": generation["prompt_tokens"],
                          "generated_tokens": generation["generated_tokens"],
                          "total_tokens": generation["total_tokens"],
                          "latency_seconds": generation["latency_seconds"],
                          "amortized_seconds_per_problem": generation["amortized_seconds_per_problem"],
                          "source_case_count": len(suite["cases"]), **result})
        scored.append(result)
        print(f"Scored {len(scored)}/{len(ids)}: {result['outcome']}", flush=True)
    print(json.dumps(Counter(record["outcome"] for record in scored)), flush=True)


if __name__ == "__main__":
    main()
