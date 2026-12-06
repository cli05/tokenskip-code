"""Grade saved Python generations with LiveCodeBench and measure completion separately."""

import argparse
import base64
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import pickletools
from statistics import mean, median
import zlib

from pilot_completion import first_program, parse_completion, syntax_passes


def load_problems(path, expected):
    problems = {}
    with path.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            key = str(row["question_id"])
            if key in expected:
                digest = sha256(line.rstrip(b"\r\n")).hexdigest()
                if key in problems or digest != expected[key]:
                    raise ValueError(f"Duplicate or changed benchmark row: {key}")
                problems[key] = row
    if problems.keys() != expected.keys():
        raise ValueError(f"Missing benchmark rows: {sorted(expected.keys() - problems.keys())}")
    return problems


def private_cases(encoded):
    try:
        return json.loads(encoded)
    except json.JSONDecodeError:
        # Legacy LiveCodeBench shards wrap a JSON string in a compressed pickle.
        # Read the string opcode without invoking the pickle virtual machine.
        payload = zlib.decompress(base64.b64decode(encoded, validate=True))
        literals = []
        for opcode, arg, _ in pickletools.genops(payload):
            if opcode.name in {"BINUNICODE", "BINUNICODE8", "SHORT_BINUNICODE"}:
                literals.append(arg)
            elif opcode.name not in {"PROTO", "FRAME", "MEMOIZE", "STOP"}:
                raise ValueError(f"Unexpected opcode in LiveCodeBench test payload: {opcode.name}")
        if len(literals) != 1:
            raise ValueError("Expected one JSON string in the LiveCodeBench test payload")
        return json.loads(literals[0])


def evaluation_sample(problem):
    cases = json.loads(problem["public_test_cases"]) + private_cases(problem["private_test_cases"])
    function = json.loads(problem["metadata"]).get("func_name")
    test_type = "functional" if function else "stdin"
    if not cases or any(case["testtype"] != test_type for case in cases):
        raise ValueError(f"Unsupported test suite for {problem['question_id']}")
    return {"input_output": json.dumps({
        "inputs": [case["input"] for case in cases],
        "outputs": [case["output"] for case in cases],
        "fn_name": function,
    })}, len(cases), test_type


def read_responses(path, problems):
    responses = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = str(row["question_id"])
            if key not in problems or key in responses:
                raise ValueError(f"Unexpected or duplicate response: {key}")
            responses[key] = row
    if responses.keys() != problems.keys():
        raise ValueError(f"Missing responses: {sorted(problems.keys() - responses.keys())}")
    if len({row["cap"] for row in responses.values()}) != 1:
        raise ValueError("Expected one configured output cap per run")
    return responses


def prepare_response(row, tokenizer):
    if "token_ids" in row:
        if tokenizer is None:
            raise ValueError("Supply --tokenizer for responses with token_ids")
        text = tokenizer.decode(row["token_ids"], skip_special_tokens=False)
        count = len(row["token_ids"])
    else:
        text, count = row["text"], row["generated_tokens"]
    cap, finish = row["cap"], row["finish_reason"]
    if type(cap) is not int or type(count) is not int or not 0 <= count <= cap or cap < 1:
        raise ValueError(f"Invalid token budget for {row['question_id']}")
    if finish not in {"stop", "length"}:
        raise ValueError(f"Invalid finish reason for {row['question_id']}")

    program, block_count = first_program(text)
    reasoning, final_code, _ = parse_completion(text)
    valid = bool(program) and syntax_passes(program)
    return program if valid else "", {
        "finish_reason": finish,
        "clean_completion": finish == "stop" and bool(final_code) and syntax_passes(final_code),
        "valid_first_program": valid,
        "complete_python_blocks": block_count,
        "generated_tokens": count,
        "reasoning_tokens": (
            len(tokenizer.encode(reasoning, add_special_tokens=False).ids) if tokenizer else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="Pinned LiveCodeBench JSONL or its selected rows")
    parser.add_argument("--generations", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, help="Generator tokenizer.json for token ID input and reasoning metrics")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=6, help="LiveCodeBench per-test timeout in seconds")
    args = parser.parse_args()
    if args.workers < 1 or args.timeout < 1:
        parser.error("Workers and timeout must be positive")
    manifest = json.loads(args.manifest.read_text())
    if not manifest["problems"]:
        raise ValueError("The benchmark manifest is empty")
    problems = load_problems(args.dataset, manifest["problems"])
    responses = read_responses(args.generations, problems)
    tokenizer = None
    if args.tokenizer:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(args.tokenizer))

    keys = sorted(problems)
    samples, candidates, records = [], [], []
    for key in keys:
        problem = problems[key]
        sample, n_cases, test_type = evaluation_sample(problem)
        candidate, response = prepare_response(responses[key], tokenizer)
        samples.append(sample)
        candidates.append([candidate])
        records.append({
            "question_id": key, "platform": problem["platform"], "difficulty": problem["difficulty"],
            "test_type": test_type, "cases_available": n_cases, **response,
        })

    from lcb_runner.evaluation import codegen_metrics

    overall, grades, metadata = codegen_metrics(
        samples, candidates, k_list=[1], num_process_evaluate=args.workers, timeout=args.timeout,
    )
    for index, record in enumerate(records):
        (case_grades,) = grades[index]
        detail = json.loads(metadata[index][0])
        if detail.get("error_code") == -5 or not case_grades:
            raise RuntimeError(f"LiveCodeBench grader failed for {record['question_id']}: {detail}")
        record["passed"] = record["valid_first_program"] and all(case is True for case in case_grades)
        if record["passed"] and len(case_grades) != record["cases_available"]:
            raise RuntimeError(f"Incomplete passing grade for {record['question_id']}")
        record["grader_error_code"] = detail.get("error_code")
        record["grader_error_message"] = detail.get("error_message") if not record["passed"] else None

    n = len(records)
    passed = sum(row["passed"] for row in records)
    clean = sum(row["clean_completion"] for row in records)
    capped = sum(row["finish_reason"] == "length" for row in records)
    if not isclose(passed / n, float(overall["pass@1"])):
        raise RuntimeError("Per-problem results disagree with LiveCodeBench pass@1")
    result = {
        "benchmark": manifest,
        "summary": {
            "n": n, "cap": next(iter(responses.values()))["cap"],
            "timeout_seconds": args.timeout, "passed": passed, "code_pass_at_1": passed / n,
            "clean_completions": clean, "clean_completion_rate": clean / n,
            "length_stops": capped, "cap_hit_rate": capped / n,
            "mean_output_tokens": mean(row["generated_tokens"] for row in records),
            "median_output_tokens": median(row["generated_tokens"] for row in records),
            "mean_reasoning_tokens": mean(row["reasoning_tokens"] for row in records) if tokenizer else None,
        },
        "per_problem": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
