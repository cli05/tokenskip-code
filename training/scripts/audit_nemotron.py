"""Audit reasoning, code, provenance, token lengths, and recovered tests."""

# Allow direct execution from either source directory.
import sys as _tokenskip_sys
from pathlib import Path as _tokenskip_path
_tokenskip_root = _tokenskip_path(__file__).resolve().parents[2]
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "training" / "scripts"))
_tokenskip_sys.path.insert(0, str(_tokenskip_root / "testing" / "scripts"))

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import statistics
import subprocess
import uuid

from tokenizers import Tokenizer

from hf_sources import SOURCES, TOKENIZER_REVISION, load_sources, tokenizer_file
from nemotron_records import extract, references
from pilot_completion import syntax_passes
from sample_nemotron import DATASET, REVISION

IMAGE = "python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016"
RUNNER = Path(__file__).with_name("run_case_batch.py").read_text()
CASE_LIMIT = 5
MAX_CASE_BYTES = 256 * 1024


def normalize(text):
    return re.sub(r"\s+", " ", text or "").strip()


def same_problem(question, row, source):
    original = normalize(row.get("description") or row.get("question"))
    observed = normalize(question)
    if not original:
        return False
    if source == "open-r1/codeforces":
        # Nemotron appends format and examples to the original description.
        original = re.sub(r"\$+", "$", original)
        observed = re.sub(r"\$+", "$", observed)
        return observed == original or any(
            observed.startswith(f"{original} {heading} ")
            for heading in ("Input", "Output", "Examples", "Note")
        )
    return observed == original


def column_pairs(data, input_key="input", output_key="output"):
    if not isinstance(data, dict):
        return []
    inputs, outputs = (data.get(key) for key in (input_key, output_key))
    if not isinstance(inputs, list) or not isinstance(outputs, list) or len(inputs) != len(outputs):
        return []
    return list(zip(inputs, outputs))


def source_tests(source, row):
    if source == "open-r1/codeforces":
        if row.get("interactive") or row.get("interaction_format") or row.get("input_mode") != "stdio":
            return [], "unsupported_io"
        if row.get("generated_checker"):
            return [], "custom_checker_excluded"
        pairs = [(test.get("input"), test.get("output")) for test in row.get("official_tests") or []]
    elif source == "code_contests":
        pairs = column_pairs(row.get("private_tests")) + column_pairs(row.get("public_tests"))
    else:
        spec = row.get("input_output") or {}
        if isinstance(spec, str):
            try:
                spec = json.loads(spec)
            except ValueError:
                return [], "malformed_tests"
        if not isinstance(spec, dict) or spec.get("fn_name"):
            return [], "unsupported_io"
        pairs = column_pairs(spec, "inputs", "outputs")
    cases = [(i, o) for i, o in pairs if isinstance(i, str) and isinstance(o, str)
             and len(i.encode()) + len(o.encode()) <= MAX_CASE_BYTES]
    return list(dict.fromkeys(cases)), "eligible" if cases else "no_eligible_tests"


def choose_tests(refs, question, sources):
    checks = []
    for source, split, index in refs:
        row = sources.get((source, split, index))
        check = {"source": source, "split": split, "index": index, "status": "source_unavailable"}
        checks.append(check)
        if row is None:
            continue
        if not same_problem(question, row, source):
            check["status"] = "statement_mismatch"
            continue
        cases, check["status"] = source_tests(source, row)
        check["eligible_tests"] = len(cases)
        if cases:
            check["official_tests_complete"] = row.get("official_tests_complete")
    candidates = [check for check in checks if check["status"] == "eligible"]
    if not candidates:
        return checks, None, []
    # Prefer a documented complete suite, then the source with the most usable cases.
    selected = max(candidates, key=lambda check: (bool(check["official_tests_complete"]), check["eligible_tests"]))
    source = selected["source"]
    cases, _ = source_tests(source, sources[source, selected["split"], selected["index"]])
    n = min(len(cases), CASE_LIMIT)
    indices = [i * (len(cases) - 1) // (n - 1) for i in range(n)] if n > 1 else [0]
    return checks, selected, [cases[i] for i in indices]


def container_run(code, tests):
    name = f"tokenskip-audit-{uuid.uuid4().hex}"
    command = [
        "docker", "run", "--pull=never", "--rm", "--name", name, "--interactive",
        "--network=none", "--read-only", "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=32m,mode=1777",
        "--user", "65534:65534", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--memory=192m", "--cpus=1", "--pids-limit=32", "--log-driver=none",
        IMAGE, "python", "-I", "-B", "-c", RUNNER,
    ]
    try:
        run = subprocess.run(command, input=json.dumps({"code": code, "tests": tests}),
                             capture_output=True, text=True, timeout=35, check=True)
        result = json.loads(run.stdout)
        if result["outcome"] not in {"pass_sampled_tests", "runtime_error", "timeout", "output_mismatch"}:
            raise ValueError("Unexpected container outcome")
        return result
    except (subprocess.SubprocessError, OSError, ValueError, KeyError):
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10, check=False)
        return {"outcome": "runner_error", "cases_run": None}


def evaluate(entry, sources, tokenizer, execute):
    sample = entry["record"]
    prompt, question, reasoning, code, parse_status = extract(sample)
    refs = references(sample)
    checks, selected, tests = choose_tests(refs, question, sources) if parse_status == "parsed" else ([], None, [])
    syntax_ok = parse_status == "parsed" and syntax_passes(code)
    result = {"outcome": "no_supported_tests", "cases_run": 0}
    if parse_status != "parsed":
        result["outcome"] = "parse_failure"
    elif not syntax_ok:
        result["outcome"] = "syntax_error"
    elif tests:
        result = container_run(code, tests) if execute else {"outcome": "tests_not_run", "cases_run": 0}
    def count(value):
        return len(tokenizer.encode(value, add_special_tokens=False).ids)

    return {
        "shard": entry["shard"], "window": entry["window"], "offset": entry["offset"],
        "uuid": sample.get("uuid"), "question_id": sample.get("question_id"), "platform": sample.get("source"),
        "difficulty": sample.get("difficulty"), "license": sample.get("license"),
        "question_sha256": sha256(normalize(question).encode()).hexdigest() if question else None,
        "parse_status": parse_status, "syntax_ok": syntax_ok,
        "reasoning_tokens": count(reasoning), "code_tokens": count(code),
        "raw_prompt_tokens": count(prompt),
        "plain_triplet_tokens": count("\n\n".join((question, reasoning, code))),
        "source_checks": checks, "selected_tests": selected, "sampled_case_count": len(tests), **result,
    }


def distribution(values):
    ordered = sorted(values)
    return {
        "min": ordered[0], "median": statistics.median(ordered),
        "p90": ordered[(9 * len(ordered) - 1) // 10],
        "max": ordered[-1],
        "over_2048": sum(x > 2048 for x in ordered), "over_4096": sum(x > 4096 for x in ordered),
        "over_8192": sum(x > 8192 for x in ordered), "over_16384": sum(x > 16384 for x in ordered),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--include-apps", action="store_true",
                        help="Also stream referenced APPS splits, which can exceed 1 GB.")
    args = parser.parse_args()
    if args.execute:
        subprocess.run(["docker", "image", "inspect", IMAGE], stdout=subprocess.DEVNULL, check=True)
    cache = args.input.parent
    with args.input.open() as stream:
        entries = [json.loads(line) for line in stream]
    if not entries:
        parser.error("The sample is empty")
    refs = {ref for entry in entries for ref in references(entry["record"])
            if ref[0] in SOURCES and (args.include_apps or ref[0] != "apps")}
    sources, errors = load_sources(refs, cache)
    tokenizer = Tokenizer.from_file(str(tokenizer_file(cache)))
    args.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        rows = list(executor.map(lambda row: evaluate(row, sources, tokenizer, args.execute), entries))
    summary = {
        "dataset": DATASET, "dataset_revision": REVISION, "tokenizer_revision": TOKENIZER_REVISION,
        "source_revisions": {source: rev for source, (_, rev, _) in SOURCES.items()},
        "container_image": IMAGE, "execution_requested": args.execute, "apps_requested": args.include_apps,
        "sample_size": len(rows), "distinct_problem_ids": len({row["question_id"] for row in rows if row["question_id"]}),
        "distinct_question_hashes": len({row["question_sha256"] for row in rows if row["question_sha256"]}),
        "parse_status": Counter(row["parse_status"] for row in rows),
        "syntax_ok": sum(row["syntax_ok"] for row in rows),
        "outcomes": Counter(row["outcome"] for row in rows),
        "platform_counts": Counter(row["platform"] for row in rows),
        "rows_with_matched_sources": sum(any(c["status"] not in {"statement_mismatch", "source_unavailable"} for c in row["source_checks"]) for row in rows),
        "rows_with_eligible_tests": sum(row["selected_tests"] is not None for row in rows),
        "scored_source_counts": Counter(row["selected_tests"]["source"] for row in rows if row["selected_tests"] and row["cases_run"]),
        "passing_by_triplet_budget": {str(limit): sum(row["outcome"] == "pass_sampled_tests" and row["plain_triplet_tokens"] <= limit for row in rows) for limit in (2048, 4096, 8192, 16384)},
        "rows_with_any_nontrain_reference": sum(any(c["split"] != "train" for c in row["source_checks"]) for row in rows),
        "source_reference_checks": {name: Counter(c["status"] for row in rows for c in row["source_checks"] if c["source"] == name) for name in SOURCES},
        "source_errors": {f"{source}:{split}": error for (source, split), error in errors.items()},
        "tokens": {key: distribution([row[key] for row in rows]) for key in ("reasoning_tokens", "code_tokens", "plain_triplet_tokens")},
    }
    (args.out / "nemotron-200-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    with (args.out / "nemotron-200-manifest.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
