"""Verify Qwen-generated short traces and export matched reasoning SFT targets."""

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
from statistics import median

from transformers import AutoTokenizer

from build_nemotron_pilot import all_tests, read_jsonl
from evaluate_pruning_pilot import matches_suite, repeated_span
from hf_sources import load_sources
from nemotron_records import PYTHON_BLOCK
from pilot_completion import CODE_OPEN, syntax_passes
from pilot_inference_prompt import SHORT_REASONING_TOKENS, no_tags_training_messages
from prepare_pruning_pilot import FrozenScorer, prune
from select_nemotron_pilot import TOKEN_LIMIT, write_jsonl


def verify(row, generated, cases, tokenizer, prompt):
    tokens = generated["token_ids"]
    if (generated["prompt"], generated["cap"], generated["generated_tokens"]) != (
        prompt, 4096, len(tokens)
    ) or len(tokens) > generated["effective_limit"]:
        raise ValueError(f"Unexpected generation settings for {row['question_id']}")
    if generated["finish_reason"] == "length":
        return "hit_generation_cap", None
    if generated["finish_reason"] != "stop":
        raise ValueError(f"Unexpected finish reason for {row['question_id']}")

    text = tokenizer.decode(tokens).strip()
    blocks = list(PYTHON_BLOCK.finditer(text))
    tail_removed = False
    if prompt == "explain-verified-code":
        if CODE_OPEN.search(text):
            return "unexpected_python_block", None
        reasoning, code = text, row["code"]
    else:
        if len(blocks) != 1 or len(CODE_OPEN.findall(text)) != 1:
            return "expected_one_python_block", None
        block = blocks[0]
        reasoning, code = text[:block.start()].strip(), block[1].strip("\r\n")
        tail_removed = bool(text[block.end():].strip())
    count = len(tokenizer.encode(reasoning, add_special_tokens=False))
    if not 0 < count <= SHORT_REASONING_TOKENS:
        return "outside_reasoning_budget", None
    if repeated_span(reasoning) or "<reasoning>" in reasoning or "</reasoning>" in reasoning:
        return "repetitive_or_tagged_reasoning", None
    if not code.strip() or not syntax_passes(code):
        return "invalid_python", None
    outcome, ran = all_tests(code, cases)
    if outcome == "runner_error" or (outcome == "passed_source_tests" and ran != len(cases)):
        raise RuntimeError(f"Source-test runner did not finish for {row['question_id']}")
    if outcome != "passed_source_tests":
        return outcome, None
    return outcome, {
        "question_id": row["question_id"], "question": row["question"],
        "reasoning": reasoning, "code": code, "reasoning_tokens": count,
        "generated_code_sha256": sha256(code.encode()).hexdigest(), "cases_run": ran,
        "post_code_text_removed": tail_removed,
    }


def collect(args, tokenizer):
    rows = read_jsonl(args.problems)
    generations = read_jsonl(args.generations)
    ids = [row["question_id"] for row in rows]
    if not ids or len(set(ids)) != len(ids) or ids != [row["question_id"] for row in generations]:
        raise ValueError("Generation IDs and order must match unique source problem IDs")
    refs = {tuple(row["verification"][key] for key in ("source", "split", "index")) for row in rows}
    sources, errors = load_sources(refs, args.cache)
    if errors or sources.keys() != refs:
        raise RuntimeError(f"Missing pinned source test suites: {errors}")
    suites = [matches_suite(row, sources) for row in rows]
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda item: verify(*item, tokenizer, args.prompt),
                                    zip(rows, generations, suites, strict=True)))

    kept = [row for _, row in results if row is not None]
    kept.sort(key=lambda row: sha256(f"577:{row['question_id']}".encode()).digest())
    valid_count = min(len(kept), max(1, round(len(kept) / 5)))
    splits = {"train": kept[valid_count:], "valid": kept[:valid_count]}
    for name, split in splits.items():
        write_jsonl(args.out / f"verified-{name}.jsonl", split)
    manifest = {
        "source_sha256": sha256(args.problems.read_bytes()).hexdigest(),
        "generations_sha256": sha256(args.generations.read_bytes()).hexdigest(),
        "reasoning_budget": SHORT_REASONING_TOKENS, "generation_prompt": args.prompt,
        "outcomes": dict(Counter(status for status, _ in results)),
        "candidate_outcomes": [{"question_id": row["question_id"], "outcome": status}
                               for row, (status, _) in zip(rows, results, strict=True)],
        "median_reasoning_tokens": median(row["reasoning_tokens"] for row in kept) if kept else None,
        "post_code_text_removed": sum(row["post_code_text_removed"] for row in kept),
        "splits": {name: [{"question_id": row["question_id"], "cases_run": row["cases_run"],
                           "code_sha256": row["generated_code_sha256"]} for row in split]
                   for name, split in splits.items()},
    }
    (args.out / "verification.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"outcomes": manifest["outcomes"], "splits": {k: len(v) for k, v in splits.items()}}))
    if len(kept) < 5:
        raise RuntimeError("At least five verified examples are required for retraining")


def export(args, tokenizer):
    from tokenizers import Tokenizer

    qwen_tokens = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    scorer = FrozenScorer(args.compressor) if args.compressor else None
    retention = 60 if scorer is not None else 100
    destination = args.out / args.condition
    destination.mkdir(parents=True, exist_ok=True)
    source_rows = ({row["question_id"]: row for row in read_jsonl(args.nemotron_traces)}
                   if args.nemotron_traces else None)
    for split in ("train", "valid"):
        chats, lengths = [], []
        for row in read_jsonl(args.out / f"verified-{split}.jsonl"):
            reasoning = row["reasoning"]
            if source_rows is not None:
                source = source_rows[row["question_id"]]
                if (source["question"], source["code"].strip()) != (row["question"], row["code"].strip()):
                    raise ValueError(f"Nemotron question or code changed for {row['question_id']}")
                reasoning = source["reasoning"]
            if scorer is not None:
                reasoning, _, _ = prune(reasoning, scorer, qwen_tokens, retention)
            messages = no_tags_training_messages(row["question"], reasoning, row["code"], retention, short_trace=True)
            prompt = tokenizer.apply_chat_template(messages[:1], tokenize=True, add_generation_prompt=True,
                                                    return_dict=False, enable_thinking=False)
            full = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                                 enable_thinking=False)
            if (len(full) > TOKEN_LIMIT or full[:len(prompt)] != prompt
                    or full[len(prompt):].count(tokenizer.eos_token_id) != 1):
                raise ValueError(f"SFT format or end-of-turn token invalid for {row['question_id']}")
            chats.append({"messages": messages})
            lengths.append(len(tokenizer.encode(reasoning, add_special_tokens=False)))
        write_jsonl(destination / f"{split}.jsonl", chats)
        print(f"{args.condition} {split}: {len(chats)} rows, median {median(lengths):g} reasoning tokens", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    subcommands = parser.add_subparsers(dest="action", required=True)
    verify_parser = subcommands.add_parser("verify")
    verify_parser.add_argument("--problems", type=Path, required=True)
    verify_parser.add_argument("--generations", type=Path, required=True)
    verify_parser.add_argument("--cache", type=Path, required=True)
    verify_parser.add_argument("--prompt", choices=("short-trace", "explain-verified-code"), default="short-trace")
    export_parser = subcommands.add_parser("export")
    export_parser.add_argument("--condition", choices=("full", "generic", "adapted", "adapted-qwen35"), required=True)
    export_parser.add_argument("--compressor", type=Path)
    export_parser.add_argument("--nemotron-traces", type=Path,
                               help="Use original Nemotron reasoning on the same problems and final code")
    args = parser.parse_args()
    if args.action == "export" and (args.condition == "full") == bool(args.compressor):
        parser.error("--compressor is required for every pruned export")
    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if args.action == "verify":
        collect(args, tokenizer)
    else:
        export(args, tokenizer)


if __name__ == "__main__":
    main()
