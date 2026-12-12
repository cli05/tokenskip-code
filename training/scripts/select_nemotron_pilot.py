"""Scan bounded Nemotron ranges and select examples that fit the pinned Qwen template."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
from urllib.request import Request, urlopen

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from audit_nemotron import normalize, syntax_passes
from hf_sources import HF, TOKENIZER, TOKENIZER_REVISION, tokenizer_file
from nemotron_records import extract, references
from sample_nemotron import DATASET, REVISION, SHARDS

TOKEN_LIMIT = 8192
MIB = 1024 * 1024
SEAM_BYTES = 12 * MIB
STRATA = 12
WINDOW_BYTES = 2 * MIB


def chat_messages(question, reasoning, code):
    return [
        {
            "role": "user",
            "content": (
                "Solve this programming problem in Python. Reasoning retention: 100%. "
                "Put your reasoning inside <reasoning> tags, followed by the final Python code block.\n\n"
                + question
            ),
        },
        {
            "role": "assistant",
            "content": f"<reasoning>\n{reasoning}\n</reasoning>\n\n```python\n{code.rstrip()}\n```",
        },
    ]


def load_chat_format(cache):
    tokenizer = Tokenizer.from_file(str(tokenizer_file(cache)))
    config = cache / "qwen-tokenizer-config.json"
    if not config.exists():
        url = f"{HF}/{TOKENIZER}/resolve/{TOKENIZER_REVISION}/tokenizer_config.json"
        with urlopen(url, timeout=45) as response:
            config.write_bytes(response.read())
    template = ImmutableSandboxedEnvironment().from_string(json.loads(config.read_text())["chat_template"])
    return tokenizer, template


def formatted_tokens(tokenizer, template, messages):
    text = template.render(messages=messages, tools=None, add_generation_prompt=False)
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def scan_windows(seed):
    rng = random.Random(seed)
    for shard, size in enumerate(SHARDS):
        begin = SEAM_BYTES if shard == 1 else 0
        end = size if shard == 1 else size - SEAM_BYTES
        boundary = 0 if shard == 1 else end
        yield shard, "boundary", boundary, boundary + SEAM_BYTES - 1
        for i in range(STRATA):
            lo = begin + (end - begin) * i // STRATA
            hi = begin + (end - begin) * (i + 1) // STRATA
            start = rng.randrange(lo, hi - WINDOW_BYTES + 1)
            yield shard, f"distributed-{i:02d}", start, start + WINDOW_BYTES - 1


def read_window(job):
    shard, group, start, end = job
    filename = f"data/competitive_programming_python_{shard:02d}.jsonl"
    url = f"{HF}/datasets/{DATASET}/resolve/{REVISION}/{filename}?pilot_range={start}-{end}"
    req = Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urlopen(req, timeout=60) as response:
        expected = f"bytes {start}-{end}/{SHARDS[shard]}"
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise RuntimeError(f"{filename}: expected HTTP 206 and {expected}")
        data = response.read(end - start + 1)
    if len(data) != end - start + 1:
        raise RuntimeError(f"{filename}: incomplete response")
    offset = start
    rows = data.splitlines(keepends=True)
    for i, line in enumerate(rows):
        complete_start = i > 0 or start == 0
        complete_end = line.endswith(b"\n") or end == SHARDS[shard] - 1
        if complete_start and complete_end:
            yield filename, group, offset, json.loads(line)
        offset += len(line)


def inspect_window(job, tokenizer, template):
    measured = []
    for filename, group, offset, raw in read_window(job):
        metadata = {
            "shard": filename, "window": group, "offset": offset, "uuid": raw.get("uuid"),
            "question_id": raw.get("question_id"), "platform": raw.get("source"),
            "difficulty": raw.get("difficulty"), "license": raw.get("license"),
        }
        _, question, reasoning, code, status = extract(raw)
        if status != "parsed" or not syntax_passes(code):
            measured.append(({**metadata, "stage": "parse_or_syntax_failed"}, None))
            continue
        messages = chat_messages(question, reasoning, code)
        tokens = formatted_tokens(tokenizer, template, messages)
        metadata["formatted_tokens"] = tokens
        row = None
        if tokens <= TOKEN_LIMIT:
            row = {
                **metadata, "question_sha256": sha256(normalize(question).encode()).hexdigest(),
                "source_refs": references(raw), "question": question, "reasoning": reasoning,
                "code": code, "messages": messages,
            }
        measured.append(({**metadata, "stage": "fits" if row else "too_long"}, row))
    return measured


def write_jsonl(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".audit"))
    parser.add_argument("--seed", type=int, default=577)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    tokenizer, template = load_chat_format(args.cache)
    # Keep tokenization parallel across HTTP windows without spawning a second thread pool.
    jobs = list(scan_windows(args.seed))
    candidates, scanned = [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for job, batch in zip(jobs, pool.map(lambda j: inspect_window(j, tokenizer, template), jobs)):
            for metadata, candidate in batch:
                scanned.append(metadata)
                if candidate:
                    candidates.append(candidate)
            print(job[:2], Counter(meta["stage"] for meta, _ in batch), flush=True)
    write_jsonl(args.cache / "pilot-scan.jsonl", scanned)
    write_jsonl(args.cache / "pilot-candidates.jsonl", candidates)
    print(f"Scanned {len(scanned)} full records; {len(candidates)} fit {TOKEN_LIMIT:,} tokens.")


if __name__ == "__main__":
    main()
