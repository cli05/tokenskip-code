"""Fetch a small, reproducible byte-window sample from the two Python shards."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
from urllib.request import Request, urlopen

DATASET = "nvidia/Nemotron-SFT-Competitive-Programming-v2"
REVISION = "778afc98a9e027e10b3cd78020c120e93e142ef2"
SHARDS = (24_034_430_476, 24_034_361_165)
WINDOW_COUNT = 10
ROWS_PER_WINDOW = 10
RANGE_BYTES = 4 * 1024 * 1024


def windows(seed):
    rng = random.Random(seed)
    for shard, size in enumerate(SHARDS):
        for window in range(WINDOW_COUNT):
            lo = size * window // WINDOW_COUNT
            hi = size * (window + 1) // WINDOW_COUNT - RANGE_BYTES
            yield shard, window, rng.randrange(lo, hi)


def sample_window(job):
    shard, window, start = job
    filename = f"data/competitive_programming_python_{shard:02d}.jsonl"
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{filename}"
    end = start + RANGE_BYTES - 1
    req = Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urlopen(req, timeout=60) as response:
        expected = f"bytes {start}-{end}/{SHARDS[shard]}"
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise RuntimeError(f"{filename}: expected HTTP 206 and {expected}")
        partial = response.readline(RANGE_BYTES)
        offset = start + len(partial)
        sample = []
        for _ in range(ROWS_PER_WINDOW):
            remaining = end + 1 - offset
            if remaining <= 0:
                raise RuntimeError(f"{filename}: window {window} exhausted")
            line = response.readline(remaining)
            if not line.endswith(b"\n"):
                raise RuntimeError(f"{filename}: window {window} ended mid-record")
            sample.append({
                "shard": filename, "window": window, "offset": offset,
                "record": json.loads(line),
            })
            offset += len(line)
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=577)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=6) as pool:
        batches = list(pool.map(sample_window, windows(args.seed)))
    samples = [row for batch in batches for row in batch]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    with temporary.open("w") as stream:
        for row in samples:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(args.out)
    print(f"Sampled {len(samples)} records into {args.out}")


if __name__ == "__main__":
    main()
