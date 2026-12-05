"""Read pinned upstream test columns without downloading entire Parquet splits."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BufferedIOBase, SEEK_CUR, SEEK_END
import json
from pathlib import Path
import re
from time import sleep
from urllib.parse import quote
from urllib.request import Request, urlopen

from pyarrow import ArrowException
import pyarrow.parquet as pq

SOURCES = {
    "open-r1/codeforces": ("open-r1/codeforces", "fbe3f6e903ee854eec2e69e9d96d0306cde59baf", "data"),
    "code_contests": ("deepmind/code_contests", "802411c3010cb00d1b05bad57ca77365a3c699d6", "data"),
    "taco": ("BAAI/TACO", "d593ed0a2becbbc952230bb89be09189bf1056dc", "ALL"),
    "apps": ("codeparrot/apps", "21e74ddf8de1a21436da12e3e653065c5213e9d1", ""),
}
TOKENIZER = "Qwen/Qwen2.5-Coder-3B-Instruct"
TOKENIZER_REVISION = "488639f1ff808d1d3d0ba301aef8c11461451ec5"
HF = "https://huggingface.co"
MAX_RANGE_BYTES = 4 * 1024 * 1024
COLUMNS = {
    "open-r1/codeforces": (
        "id", "description", "input_format", "output_format", "official_tests",
        "official_tests_complete", "input_mode", "generated_checker", "executable",
        "interaction_format",
    ),
    "code_contests": (
        "description", "public_tests", "private_tests",
    ),
    "taco": ("question", "input_output"),
}


class RangeReader(BufferedIOBase):
    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        base = {0: 0, SEEK_CUR: self.position, SEEK_END: self.size}[whence]
        if base + offset < 0:
            raise ValueError("Negative seek")
        self.position = base + offset
        return self.position

    def read(self, size=-1):
        remaining = max(0, self.size - self.position)
        size = remaining if size < 0 else min(size, remaining)
        if not size:
            return b""
        chunks = []
        for start in range(self.position, self.position + size, MAX_RANGE_BYTES):
            end = min(start + MAX_RANGE_BYTES, self.position + size) - 1
            chunks.append(self.read_range(start, end))
        self.position += size
        return b"".join(chunks)

    def read_range(self, start, end):
        expected = f"bytes {start}-{end}/{self.size}"
        for attempt in range(3):
            request = Request(f"{self.url}?range={start}-{end}&attempt={attempt}",
                              headers={"Range": f"bytes={start}-{end}"})
            try:
                with urlopen(request, timeout=25) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise OSError(f"Range unavailable: {self.url} ({expected})")
                    data = response.read(end - start + 1)
                if len(data) != end - start + 1:
                    raise OSError(f"Incomplete range: {self.url}")
                return data
            except (OSError, TimeoutError):
                if attempt == 2:
                    raise
                sleep(attempt + 1)


def tokenizer_file(cache):
    path = cache / "qwen-tokenizer.json"
    if not path.exists():
        with urlopen(f"{HF}/{TOKENIZER}/resolve/{TOKENIZER_REVISION}/tokenizer.json", timeout=45) as response:
            path.write_bytes(response.read())
    return path


def selected_parquet(file, wanted, columns):
    result = {}
    start = 0
    for group in range(file.num_row_groups):
        size = file.metadata.row_group(group).num_rows
        here = [index for index in wanted if start <= index < start + size]
        if here:
            table = file.read_row_group(group, columns=columns, use_threads=False)
            for index in here:
                result[index] = table.slice(index - start, 1).to_pylist()[0]
        start += size
    return result


def fetch_rows(source, split, indices):
    repo, revision, directory = SOURCES[source]
    if not re.fullmatch(r"train|test|valid|validation", split):
        raise ValueError(f"Unknown split {split!r}")
    resolve = f"{HF}/datasets/{repo}/resolve/{revision}"
    if source == "apps":
        # The original split is JSONL in source row order. Read only through the final target row.
        result = {}
        with urlopen(f"{resolve}/{split}.jsonl", timeout=90) as response:
            for index, line in enumerate(response):
                if index in indices:
                    raw = json.loads(line)
                    result[index] = {k: raw.get(k) for k in ("question", "input_output")}
                    if len(result) == len(indices):
                        break
        return result

    tree = f"{HF}/api/datasets/{repo}/tree/{revision}/{directory}?limit=100"
    with urlopen(tree, timeout=45) as response:
        entries = json.load(response)
    prefix = f"{directory}/{split}-"
    files = sorted((entry["path"], entry["size"]) for entry in entries
                   if entry["path"].startswith(prefix) and entry["path"].endswith(".parquet"))
    if not files:
        raise ValueError(f"No source files found for {source}:{split}")

    result = {}
    start = 0
    jobs = []
    for path, size in files:
        with RangeReader(f"{resolve}/{quote(path)}", size) as handle:
            parquet = pq.ParquetFile(handle)
            end = start + parquet.metadata.num_rows
        wanted = {index - start for index in indices if start <= index < end}
        if wanted:
            jobs.append((path, size, start, wanted))
        start = end
        if start > max(indices):
            break

    def read_file(job):
        path, size, start, wanted = job
        with RangeReader(f"{resolve}/{quote(path)}", size) as handle:
            parquet = pq.ParquetFile(handle)
            available = [name for name in COLUMNS[source] if name in parquet.schema_arrow.names]
            rows = selected_parquet(parquet, wanted, available)
            return {start + index: row for index, row in rows.items()}

    with ThreadPoolExecutor(max_workers=4 if source == "open-r1/codeforces" else 2) as pool:
        for rows in pool.map(read_file, jobs):
            result.update(rows)
    return result


def load_sources(refs, cache: Path):
    grouped = defaultdict(set)
    for source, split, index in refs:
        grouped[source, split].add(index)

    def load(item):
        (source, split), indices = item
        cache_path = cache / f"{source.replace('/', '-')}-{split}-selected.json"
        existing = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        missing = indices - {int(index) for index in existing}
        if missing:
            fresh = fetch_rows(source, split, missing)
            existing.update({str(k): v for k, v in fresh.items()})
            temporary = cache_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(existing, default=str))
            temporary.replace(cache_path)
        return {(source, split, index): existing[str(index)] for index in indices if str(index) in existing}

    rows, errors = {}, {}
    with ThreadPoolExecutor(max_workers=6) as executor:
        pending = {k: executor.submit(load, (k, indices)) for k, indices in sorted(grouped.items())}
        for key, future in pending.items():
            try:
                rows.update(future.result())
                print(f"Source loaded: {key[0]} / {key[1]}", flush=True)
            except (ValueError, OSError, ArrowException) as exc:
                errors[key] = str(exc)
                print(f"Source unavailable: {key[0]} / {key[1]}: {exc}", flush=True)
    return rows, errors
