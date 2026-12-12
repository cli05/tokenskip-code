"""Run stdin/stdout test cases inside an isolated Apptainer container."""

import json
from pathlib import Path
import resource
import subprocess
import sys
import tempfile

OUTPUT_LIMIT = 2 * 1024 * 1024
MEMORY_LIMIT = 512 * 1024 * 1024
CASE_TIMEOUT_SECONDS = 3


def limit_child():
    resource.setrlimit(resource.RLIMIT_FSIZE, (OUTPUT_LIMIT, OUTPUT_LIMIT))
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT, MEMORY_LIMIT))


def run(payload):
    result = {"outcome": "pass_source_tests", "cases_run": 0}
    with tempfile.TemporaryDirectory() as path:
        solution = Path(path) / "solution.py"
        solution.write_text(payload["code"])
        for data, expected in payload["tests"]:
            result["cases_run"] += 1
            with tempfile.TemporaryFile() as output:
                try:
                    task = subprocess.run(
                        [sys.executable, "-I", "-B", str(solution)],
                        input=data.encode(), stdout=output, stderr=subprocess.DEVNULL,
                        cwd=path, timeout=CASE_TIMEOUT_SECONDS, preexec_fn=limit_child,
                    )
                except subprocess.TimeoutExpired:
                    result["outcome"] = "timeout"
                    break
                if task.returncode != 0:
                    result["outcome"] = "runtime_error"
                    break
                output.seek(0)
                if output.read(OUTPUT_LIMIT).split() != expected.encode().split():
                    result["outcome"] = "output_mismatch"
                    break
    return result


if __name__ == "__main__":
    print(json.dumps(run(json.load(sys.stdin))))
