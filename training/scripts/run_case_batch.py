"""Container-side runner for stdout-based algorithmic test cases."""

import json
from pathlib import Path
import resource
import subprocess
import sys
import tempfile

OUTPUT_LIMIT = 2 * 1024 * 1024
CASE_TIMEOUT_SECONDS = 3


def limit_child():
    resource.setrlimit(resource.RLIMIT_FSIZE, (OUTPUT_LIMIT, OUTPUT_LIMIT))


def run(payload):
    results = {"outcome": "pass_sampled_tests", "cases_run": 0}
    with tempfile.TemporaryDirectory() as path:
        solution = Path(path) / "solution.py"
        solution.write_text(payload["code"])
        for data, expected in payload["tests"]:
            results["cases_run"] += 1
            with tempfile.TemporaryFile() as output:
                try:
                    task = subprocess.run(
                        [sys.executable, "-I", "-B", str(solution)],
                        input=data.encode(), stdout=output, stderr=subprocess.DEVNULL,
                        cwd=path, timeout=CASE_TIMEOUT_SECONDS, preexec_fn=limit_child,
                    )
                except subprocess.TimeoutExpired:
                    results["outcome"] = "timeout"
                    break
                if task.returncode != 0:
                    results["outcome"] = "runtime_error"
                    break
                output.seek(0)
                if output.read(OUTPUT_LIMIT).split() != expected.encode().split():
                    results["outcome"] = "output_mismatch"
                    break
    return results


if __name__ == "__main__":
    print(json.dumps(run(json.load(sys.stdin))))
