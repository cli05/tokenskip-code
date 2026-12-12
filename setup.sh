#!/usr/bin/env bash
# Set up the CUDA/PyTorch environment for the TokenSkip submission.
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_dir"

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: uv is required. Install uv before running setup.sh." >&2
  exit 1
fi

uv python install 3.12
uv venv --python 3.12 .venv

uv pip install --python .venv/bin/python \
  -r requirements-audit.txt \
  -r requirements-livecodebench.txt \
  'torch==2.9.1' \
  'transformers==5.26.0' \
  'peft' \
  'bitsandbytes' \
  'accelerate' \
  'datasets'

echo "Environment ready. Run: source .venv/bin/activate"
