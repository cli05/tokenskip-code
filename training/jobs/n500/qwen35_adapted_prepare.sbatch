#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-q35-adaptprep
#SBATCH --partition=cpu
#SBATCH --account=scholar
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35/logs/%x-%j.log
set -euo pipefail
root=/scratch/scholar/bhowmik1/tokenskip-n500
experiment=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35
base=/scratch/scholar/bhowmik1/tokenskip-debug
compressor="$experiment/compressors/adapted-qwen35"
output="$experiment/sft/adapted-qwen35"
test -s "$compressor/model.safetensors"
export APPTAINERENV_PYTHONPATH="$experiment/source/training/scripts:$experiment/source/testing/scripts:$root/source/training/scripts:$root/source/testing/scripts"
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
export APPTAINERENV_TMPDIR="$base/runtime/tmp"
apptainer exec --cleanenv --bind "$root,$experiment,$base" --pwd "$root" \
  "$base/runtime/python312-bookworm.sif" "$base/bert-env/bin/python" -u \
  "$experiment/source/training/scripts/prepare_pruning_pilot.py" \
  --data "$root/data" --cache "$base/audit-cache" \
  --compressor "$compressor" --out "$output" --seed 577
test "$(wc -l < "$output/train.jsonl")" -eq 500
test "$(wc -l < "$output/valid.jsonl")" -eq 100
python3 - "$root/sft/generic/pruning-manifest.jsonl" "$output/pruning-manifest.jsonl" <<'PY'
import json
import sys

def rows(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]

reference, adapted = (rows(path) for path in sys.argv[1:])
assert len(reference) == len(adapted) == 500
assert [r["question_id"] for r in reference] == [r["question_id"] for r in adapted]
assert [r["requested_retention"] for r in reference] == [r["requested_retention"] for r in adapted]
print("Verified same 500 problem IDs and retention assignments", flush=True)
PY
