#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-q35-prefix-r80
#SBATCH --partition=cpu
#SBATCH --account=scholar
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35/logs/%x-%j.log
set -euo pipefail
experiment=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35
root=/scratch/scholar/bhowmik1/tokenskip-n500
base=/scratch/scholar/bhowmik1/tokenskip-debug
export PYTHONPATH="$root/source/scripts:$experiment/source/scripts"
python3 -u "$experiment/source/scripts/score_qwen35_prefix.py" \
  --dev "$root/eval50/eval.jsonl" --tests "$root/eval50/source-tests.jsonl" \
  --verification "$root/eval50/reference-verification.jsonl" \
  --generation "$experiment/eval50/generations/adapted-qwen35/ratio80.jsonl" \
  --image "$base/runtime/python312-bookworm.sif" \
  --out "$experiment/eval50/scores/adapted-qwen35/ratio80.jsonl"
