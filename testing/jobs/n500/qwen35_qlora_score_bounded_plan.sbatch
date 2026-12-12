#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-q35-score-plan
#SBATCH --partition=cpu
#SBATCH --account=scholar
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35/logs/%x-%j.log
set -euo pipefail
condition="${1:-adapted-qwen35}"
case "$condition" in adapted-qwen35|generic) ;; *) echo "Expected adapted-qwen35 or generic" >&2; exit 2 ;; esac
experiment=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35
root=/scratch/scholar/bhowmik1/tokenskip-n500
base=/scratch/scholar/bhowmik1/tokenskip-debug
out="$experiment/eval50/scores/$condition/bounded-plan-256.jsonl"
mkdir -p "$(dirname "$out")"
python3 -u "$root/source/testing/scripts/score_n500_dev.py" \
  --dev "$root/eval50/eval.jsonl" --tests "$root/eval50/source-tests.jsonl" \
  --image "$base/runtime/python312-bookworm.sif" \
  --verification "$root/eval50/reference-verification.jsonl" \
  --generation "$experiment/eval50/generations/$condition/bounded-plan-256.jsonl" \
  --out "$out"
test "$(wc -l < "$out")" -eq 50
