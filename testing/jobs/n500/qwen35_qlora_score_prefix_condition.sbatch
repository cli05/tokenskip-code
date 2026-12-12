#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-q35-score-prefix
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
condition="${1:?full or adapted-qwen35 condition required}"
case "$condition" in full|adapted-qwen35) ;; *) echo "Invalid condition: $condition" >&2; exit 2 ;; esac
experiment=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35
root=/scratch/scholar/bhowmik1/tokenskip-n500
base=/scratch/scholar/bhowmik1/tokenskip-debug
export PYTHONPATH="$root/source/training/scripts:$root/source/testing/scripts:$experiment/source/training/scripts:$experiment/source/testing/scripts"
python3 -u "$experiment/source/testing/scripts/score_qwen35_prefix.py" \
  --dev "$root/eval50/eval.jsonl" --tests "$root/eval50/source-tests.jsonl" \
  --verification "$root/eval50/reference-verification.jsonl" \
  --generation "$experiment/eval50/generations/$condition/generic.jsonl" \
  --image "$base/runtime/python312-bookworm.sif" \
  --out "$experiment/eval50/scores/$condition/generic.jsonl"
