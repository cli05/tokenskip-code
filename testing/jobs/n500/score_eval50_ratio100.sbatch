#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-eval50-r100-score
#SBATCH --partition=cpu
#SBATCH --account=scholar
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/scholar/bhowmik1/tokenskip-n500/logs/%x-%j.log
set -euo pipefail
name="${1:?Give full, generic, or adapted}"
case "$name" in full|generic|adapted) ;; *) exit 2;; esac
root=/scratch/scholar/bhowmik1/tokenskip-n500
base=/scratch/scholar/bhowmik1/tokenskip-debug
python3 -u "$root/source/testing/scripts/score_n500_dev.py" \
  --dev "$root/eval50/eval.jsonl" --tests "$root/eval50/source-tests.jsonl" \
  --image "$base/runtime/python312-bookworm.sif" \
  --verification "$root/eval50/reference-verification.jsonl" \
  --generation "$root/eval50/generations/ratio100/$name.jsonl" \
  --out "$root/eval50/scores/ratio100/$name.jsonl"
