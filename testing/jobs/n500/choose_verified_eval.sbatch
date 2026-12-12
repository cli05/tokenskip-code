#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-eval-choose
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
root=/scratch/scholar/bhowmik1/tokenskip-n500
base=/scratch/scholar/bhowmik1/tokenskip-debug
python3 -u "$root/source/testing/scripts/choose_verified_eval.py" \
  --candidates "$root/eval50/candidates.jsonl" \
  --image "$base/runtime/python312-bookworm.sif" \
  --out "$root/eval50" --count 50
