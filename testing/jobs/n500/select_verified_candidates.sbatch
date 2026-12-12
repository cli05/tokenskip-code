#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-eval-candidates
#SBATCH --partition=cpu
#SBATCH --account=scholar
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/scholar/bhowmik1/tokenskip-n500/logs/%x-%j.log
set -euo pipefail
root=/scratch/scholar/bhowmik1/tokenskip-n500
base=/scratch/scholar/bhowmik1/tokenskip-debug
export APPTAINERENV_PYTHONPATH="$root/source/training/scripts:$root/source/testing/scripts"
export APPTAINERENV_TMPDIR="$base/runtime/tmp"
apptainer exec --cleanenv --bind "$root,$base" --pwd "$root" \
  "$base/runtime/python312-bookworm.sif" "$base/bert-env/bin/python" -u \
  "$root/source/testing/scripts/select_n500_verified_candidates.py" \
  --train "$root/data/train.jsonl" --cache "$root/eval50/source-cache" \
  --out "$root/eval50/candidates.jsonl" --seed 577
