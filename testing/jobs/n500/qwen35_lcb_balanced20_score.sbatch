#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-q35-balanced20-score
#SBATCH --partition=cpu
#SBATCH --account=scholar
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/scholar/bhowmik1/tokenskip-lcb-balanced20/logs/%x-%j.log
set -euo pipefail
condition="${1:?Pass base, adapted-qwen35, or generic}"
case "$condition" in base|adapted-qwen35|generic) ;; *) exit 2 ;; esac
stage=/scratch/scholar/bhowmik1/tokenskip-lcb-balanced20
experiment=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35
base=/scratch/scholar/bhowmik1/tokenskip-debug
grader=/scratch/scholar/bhowmik1/tokenskip-lcb-final100
generation="$stage/generations/$condition/bounded-plan-256.jsonl"
out="$stage/scores/$condition/bounded-plan-256.json"
test "$(wc -l < "$generation")" -eq 20
mkdir -p "$(dirname "$out")"
apptainer exec --cleanenv --containall --net --network none \
  --bind /scratch/scholar --pwd / "$base/runtime/python312-bookworm.sif" \
  env PYTHONPATH="$grader/upstream:$grader/scripts" OPENBLAS_NUM_THREADS=1 \
  "$experiment/torch-env/bin/python" -u "$grader/scripts/evaluate_livecodebench.py" \
  --manifest "$stage/manifest.json" --dataset "$stage/test.jsonl" \
  --generations "$generation" --tokenizer "$experiment/model-original/tokenizer.json" \
  --output "$out" --workers 2 --timeout 6
test -s "$out"
