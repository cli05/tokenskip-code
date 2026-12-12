#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-q35-lcb100-score
#SBATCH --partition=cpu
#SBATCH --account=scholar
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/scholar/bhowmik1/tokenskip-lcb-final100/logs/%x-%j.log
set -euo pipefail
condition="${1:?condition required}"
mode="${2:?mode required}"
case "$condition" in base|code|full|generic|adapted-qwen35) ;; *) exit 2 ;; esac
case "$mode" in code|ratio80|ratio100|bounded-plan-256) ;; *) exit 2 ;; esac
stage=/scratch/scholar/bhowmik1/tokenskip-lcb-final100
experiment=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35
base=/scratch/scholar/bhowmik1/tokenskip-debug
generation="$stage/generations/$condition/${mode}-first20.jsonl"
out="$stage/scores/$condition/${mode}-first20.json"
test "$(wc -l < "$generation")" -eq 20
mkdir -p "$(dirname "$out")"
apptainer exec --cleanenv --containall --net --network none \
  --bind /scratch/scholar --pwd / "$base/runtime/python312-bookworm.sif" \
  env PYTHONPATH="$stage/upstream:$stage/scripts" OPENBLAS_NUM_THREADS=1 \
  "$experiment/torch-env/bin/python" -u "$stage/scripts/evaluate_livecodebench.py" \
  --manifest "$stage/first20/manifest.json" --dataset "$stage/first20/test.jsonl" \
  --generations "$generation" --tokenizer "$experiment/model-original/tokenizer.json" \
  --output "$out" --workers 2 --timeout 6
test -s "$out"
