#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-n500-adaptprep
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
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
export APPTAINERENV_TMPDIR="$base/runtime/tmp"
container=(apptainer exec --cleanenv --bind "$root,$base" --pwd "$root" "$base/runtime/python312-bookworm.sif" "$base/bert-env/bin/python" -u)
"${container[@]}" "$root/source/training/scripts/prepare_pruning_pilot.py" --data "$root/data" --cache "$base/audit-cache" --compressor "$root/compressor/model" --out "$root/sft/adapted" --seed 577
test "$(wc -l < "$root/sft/adapted/train.jsonl")" -eq 500
test "$(wc -l < "$root/sft/adapted/valid.jsonl")" -eq 100
