#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-n500-teacher
#SBATCH --partition=gpu
#SBATCH --account=scholar
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/scholar/bhowmik1/tokenskip-n500/logs/%x-%j.log
set -euo pipefail
root=/scratch/scholar/bhowmik1/tokenskip-n500
base=/scratch/scholar/bhowmik1/tokenskip-debug
export APPTAINERENV_PYTHONPATH="$root/source/training/scripts:$root/source/testing/scripts"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_CUDA_HOME="$base/runtime/cuda-12.9"
export APPTAINERENV_TMPDIR="$base/runtime/tmp"
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
gpu=(apptainer exec --cleanenv --nv --bind "$root,$base" --pwd "$root" "$base/runtime/python312-bookworm.sif" "$base/runtime/mlx-env/bin/python" -u)
"${gpu[@]}" "$root/source/training/scripts/label_n500_with_qwen.py" --data "$root/data" --model "$base/qwen-mlx-4bit" --out "$root/teacher"
test "$(wc -l < "$root/teacher/train-labels.jsonl")" -eq 500
test "$(wc -l < "$root/teacher/dev-labels.jsonl")" -eq 100
