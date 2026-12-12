#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-q35-eval50
#SBATCH --partition=gpu
#SBATCH --constraint=a40
#SBATCH --account=scholar
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35/logs/%x-%j.log
set -euo pipefail
experiment=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35
root=/scratch/scholar/bhowmik1/tokenskip-n500
base=/scratch/scholar/bhowmik1/tokenskip-debug
test "$(wc -l < "$root/eval50/eval.jsonl")" -eq 50
test -s "$experiment/adapters/generic/adapters.safetensors"
mkdir -p "$experiment/eval50/generations/ratio100" "$experiment/eval50/scores/ratio100"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_CUDA_HOME="$base/runtime/cuda-12.9"
export APPTAINERENV_TMPDIR="$base/runtime/tmp"
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
export APPTAINERENV_PYTHONPATH="$experiment/source/training/scripts:$experiment/source/testing/scripts"
apptainer exec --cleanenv --nv --bind /scratch/scholar \
  "$base/runtime/python312-bookworm.sif" "$base/runtime/mlx-env/bin/python" -u \
  "$experiment/source/testing/scripts/generate_n500_dev.py" \
  --dev "$root/eval50/eval.jsonl" --model "$experiment/model-4bit" \
  --adapter "$experiment/adapters/generic" --prompt ratio100 \
  --out "$experiment/eval50/generations/ratio100/generic.jsonl" \
  --cap 4096 --batch-size 8
test "$(wc -l < "$experiment/eval50/generations/ratio100/generic.jsonl")" -eq 50
