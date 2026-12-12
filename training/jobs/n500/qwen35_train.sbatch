#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-q35-train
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
test "$(wc -l < "$root/sft/generic/train.jsonl")" -eq 500
test -f "$experiment/model-4bit/config.json"
mkdir -p "$experiment/adapters/generic"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_CUDA_HOME="$base/runtime/cuda-12.9"
export APPTAINERENV_TMPDIR="$base/runtime/tmp"
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
apptainer exec --cleanenv --nv --bind /scratch/scholar \
  "$base/runtime/python312-bookworm.sif" "$base/runtime/mlx-env/bin/python" -u \
  -m mlx_lm.lora --config "$experiment/config/generic.yaml"
test -s "$experiment/adapters/generic/adapters.safetensors"
