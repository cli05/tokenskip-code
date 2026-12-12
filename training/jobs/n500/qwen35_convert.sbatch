#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-q35-convert
#SBATCH --partition=gpu
#SBATCH --constraint=a40
#SBATCH --account=scholar
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35/logs/%x-%j.log
set -euo pipefail
experiment=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35
base=/scratch/scholar/bhowmik1/tokenskip-debug
test -f "$experiment/model-original/model.safetensors.index.json"
test ! -e "$experiment/model-4bit"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_CUDA_HOME="$base/runtime/cuda-12.9"
export APPTAINERENV_TMPDIR="$base/runtime/tmp"
export APPTAINERENV_HF_HUB_OFFLINE=1
apptainer exec --cleanenv --nv --bind /scratch/scholar \
  "$base/runtime/python312-bookworm.sif" "$base/runtime/mlx-env/bin/python" -u \
  -m mlx_lm.convert --hf-path "$experiment/model-original" \
  --mlx-path "$experiment/model-4bit" --quantize --q-bits 4 --q-group-size 64
test -f "$experiment/model-4bit/config.json"
