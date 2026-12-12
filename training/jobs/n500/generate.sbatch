#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-n500-generate
#SBATCH --partition=gpu
#SBATCH --constraint=a30
#SBATCH --account=scholar
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/scholar/bhowmik1/tokenskip-n500/logs/%x-%j.log
set -euo pipefail
name="${1:?Give base, code, full, generic, or adapted}"
prompt="${2:?Give code or ratio60}"
case "$name" in base|code|full|generic|adapted) ;; *) exit 2;; esac
case "$prompt" in code|ratio60) ;; *) exit 2;; esac
root=/scratch/scholar/bhowmik1/tokenskip-n500
base=/scratch/scholar/bhowmik1/tokenskip-debug
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_CUDA_HOME="$base/runtime/cuda-12.9"
export APPTAINERENV_TMPDIR="$base/runtime/tmp"
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
export APPTAINERENV_PYTHONPATH="$root/source/training/scripts:$root/source/testing/scripts"
gpu=(apptainer exec --cleanenv --nv --bind "$root,$base" --pwd "$root" "$base/runtime/python312-bookworm.sif" "$base/runtime/mlx-env/bin/python" -u)
adapter=()
if [[ "$name" != base ]]; then adapter=(--adapter "$root/adapters/$name"); fi
"${gpu[@]}" "$root/source/testing/scripts/generate_n500_dev.py" \
  --dev "$root/data/dev.jsonl" --model "$base/qwen-mlx-4bit" \
  "${adapter[@]}" --prompt "$prompt" \
  --out "$root/generations/$prompt/$name.jsonl" --cap 4096 --batch-size 8
test "$(wc -l < "$root/generations/$prompt/$name.jsonl")" -eq 100
