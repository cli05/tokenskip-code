#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-n500-qwen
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
name="${1:?Give full, generic, code, or adapted}"
case "$name" in full|generic|code|adapted) ;; *) exit 2;; esac
root=/scratch/scholar/bhowmik1/tokenskip-n500
base=/scratch/scholar/bhowmik1/tokenskip-debug
test "$(wc -l < "$root/sft/$name/train.jsonl")" -eq 500
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_CUDA_HOME="$base/runtime/cuda-12.9"
export APPTAINERENV_TMPDIR="$base/runtime/tmp"
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
gpu=(apptainer exec --cleanenv --nv --bind "$root,$base" --pwd "$root" "$base/runtime/python312-bookworm.sif" "$base/runtime/mlx-env/bin/python" -u)
"${gpu[@]}" -m mlx_lm.lora --config "$root/config/$name.yaml"
test -s "$root/adapters/$name/adapters.safetensors"
