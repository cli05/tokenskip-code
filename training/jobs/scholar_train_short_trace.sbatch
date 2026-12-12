#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-short-sft
#SBATCH --partition=gpu
#SBATCH --constraint=a30|a40
#SBATCH --account=scholar
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:25:00
set -euo pipefail

if [[ $# -ne 4 ]]; then
    echo "Usage: sbatch training/jobs/scholar_train_short_trace.sbatch MODEL_DIR SFT_DIR ADAPTER_DIR TRAINING_CONFIG" >&2
    exit 2
fi
model="$1"
data="$2"
output="$3"
settings="$4"
runtime="${TOKENSKIP_RUNTIME_ROOT:?Set TOKENSKIP_RUNTIME_ROOT to the Scholar MLX runtime}"
repo="${SLURM_SUBMIT_DIR:?}"
test -f "$model/config.json"
test -s "$data/train.jsonl"
test -s "$data/valid.jsonl"
test -s "$settings"
test ! -e "$output/adapters.safetensors"
mkdir -p "$output"

export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_CUDA_HOME="$runtime/cuda-12.9"
export APPTAINERENV_TMPDIR="$runtime/tmp"
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
rows=$(wc -l < "$data/train.jsonl")
apptainer exec --cleanenv --nv --bind /scratch/scholar --pwd "$repo" \
    "$runtime/python312-bookworm.sif" "$runtime/mlx-env/bin/python" -u -m mlx_lm.lora \
    --config "$settings" --model "$model" --data "$data" --adapter-path "$output" \
    --iters "$rows" --save-every "$rows" --steps-per-eval "$rows"
test -s "$output/adapters.safetensors"
