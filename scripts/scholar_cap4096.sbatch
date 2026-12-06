#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-4096
#SBATCH --partition=gpu
#SBATCH --account=scholar
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:15:00
#SBATCH --output=logs/%x-%j.log

# Submit from the staged directory with a full A30 or A40 GPU request.
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
results="results/${SLURM_JOB_ID:?}"
if [[ $# -gt 0 ]]; then
    if [[ $# -ne 1 || ! "$1" =~ ^[0-9]+$ || ! -s "results/$1/probe-100.jsonl" ]]; then
        echo "Give the ID of a finished job with saved results to resume." >&2
        exit 2
    fi
    results="results/$1"
fi

runtime="/scratch/scholar/${USER:?}/tokenskip-qwen-cap4096"
mkdir -p "$runtime/cache" "$runtime/tmp"
export APPTAINER_CACHEDIR="$runtime/cache"
export APPTAINER_TMPDIR="$runtime/tmp"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
export APPTAINERENV_TMPDIR="$runtime/tmp"

image="$runtime/python312-bookworm.sif"
venv="$runtime/mlx-env"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
if [[ ! -f "$image" ]]; then
    apptainer pull "$image" docker://python:3.12-slim-bookworm
fi
container=(apptainer exec --cleanenv --bind "$runtime,$PWD" --pwd "$PWD" "$image")
requirements_hash=$(sha256sum requirements.txt | cut -d ' ' -f 1)
if [[ ! -f "$venv/.ready-$requirements_hash" ]]; then
    [[ -x "$venv/bin/python" ]] || "${container[@]}" python -m venv "$venv"
    "${container[@]}" "$venv/bin/python" -m pip install --disable-pip-version-check --no-cache-dir -r requirements.txt
    "${container[@]}" "$venv/bin/python" -m pip check
    touch "$venv/.ready-$requirements_hash"
fi

cuda="$runtime/cuda-12.9"
nvidia="$venv/lib/python3.12/site-packages/nvidia"
mkdir -p "$cuda/include"
for directory in cuda_runtime cuda_nvcc cuda_cccl; do
    cp -asf "$nvidia/$directory/include/." "$cuda/include/"
done
test -f "$cuda/include/cuda_runtime.h"
test -f "$cuda/include/crt/host_config.h"
test -d "$cuda/include/cub"
export APPTAINERENV_CUDA_HOME="$cuda"
export APPTAINERENV_HF_HUB_OFFLINE=1
gpu=(apptainer exec --cleanenv --nv --bind "$runtime,$PWD" --pwd "$PWD" "$image" "$venv/bin/python" -u)
"${gpu[@]}" -m pip freeze > "logs/packages-${SLURM_JOB_ID}.txt"
if [[ ! -s "$results/probe-100.jsonl" ]]; then
    "${gpu[@]}" generate_pilot_dev.py --adapter adapters/full-reasoning-qwen-pilot \
        --retention 100 --probe --out "$results"
fi

for adapter in full-reasoning-qwen-pilot llmlingua2-qwen-pilot; do
    for retention in 100 60; do
        output="$results/$adapter"
        if [[ -s "$output/generations-$retention.jsonl" ]]; then
            echo "Reusing $output/generations-$retention.jsonl"
            continue
        fi
        "${gpu[@]}" generate_pilot_dev.py --adapter "adapters/$adapter" \
            --retention "$retention" --out "$output"
    done
done
