#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-code
#SBATCH --partition=gpu
#SBATCH --account=scholar
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.log

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
runtime="/scratch/scholar/${USER:?}/tokenskip-qwen-cap4096"
image="$runtime/python312-bookworm.sif"
venv="$runtime/mlx-env"
previous="$(realpath ../tokenskip-qwen-cap4096)"
test -s "$image" || { echo "Missing Apptainer image: $image" >&2; exit 1; }
test -s "$venv/pyvenv.cfg" || { echo "Missing MLX environment: $venv" >&2; exit 1; }
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_CUDA_HOME="$runtime/cuda-12.9"
export APPTAINERENV_TMPDIR="$runtime/tmp"
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
test -f "$APPTAINERENV_CUDA_HOME/include/cuda_runtime.h"
gpu=(apptainer exec --cleanenv --nv --bind "$runtime,$previous,$PWD" --pwd "$PWD" "$image" "$venv/bin/python" -u)
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

case "${1:?Choose train or eval}" in
    train)
        "${gpu[@]}" -m mlx_lm.lora --config code-only.yaml
        test -s adapters/code-only/adapters.safetensors
        ;;
    eval|concise)
        case "${2:-${SLURM_ARRAY_TASK_ID:-}}" in
            0) label=base; adapter=() ;;
            1) label=full-reasoning; adapter=(--adapter "$previous/adapters/full-reasoning-qwen-pilot") ;;
            2) label=llmlingua2; adapter=(--adapter "$previous/adapters/llmlingua2-qwen-pilot") ;;
            code-only) label=code-only; adapter=(--adapter adapters/code-only) ;;
            *) echo 'Choose base (0), full reasoning (1), LLMLingua-2 (2), or code-only.' >&2; exit 2 ;;
        esac
        prompts=sft/code-prompts.json
        output=results
        if [[ "$1" == concise ]]; then
            prompts=concise-prompts.json
            output=results-concise
        fi
        "${gpu[@]}" generate_pilot_dev.py --model "$previous/model" "${adapter[@]}" \
            --prompts "$prompts" --retention 0 --cap 4096 --out "$output/$label"
        ;;
    *) echo 'Choose train, eval, or concise.' >&2; exit 2 ;;
esac
