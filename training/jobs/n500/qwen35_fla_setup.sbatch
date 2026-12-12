#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-q35-fla
#SBATCH --partition=cpu
#SBATCH --account=scholar
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35/logs/%x-%j.log
set -euo pipefail
experiment=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35
image=/scratch/scholar/bhowmik1/tokenskip-debug/runtime/python312-bookworm.sif
env="$experiment/torch-env"
apptainer exec --cleanenv --bind /scratch/scholar "$image" \
  "$env/bin/python" -m pip install 'flash-linear-attention[cuda]'
apptainer exec --cleanenv --bind /scratch/scholar "$image" \
  "$env/bin/python" -c 'from fla.ops.gated_delta_rule import chunk_gated_delta_rule; print("FLA import OK")'
