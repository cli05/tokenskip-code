#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-q35-torch
#SBATCH --partition=cpu
#SBATCH --account=scholar
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35/logs/%x-%j.log
set -euo pipefail
experiment=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35
base=/scratch/scholar/bhowmik1/tokenskip-debug
image="$base/runtime/python312-bookworm.sif"
env="$experiment/torch-env"
if [[ ! -x "$env/bin/python" ]]; then
  apptainer exec --cleanenv --bind /scratch/scholar "$image" python3 -m venv "$env"
fi
apptainer exec --cleanenv --bind /scratch/scholar "$image" \
  "$env/bin/python" -m pip install --upgrade pip
apptainer exec --cleanenv --bind /scratch/scholar "$image" \
  "$env/bin/python" -m pip install \
  'torch==2.9.1' 'transformers==5.26.0' \
  'peft' 'trl' 'bitsandbytes' 'accelerate' 'datasets'
# Qwen3.5 has built-in PyTorch fallbacks; avoid optional Hub kernels that
# require runtime downloads and publisher verification on compute nodes.
apptainer exec --cleanenv --bind /scratch/scholar "$image" \
  "$env/bin/python" -m pip uninstall -y kernels
apptainer exec --cleanenv --bind /scratch/scholar "$image" \
  "$env/bin/python" -m pip freeze > "$experiment/torch-env-freeze.txt"
