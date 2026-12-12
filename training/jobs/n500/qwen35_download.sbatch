#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-q35-download
#SBATCH --partition=cpu
#SBATCH --account=scholar
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35/logs/%x-%j.log
set -euo pipefail
experiment=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35
base=/scratch/scholar/bhowmik1/tokenskip-debug
export APPTAINERENV_HF_HOME="$experiment/hf-cache"
export APPTAINERENV_HF_XET_HIGH_PERFORMANCE=1
apptainer exec --cleanenv --bind /scratch/scholar \
  "$base/runtime/python312-bookworm.sif" "$base/runtime/mlx-env/bin/python" -u - <<'PY'
from huggingface_hub import snapshot_download
path = snapshot_download(
    repo_id="Qwen/Qwen3.5-9B",
    revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    local_dir="/scratch/scholar/bhowmik1/tokenskip-n500-qwen35/model-original",
    allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt"],
)
print(path, flush=True)
PY
test -f "$experiment/model-original/config.json"
test -f "$experiment/model-original/model.safetensors.index.json"
