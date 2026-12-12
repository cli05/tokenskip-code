#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-qwen-generate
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
set -euo pipefail

if [[ $# -lt 5 || $# -gt 10 ]]; then
  echo "Usage: sbatch training/jobs/scholar_generate_qwen.sbatch DATA.jsonl MODEL_DIR ADAPTER_DIR|none PROMPT OUTPUT.jsonl [CAP] [TEMPERATURE] [TOP_P] [TOP_K] [SEED]" >&2
  exit 2
fi
data="$1"
model="$2"
adapter="$3"
prompt="$4"
output="$5"
cap="${6:-4096}"
temperature="${7:-0}"
top_p="${8:-0}"
top_k="${9:-0}"
seed="${10:-577}"
repo="$PWD"
runtime="${TOKENSKIP_RUNTIME_ROOT:-/scratch/scholar/bhowmik1/tokenskip-debug/runtime}"
test -s "$data"
test -f "$model/config.json"
# The venv's Python symlink resolves inside Apptainer.
test -f "$runtime/mlx-env/pyvenv.cfg"
mkdir -p "$(dirname "$output")"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_CUDA_HOME="$runtime/cuda-12.9"
export APPTAINERENV_TMPDIR="$runtime/tmp"
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
export APPTAINERENV_PYTHONPATH="$repo/training/scripts:$repo/testing/scripts"
args=(--dev "$data" --model "$model" --prompt "$prompt" --out "$output" --cap "$cap" \
      --temperature "$temperature" --top-p "$top_p" --top-k "$top_k" --seed "$seed")
if [[ "$adapter" != none ]]; then args+=(--adapter "$adapter"); fi
apptainer exec --cleanenv --nv --bind /scratch/scholar --pwd "$repo" \
  "$runtime/python312-bookworm.sif" "$runtime/mlx-env/bin/python" -u \
  "$repo/testing/scripts/generate_n500_dev.py" "${args[@]}"
