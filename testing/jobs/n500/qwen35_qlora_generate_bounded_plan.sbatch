#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-q35-plan256
#SBATCH --partition=gpu
#SBATCH --constraint=a40
#SBATCH --account=scholar
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35/logs/%x-%j.log
set -euo pipefail
max_problems="${1:-50}"
case "$max_problems" in 1|50) ;; *) echo "Expected 1 or 50 problems" >&2; exit 2 ;; esac
condition="${2:-adapted-qwen35}"
case "$condition" in adapted-qwen35|generic) ;; *) echo "Expected adapted-qwen35 or generic" >&2; exit 2 ;; esac
experiment=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35
root=/scratch/scholar/bhowmik1/tokenskip-n500
base=/scratch/scholar/bhowmik1/tokenskip-debug
adapter="$experiment/adapters/torch-$condition/final"
out="$experiment/eval50/generations/$condition/bounded-plan-256.jsonl"
test "$(wc -l < "$root/eval50/eval.jsonl")" -eq 50
test -s "$adapter/adapter_model.safetensors"
mkdir -p "$(dirname "$out")"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
export APPTAINERENV_PYTHONPATH="$experiment/source/training/scripts:$experiment/source/testing/scripts"
export APPTAINERENV_CC="$experiment/source/training/scripts/scholar_host_gcc.sh"
apptainer exec --cleanenv --nv \
  --bind /scratch/scholar,/usr/bin/gcc,/usr/bin/as,/usr/bin/ld,/usr/libexec/gcc,/usr/lib/gcc,/usr/include,/usr/lib64/crti.o:/lib64/crti.o,/usr/lib64/crtn.o:/lib64/crtn.o,/usr/lib64/libgcc_s.so.1:/lib64/libgcc_s.so.1 \
  "$base/runtime/python312-bookworm.sif" "$experiment/torch-env/bin/python" -u \
  "$experiment/source/testing/scripts/generate_qwen35_bounded_plan_eval50.py" \
  --model "$experiment/model-original" --adapter "$adapter" \
  --dev "$root/eval50/eval.jsonl" --out "$out" --plan-cap 256 --cap 4096 \
  --max-problems "$max_problems"
test "$(wc -l < "$out")" -eq "$max_problems"
