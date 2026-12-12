#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-q35-balanced20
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
#SBATCH --output=/scratch/scholar/bhowmik1/tokenskip-lcb-balanced20/logs/%x-%j.log
set -euo pipefail
condition="${1:?Pass base, adapted-qwen35, or generic}"
case "$condition" in base|adapted-qwen35|generic) ;; *) exit 2 ;; esac
stage=/scratch/scholar/bhowmik1/tokenskip-lcb-balanced20
experiment=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35
base=/scratch/scholar/bhowmik1/tokenskip-debug
out="$stage/generations/$condition/bounded-plan-256.jsonl"
test "$(wc -l < "$stage/prompts.jsonl")" -eq 20
adapter_args=()
if [[ "$condition" != base ]]; then
  adapter="$experiment/adapters/torch-$condition/final"
  test -s "$adapter/adapter_model.safetensors"
  adapter_args=(--adapter "$adapter")
fi
mkdir -p "$(dirname "$out")"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
export APPTAINERENV_PYTHONPATH="$experiment/source/training/scripts:$experiment/source/testing/scripts"
export APPTAINERENV_CC="$experiment/source/training/scripts/scholar_host_gcc.sh"
apptainer exec --cleanenv --nv \
  --bind /scratch/scholar,/usr/bin/gcc,/usr/bin/as,/usr/bin/ld,/usr/libexec/gcc,/usr/lib/gcc,/usr/include,/usr/lib64/crti.o:/lib64/crti.o,/usr/lib64/crtn.o:/lib64/crtn.o,/usr/lib64/libgcc_s.so.1:/lib64/libgcc_s.so.1 \
  "$base/runtime/python312-bookworm.sif" "$experiment/torch-env/bin/python" -u \
  "$experiment/source/testing/scripts/generate_qwen35_bounded_plan_eval50.py" \
  --model "$experiment/model-original" "${adapter_args[@]}" \
  --dev "$stage/prompts.jsonl" --out "$out" \
  --expected-problems 20 --max-problems 20 --plan-cap 256 --cap 4096
test "$(wc -l < "$out")" -eq 20
