#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-q35-lcb100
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
#SBATCH --output=/scratch/scholar/bhowmik1/tokenskip-lcb-final100/logs/%x-%j.log
set -euo pipefail
condition="${1:?base, code, full, generic, or adapted-qwen35 required}"
mode="${2:-ratio100}"
case "$condition" in base|code|full|generic|adapted-qwen35) ;; *) exit 2 ;; esac
case "$mode" in code|ratio80|ratio100|bounded-plan-256) ;; *) exit 2 ;; esac
if [[ "$condition" == code && "$mode" != code ]]; then
  echo "Code-only adapter requires code mode" >&2; exit 2
fi
if [[ "$condition" != code && "$mode" == code ]]; then
  echo "Code mode requires code-only adapter" >&2; exit 2
fi
if [[ "$mode" == bounded-plan-256 && "$condition" != generic && "$condition" != adapted-qwen35 ]]; then
  echo "Bounded-plan mode is defined for the two compressor adapters" >&2; exit 2
fi
stage=/scratch/scholar/bhowmik1/tokenskip-lcb-final100
experiment=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35
base=/scratch/scholar/bhowmik1/tokenskip-debug
out="$stage/generations/$condition/${mode}-first20.jsonl"
test "$(wc -l < "$stage/prompts.jsonl")" -eq 100
mkdir -p "$(dirname "$out")"
adapter_args=()
if [[ "$condition" != base ]]; then
  adapter="$experiment/adapters/torch-$condition/final"
  test -s "$adapter/adapter_model.safetensors"
  adapter_args=(--adapter "$adapter")
fi
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
export APPTAINERENV_PYTHONPATH="$experiment/source/training/scripts:$experiment/source/testing/scripts"
export APPTAINERENV_CC="$experiment/source/training/scripts/scholar_host_gcc.sh"
script=generate_qwen35_eval50.py
mode_args=(--prompt "$mode")
if [[ "$mode" == bounded-plan-256 ]]; then
  script=generate_qwen35_bounded_plan_eval50.py
  mode_args=(--plan-cap 256)
fi
apptainer exec --cleanenv --nv \
  --bind /scratch/scholar,/usr/bin/gcc,/usr/bin/as,/usr/bin/ld,/usr/libexec/gcc,/usr/lib/gcc,/usr/include,/usr/lib64/crti.o:/lib64/crti.o,/usr/lib64/crtn.o:/lib64/crtn.o,/usr/lib64/libgcc_s.so.1:/lib64/libgcc_s.so.1 \
  "$base/runtime/python312-bookworm.sif" "$experiment/torch-env/bin/python" -u \
  "$experiment/source/testing/scripts/$script" \
  --model "$experiment/model-original" "${adapter_args[@]}" "${mode_args[@]}" \
  --dev "$stage/prompts.jsonl" --out "$out" \
  --expected-problems 100 --max-problems 20 --cap 4096
test "$(wc -l < "$out")" -eq 20
