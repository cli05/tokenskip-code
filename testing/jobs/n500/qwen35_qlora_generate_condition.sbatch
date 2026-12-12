#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-q35-generate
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
condition="${1:?full, code, or base condition required}"
case "$condition" in full|code|base|adapted-qwen35) ;; *) echo "Invalid condition: $condition" >&2; exit 2 ;; esac
experiment=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35
root=/scratch/scholar/bhowmik1/tokenskip-n500
base=/scratch/scholar/bhowmik1/tokenskip-debug
test "$(wc -l < "$root/eval50/eval.jsonl")" -eq 50
mkdir -p "$experiment/eval50/generations/$condition"
prompt=ratio100
adapter_args=()
if [[ "$condition" == code ]]; then prompt=code; fi
if [[ "$condition" != base ]]; then
  adapter="$experiment/adapters/torch-$condition/final"
  test -s "$adapter/adapter_model.safetensors"
  adapter_args=(--adapter "$adapter")
fi
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
export APPTAINERENV_PYTHONPATH="$experiment/source/training/scripts:$experiment/source/testing/scripts"
export APPTAINERENV_CC="$experiment/source/training/scripts/scholar_host_gcc.sh"
apptainer exec --cleanenv --nv \
  --bind /scratch/scholar,/usr/bin/gcc,/usr/bin/as,/usr/bin/ld,/usr/libexec/gcc,/usr/lib/gcc,/usr/include,/usr/lib64/crti.o:/lib64/crti.o,/usr/lib64/crtn.o:/lib64/crtn.o,/usr/lib64/libgcc_s.so.1:/lib64/libgcc_s.so.1 \
  "$base/runtime/python312-bookworm.sif" "$experiment/torch-env/bin/python" -u \
  "$experiment/source/testing/scripts/generate_qwen35_eval50.py" \
  --model "$experiment/model-original" "${adapter_args[@]}" --prompt "$prompt" \
  --dev "$root/eval50/eval.jsonl" \
  --out "$experiment/eval50/generations/$condition/generic.jsonl"
test "$(wc -l < "$experiment/eval50/generations/$condition/generic.jsonl")" -eq 50
