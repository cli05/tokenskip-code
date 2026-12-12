#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-q35-generate50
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
experiment=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35
root=/scratch/scholar/bhowmik1/tokenskip-n500
base=/scratch/scholar/bhowmik1/tokenskip-debug
test -s "$experiment/adapters/torch-generic/final/adapter_model.safetensors"
test "$(wc -l < "$root/eval50/eval.jsonl")" -eq 50
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
export APPTAINERENV_PYTHONPATH="$experiment/source/training/scripts:$experiment/source/testing/scripts"
export APPTAINERENV_CC="$experiment/source/training/scripts/scholar_host_gcc.sh"
apptainer exec --cleanenv --nv \
  --bind /scratch/scholar,/usr/bin/gcc,/usr/bin/as,/usr/bin/ld,/usr/libexec/gcc,/usr/lib/gcc,/usr/include,/usr/lib64/crti.o:/lib64/crti.o,/usr/lib64/crtn.o:/lib64/crtn.o,/usr/lib64/libgcc_s.so.1:/lib64/libgcc_s.so.1 \
  "$base/runtime/python312-bookworm.sif" "$experiment/torch-env/bin/python" -u \
  "$experiment/source/testing/scripts/generate_qwen35_eval50.py" \
  --model "$experiment/model-original" --adapter "$experiment/adapters/torch-generic/final" \
  --dev "$root/eval50/eval.jsonl" \
  --out "$experiment/eval50/generations/ratio100-sample/generic.jsonl"
test "$(wc -l < "$experiment/eval50/generations/ratio100-sample/generic.jsonl")" -eq 50
