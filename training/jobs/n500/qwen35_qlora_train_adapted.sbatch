#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-q35-train-adapted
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
base=/scratch/scholar/bhowmik1/tokenskip-debug
data="$experiment/sft/adapted-qwen35/train.jsonl"
out="$experiment/adapters/torch-adapted-qwen35"
test "$(wc -l < "$data")" -eq 500
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
export APPTAINERENV_PYTORCH_ALLOC_CONF=expandable_segments:True
export APPTAINERENV_CC="$experiment/source/training/scripts/scholar_host_gcc.sh"
apptainer exec --cleanenv --nv \
  --bind /scratch/scholar,/usr/bin/gcc,/usr/bin/as,/usr/bin/ld,/usr/libexec/gcc,/usr/lib/gcc,/usr/include,/usr/lib64/crti.o:/lib64/crti.o,/usr/lib64/crtn.o:/lib64/crtn.o,/usr/lib64/libgcc_s.so.1:/lib64/libgcc_s.so.1 \
  "$base/runtime/python312-bookworm.sif" "$experiment/torch-env/bin/python" -u \
  "$experiment/source/training/scripts/train_qwen35_generic_qlora.py" \
  --model "$experiment/model-original" --data "$data" --out "$out"
test -s "$out/final/adapter_model.safetensors"
