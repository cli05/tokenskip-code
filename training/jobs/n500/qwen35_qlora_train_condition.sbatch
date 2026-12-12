#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-q35-sft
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
condition="${1:?full or code condition required}"
case "$condition" in full|code) ;; *) echo "Invalid condition: $condition" >&2; exit 2 ;; esac
experiment=/scratch/scholar/bhowmik1/tokenskip-n500-qwen35
root=/scratch/scholar/bhowmik1/tokenskip-n500
base=/scratch/scholar/bhowmik1/tokenskip-debug
test "$(wc -l < "$root/sft/$condition/train.jsonl")" -eq 500
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
export APPTAINERENV_PYTORCH_ALLOC_CONF=expandable_segments:True
export APPTAINERENV_CC="$experiment/source/training/scripts/scholar_host_gcc.sh"
apptainer exec --cleanenv --nv \
  --bind /scratch/scholar,/usr/bin/gcc,/usr/bin/as,/usr/bin/ld,/usr/libexec/gcc,/usr/lib/gcc,/usr/include,/usr/lib64/crti.o:/lib64/crti.o,/usr/lib64/crtn.o:/lib64/crtn.o,/usr/lib64/libgcc_s.so.1:/lib64/libgcc_s.so.1 \
  "$base/runtime/python312-bookworm.sif" "$experiment/torch-env/bin/python" -u \
  "$experiment/source/training/scripts/train_qwen35_generic_qlora.py" \
  --model "$experiment/model-original" --data "$root/sft/$condition/train.jsonl" \
  --out "$experiment/adapters/torch-$condition"
test -s "$experiment/adapters/torch-$condition/final/adapter_model.safetensors"
