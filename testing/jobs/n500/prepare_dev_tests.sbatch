#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-n500-tests
#SBATCH --partition=cpu
#SBATCH --account=scholar
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/scholar/bhowmik1/tokenskip-n500/logs/%x-%j.log
set -euo pipefail
root=/scratch/scholar/bhowmik1/tokenskip-n500
base=/scratch/scholar/bhowmik1/tokenskip-debug
export APPTAINERENV_PYTHONPATH="$root/source/training/scripts:$root/source/testing/scripts"
export APPTAINERENV_TMPDIR="$base/runtime/tmp"
container=(apptainer exec --cleanenv --bind "$root,$base" --pwd "$root" "$base/runtime/python312-bookworm.sif" "$base/bert-env/bin/python" -u)
"${container[@]}" "$root/source/testing/scripts/prepare_n500_dev_tests.py" \
  --dev "$root/data/dev.jsonl" --cache "$root/source-test-cache" \
  --out "$root/data/dev-source-tests.jsonl"
test "$(wc -l < "$root/data/dev-source-tests.jsonl")" -eq 100
