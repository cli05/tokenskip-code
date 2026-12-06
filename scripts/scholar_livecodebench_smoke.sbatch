#!/usr/bin/env bash
#SBATCH --job-name=tokenskip-lcb-smoke
#SBATCH --partition=cpu
#SBATCH --account=scholar
#SBATCH --qos=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.log

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"

work="$PWD"
runtime="/scratch/scholar/${USER:?}/tokenskip-livecodebench"
mkdir -p "$runtime"
image="${LCB_IMAGE:-$runtime/python312-bookworm.sif}"
if [[ ! -s "$image" ]]; then
    apptainer pull "$image" docker://python:3.12-slim-bookworm
fi
container=(apptainer exec --cleanenv --containall --bind "$work:/work" --pwd /work "$image")
install_tmp=".pip-tmp/$SLURM_JOB_ID"
mkdir -p "$install_tmp"
"${container[@]}" python -m venv .venv
"${container[@]}" env TMPDIR="/work/$install_tmp" .venv/bin/python -m pip install \
    --disable-pip-version-check --no-cache-dir -r requirements-livecodebench.txt
"${container[@]}" .venv/bin/python -c 'import platform; print("Runtime:", platform.system(), platform.machine(), platform.python_version())'
"${container[@]}" env PYTHONPATH=/work/upstream OPENBLAS_NUM_THREADS=1 .venv/bin/python \
    scripts/smoke_livecodebench.py --dataset test6.jsonl --tokenizer tokenizer.json \
    --out "results/$SLURM_JOB_ID"
