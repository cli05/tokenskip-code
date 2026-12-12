#!/usr/bin/env bash
set -euo pipefail
condition="${1:?Pass base, code, full, generic, or adapted-qwen35}"
mode="${2:?Pass code, ratio80, ratio100, or bounded-plan-256}"
jobs_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
first="$(sbatch --parsable "$jobs_dir/qwen35_lcb100_generate.sbatch" "$condition" "$mode")"
resume="$(sbatch --parsable --dependency="afterany:$first" \
  "$jobs_dir/qwen35_lcb100_generate.sbatch" "$condition" "$mode")"
score="$(sbatch --parsable --dependency="afterok:$resume" \
  "$jobs_dir/qwen35_lcb100_score.sbatch" "$condition" "$mode")"
printf 'generation=%s resume=%s scoring=%s\n' "$first" "$resume" "$score"
