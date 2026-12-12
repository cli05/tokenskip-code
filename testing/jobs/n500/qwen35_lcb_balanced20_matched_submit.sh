#!/usr/bin/env bash
set -euo pipefail
condition="${1:?Pass code-grounded or pruned-matched}"
jobs_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
first="$(sbatch --parsable "$jobs_dir/qwen35_lcb_balanced20_matched_generate.sbatch" "$condition")"
resume="$(sbatch --parsable --dependency="afterany:$first" \
  "$jobs_dir/qwen35_lcb_balanced20_matched_generate.sbatch" "$condition")"
score="$(sbatch --parsable --dependency="afterok:$resume" \
  "$jobs_dir/qwen35_lcb_balanced20_matched_score.sbatch" "$condition")"
printf 'generation=%s resume=%s scoring=%s\n' "$first" "$resume" "$score"
