#!/usr/bin/env bash
# Score generated Python in an isolated, offline container.
set -euo pipefail

if [[ $# -ne 6 ]]; then
  echo 'Usage: score_livecodebench_docker.sh UPSTREAM DEPS MANIFEST DATASET GENERATIONS TOKENIZER' >&2
  exit 2
fi

repo=$(cd "$(dirname "$0")/../.." && pwd)
upstream=$(realpath "$1")
deps=$(realpath "$2")
manifest=$(realpath "$3")
dataset=$(realpath "$4")
generations=$(realpath "$5")
tokenizer=$(realpath "$6")
image='python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016'

docker run --pull=never --rm --network=none --read-only --cap-drop=ALL \
  --security-opt=no-new-privileges --memory=2g --cpus=2 --pids-limit=128 \
  --user=65534:65534 --tmpfs /tmp:rw,nosuid,nodev,noexec,mode=1777,size=256m \
  --mount "type=bind,src=$repo/testing/scripts,dst=/scripts,readonly" \
  --mount "type=bind,src=$upstream,dst=/upstream,readonly" \
  --mount "type=bind,src=$deps,dst=/deps,readonly" \
  --mount "type=bind,src=$manifest,dst=/manifest.json,readonly" \
  --mount "type=bind,src=$dataset,dst=/dataset.jsonl,readonly" \
  --mount "type=bind,src=$generations,dst=/generations.jsonl,readonly" \
  --mount "type=bind,src=$tokenizer,dst=/tokenizer.json,readonly" \
  -e PYTHONPATH=/upstream:/deps:/scripts -e OPENBLAS_NUM_THREADS=1 "$image" \
  sh -ec 'python /scripts/evaluate_livecodebench.py --manifest /manifest.json --dataset /dataset.jsonl --generations /generations.jsonl --tokenizer /tokenizer.json --output /tmp/report.json >&2; cat /tmp/report.json'
