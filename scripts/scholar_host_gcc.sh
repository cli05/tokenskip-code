#!/usr/bin/env bash
# Limit Scholar's host compiler libraries to compiler subprocesses only.
export LD_LIBRARY_PATH="/scratch/scholar/bhowmik1/tokenskip-n500-qwen35/host-compiler-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="/scratch/scholar/bhowmik1/tokenskip-n500-qwen35/host-gcc-libs${LIBRARY_PATH:+:$LIBRARY_PATH}"
exec /usr/bin/gcc "$@"
