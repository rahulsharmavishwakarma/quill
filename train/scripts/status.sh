#!/usr/bin/env bash
# Progress at a glance: launched jobs, last lines of each run, GPU samples, results.
source "$(dirname "$0")/env.sh"
for pid in "$LOGS"/*.pid; do [ -e "$pid" ] && { n=$(basename "$pid" .pid); kill -0 "$(cat "$pid")" 2>/dev/null && echo "running: $n" || echo "stopped: $n"; }; done
for f in "$ROOT"/runs/*/train.log; do [ -e "$f" ] && { echo "== $f"; grep -v autotune "$f" | tail -n 2; }; done
for f in "$LOGS"/parallel/*.log; do [ -e "$f" ] && { echo "== $f"; tail -n 2 "$f"; }; done
ls "$ROOT"/runs/*/DONE "$ROOT"/runs/*/FAILED "$ROOT"/preds/*.done "$ROOT"/ALL_* 2>/dev/null
[ -e "$LOGS/parallel/gpu.csv" ] && tail -n 3 "$LOGS/parallel/gpu.csv"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
