#!/usr/bin/env bash
# VM -> Mac for the whole run: each student's checkpoints, best weights and exported model (sha256-verified,
# via sync_runs.sh), plus outputs, scores and logs every --interval seconds, until ALL_DONE/ALL_FAILED.
#   bash scripts/colab/sync_all.sh SESSION [/content/wroot] [~/vesper-quill-runs/<date>]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/lib/transport.sh"
session="$1"; root="${2:-/content/wroot}"
dest="${3:-$HOME/vesper-quill-runs/$(date +%Y%m%d)}"
interval="${INTERVAL:-300}"
transport_init "$session"
mkdir -p "$dest"/{preds,results,logs}
for run in ${RUNS:-qwen gemma1b gemma270m}; do
  nohup bash "$here/sync_runs.sh" --interval "$interval" "$session" "$root/runs/$run" "$dest/runs/$run" >> "$dest/logs/sync-$run.log" 2>&1 &
done
while true; do
  pull_matching "$root/preds" "$dest/preds" "*.jsonl" "*.done"
  pull_matching "$root/results" "$dest/results" "*.json" "*.md"
  pull_matching "$root/logs/parallel" "$dest/logs" "*.log" "*.csv"
  pull_matching "$root" "$dest" "ALL_DONE" "ALL_FAILED"
  if [[ -f "$dest/ALL_DONE" ]]; then echo "run finished: ALL_DONE"; break; fi
  if [[ -f "$dest/ALL_FAILED" ]]; then echo "run finished: ALL_FAILED"; break; fi
  sleep "$interval"
done
