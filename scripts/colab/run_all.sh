#!/usr/bin/env bash
# The whole run on one GPU: baseline outputs and the three students in parallel, then scoring.
# Every job resumes, so rerunning this script after a disconnect or a VM restart continues the run.
#   bash scripts/colab/launch.sh all scripts/colab/run_all.sh
set -uo pipefail
source "$(dirname "$0")/env.sh"
JOBS="${JOBS:-baseline qwen gemma1b gemma270m}"
args=()
for j in $JOBS; do args+=(--job "$j" "bash $CODE/scripts/colab/job.sh $j"); done
"$PY" -m quill.runtime.parallel --parallel 4 --logs "$LOGS/parallel" "${args[@]}"
status=$?
"$PY" -m quill.train.score --preds "$ROOT/preds" --out "$ROOT/results" --pack "$CODE/pack"
if [ "$status" = 0 ]; then date > "$ROOT/ALL_DONE"; else echo "some jobs failed (exit $status); rerun to resume" > "$ROOT/ALL_FAILED"; fi
exit "$status"
