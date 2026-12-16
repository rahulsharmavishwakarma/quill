# Sourced by every VM script: paths and GPU settings. Override any variable in the environment.
export CODE="${CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"   # this train/ dir (+ guard.py, translit.py)
export ROOT="${ROOT:-/content/wroot}"            # local NVMe: tokenized cache, runs, preds, results, logs
export SYNC="${SYNC:-}"                          # optional second copy of checkpoints, e.g. /content/drive/MyDrive/vesper-quill
export PY="${PY:-python3}"
export LOGS="${LOGS:-$ROOT/logs}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$ROOT" "$LOGS"
cd "$CODE"
sync_args() { if [ -n "$SYNC" ]; then echo "--copy-dir $SYNC/runs/$1"; fi; }
