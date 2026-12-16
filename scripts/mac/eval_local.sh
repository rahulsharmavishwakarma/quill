#!/usr/bin/env bash
# Evaluate a writer on this Mac with Apple MPS: greedy outputs on every eval prompt, then the scores.
# Evals run here, not on a rented GPU: Colab is for training only, and its runtime is released as
# soon as the trained model is exported and copied to the Mac.
#
#   bash scripts/mac/eval_local.sh                 # start in the background: nohup, nice 10, caffeinate -i
#   bash scripts/mac/eval_local.sh --follow        # start, then follow the log (Ctrl-C stops following only)
#   bash scripts/mac/eval_local.sh --stop          # SIGTERM; finished batches are kept, a rerun resumes
#   bash scripts/mac/eval_local.sh --status        # pid, last progress line, scores when done
#
# Resumable: `quill.train.generate` appends each finished batch to $OUT/preds/$NAME.jsonl and skips those
# prompts on a rerun; $OUT/preds/$NAME.done marks completion. Scoring (`quill.train.score`) covers every
# system in $OUT/preds, so put a baseline's .jsonl there to compare.
#
# Settings (environment):
#   MODEL=rahulsharmavishwakarma/vesper-quill-0.8b               a Hub id, an exported model dir, or a model.tar
#                                        (unpacked beside it), or a Hub id such as Qwen/Qwen3.5-0.8B
#   NAME=qwen                            system name: $OUT/preds/$NAME.jsonl
#   MODE=chat                            chat (student: own template + custom-model prompt) or app
#                                        (the shipped built-in Qwen prompt; the baseline)
#   OUT=<MODEL's run dir>/mac-eval       preds/, results/, eval.log
#   SETS=""                              limit to these eval sets (fleurs_test heldout_web rule_val teacher_val)
#   LIMIT=0                              first N prompts per set (0 = all 12,824)
#   BATCH_TOKENS=65536                   prompt + new tokens per generation batch (halves rows on OOM)
#   MPS_MEM_GB=40                        MPS allocation cap (PYTORCH_MPS_HIGH_WATERMARK_RATIO), so the Mac
#                                        stays usable; past it generation halves its batch
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
CODE="$(cd "$here/../.." && pwd)"   # repo root
MODEL="${MODEL:-rahulsharmavishwakarma/vesper-quill-0.8b}"
NAME="${NAME:-qwen}"
MODE="${MODE:-chat}"
SETS="${SETS:-}"
LIMIT="${LIMIT:-0}"
BATCH_TOKENS="${BATCH_TOKENS:-65536}"
MPS_MEM_GB="${MPS_MEM_GB:-40}"
if [[ "$MODEL" == *.tar ]]; then
  dir="$(dirname "$MODEL")"
  [ -d "$dir/model" ] || tar -xf "$MODEL" -C "$dir"
  MODEL="$dir/model"
fi
if [ -d "$MODEL" ]; then OUT="${OUT:-$(dirname "$MODEL")/mac-eval}"; else OUT="${OUT:-$HOME/vesper-quill-runs/mac-eval}"; fi
mkdir -p "$OUT"
LOG="$OUT/eval.log"
PID_FILE="$OUT/eval-$NAME.pid"
# One uv environment, pinned like the VM (scripts/colab/requirements.txt); torch from PyPI has MPS.
PY=(uv run --quiet --no-project --python 3.13 --with torch --with transformers==5.27.1 --with safetensors
    --with huggingface_hub --with num2words --with jinja2 --with numpy python)
export PYTHONPATH="$CODE/src" PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1

running() { [ -e "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }

case "${1:-}" in
  --stop)
    if running; then pkill -TERM -P "$(cat "$PID_FILE")" 2>/dev/null || true; kill -TERM "$(cat "$PID_FILE")"; echo "stopped; rerun to resume"
    else echo "not running"; fi
    exit 0 ;;
  --status)
    if running; then echo "running (pid $(cat "$PID_FILE"))"; else echo "not running"; fi
    tr '\r' '\n' < "$LOG" 2>/dev/null | grep -E "^$NAME: |Traceback|Error" | tail -n 2 || true
    [ -e "$OUT/results/summary.md" ] && head -n 4 "$OUT/results/summary.md"
    exit 0 ;;
  ""|--follow) ;;
  *) sed -n '2,30p' "$0"; exit 2 ;;
esac

if running; then echo "already running (pid $(cat "$PID_FILE"))" >&2; exit 1; fi
command -v uv >/dev/null || { echo "uv is required" >&2; exit 1; }
ratio=$("${PY[@]}" -c "import torch,sys; m=torch.mps.recommended_max_memory()/2**30; print(f'{min(1.0, $MPS_MEM_GB/m):.2f}')")
export PYTORCH_MPS_HIGH_WATERMARK_RATIO="$ratio" PYTORCH_MPS_LOW_WATERMARK_RATIO="$ratio"  # low must not exceed high (default 1.4)

gen=(-m quill.train.generate --model "$MODEL" --name "$NAME" --mode "$MODE" --out "$OUT/preds" --pack "$CODE/pack"
     --batch-tokens "$BATCH_TOKENS" --limit "$LIMIT")
if [ -n "$SETS" ]; then read -r -a sets <<< "$SETS"; gen+=(--sets "${sets[@]}"); fi
score=(-m quill.train.score --preds "$OUT/preds" --out "$OUT/results" --pack "$CODE/pack")
cmd="$(printf '%q ' "${PY[@]}" "${gen[@]}") && $(printf '%q ' "${PY[@]}" "${score[@]}")"
echo "[$(date '+%F %T')] $NAME ($MODE) on MPS, cap ${MPS_MEM_GB} GB (ratio $ratio): $MODEL" >> "$LOG"
cd "$CODE"
nohup nice -n 10 caffeinate -i bash -c "$cmd" >> "$LOG" 2>&1 &
echo $! > "$PID_FILE"
echo "started $NAME (pid $!); log: $LOG; results: $OUT/results/summary.md"
if [ "${1:-}" = "--follow" ]; then tail -f "$LOG"; fi
