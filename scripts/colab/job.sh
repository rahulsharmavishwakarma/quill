#!/usr/bin/env bash
# One job of the parallel run: train a student, then generate its eval outputs (both resumable).
# `baseline` only generates with the shipped Qwen3.5-0.8B and the app's built-in prompt.
set -euo pipefail
source "$(dirname "$0")/env.sh"
name="$1"
case "$name" in
  qwen)      model=Qwen/Qwen3.5-0.8B;      lr=2e-5; share=0.36 ;;
  gemma1b)   model=google/gemma-3-1b-it;   lr=2e-5; share=0.40 ;;
  gemma270m) model=google/gemma-3-270m-it; lr=5e-5; share=0.14 ;;
  baseline)  exec "$PY" -m quill.train.generate --model Qwen/Qwen3.5-0.8B --mode app --name baseline --out "$ROOT/preds" --pack "$CODE/pack" --batch-tokens 65536 ${GEN_ARGS:-} ;;
  *) echo "unknown job $name" >&2; exit 2 ;;
esac
share="${SHARE:-$share}"
# shellcheck disable=SC2046  # sync_args and TRAIN_ARGS expand to several arguments
"$PY" -m quill.train.trainer --model "$model" --run-dir "$ROOT/runs/$name" --pack "$CODE/pack" --cache "$ROOT/cache" \
  --lr "$lr" --vram-share "$share" $(sync_args "$name") ${TRAIN_ARGS:-}
"$PY" -m quill.train.generate --model "$ROOT/runs/$name/export" --name "$name" --out "$ROOT/preds" --pack "$CODE/pack" ${GEN_ARGS:-}
