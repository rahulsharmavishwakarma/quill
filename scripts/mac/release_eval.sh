#!/usr/bin/env bash
# Score every release format of a writer on this Mac against the bf16 reference, on one fixed subset.
#
#   bash scripts/mac/release_eval.sh            # background: nohup, nice 10, caffeinate -i; log in $OUT/release-eval.log
#   bash scripts/mac/release_eval.sh --status
#
# For each GGUF in $RELEASE it starts llama-server (Metal, 16 slots), runs `quill.train.generate --backend llama`,
# then stops the server; for each MLX dir it runs `--backend mlx`. All use the same prompts (the student's
# chat template + the app's custom-model system prompt), greedy decoding and new-token budgets, on the
# `--per-lang $PER_LANG` subset (up to K rows per eval set and language, fixed by id hash). The bf16
# reference (`bf16-hf`) and the shipped baseline are the full-run predictions restricted to the same rows.
# Resumable: finished systems are skipped (generate.py resumes inside a system too). Then `quill.train.score`.
#
# LANE=gguf|mlx|all (default all): run only that family, so the GGUF lane (llama-server) and the MLX lane run
# at the same time (`LANE=gguf bash ...; LANE=mlx bash ...`); each lane has its own log and pid, and scores
# whatever predictions exist when it finishes (the last lane to finish has every system).
# Settings: RELEASE (GGUF files and MLX dirs), REF_PREDS (full-run preds dir with qwen.jsonl and
# baseline.jsonl), TOKENIZER (HF model dir: prompt text and budgets), OUT, PER_LANG=40, PORT=8090, SLOTS=16.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
CODE="$(cd "$here/../.." && pwd)"   # repo root
RUN="${RUN:?set RUN to the run directory holding final/ (model, preds) and release/ (GGUF, MLX)}"
RELEASE="${RELEASE:-$RUN/release}"
REF_PREDS="${REF_PREDS:-$RUN/final/preds}"
TOKENIZER="${TOKENIZER:-$RUN/final/model}"
OUT="${OUT:-$RUN/release-eval}"
PER_LANG="${PER_LANG:-40}"
PORT="${PORT:-8090}"
SLOTS="${SLOTS:-16}"
LLAMA="${LLAMA:-$(dirname "$(command -v llama-server || echo ./llama-server)")}"  # llama.cpp build/bin
LANE="${LANE:-all}"
LOG="$OUT/release-eval-$LANE.log"
PID_FILE="$OUT/release-eval-$LANE.pid"
mkdir -p "$OUT/preds"

if [ "${1:-}" = "--status" ]; then
  if [ -e "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then echo "running"; else echo "not running"; fi
  tr '\r' '\n' < "$LOG" | grep -E "^==|: [0-9]+/[0-9]+|Traceback|Error|DONE" | tail -n 3
  exit 0
fi
if [ "${1:-}" != "--fg" ]; then
  LANE="$LANE" nohup nice -n 10 caffeinate -i bash "$0" --fg >> "$LOG" 2>&1 &
  echo $! > "$PID_FILE"
  echo "started (pid $!); log: $LOG"
  exit 0
fi

export PYTHONPATH="$CODE/src" TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
PY=(uv run --quiet --no-project --python 3.13 --with torch --with transformers==5.27.1 --with jinja2 --with num2words
    --with mlx-lm==0.32.2 python)
cd "$CODE"
gen=(-m quill.train.generate --pack "$CODE/pack" --out "$OUT/preds" --per-lang "$PER_LANG")

# References on the same rows
"${PY[@]}" - "$OUT/preds" "$REF_PREDS" "$PER_LANG" <<'EOF'
import json, sys
from pathlib import Path
from quill.train.data import read_gz
from quill.train.generate import subset
out, ref, k = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
ids = {r["id"] for r in subset(read_gz("pack/eval.jsonl.gz"), k)}
for src, name in (("qwen", "bf16-hf"), ("baseline", "baseline")):
    rows = [l for l in open(ref / f"{src}.jsonl", encoding="utf-8") if json.loads(l)["id"] in ids]
    (out / f"{name}.jsonl").write_text("".join(rows), encoding="utf-8")
    print(f"== {name}: {len(rows)} reference rows")
EOF

server=""
stop_server() { [ -n "$server" ] && kill "$server" 2>/dev/null && wait "$server" 2>/dev/null; server=""; }
trap stop_server EXIT

for gguf in "$RELEASE"/*.gguf; do
  [ "$LANE" = mlx ] && break
  q="${gguf##*-0.8b-}"; q="${q%.gguf}"
  [[ "$gguf" == *imatrix* ]] && continue
  name="gguf-$q"
  [ -e "$OUT/preds/$name.done" ] && { echo "== $name: done"; continue; }
  echo "== $name: $(date '+%T')"
  "$LLAMA/llama-server" -m "$gguf" -ngl 99 -c $((SLOTS * 2048)) --parallel "$SLOTS" --port "$PORT" -fa on --no-webui \
    > "$OUT/server-$name.log" 2>&1 &
  server=$!
  until curl -s "localhost:$PORT/health" | grep -q ok; do
    kill -0 "$server" 2>/dev/null || { echo "llama-server failed: $OUT/server-$name.log"; exit 1; }
    sleep 1
  done
  "${PY[@]}" "${gen[@]}" --backend llama --server "http://127.0.0.1:$PORT" --parallel "$SLOTS" --model "$TOKENIZER" --name "$name"
  stop_server
done

for dir in "$RELEASE"/*-mlx-*/; do
  [ "$LANE" = gguf ] && break
  dir="${dir%/}"; name="mlx-${dir##*-mlx-}"
  [ -e "$OUT/preds/$name.done" ] && { echo "== $name: done"; continue; }
  echo "== $name: $(date '+%T')"
  "${PY[@]}" "${gen[@]}" --backend mlx --model "$dir" --name "$name"
done

"${PY[@]}" -m quill.train.score --preds "$OUT/preds" --out "$OUT/results" --pack "$CODE/pack"
echo "DONE $(date '+%F %T')"
