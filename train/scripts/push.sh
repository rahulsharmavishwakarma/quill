#!/usr/bin/env bash
# Mac -> VM: the code, the rendered pack, guard.py/translit.py and the Hugging Face token (never printed).
#   bash scripts/push.sh SESSION [/content/writer]
# Over the shared SSH socket; when SSH fails, the tarball goes up with `colab upload` and is unpacked with
# `colab exec`.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
source "$here/scripts/lib/transport.sh"
transport_init "$1"
dest="${2:-/content/writer}"
stage="$(mktemp -d)"
trap 'rm -rf -- "$stage"' EXIT
mkdir -p "$stage/code"
rsync -a --exclude __pycache__ --exclude .incoming "$here/" "$stage/code/"
cp "$here/../guard.py" "$here/../translit.py" "$stage/code/"
( cd "$here" && find writer scripts pack ../guard.py ../translit.py -type f -not -path "*/__pycache__/*" -print0 | sort -z | xargs -0 shasum -a 256 | shasum -a 256 | cut -c1-16 ) > "$stage/code/REVISION"
tar czf "$stage/writer.tgz" -C "$stage/code" .
echo "code revision $(cat "$stage/code/REVISION"), $(du -h "$stage/writer.tgz" | cut -f1)"
push "$stage/writer.tgz" "$dest.tgz"
unpack="import os, tarfile; os.makedirs('$dest', exist_ok=True); tarfile.open('$dest.tgz').extractall('$dest'); print('unpacked to $dest')"
rssh "python3 -c \"$unpack\"" 2>/dev/null || colab exec -s "$SESSION" --timeout 120 <<< "$unpack"
token="$HOME/.cache/huggingface/token"
if [[ -f "$token" && "$SESSION" != "local" ]]; then
  push "$token" /root/.cache/huggingface/token
  rssh "chmod 600 /root/.cache/huggingface/token" 2>/dev/null || true
  echo "Hugging Face token copied (not shown)"
fi
