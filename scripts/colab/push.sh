#!/usr/bin/env bash
# Mac -> VM: the package (src/), the scripts, the rendered pack and the Hugging Face token (never printed).
#   bash scripts/colab/push.sh SESSION [/content/quill]
# Over the shared SSH socket; when SSH fails, the tarball goes up with `colab upload` and is unpacked with
# `colab exec`.
set -euo pipefail
here="$(cd "$(dirname "$0")/../.." && pwd)"   # repo root
source "$here/scripts/colab/lib/transport.sh"
transport_init "$1"
dest="${2:-/content/quill}"
stage="$(mktemp -d)"
trap 'rm -rf -- "$stage"' EXIT
mkdir -p "$stage/code"
for d in src scripts pack; do rsync -a --exclude __pycache__ --exclude .incoming "$here/$d" "$stage/code/"; done
( cd "$here" && find src scripts pack -type f -not -path "*/__pycache__/*" -print0 | sort -z | xargs -0 shasum -a 256 | shasum -a 256 | cut -c1-16 ) > "$stage/code/REVISION"
tar czf "$stage/quill.tgz" -C "$stage/code" .
echo "code revision $(cat "$stage/code/REVISION"), $(du -h "$stage/quill.tgz" | cut -f1)"
push "$stage/quill.tgz" "$dest.tgz"
unpack="import os, tarfile; os.makedirs('$dest', exist_ok=True); tarfile.open('$dest.tgz').extractall('$dest'); print('unpacked to $dest')"
rssh "python3 -c \"$unpack\"" 2>/dev/null || colab exec -s "$SESSION" --timeout 120 <<< "$unpack"
token="$HOME/.cache/huggingface/token"
if [[ -f "$token" && "$SESSION" != "local" ]]; then
  push "$token" /root/.cache/huggingface/token
  rssh "chmod 600 /root/.cache/huggingface/token" 2>/dev/null || true
  echo "Hugging Face token copied (not shown)"
fi
