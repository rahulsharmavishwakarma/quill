#!/usr/bin/env bash
# VM environment on Colab's Python and CUDA torch (safe to rerun). Pins are in scripts/colab/requirements.txt.
# The fast Qwen3.5 kernels (flash-linear-attention, causal-conv1d) are optional: without them transformers
# falls back to its reference PyTorch path (correct, slower), and the log says which path is in use.
set -euo pipefail
source "$(dirname "$0")/env.sh"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv pip install -q --system -r "$CODE/scripts/colab/requirements.txt"
uv pip install -q --system flash-linear-attention || echo "flash-linear-attention: not installed (reference path)"
timeout 900 uv pip install -q --system --no-build-isolation causal-conv1d || echo "causal-conv1d: not installed (reference path)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h "$ROOT" | tail -1
"$PY" - <<'PY'
import importlib.util, torch, transformers
print("torch", torch.__version__, "CUDA", torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0),
      "capability", torch.cuda.get_device_capability(0), "bf16", torch.cuda.is_bf16_supported(), "| transformers", transformers.__version__)
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16); torch.cuda.synchronize(); (x @ x).sum().item()
for mod in ("fla", "causal_conv1d"):
    print(mod, "available" if importlib.util.find_spec(mod) else "missing (reference path)")
from huggingface_hub import whoami
try:
    whoami(); print("Hugging Face token: ok")
except Exception as e:
    print("Hugging Face token: MISSING or invalid (gated Gemma downloads will fail)", type(e).__name__)
PY
for m in Qwen/Qwen3.5-0.8B google/gemma-3-1b-it google/gemma-3-270m-it; do
  "$PY" -c "from huggingface_hub import snapshot_download as s; s('$m', allow_patterns=['*.json','*.safetensors','*.jinja','*.model','*.txt'])" >/dev/null \
    && echo "downloaded $m" || echo "DOWNLOAD FAILED: $m"
done
