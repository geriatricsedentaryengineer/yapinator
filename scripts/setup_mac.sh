#!/usr/bin/env bash
# One-time setup on Apple silicon. Creates .venv, installs deps, pre-downloads models for the preset.
#   ./scripts/setup_mac.sh            # balanced preset (Qwen3-8B-4bit + Qwen3-4B-4bit)
#   PRESET=fast ./scripts/setup_mac.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PRESET="${PRESET:-balanced}"

[[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]] || { echo "Needs macOS on Apple silicon (arm64)"; exit 1; }
command -v brew >/dev/null || { echo "Install Homebrew first: https://brew.sh"; exit 1; }
brew list espeak-ng >/dev/null 2>&1 || brew install espeak-ng      # Kokoro G2P fallback for rare words
brew list portaudio >/dev/null 2>&1 || brew install portaudio      # sounddevice backend

PY="${PYTHON:-python3}"
"$PY" -c 'import platform,sys; assert platform.machine()=="arm64", "use a native arm64 Python"; assert (3,10)<=sys.version_info[:2]<=(3,12), "use Python 3.10-3.12"'
"$PY" -m venv .venv
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt

python - <<EOF
from huggingface_hub import snapshot_download
from debate.config import PRESETS
p = PRESETS["$PRESET"]
for repo in {p["main"], p["util"], "mlx-community/Kokoro-82M-bf16", "BAAI/bge-small-en-v1.5",
             "cross-encoder/nli-deberta-v3-xsmall"}:
    print("downloading", repo); snapshot_download(repo)
import mlx.core as mx
print("MLX", mx.__version__, "| device:", mx.default_device())
EOF
echo "Done. Run:  source .venv/bin/activate && python main.py --preset $PRESET"
