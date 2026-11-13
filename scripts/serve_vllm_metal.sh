#!/usr/bin/env bash
# OPTIONAL alternative backend: vLLM's Apple-silicon plugin (vllm-metal, MLX underneath), exposed as an
# OpenAI-compatible server. Worth it only if many clients hit the same Mac concurrently; for one
# debate the default in-process MLX engine has lower latency.
#   ./scripts/serve_vllm_metal.sh
#   python main.py --backend http --endpoints http://localhost:8000/v1
set -euo pipefail
MODEL="${MODEL:-Qwen/Qwen3-4B}"
VENV="${VENV:-$HOME/.venv-vllm-metal}"
if [[ ! -x "$VENV/bin/vllm" ]]; then
  curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm-metal/main/install.sh | bash
fi
"$VENV/bin/vllm" serve "$MODEL" --port 8000 --max-model-len 16384 --reasoning-parser qwen3
