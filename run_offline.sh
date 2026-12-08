#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

VENV_DIR="${VENV_DIR:-$ROOT_DIR/.venv-cpu}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
export CUDA_VISIBLE_DEVICES=""
export LD_LIBRARY_PATH="$ROOT_DIR/third_party/llama.cpp/bin:${LD_LIBRARY_PATH:-}"

mkdir -p "$ROOT_DIR/logs"
exec "$VENV_DIR/bin/python" -m tools.run
