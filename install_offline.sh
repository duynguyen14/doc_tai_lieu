#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-$ROOT_DIR/.venv-cpu}"

echo "[1/4] Checking Python version..."
"$PYTHON_BIN" --version

if [ ! -d "$VENV_DIR" ]; then
  echo "[2/4] Creating virtual environment at $VENV_DIR..."
  "$PYTHON_BIN" -m venv "$VENV_DIR"
else
  echo "[2/4] Reusing existing virtual environment at $VENV_DIR..."
fi

echo "[3/4] Verifying and installing offline wheels from ./wheelhouse (no Internet)..."
"$VENV_DIR/bin/python" -m tools.offline verify --wheelhouse "$ROOT_DIR/wheelhouse"
"$VENV_DIR/bin/python" -m tools.offline install --wheelhouse "$ROOT_DIR/wheelhouse"

echo "[4/4] Validating local models and .env configuration..."
"$VENV_DIR/bin/python" -c "
from app.core.config import get_settings
from app.assets import validate_assets
s = get_settings()
for grp in ('ocr', 'mrz', 'extraction'):
    validate_assets(s, group=grp)
print('ALL MODEL ASSETS VALIDATED OK!')
"

echo "Offline installation complete. Start the server with: ./run_offline.sh"
