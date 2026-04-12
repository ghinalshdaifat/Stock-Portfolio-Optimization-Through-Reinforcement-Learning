#!/bin/bash
# run_pipeline.sh
# Fetches data, engineers features, runs smoke tests, and saves CSVs to data/saved/.
# Run from the repo root: bash run_pipeline.sh
set -e

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$REPO_ROOT/.venv"

# ── 1. Create & activate virtual environment ──────────────────────────────────
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment at .venv ..."
    python3 -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"

# ── 2. Install dependencies ───────────────────────────────────────────────────
echo "Installing requirements ..."
pip install --quiet --upgrade pip
pip install --quiet -r "$REPO_ROOT/requirements.txt"

# ── 3. Run data pipeline ──────────────────────────────────────────────────────
echo ""
echo "=== Running data pipeline (main.py) ==="
cd "$REPO_ROOT"
python main.py

echo ""
echo "=== Pipeline complete. Data saved to data/saved/ ==="
