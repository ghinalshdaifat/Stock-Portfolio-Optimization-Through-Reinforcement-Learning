#!/bin/bash
# run_training.sh
# Trains PPO and SAC agents on all tickers simultaneously (multi-asset env).
# Requires data/saved/ to be populated first — run run_pipeline.sh beforehand.
# Run from the repo root: bash run_training.sh
set -e

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$REPO_ROOT/.venv"

# ── Activate virtual environment ──────────────────────────────────────────────
if [ ! -d "$VENV_DIR" ]; then
    echo "Virtual environment not found. Run run_pipeline.sh first."
    exit 1
fi
source "$VENV_DIR/bin/activate"

cd "$REPO_ROOT"

# ── Training ──────────────────────────────────────────────────────────────────
echo "=== Training PPO (multi-asset) ==="
python train/train_ppo_multi_asset.py

echo ""
echo "=== Training SAC (multi-asset) ==="
python train/train_sac_multi_asset.py

echo ""
echo "=== Training complete. Results saved to results/ ==="
