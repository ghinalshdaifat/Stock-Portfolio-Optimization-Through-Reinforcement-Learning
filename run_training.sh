#!/bin/bash
# run_training.sh
# Trains PPO and SAC agents on all tickers simultaneously (multi-asset env).
# Requires data/saved/ to be populated first — run run_pipeline.sh beforehand.
# Run from the repo root: bash run_training.sh
#
# Note: Both training scripts now support CLI customization via flags:
#   --initial-capital 500000     (default: 100000)
#   --transaction-cost 0.001     (default: 0.002 = 0.2%)
#   --learning-rate 5e-4         (default: 3e-4)
#   --batch-size 128             (default: 64)
#   --n-steps 4096               (PPO only; default: 2048)
#   --timesteps 100000           (default: 200000)
#   --reward sharpe              (pnl | sharpe | drawdown | all; default: all)
#   --tickers AAPL MSFT GOOG     (default: all 29 S&P 500 stocks)
#   --seed 123                   (default: 42)
#
# Examples:
#   python train/train_ppo_multi_asset.py --learning-rate 5e-4 --n-steps 4096
#   python train/train_sac_multi_asset.py --batch-size 128 --reward sharpe
#
# For more info, see REFACTORING_COMPLETE.md or run scripts with --help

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
echo "=== Training PPO (multi-asset, default settings) ==="
python train/train_ppo_multi_asset.py

echo ""
echo "=== Training SAC (multi-asset, default settings) ==="
python train/train_sac_multi_asset.py

echo ""
echo "=== Training complete. Results saved to results/ ==="
