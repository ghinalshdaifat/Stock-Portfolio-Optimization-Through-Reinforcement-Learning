#!/bin/bash
#SBATCH --job-name=sac_multi
#SBATCH --account=cims_ga_1003-2026sp
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/rl_portfolio_%j.log
#SBATCH --error=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/rl_portfolio_%j.err
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=hy1331@nyu.edu

set -e

REPO_ROOT="/scratch/hy1331/Stock-Portfolio-Optimization-RL"
PYTHON="/home/hy1331/.conda/envs/rl_env/bin/python -u"

cd "$REPO_ROOT"

# ── 1. Data pipeline ──────────────────────────────────────────────────────────
echo "============================================================"
echo "  STEP 1: Data pipeline"
echo "============================================================"
$PYTHON main.py
echo "Data pipeline complete. Data saved to data/saved/"

# ── 2. Multi-asset training ───────────────────────────────────────────────────
# Note: Both training scripts now support customization via CLI arguments.
# Examples:
#   --initial-capital 500000     (default: 100000)
#   --transaction-cost 0.001     (default: 0.002 = 0.2%)
#   --learning-rate 5e-4         (PPO: 3e-4, SAC: 3e-4)
#   --batch-size 128             (default: 64)
#   --timesteps 100000           (default: 500000)
#   --reward sharpe              (all | pnl | sharpe | drawdown)
#   --tickers AAPL MSFT GOOG     (default: all 29 S&P 500 stocks)
#
# See run_ppo.sh or run_sac.sh for full option list.

echo ""
echo "============================================================"
echo "  STEP 2: PPO multi-asset training (500k steps)"
echo "============================================================"
$PYTHON train/train_ppo_multi_asset.py

echo ""
echo "============================================================"
echo "  STEP 3: SAC multi-asset training (500k steps)"
echo "============================================================"
$PYTHON train/train_sac_multi_asset.py

echo ""
echo "============================================================"
echo "  STEP 4: Drawdown penalty sweep (PPO + SAC, 200k steps each)"
echo "============================================================"
$PYTHON train/sweep_drawdown_penalty.py --agent ppo --timesteps 200000
$PYTHON train/sweep_drawdown_penalty.py --agent sac --timesteps 200000

echo ""
echo "============================================================"
echo "  All steps complete. Results saved to results/"
echo "============================================================"
