#!/bin/bash
#SBATCH --job-name=rl_portfolio
#SBATCH --account=torch_pr_932_general
#SBATCH --output=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/rl_portfolio_%j.log
#SBATCH --error=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/rl_portfolio_%j.err
#SBATCH --time=08:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --comment="preemption=yes;requeue=true"

set -e

REPO_ROOT="/scratch/hy1331/Stock-Portfolio-Optimization-RL"

# ── Environment ───────────────────────────────────────────────────────────────
PYTHON="/scratch/hy1331/.conda/envs/rl_env/bin/python -u"

cd "$REPO_ROOT"

# ── 1. Data pipeline ──────────────────────────────────────────────────────────
echo "============================================================"
echo "  STEP 1: Data pipeline"
echo "============================================================"
$PYTHON main.py
echo "Data pipeline complete. Data saved to data/saved/"

# ── 2. Multi-asset training ───────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "  STEP 2: PPO multi-asset training"
echo "============================================================"
$PYTHON train/train_ppo_multi_asset.py

echo ""
echo "============================================================"
echo "  STEP 3: SAC multi-asset training"
echo "============================================================"
$PYTHON train/train_sac_multi_asset.py

echo ""
echo "============================================================"
echo "  All steps complete. Results saved to results/"
echo "============================================================"
