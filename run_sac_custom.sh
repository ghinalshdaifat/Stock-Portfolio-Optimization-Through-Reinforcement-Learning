#!/bin/bash
#SBATCH --job-name=sac_custom_exp
#SBATCH --account=torch_pr_932_general
#SBATCH --output=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/sac_custom_exp_%j.log
#SBATCH --error=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/sac_custom_exp_%j.err
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=16G

set -e

REPO_ROOT="/scratch/hy1331/Stock-Portfolio-Optimization-RL"
PYTHON="/scratch/hy1331/.conda/envs/rl_env/bin/python -u"

cd "$REPO_ROOT"

echo "============================================================"
echo "  SAC with Custom Configuration"
echo "============================================================"
echo ""
echo "Configuration:"
echo "  - Initial capital: $500k"
echo "  - Transaction cost: 0.1% (lower, for high-freq trading)"
echo "  - Learning rate: 5e-4 (faster learning)"
echo "  - Batch size: 128 (larger, for more stable updates)"
echo "  - Timesteps: 100k per reward"
echo "  - Tickers: Top 10 tech stocks"
echo ""

$PYTHON train/train_sac_multi_asset.py \
  --initial-capital 500000 \
  --transaction-cost 0.001 \
  --learning-rate 5e-4 \
  --batch-size 128 \
  --timesteps 100000

echo ""
echo "============================================================"
echo "  Done. Check results/sac_multi/ for outputs."
echo "============================================================"
