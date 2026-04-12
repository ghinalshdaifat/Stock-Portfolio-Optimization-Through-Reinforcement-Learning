#!/bin/bash
#SBATCH --job-name=ppo_multi
#SBATCH --account=torch_pr_932_general
#SBATCH --output=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/ppo_multi_%j.log
#SBATCH --error=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/ppo_multi_%j.err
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
echo "  PPO multi-asset training"
echo "============================================================"
echo ""
echo "Available options:"
echo "  --initial-capital      Starting portfolio cash (default: 100000)"
echo "  --transaction-cost     Fee as % of trade (default: 0.002 = 0.2%)"
echo "  --learning-rate        PPO learning rate (default: 3e-4)"
echo "  --batch-size           PPO batch size (default: 64)"
echo "  --n-steps              PPO rollout buffer size (default: 2048)"
echo "  --reward               pnl | sharpe | drawdown | all (default: all)"
echo "  --timesteps            Total training steps (default: 200000)"
echo "  --tickers              Ticker symbols to trade (default: all 29)"
echo ""
echo "Example customizations:"
echo "  Higher capital:   $PYTHON train/train_ppo_multi_asset.py --initial-capital 500000"
echo "  Lower fees:       $PYTHON train/train_ppo_multi_asset.py --transaction-cost 0.001"
echo "  Larger horizon:   $PYTHON train/train_ppo_multi_asset.py --n-steps 4096"
echo "  Single reward:    $PYTHON train/train_ppo_multi_asset.py --reward sharpe --timesteps 100000"
echo ""
echo "Running with current settings (defaults, 4 parallel envs)..."
echo ""

# Default run (all 3 reward functions, 200k timesteps each, 4 parallel envs)
$PYTHON train/train_ppo_multi_asset.py --timesteps 200000

echo ""
echo "============================================================"
echo "  Done. Results saved to results/ppo_multi/"
echo "============================================================"
