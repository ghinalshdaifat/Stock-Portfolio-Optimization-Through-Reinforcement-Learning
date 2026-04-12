#!/bin/bash
#SBATCH --job-name=sac_multi
#SBATCH --account=cims_ga_1003-2026sp
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/sac_multi_%j.log
#SBATCH --error=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/sac_multi_%j.err
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=16G
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=hy1331@nyu.edu

set -e

REPO_ROOT="/scratch/hy1331/Stock-Portfolio-Optimization-RL"
PYTHON="/home/hy1331/.conda/envs/rl_env/bin/python -u"

cd "$REPO_ROOT"

echo "============================================================"
echo "  SAC multi-asset training"
echo "============================================================"
echo ""
echo "Available options:"
echo "  --initial-capital      Starting portfolio cash (default: 100000)"
echo "  --transaction-cost     Fee as % of trade (default: 0.002 = 0.2%)"
echo "  --learning-rate        SAC learning rate (default: 3e-4)"
echo "  --batch-size           SAC batch size (default: 64)"
echo "  --reward               which | sharpe | drawdown | all (default: all)"
echo "  --timesteps            Total training steps (default: 200000)"
echo "  --tickers              Ticker symbols to trade (default: all 29)"
echo ""
echo "Example customizations:"
echo "  Higher capital:   $PYTHON train/train_sac_multi_asset.py --initial-capital 500000"
echo "  Lower fees:       $PYTHON train/train_sac_multi_asset.py --transaction-cost 0.001"
echo "  Faster learning:  $PYTHON train/train_sac_multi_asset.py --learning-rate 5e-4 --batch-size 128"
echo "  Single reward:    $PYTHON train/train_sac_multi_asset.py --reward sharpe --timesteps 100000"
echo ""
echo "Running with current settings (defaults)..."
echo ""

# Default run (all 3 reward functions, 200k timesteps each)
$PYTHON train/train_sac_multi_asset.py --timesteps 200000

echo ""
echo "============================================================"
echo "  Done. Results saved to results/sac_multi/"
echo "============================================================"
