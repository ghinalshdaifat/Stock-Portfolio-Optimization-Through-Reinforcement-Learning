#!/bin/bash
#SBATCH --job-name=ppo_quick_test
#SBATCH --account=torch_pr_932_general
#SBATCH --output=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/ppo_quick_test_%j.log
#SBATCH --error=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/ppo_quick_test_%j.err
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gpus=1
#SBATCH --mem=8G

set -e

REPO_ROOT="/scratch/hy1331/Stock-Portfolio-Optimization-RL"
PYTHON="/scratch/hy1331/.conda/envs/rl_env/bin/python -u"

cd "$REPO_ROOT"

echo "============================================================"
echo "  Quick PPO Test (10k steps, single reward)"
echo "============================================================"

# Quick smoke test: 10k steps on sharpe reward only
$PYTHON train/train_ppo_multi_asset.py \
  --reward sharpe \
  --timesteps 10000

echo ""
echo "============================================================"
echo "  Quick test complete."
echo "============================================================"
