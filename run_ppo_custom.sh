#!/bin/bash
#SBATCH --job-name=ppo_custom_exp
#SBATCH --account=torch_pr_932_general
#SBATCH --output=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/ppo_custom_exp_%j.log
#SBATCH --error=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/ppo_custom_exp_%j.err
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
echo "  PPO with Custom Configuration"
echo "============================================================"
echo ""
echo "Configuration:"
echo "  - Initial capital: $1M (high capital)"
echo "  - Transaction cost: 0.05% (low cost with rebate programs)"
echo "  - Learning rate: 1e-3 (faster learning)"
echo "  - Batch size: 128 (larger batches)"
echo "  - N-steps: 4096 (longer rollout for better advantage estimation)"
echo "  - Timesteps: 100k per reward"
echo "  - 4 parallel environments (default)"
echo ""

$PYTHON train/train_ppo_multi_asset.py \
  --initial-capital 1000000 \
  --transaction-cost 0.0005 \
  --learning-rate 1e-3 \
  --batch-size 128 \
  --n-steps 4096 \
  --timesteps 100000

echo ""
echo "============================================================"
echo "  Done. Check results/ppo_multi/ for outputs."
echo "============================================================"
