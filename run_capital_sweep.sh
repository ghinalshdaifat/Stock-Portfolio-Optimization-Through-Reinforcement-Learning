#!/bin/bash
#SBATCH --job-name=training
#SBATCH --account=system
#SBATCH --output=/gpfs/scratch/hj1314/Stock-Portfolio-Optimization-RL/logs/training_%j.log
#SBATCH --error=/gpfs/scratch/hj1314/Stock-Portfolio-Optimization-RL/logs/training_%j.err
#SBATCH --time=08:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --partition=a100_short
#SBATCH --mem=16G
# Capital sweep disabled: initial_capital has no effect on returns-based metrics.
# Uses the default from config.py (INITIAL_CAPITAL = 100_000).

set -e

REPO_ROOT="/gpfs/scratch/hj1314/Stock-Portfolio-Optimization-RL"
PYTHON="/gpfs/scratch/hj1314/.conda/envs/rl_env/bin/python -u"

cd "$REPO_ROOT"

# PPO
$PYTHON train/train_ppo_multi_asset.py \
  --timesteps 200000

# SAC (uncomment when teammate is ready)
# $PYTHON train/train_sac_multi_asset.py \
#   --timesteps 200000

echo "Done. Results → results/ppo_multi/"
