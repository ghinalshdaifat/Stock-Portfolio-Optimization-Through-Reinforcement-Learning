#!/bin/bash
#SBATCH --job-name=capital_sweep
#SBATCH --account=torch_pr_932_general
#SBATCH --output=/gpsf/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/capital_sweep_%A_%a.log
#SBATCH --error=/gpsf/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/capital_sweep_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=16G
#SBATCH --array=0-2        # 3 capital values → indices 0,1,2

set -e

REPO_ROOT="/gpsf/scratch/hy1331/Stock-Portfolio-Optimization-RL"
PYTHON="/gpsf/scratch/hy1331/.conda/envs/rl_env/bin/python -u"

# Map array index → capital amount
CAPITALS=(50000 100000 500000)
CAPITAL=${CAPITALS[$SLURM_ARRAY_TASK_ID]}
SUFFIX="_${CAPITAL}"

cd "$REPO_ROOT"

echo "Array task $SLURM_ARRAY_TASK_ID — capital=$CAPITAL suffix=$SUFFIX"

# PPO
$PYTHON train/train_ppo_multi_asset.py \
  --initial-capital "$CAPITAL" \
  --results-suffix  "$SUFFIX" \
  --timesteps 200000

# SAC (uncomment when teammate is ready)
# $PYTHON train/train_sac_multi_asset.py \
#   --initial-capital "$CAPITAL" \
#   --results-suffix  "$SUFFIX" \
#   --timesteps 200000

echo "Done. Results → results/ppo_multi${SUFFIX}/"
