#!/bin/bash
#SBATCH --job-name=sac_multi
#SBATCH --account=torch_pr_932_general
#SBATCH --output=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/sac_multi_%j.log
#SBATCH --error=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/sac_multi_%j.err
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --partition=cpu_short

set -e

REPO_ROOT="/scratch/hy1331/Stock-Portfolio-Optimization-RL"
PYTHON="/scratch/hy1331/.conda/envs/rl_env/bin/python -u"

cd "$REPO_ROOT"

echo "============================================================"
echo "  SAC multi-asset training"
echo "============================================================"
$PYTHON train/train_sac_multi_asset.py --timesteps 100000

echo ""
echo "============================================================"
echo "  Done. Results saved to results/sac_multi/"
echo "============================================================"
