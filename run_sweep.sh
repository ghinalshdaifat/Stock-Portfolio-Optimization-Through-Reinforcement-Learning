#!/bin/bash
#SBATCH --job-name=dd_sweep
#SBATCH --account=cims_ga_1003-2026sp
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/rl_portfolio_%j.log
#SBATCH --error=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/rl_portfolio_%j.err
#SBATCH --time=08:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=hy1331@nyu.edu

set -e

REPO_ROOT="/scratch/hy1331/Stock-Portfolio-Optimization-RL"
PYTHON="/home/hy1331/.conda/envs/rl_env/bin/python -u"

cd "$REPO_ROOT"

echo "============================================================"
echo "  Drawdown penalty sweep (PPO + SAC, 200k steps each)"
echo "============================================================"
$PYTHON train/sweep_drawdown_penalty.py --agent both --timesteps 200000

echo ""
echo "============================================================"
echo "  Sweep complete. Results saved to results/drawdown_penalty_sweep/"
echo "============================================================"
