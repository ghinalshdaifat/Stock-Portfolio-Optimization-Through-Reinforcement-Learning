#!/bin/bash
#SBATCH --job-name=debug_sac
#SBATCH --account=torch_pr_932_general
#SBATCH --output=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/debug_sac_%j.log
#SBATCH --error=/scratch/hy1331/Stock-Portfolio-Optimization-RL/logs/debug_sac_%j.err
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=cpu_short

set -e

REPO_ROOT="/scratch/hy1331/Stock-Portfolio-Optimization-RL"
PYTHON="/scratch/hy1331/.conda/envs/rl_env/bin/python -u"

cd "$REPO_ROOT"

echo "============================================================"
echo "  SAC Training Diagnostic"
echo "============================================================"
$PYTHON debug_sac.py

echo ""
echo "============================================================"
echo "  Diagnostic complete. Check logs for details."
echo "============================================================"
