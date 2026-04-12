#!/bin/bash
#SBATCH --job-name=env_setup
#SBATCH --account=torch_pr_932_general
#SBATCH --output=env_setup_%j.log
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --comment="preemption=yes;requeue=true"

module load anaconda3/2025.06
source /share/apps/anaconda3/2025.06/etc/profile.d/conda.sh
export CONDA_ENVS_PATH=/scratch/hy1331/.conda/envs

conda create -n rl_env python=3.10 -y
conda activate rl_env
pip install -r requirements.txt

pip install ipykernel
python -m ipykernel install --user --name rl_env --display-name "Python (rl_env)"