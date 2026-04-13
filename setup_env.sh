#!/bin/bash
#SBATCH --job-name=env_setup
#SBATCH --account=cims_ga_1003-2026sp
#SBATCH --partition=n2c48m24
#SBATCH --output=env_setup_%j.log
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --requeue

conda create -n rl_env python=3.10 -y
source activate rl_env
pip install -r requirements.txt
pip install ipykernel
python -m ipykernel install --user --name rl_env --display-name "Python (rl_env)"