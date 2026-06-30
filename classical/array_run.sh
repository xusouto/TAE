#!/bin/bash
#SBATCH -J tae_mxc
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --array=1-20%20

module load qmio/hpc miniconda3/22.11.1-1
conda activate tae

cd /mnt/netapp1/Store_CESGA/home/cesga/jsouto/TAE
export PYTHONPATH="$PWD:$PYTHONPATH"

id=$SLURM_ARRAY_TASK_ID

param_file="params/param_classical.txt"
param_combination=$(sed -n "${id}p" "$param_file")

instance=$(echo $param_combination | cut -d ' ' -f1)  # First column is instance
seed=$(echo $param_combination | cut -d ' ' -f2)      # Second column is seed
depth=$(echo $param_combination | cut -d ' ' -f3)     # Third column is depth

echo "Task ID: $id, Depth: $depth, Seed: $seed, Instance: $instance"

srun  python classical/cplex_sol.py --seed "$seed" --depth 0 --n 16 --instance 0

conda deactivate