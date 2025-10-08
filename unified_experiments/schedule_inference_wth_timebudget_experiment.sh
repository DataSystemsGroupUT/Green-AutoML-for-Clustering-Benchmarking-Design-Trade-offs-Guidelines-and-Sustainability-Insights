#!/bin/bash

#SBATCH --account=my_slurm_account_name
#SBATCH -J 1-inference-experiment
#SBATCH --partition=main
#SBATCH -t 10:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=./slurm-execution-%j.out

echo "Running inference with timebudget experiment"
echo "--------------------------------------------"

module purge
module load any/python/3.8.3-conda
source activate autocluster_experiments

python ./inference_wth_timebudget_experiment.py -f best_framework_configs_per_tb.csv -o . -d $1

conda deactivate
echo "Experiments have concluded"

