#!/bin/bash

# Run this as: ./schedule_inference_wth_timebudget_experiment.sh /my/project/path <my_slurm_account>

project_dir=$1
slurm_account_name=$2
input_csv_file=$3

sbatch <<EOT
#!/bin/bash

#SBATCH --account=$slurm_account_name
#SBATCH -J 1c-inference-experiment
#SBATCH --partition=main
#SBATCH -t 24:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=./slurm-execution-%j.out

echo "Running inference with timebudget experiment"
echo "--------------------------------------------"

module purge
module load any/python/3.8.3-conda
source activate autocluster_experiments

export PYTHONPATH=$PYTHONPATH:$project_dir/frameworks/autocluster                                                                                       
python3 ./inference_wth_timebudget_experiment.py -f $input_csv_file -o ./ -d $project_dir

conda deactivate
echo "Experiments have concluded"
EOT
