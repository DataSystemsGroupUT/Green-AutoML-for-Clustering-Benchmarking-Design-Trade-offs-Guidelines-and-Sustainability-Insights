#!/bin/bash

directory_results=$1
project_directory=$2
dataset_directory=$3
soft_time_budget=$4
hard_time_budget=$5
experiment_type=$6
seeds=$7
all_datasets=$8
dataset_names=$9
framework=${10}
sleep_time=${11}

# Define the conda environment name
conda_env_name=${framework}_experiments

# Check if the conda environment exists
if conda env list | grep -q "$conda_env_name"; then
    echo "Conda environment '$conda_env_name' already exists."
else
    # Create conda environment from environment.yml
	echo $project_directory/frameworks/$framework/environment.yml
	ls -la /$project_directory/frameworks/automl4clust
    conda env create --name "$conda_env_name" --file /$project_directory/frameworks/$framework/environment.yml
fi

# Activate the conda environment
source activate "$conda_env_name"

# Make AutoML framework module available
export PYTHONPATH=$PYTHONPATH:$project_directory/frameworks/$framework

# Execute the Python script
# TODO: right here we can begin to modify the code
# so we are able to run multiple experiments for pc or minipc jobs only
python3 $project_directory/frameworks/run_framework.py --directory_results $directory_results --project_directory $project_directory --dataset_directory $dataset_directory --soft_time_budget $soft_time_budget --hard_time_budget $hard_time_budget --experiment_type $experiment_type --seeds $seeds --all_datasets $all_datasets --dataset_names $dataset_names --framework $framework --sleep_time $sleep_time

conda deactivate
