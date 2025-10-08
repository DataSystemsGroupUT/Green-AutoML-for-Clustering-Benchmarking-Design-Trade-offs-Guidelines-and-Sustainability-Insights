#!/bin/bash

# Define the conda environment name
conda_env_name="automl4clust_experiments"

# Check if the conda environment exists
if conda env list | grep -q "$conda_env_name"; then
    echo "Conda environment '$conda_env_name' already exists."
else
    # Create conda environment from environment.yml
    conda env create --name "$conda_env_name" --file $3/automl4clust/environment.yml
fi

# Activate the conda environment
source activate "$conda_env_name"

# Execute the Python script
python3 $3/automl4clust/src/automl4clust_experiments.py -t $1 -l $2

conda deactivate
