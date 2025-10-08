#!/bin/bash

# Define the conda environment name
conda_env_name="csmartml_experiments"

# Check if the conda environment exists
if conda env list | grep -q "$conda_env_name"; then
    echo "Conda environment '$conda_env_name' already exists."
else
    # Create conda environment from environment.yml
    conda env create --name "$conda_env_name" --file environment.yml
fi

# Activate the conda environment
source activate "$conda_env_name"

conda info --envs

# Execute the Python script
python3 $3/csmartml/server/csmartml_experiments.py -t $1 -l $2

conda deactivate
