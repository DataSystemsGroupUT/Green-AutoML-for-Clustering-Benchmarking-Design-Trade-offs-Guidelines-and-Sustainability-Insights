#!/bin/bash

echo "Running 1-million experiment ETL process for HPC env"
echo "-----------------------------------------------------"

# Environment of experiment
module purge
module load any/python/3.8.3-conda
source activate autocluster_experiments

# Run experiment
python 1_million_experiment_etl_hpc.py -f $1

source ./deactivate_etl_environment.sh
