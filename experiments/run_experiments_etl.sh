#!/bin/bash

# TODO: two options as input args or by defult if no input args
env_type=hpc
wdirectory=./600_1800_tb_results/
etlresults_dir=./

# Environment by default for PC runs. This env is automatically created when running an experiment on PC
virtualenv_name=etl_env
mkdir -p $etlresults_dir

echo "Activating ETL experiment environment for: " $env_type
if [ $env_type = 'hpc' ]; then
   module purge
   module load any/python/3.8.3-conda
   source activate autocluster_experiments
else
   source ../libs/virtualenv/$virtualenv_name/bin/activate
fi
   
echo "Starting the ETL job"
python ./experiments_etl.py -d $wdirectory -o $etlresults_dir

echo "Deactivating ETL experiment environment"
if [ $env_type = 'hpc' ]; then
   conda deactivate
   module purge
else
   deactivate
fi

echo "ETL job has finished"
