#!/bin/bash

echo "Activating ETL experiment environment"
module purge
module load any/python/3.8.3-conda

conda activate autocluster_experiments


