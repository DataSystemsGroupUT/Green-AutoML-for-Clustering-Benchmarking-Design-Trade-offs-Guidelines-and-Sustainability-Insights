#!/bin/bash

source ./activate_etl_environment.sh
python ./experiments_etl.py -d $1
source ./deactivate_etl_environment.sh
