#!/bin/bash

echo "Running inference with timebudget ETL"
echo "====================================="

source ./activate_etl_environment.sh
python ./inference_wth_timebudget_etl.py -f ./bfdf_iwtbe_res.csv
source ./deactivate_etl_environment.sh
