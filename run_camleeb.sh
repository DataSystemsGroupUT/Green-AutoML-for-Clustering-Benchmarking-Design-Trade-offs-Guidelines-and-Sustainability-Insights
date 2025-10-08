#!/bin/bash
echo "Make sure docker is part of the group"

execution_logs_file_path=./exec_logs.txt
echo "CAMLEEB will run in background. Check file $execution_logs_file_path to explore experiment execution results"
(time ./run_experiment_manager.sh; echo "**********************************************************") > $execution_logs_file_path 2>&1 &
