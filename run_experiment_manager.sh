#!/bin/bash

# TODO: dev on top of the whole thing
# Another file to redirect to a dir in which all the 
# yamls are saved. Upload each and call the yaml parser
# Get parameter from yaml file
parsing_type='project_info'
project_confs=$(./experiments/yaml_parser.sh ./experiments/experiment_yamls/compound_runs_1.yaml $parsing_type)

echo $project_confs

IFS=' ' read -a array_info <<< "$project_confs"
project_name=${array_info[0]}
multiple=${array_info[1]}
yaml_dir_abs_path=${array_info[2]}
run_times=${array_info[3]}
single=${array_info[4]}
yaml_file_abs_path=${array_info[5]}

echo "Project name: " $project_name
echo "Multiple experiments:" $multiple
echo "Dir path of experiment yaml files: " $yaml_dir_abs_path
echo "Number of runs of all the experiments: " $run_times
echo "Single experiment: " $single
echo "Dir path of the single experiments yaml: " $yaml_file_abs_path

parsing_type='experiment_info'
for r in $(seq 1 $run_times); do
  files=$yaml_dir_abs_path/*
  for file in $files; do
    echo "Yaml file found: " $file
    yaml_file_path=$file
    experiment_confs=$(./experiments/yaml_parser.sh $yaml_file_path $parsing_type)
    # Running the experimet manager
    # ToDo: take care of errored experiment_confs
    ./experiments/experiment_manager.sh $experiment_confs

	 # Wait a moment for the last initiated container begin to run
	 # be carefull with the search time budget not to be less than this value
	 echo "Waiting for a moment to let the container initiate"
	 sleep 4

	 # Show ongoing container
	 echo "KEYWORD_EXP: Running container for experiment: " $experiment_confs
	 docker ps

	 # Wait for the container to finish before jumping to the next one exp
	 echo "Waiting for the experiment to finish"
	 DCID=$(docker ps --filter="name=bmmachine_" -q | xargs)
    docker container wait $DCID

	 # Sleep to slow down a bit the things on OS
	 sleep 300

	 echo "-----------------------------------------------------------------------"
	 echo "-----------------------------------------------------------------------"

  done
done

echo "Experiments done"
echo "Experiment elaped time: "
