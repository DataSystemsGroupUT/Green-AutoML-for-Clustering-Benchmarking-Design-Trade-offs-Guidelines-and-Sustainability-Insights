#!/bin/bash

# Yaml file parsing script
# This makes it possible to get benchmarking experiment properties

# When running in HPC it should import yq
module load yq

# Get the yaml file path
yaml_file="$1"

# Get type of parsing
type_of_parsing="$2"

# to output
output_string=""

if [ -z "$yaml_file" ]; then
  echo "Usage: $0 <yaml_file>"
  exit 1
fi

if [[ $type_of_parsing = "project_info" ]]; then
  if command -v yq >/dev/null 2>&1; then
    if [ -f "$yaml_file" ]; then
      # Project info
	   if project_name=$(yq '.project_info[0].project_name' "$yaml_file" 2>/dev/null); then
		  output_string+="$project_name "
		fi

	   # Multiple experiments:
		if multiple=$(yq '.multiple_exps[0].multiple' "$yaml_file" 2>/dev/null); then
		  output_string+="$multiple "
      fi
		if yaml_dir_abs_path=$(yq '.multiple_exps[1].yaml_dir_abs_path' "$yaml_file" 2>/dev/null); then
		  output_string+="$yaml_dir_abs_path "
		fi 
	   if run_times=$(yq '.multiple_exps[2].run_times' "$yaml_file" 2>/dev/null); then
        output_string+="$run_times "
		fi

	   # Single experiment:
	   if single=$(yq '.single_exp[0].single' "$yaml_file" 2>/dev/null); then
		  output_string+="$single "
		fi
	   if yaml_file_abs_path=$(yq '.single_exp[1].yaml_file_abs_path' "$yaml_file" 2>/dev/null); then
		  output_string+="$yaml_file_abs_path "
		fi

		echo "$output_string"

    else
      echo "Error: YAML file '$yaml_file' not found."
      exit 1
    fi
  else
    echo "Error: yq command not found. Please install it running: snap install yq --channel=v4/stable"
    exit 1
  fi

elif [[ $type_of_parsing = "experiment_info" ]]; then
  if command -v yq >/dev/null 2>&1; then
    if [ -f "$yaml_file" ]; then
      # Experiment info
      if experiment_name=$(yq '.experiment_info[0].experiment_name' "$yaml_file" 2>/dev/null); then
        output_string+="--experiment_name=$experiment_name "
      fi

      # Frameworks
      if frameworks=$(yq '.frameworks[] | to_entries[] | .value' "$yaml_file" 2>/dev/null); then
        for framework in $frameworks; do
          output_string+="--framework=$framework "
        done
      fi

      # Directories
      if directory_results=$(yq '.directories[0].directory_results' "$yaml_file" 2>/dev/null); then
        output_string+="--directory_results=$directory_results "
      fi

      if project_directory=$(yq '.directories[1].project_directory' "$yaml_file" 2>/dev/null); then
        output_string+="--project_directory=$project_directory "
      fi

      if dataset_directory=$(yq '.directories[2].dataset_directory' "$yaml_file" 2>/dev/null); then
        output_string+="--dataset_directory=$dataset_directory "
      fi

      # Experiment Setup
      if number_of_cores=$(yq '.experiment_setup[0].number_of_cores' "$yaml_file" 2>/dev/null); then
        output_string+="--number_of_cores=$number_of_cores "
      fi

      if slurm_account=$(yq '.experiment_setup[1].slurm_account' "$yaml_file" 2>/dev/null); then
        output_string+="--slurm_account=$slurm_account "
      fi

      if hpc_or_pc=$(yq '.experiment_setup[2].hpc_or_pc' "$yaml_file" 2>/dev/null); then
        output_string+="--hpc_or_pc=$hpc_or_pc "
      fi

      if partition=$(yq '.experiment_setup[3].partition' "$yaml_file" 2>/dev/null); then
        output_string+="--partition=$partition "
      fi

      if experiment_hours=$(yq '.experiment_setup[4].experiment_hours' "$yaml_file" 2>/dev/null); then
        output_string+="--experiment_hours=$experiment_hours "
      fi

      if sleep_time=$(yq '.experiment_setup[5].sleep_time' "$yaml_file" 2>/dev/null); then
        output_string+="--sleep_time=$sleep_time "
      fi

      if time_budgets=$(yq '.experiment_setup[6].soft_time_budgets[]' "$yaml_file" 2>/dev/null); then
        for budget in $time_budgets; do
          output_string+="--soft_time_budget=$budget "
        done
      fi

      if experiment_type=$(yq '.experiment_setup[7].experiment_type' "$yaml_file" 2>/dev/null); then
        output_string+="--experiment_type=$experiment_type "
      fi

      if pm_sampling=$(yq '.experiment_setup[8].pm_sampling' "$yaml_file" 2>/dev/null); then
        output_string+="--pm_sampling=$pm_sampling "
      fi

      if pm_api_service_key=$(yq '.experiment_setup[9].pm_api_service_key' "$yaml_file" 2>/dev/null); then
        output_string+="--pm_api_service_key=$pm_api_service_key "
      fi

      if pm_device_id=$(yq '.experiment_setup[10].pm_device_id' "$yaml_file" 2>/dev/null); then
        output_string+="--pm_device_id=$pm_device_id "
      fi

      if hard_time_budget=$(yq '.experiment_setup[11].hard_time_budget' "$yaml_file" 2>/dev/null); then
        output_string+="--hard_time_budget=$hard_time_budget "
      fi

      if seeds=$(yq '.experiment_setup[12].seeds[]' "$yaml_file" 2>/dev/null); then
        for seed in $seeds; do
          output_string+="--seed=$seed "
        done
      fi

      if all_datasets=$(yq '.experiment_setup[13].all_datasets' "$yaml_file" 2>/dev/null); then
        output_string+="--all_datasets=$all_datasets "
      fi

      if dataset_names=$(yq '.experiment_setup[14].dataset_names[]' "$yaml_file" 2>/dev/null); then
        for dataset_name in $dataset_names; do
          output_string+="--dataset_name=$dataset_name "
        done
      fi

      echo "$output_string"
    else
      echo "Error: YAML file '$yaml_file' not found."
      exit 1
    fi
  else
    echo "Error: yq command not found. Please install it running: snap install yq --channel=v4/stable"
    exit 1
  fi
fi
