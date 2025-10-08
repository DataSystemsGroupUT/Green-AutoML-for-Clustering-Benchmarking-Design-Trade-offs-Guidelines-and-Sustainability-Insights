#!/bin/bash

# Define variables and paths
# -- Import variables
set -a
source ./.env
set +a

# -- Parse input array
declare -a args frameworks cores time_budgets exp_hrs
while (( $# )); do
   case $1 in
      --frameworks=*)   frameworks+=( "${1#*=}" );;
      --cores=*)        cores+=( "${1#*=}" );;
      --time_budgets=*) time_budgets+=( "${1#*=}" );;
      --exp_hrs=*)      exp_hrs+=( "${1#*=}" );;
      *)	        args+=( "$1" );;
   esac
   shift
done

# -- Defining script variables
project_dir="$project_directory"
slurm_account="$slurm_account"
autocluster_folder=$project_dir/"autocluster"
automl4clust_folder=$project_dir/"automl4clust"
csmartml_folder=$project_dir/"csmartml"
ml2dac_folder=$project_dir/"ml2dac"
exp_folder="experiments-$(date +"%d-%m-%Y.%H-%M-%S")"

# Create folders to save results and run jobs to be scheduled
for framework in "${frameworks[@]}"; do 
   for time_budget in "${time_budgets[@]}"; do
      for core in "${cores[@]}"; do
	 experiment=$time_budget\s-$core\c
         fef=$project_dir/unified_experiments/experiments/$exp_folder/$framework/$experiment
         echo " ************" $framework
         echo " >>>>>> experiment:" $experiment
         echo " ------ Creating new folder"
         echo $fef
         mkdir -p $fef

	 echo " ------ Running the job"
         partition="main"
         num_of_cores=$core
         num_of_exp_hrs=${exp_hrs[@]}
         time_budget=$time_budget #seconds
         log_folder=$fef
	 if [ $framework = 'autocluster' ]; then
            $autocluster_folder/schedule_run_autocluster_experiment_v3.sh $partition $num_of_cores $num_of_exp_hrs $time_budget $log_folder $project_directory $slurm_account
	 fi
	 if [ $framework = 'automl4clust' ]; then
            $automl4clust_folder/schedule_run_automl4clust_experiment_v3.sh $partition $num_of_cores $num_of_exp_hrs $time_budget $log_folder $project_directory $slurm_account
	 fi
	 if [ $framework = 'csmartml' ]; then
            $csmartml_folder/schedule_run_csmartml_experiment_v3.sh $partition $num_of_cores $num_of_exp_hrs $time_budget $log_folder $project_dir $slurm_account
	 fi
	 if [ $framework = 'ml2dac' ]; then
            $ml2dac_folder/schedule_run_ml2dac_experiment_v3.sh $partition $num_of_cores $num_of_exp_hrs $time_budget $log_folder $project_dir $slurm_account
	 fi

      done
   done
done
