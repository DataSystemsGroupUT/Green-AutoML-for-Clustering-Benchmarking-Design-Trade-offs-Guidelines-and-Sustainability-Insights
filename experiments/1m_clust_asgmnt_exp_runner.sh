#!/bin/bash

# Define variables and paths
# -- Import variables
set -a
source ./.env
set +a

# -- Parse input array
declare -a args frameworks time_budgets run_times exp_hrs dataset_folder pred_exp_type best_framework_configs_per_tb single_pred_group_times 
while (( $# )); do
   case $1 in
      --frameworks=*)                      frameworks+=( "${1#*=}" );;
      --time_budgets=*)                    time_budgets+=( "${1#*=}" );;
      --run_times=*)                       run_times+=( "${1#*=}" );;
      --exp_hrs=*)                         exp_hrs+=( "${1#*=}" );;
      --dataset_folder=*)                  dataset_folder+=( "${1#*=}" );;
      --pred_exp_type=*)      		       pred_exp_type+=( "${1#*=}" );;
      --best_framework_configs_per_tb=*)   best_framework_configs_per_tb+=( "${1#*=}" );;
      --single_pred_group_times=*)         single_pred_group_times+=( "${1#*=}" );;
      *)	        args+=( "$1" );;
   esac
   shift
done

# -- Defining script variables
project_dir="$project_directory"
slurm_account="$slurm_account"
partition="main"
exp_folder="experiments-$(date +"%d-%m-%Y.%H-%M-%S")"

# Create folders to save results and run jobs to be scheduled
echo "Prediction experiments up to 1 trillion"
for framework in "${frameworks[@]}"; do 
   for time_budget in "${time_budgets[@]}"; do 
      tb_folder_name="${time_budget}s"
      fef=$project_dir/experiments/million_pred_res/$exp_folder/$framework/$tb_folder_name
      echo " ************" $framework " and " $time_budget
      echo " ------ Creating new folder"
      echo $fef
      mkdir -p $fef

      echo " ------ Running the job"
      num_of_exp_hrs=${exp_hrs[@]}
      exp_run_times=${run_times[@]}
      ds_folder=${dataset_folder[@]}
      log_folder=$fef
	   pet=${pred_exp_type[@]}
	   spgt=${single_pred_group_times[@]}

      $project_dir/experiments/schedule_1m_clust_asgmnt_exp.sh $framework \
																			      $time_budget \
																		         $partition \
																		         $num_of_exp_hrs \
																		  	      $log_folder \
																		  	      $project_dir \
																		  	      $exp_run_times \
																		  	      $ds_folder \
																			      $pet \
																			      $spgt \
																			      $slurm_account \
                                                               $best_framework_configs_per_tb
   done
done
