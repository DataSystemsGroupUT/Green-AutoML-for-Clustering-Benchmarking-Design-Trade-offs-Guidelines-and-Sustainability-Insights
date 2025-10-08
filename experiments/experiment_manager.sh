#!/bin/bash

# Define variables and paths
# -- Import variables
#set -a
#source ./.env
#set +a

# -- Parse input array
#declare -a args experiment_name framework directory_results project_directory dataset_directory number_of_cores slurm_account hpc_or_pc partition experiment_hours sleep_time soft_time_budget experiment_type pm_sampling hard_time_budget seed all_datasets dataset_name 

while (( $# )); do
   case $1 in
      --experiment_name=*)     experiment_name+=( "${1#*=}" );;
      --framework=*)           framework+=( "${1#*=}" );;
      --directory_results=*)   directory_results+=( "${1#*=}" );;
      --project_directory=*)   project_directory+=( "${1#*=}" );;
      --dataset_directory=*)   dataset_directory+=( "${1#*=}" );;
      --number_of_cores=*)     number_of_cores+=( "${1#*=}" );;
      --slurm_account=*)       slurm_account+=( "${1#*=}" );;
      --hpc_or_pc=*)           hpc_or_pc+=( "${1#*=}" );;
      --partition=*)           partition+=( "${1#*=}" );;
      --experiment_hours=*)    experiment_hours+=( "${1#*=}" );;
      --sleep_time=*)          sleep_time+=( "${1#*=}" );;
      --experiment_type=*)     experiment_type+=( "${1#*=}" );;
      --pm_sampling=*)         pm_sampling+=( "${1#*=}" );;
      --pm_api_service_key=*)  pm_api_service_key+=( "${1#*=}" );;
      --pm_device_id=*)        pm_device_id+=( "${1#*=}" );;
      --soft_time_budget=*)    soft_time_budget+=( "${1#*=}" );;
      --hard_time_budget=*)    hard_time_budget+=( "${1#*=}" );;
      --seed=*)     		       seed+=( "${1#*=}" );;
      --all_datasets=*)        all_datasets+=( "${1#*=}" );;
      --dataset_name=*)        dataset_name+=( "${1#*=}" );;
      *) args+=( "$1" );;
   esac
   shift
done

# Displaying the configuration for confirmation
echo "Experiment name: " $experiment_name
echo "Frameworks: " ${framework[@]}
echo "Directory results path: " $directory_results
echo "Project directory: " $project_directory
echo "Dataset directory: " $dataset_directory
echo "Number of cores: " $number_of_cores
echo "Slurm account: " $slurm_account
echo "HPC or PC: " $hpc_or_pc
echo "HPC partition: " $partition
echo "Experiment hours: " $experiment_hours
echo "Sleep time: " $sleep_time
echo "Experiment soft search time budgets: " ${soft_time_budget[@]}
echo "Experiment hard search time budgets: " $hard_time_budget
echo "Experiment type: " $experiment_type
echo "Experiment powe-meter sampling: " $pm_sampling
echo "API service key: " $pm_api_service_key
echo "Deice ID: " $pm_device_id
echo "Seeds: " ${seed[@]}
echo "all_datasets flag: " ${all_datasets[@]}
echo "Dataset names: " ${dataset_name[@]}

# Create folders to save results and run jobs to be scheduled
exp_folder="experiments-$(date +"%d-%m-%Y.%H-%M-%S")"
for f in "${framework[@]}"; do
   for tb in "${soft_time_budget[@]}"; do
      for core in "${number_of_cores[@]}"; do
         for s in "${seed[@]}"; do
	    dataset_group=0
            for dsn in "${dataset_name[@]}"; do
	       dataset_group=$((dataset_group+1))
	       # Create folder for logging
	       ss=${s//[,]/_}
               experiment=$tb\s-$core\c
               fef=$project_directory/$directory_results/$experiment_type/$exp_folder/$f/$experiment/$ss/$dataset_group
               echo " ************" $f
               echo " >>>>>> experiment:" $experiment
               echo " ------ Creating new folder"
               echo $fef
               mkdir -p $fef

               if [ $hpc_or_pc = 'hpc' ]; then
                  echo "Experiment: " $tb $core $s $dsn " for hpc"
	          $project_directory/experiments/schedule_slurm_job.sh $slurm_account $fef $project_directory $dataset_directory $core $partition $experiment_hours $tb $hard_time_budget $experiment_type $s $all_datasets $dsn $f $sleep_time $exp_folder $dataset_group
               fi

               if [ "$hpc_or_pc" = "pc" ] || [ "$hpc_or_pc" = "minipc" ]; then
                  echo "Experiment: " $tb $core $s $dsn " for pc"
                  fef=$directory_results/$experiment_type/$exp_folder/$f/$experiment/$ss/$dataset_group
                  $project_directory/experiments/schedule_pc_job.sh $fef $project_directory $dataset_directory $core $experiment_hours $tb $hard_time_budget $experiment_type $s $all_datasets $dsn $f $dataset_group $exp_folder $sleep_time $hpc_or_pc $pm_sampling $pm_api_service_key $pm_device_id
               fi
            done
         done
      done
   done
done
