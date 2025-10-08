#!/bin/bash

# Input arguments
directory_results=$1
project_directory=$2
dataset_directory=$3
core=$4
experiment_hours=$5
soft_time_budget=$6
hard_time_budget=$7
experiment_type=${8}
seeds=${9}
all_datasets=${10}
dataset_names=${11}
framework=${12}
dataset_group=${13}
exp_name_date_time=${14}
sleep_time=${15}
hpc_or_pc=${16}
pm_sampling=${17}
pm_api_service_key=${18}
pm_device_id=${19}
#HPC_OR_PC="1" # for PC: Fedora

# Define the volume name and other env variables
VOLUME_NAME="job"
VOLUME_PATH=$project_directory
seedn=${seeds//[,]/_}
CONTAINER_NAME=bmmachine_${framework}_${experiment_type}_${seedn}_${dataset_group}_${soft_time_budget}_${exp_name_date_time}
IMAGE_NAME="3rickmfs/clusteringautomleebpcenv:1.0.5"
MEMORY=1g
CONDA_ENV_PATH=libs/conda/envs
CONDA_PKG_PATH=libs/conda/pkgs
CONTAINER_CONDA_VOLUME=/opt/conda/envs
CONTAINER_CONDA_PKG_VOLUME=/opt/conda/pkgs
LOCAL_CONDA_VOLUME=$project_directory/$CONDA_ENV_PATH
LOCAL_CONDA_PKG_VOLUME=$project_directory/$CONDA_PKG_PATH
RES_DIR=$VOLUME_NAME/$directory_results
DS_DIR=$VOLUME_NAME/$dataset_directory 
CONTAINER_OUTPUT_FILE_NAME=${CONTAINER_NAME}_output.log
CONTAINER_OUTPUT_PATH=${RES_DIR}/$CONTAINER_OUTPUT_FILE_NAME
VIRTUALENV_NAME=etl_env
VIRTUALENV_PATH=$project_directory/libs/virtualenv/$VIRTUALENV_NAME


# Create folder for environments, frameworks and some results if required
mkdir -p $project_directory/libs/conda/envs
mkdir -p $project_directory/libs/conda/pkgs
mkdir -p $project_directory/libs/virtualenv
mkdir -p $project_directory/experiments/log_hw_stats_results
touch $project_directory/$directory_results/$CONTAINER_OUTPUT_FILE_NAME

# It is necessary to create a separated env for ETL jobs
if [ -d "$VIRTUALENV_PATH" ]; then
   echo "Environment " $VIRTUALENV_NAME " already exists"
else
   echo "Creating and preparing new environment for ETL jobs"
   virtualenv $project_directory/libs/virtualenv/$VIRTUALENV_NAME
   echo "Activating provisionally the virtual environment: " $VIRTUALENV_NAME
   source $project_directory/libs/virtualenv/$VIRTUALENV_NAME/bin/activate
   echo "Installing basic packages for processing info"
   pip install numpy
   pip install pandas
   pip install matplotlib
   pip install seaborn
	pip install autorank
	pip install scikit-learn
   echo "Deactivating environment: " $VIRTUALENV_NAME
   deactivate
fi

# Get the core IDs:
# Get the input number of cores
n=$core
# Initialize an empty string
output=""

# Loop from 0 up to (but not including) the input number
for i in $(seq 0 $((n - 1))); do
  # Append the current number to the output string
  output+="$i"
  # If it's not the last number, add a comma
  if [ "$i" -lt $((n - 1)) ]; then
    output+=","
  fi
done

echo "The CPUs IDs to be used are: " $output
CPU_IDS=$output

echo "Running the job container and mounting the volume..."
if [ "$pm_sampling" = "false" ]; then
  docker run --rm \
		  --name "$CONTAINER_NAME" \
		  -e CONTAINER_NAME="$CONTAINER_NAME" \
        -e VOLUME_NAME="$VOLUME_NAME" \
		  -e DIRECTORY_RESULTS="$RES_DIR" \
		  -e PROJECT_DIRECTORY="$VOLUME_NAME" \
		  -e DATASET_DIRECTORY="$DS_DIR" \
		  -e SOFT_TIME_BUDGET="$soft_time_budget" \
        -e HARD_TIME_BUDGET="$hard_time_budget" \
		  -e EXPERIMENT_TYPE=$experiment_type \
		  -e SEEDS="$seeds" \
        -e ALL_DATASETS="$all_datasets" \
	     -e DATASET_NAMES="$dataset_names" \
		  -e FRAMEWORK="$framework" \
		  -e CONTAINER_OUTPUT_PATH="$CONTAINER_OUTPUT_PATH" \
		  -e SLEEP_TIME="$sleep_time" \
		  -e HPC_OR_PC="$hpc_or_pc" \
        -v "$VOLUME_PATH:/$VOLUME_NAME" \
        -v "$LOCAL_CONDA_PKG_VOLUME:/$CONTAINER_CONDA_PKG_VOLUME" \
		  --cpus=$core \
		  --cpuset-cpus=$CPU_IDS \
		  -m $MEMORY \
		  --entrypoint "bash" -d $IMAGE_NAME \
		  -c '$VOLUME_NAME/experiments/log_hw_stats.sh $VOLUME_NAME/experiments/log_hw_stats_results $CONTAINER_NAME $HPC_OR_PC & PID=$!; echo "lolololo"; echo "Sleep time for: " $sleep_time " seconds"; sleep $SLEEP_TIME; $VOLUME_NAME/experiments/experiment_starter.sh $DIRECTORY_RESULTS $VOLUME_NAME $DATASET_DIRECTORY $SOFT_TIME_BUDGET $HARD_TIME_BUDGET $EXPERIMENT_TYPE $SEEDS $ALL_DATASETS $DATASET_NAMES $FRAMEWORK $SLEEP_TIME > $CONTAINER_OUTPUT_PATH 2>&1; sleep $SLEEP_TIME; kill $PID'

elif [ "$pm_sampling" = "true" ]; then
   pm_sampling_fn=${CONTAINER_NAME}_pm_sampling.csv
   docker run --rm \
		  --name "$CONTAINER_NAME" \
		  -e CONTAINER_NAME="$CONTAINER_NAME" \
        -e VOLUME_NAME="$VOLUME_NAME" \
		  -e DIRECTORY_RESULTS="$RES_DIR" \
		  -e PROJECT_DIRECTORY="$VOLUME_NAME" \
		  -e DATASET_DIRECTORY="$DS_DIR" \
		  -e SOFT_TIME_BUDGET="$soft_time_budget" \
        -e HARD_TIME_BUDGET="$hard_time_budget" \
		  -e EXPERIMENT_TYPE=$experiment_type \
		  -e SEEDS="$seeds" \
        -e ALL_DATASETS="$all_datasets" \
	     -e DATASET_NAMES="$dataset_names" \
		  -e FRAMEWORK="$framework" \
		  -e CONTAINER_OUTPUT_PATH="$CONTAINER_OUTPUT_PATH" \
		  -e SLEEP_TIME="$sleep_time" \
		  -e HPC_OR_PC="$hpc_or_pc" \
		  -e PM_SAMPLING_FN="$pm_sampling_fn" \
		  -e PM_API_SERVICE_KEY="$pm_api_service_key" \
		  -e PM_DEVICE_ID="$pm_device_id" \
        -v "$VOLUME_PATH:/$VOLUME_NAME" \
        -v "$LOCAL_CONDA_PKG_VOLUME:/$CONTAINER_CONDA_PKG_VOLUME" \
		  --cpus=$core \
		  --cpuset-cpus=$CPU_IDS \
		  -m $MEMORY \
		  --entrypoint "bash" -d $IMAGE_NAME \
		  -c '$VOLUME_NAME/experiments/log_hw_stats.sh $VOLUME_NAME/experiments/log_hw_stats_results $CONTAINER_NAME $HPC_OR_PC & PID=$!; echo "Running power-meter sampling script"; $VOLUME_NAME/experiments/log_pm_ec_stats.sh $VOLUME_NAME $PM_SAMPLING_FN $PM_API_SERVICE_KEY $PM_DEVICE_ID & pmsPID=$!; echo "Sleep time for: " $sleep_time " seconds"; sleep $SLEEP_TIME; $VOLUME_NAME/experiments/experiment_starter.sh $DIRECTORY_RESULTS $VOLUME_NAME $DATASET_DIRECTORY $SOFT_TIME_BUDGET $HARD_TIME_BUDGET $EXPERIMENT_TYPE $SEEDS $ALL_DATASETS $DATASET_NAMES $FRAMEWORK $SLEEP_TIME > $CONTAINER_OUTPUT_PATH 2>&1; sleep $SLEEP_TIME; kill $PID $pmsPID'

fi

echo "Container '$CONTAINER_NAME' is running with volume '$VOLUME_PATH' mounted at /$VOLUME_NAME inside the container."

#     docker run -d --name my_container -m 128m --cpus=0.5 timeout 60 python main.py
