#!/bin/bash

slurm_account=$1
directory_results=$2
project_directory=$3
dataset_directory=$4
core=$5
partition=$6
experiment_hours=$7
soft_time_budget=$8
hard_time_budget=$9
experiment_type=${10}
seeds=${11}
all_datasets=${12}
dataset_names=${13}
framework=${14}
sleep_time=${15}
exp_folder=${16}
dataset_group=${17}
HPC_OR_PC="hpc"

seedn=${seeds//[,]/_}
CPU_USAGE_FILENAME="HPC"_${framework}_${experiment_type}_${seedn}_${dataset_group}_${soft_time_budget}_${exp_folder}

#cat <<EOT
sbatch <<EOT
#!/bin/bash

#SBATCH --account=$slurm_account
#SBATCH -J green_automl_clustering_benchmarking_v1
#SBATCH --exclusive
#SBATCH --partition=$partition
#SBATCH --ntasks=1
#SBATCH -t $experiment_hours:00:00
#SBATCH --cpus-per-task=3
#SBATCH --mem=16G
#SBATCH --output=$directory_results/slurm-execution-%j.out

module purge
module load any/python/3.8.3-conda
module load yq

#/home/erickfs/dev/Clustering-AutoML-Energy-Efficiency-Benchmarking For logs about CPU and RAM usage
echo "Creating log_hw_stats_results folder"
mkdir -p $project_directory/experiments/log_hw_stats_results

# Run cpu ussage logger
# command with a sleep for an specific amount of time to map CPU and RAM behaviour without experiment load

chmod +x $project_directory/experiments/experiment_starter.sh
srun --ntasks=1 --exact --output=$directory_results/task1_%j.out bash -c 'set -x; $project_directory/experiments/log_hw_stats.sh $project_directory ./experiments/log_hw_stats_results/$CPU_USAGE_FILENAME $HPC_OR_PC & echo "Sleep time for: " $sleep_time " seconds from: $(date +"%d-%m-%Y.%H-%M-%S")"; sleep $sleep_time; $project_directory/experiments/experiment_starter.sh $directory_results $project_directory $dataset_directory $soft_time_budget $hard_time_budget $experiment_type $seeds $all_datasets $dataset_names $framework $sleep_time; echo "Sleep time for: " $sleep_time " seconds"; sleep $sleep_time; echo "Waking-up time"'

#SRUN_EXIT_CODE=$? # Capture srun's direct exit code
#TASK1_PID=$!
#echo "srun client exit code: $SRUN_EXIT_CODE"
#echo "TASK1_PID: [$TASK1_PID]"

#srun --ntasks=1 --exact --output=$directory_results/task2_%j.out bash -c '

#echo "Exitinggg"

# echo 'sleeping: '; sleep 1; echo 'kakaka'"

EOT

# S B A T C H --nodelist=artemis14
#JOB_ID=$(squeue -u "$USER" -t PENDING,RUNNING | awk 'NR==2 {print $1}')
#echo "JOB ID: " $JOB_ID

#echo "SLEEPING FOR: " $sleep_time
#sleep 1
#echo "WAKING UP"




#srun --ntasks=1 --exact --output=$directory_results/task1_%j.out bash -c 'set -x; $project_directory/experiments/log_hw_stats.sh $project_directory ./experiments/log_hw_stats_results/${slurm_account}_${exp_folder} & echo "Sleep time for: " $sleep_time " seconds from: $(date +"%d-%m-%Y.%H-%M-%S")"; pid=$(bash -c 'sleep 30 & echo $!'); echo $pid; echo "Waking-up time to $(date +"%d-%m-%Y.%H-%M-%S")"; $project_directory/experiments/experiment_starter.sh $directory_results $project_directory $dataset_directory $soft_time_budget $hard_time_budget $experiment_type $seeds $all_datasets $dataset_names $framework; echo "Sleep time for: " $sleep_time " seconds"; sleep $sleep_time; echo "Waking-up time"'



#srun --ntasks=1 --exact --output=$directory_results/task1_%j.out bash -c '$project_directory/experiments/log_hw_stats.sh $project_directory ./experiments/log_hw_stats_results/${slurm_account}_${exp_folder} & echo "Sleep time for: " $sleep_time " seconds from: $(date +"%d-%m-%Y.%H-%M-%S")"; sleep 2; echo "Waking-up time to $(date +"%d-%m-%Y.%H-%M-%S")"; $project_directory/experiments/experiment_starter.sh $directory_results $project_directory $dataset_directory $soft_time_budget $hard_time_budget $experiment_type $seeds $all_datasets $dataset_names $framework; echo "Sleep time for: " $sleep_time " seconds"; sleep $sleep_time; echo "Waking-up time"'

#srun --output=$directory_results/logger_output.txt bash -c "$cmd"
#srun --output=$directory_results/framework_run_output.txt bash -c "$cmd"
# S B A T C H --output=$directory_results/slurm-execution-%j.out
#PID=$!
# Sleep for an specific amount of time to map CPU and RAM behaviour without experiment load
# Finally kill the logger
#cmd='
#sleep $sleep_time
#scancel $JOB_ID
#'
#srun --output=$directory_results/kill_job_cmd_output.txt bash -c "$cmd"
