#!/bin/bash

echo "################################################"
echo "-----Starting reproduction of paper results-----"
echo "################################################"

echo "Installing conda environment"
# Define the conda environment name.
# We're using same environment for running experiment with autocluster_experiments
conda_env_name="autocluster_experiments"

# Check if the conda environment exists
if conda env list | grep -q "$conda_env_name"; then
    echo "Conda environment '$conda_env_name' already exists."
else
    # Create conda environment from environment.yml
    conda env create --name "$conda_env_name" --file ../autocluster/environment.yml
fi

# Activate the conda environment
source activate "$conda_env_name"

echo "Activating conda environment"
source activate autocluster_experiments
echo "**** Running experiments_etl.py"
# change the following wdirectory when pushing to github
wdirectory=./reproduce_paper_results_info/last_framework_execution_results/experiments
results_path=./reproduce_paper_results_info/info_from_running_reproduction
python ./experiments_etl.py -d $wdirectory -o $results_path

echo "***************************************************"
echo "***************************************************"
echo "***************************************************"
echo "**** Running inference_wth_timebudget_experiment.py"
csv_file=./reproduce_paper_results_info/last_framework_inference_with_tb_results/rbfdf_iwtbe_res.csv
results_path=./reproduce_paper_results_info/info_from_running_reproduction
python ./inference_wth_timebudget_etl.py -f $csv_file -o $results_path

echo "***************************************************"
echo "***************************************************"
echo "***************************************************"
echo "**** Running Million clustered instances predictions"
experiment_res_folder_path=./reproduce_paper_results_info/last_framework_inference_results/experiments-22-03-2025.14-12-14
results_path=./reproduce_paper_results_info/info_from_running_reproduction
python ./1_million_experiment_etl_hpc.py -f $experiment_res_folder_path -o $results_path

echo "***************************************************"
echo "***************************************************"
echo "***************************************************"
echo "**** Generating execution_and_prediction_results.csv that makes with data of tables: "
echo "****   - Cost of 1 million clustered instances across AutoML clustering frameworks"
echo "****   - Actual execution time for specified time budgets"
general_res_df=./reproduce_paper_results_info/last_framework_execution_etl_csv_results/general_res_df.csv
framework_results_df=./reproduce_paper_results_info/last_framework_execution_etl_csv_results/framework_results_df.csv
million_exp_res_df=./reproduce_paper_results_info/last_framework_execution_etl_csv_results/1_trillion_exp_res_df.csv 
results_path=./reproduce_paper_results_info/info_from_running_reproduction
python ./build_extra_tables.py -c1 $general_res_df -c2 $framework_results_df -c3 $million_exp_res_df -o $results_path

echo "***************************************************"
echo "***************************************************"
echo "***************************************************"
echo "**** Getting CD plots of statistical tests"
framework_results_df=./reproduce_paper_results_info/last_framework_execution_etl_csv_results/framework_results_df.csv
rbfdf_iwtbe_res=./reproduce_paper_results_info/last_framework_inference_with_tb_results/rbfdf_iwtbe_res.csv
results_path=./reproduce_paper_results_info/info_from_running_reproduction
python ./statistical_test.py -c1 $framework_results_df -c2 $rbfdf_iwtbe_res -o $results_path

echo "Reproduction is done"

