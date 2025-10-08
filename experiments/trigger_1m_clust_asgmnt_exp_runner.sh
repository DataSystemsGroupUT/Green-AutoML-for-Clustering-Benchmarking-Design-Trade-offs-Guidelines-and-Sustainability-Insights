# Running the predictions experiment considering the frameworks and times of experiments as input arguments
# Prediction experiment type could be:
#    multiple: measure energy consumption up to 1m predictions by multiple groups
#    single: not implemented yet
# Consider --single_pred_group_times to be nop for pred_exp_type single only

#chmod +x ./run_prediction_experiment.sh
#chmod +x ./predictions_experiment_runner.sh
#chmod +x ./schedule_run_prediction_experiments.sh

./1m_clust_asgmnt_exp_runner.sh --frameworks=ML2DAC\
                                --frameworks=AutoML4Clust\
                                --frameworks=cSmartML\
                                --frameworks=AutoCluster\
                                --time_budgets=10 \
                                --time_budgets=30 \
                                --time_budgets=60 \
                                --time_budgets=300 \
								        --run_times=5 \
								        --exp_hrs=72 \
								        --dataset_folder=../datasets \
								        --pred_exp_type=multiple \
										  --best_framework_configs_per_tb=/gpfs/helios/home/etais/hpc_3rickfs/dev/Clustering-AutoML-Energy-Efficiency-Benchmarking/unified_experiments/reproduce_paper_results_info/info_from_running_reproduction/best_framework_configs_per_tb.csv \
							           --single_pred_group_times=1
