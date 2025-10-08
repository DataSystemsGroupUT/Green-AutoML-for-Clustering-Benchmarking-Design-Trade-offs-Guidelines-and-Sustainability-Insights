# Running the predictions experiment considering the frameworks and times of experiments as input arguments
# Prediction experiment type could be:
#    multiple: measure energy consumption up to 1m predictions by multiple groups
#    single: single group of prediction energy consumption experiment
# Consider --single_pred_group_times to be nop for pred_exp_type single only

chmod +x ./run_prediction_experiment.sh
chmod +x ./predictions_experiment_runner.sh
chmod +x ./schedule_run_prediction_experiments.sh


./predictions_experiment_runner.sh --frameworks=ML2DAC \
                                   --frameworks=cSmartML \
                                   --frameworks=AutoML4Clust \
                                   --frameworks=AutoCluster \
                                   --time_budgets=10 \
                                   --time_budgets=30 \
                                   --time_budgets=60 \
                                   --time_budgets=300 \
								   --run_times=10 \
								   --exp_hrs=72 \
								   --dataset_folder=../datasets \
								   --pred_exp_type=multiple \
							       --single_pred_group_times=1


