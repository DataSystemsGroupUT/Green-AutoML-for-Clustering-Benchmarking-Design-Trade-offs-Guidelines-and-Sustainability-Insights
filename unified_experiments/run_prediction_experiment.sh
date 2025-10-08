#!/bin/bash

echo "Prediction experiments: from 1 to 1 million"
echo "==========================================="
echo ""

# Define the conda environment name
if [[ "$1" == "AutoCluster" ]]; then
   echo "Enabling AutoCluster environment"
   source activate autocluster_experiments 
fi

if [[ "$1" == "AutoML4Clust" ]]; then
   echo "Enabling AutoML4Clust environment"
   source activate automl4clust_experiments
fi

if [[ "$1" == "cSmartML" ]]; then
   echo "Enabling cSmartML environment"
   source activate csmartml_experiments
fi

if [[ "$1" == "ML2DAC" ]]; then
   echo "Enabling ML2DAC environment"
   source activate ml2dac_experiments
fi

# Double-checking current activated environment
conda info --envs

# Set type of experiment parameters
if [[ "$7" == "multiple" ]]; then
   prediction_times=(1 10 100 1000 10000 100000 1000000)
fi

if [[ "$7" == "single" ]]; then
   prediction_times=($8)
fi

# Run experiments:
for p in "${prediction_times[@]}"
do
   echo "-------------------------------------------------------------------------"
   echo "Experiment: running" $p"- type " $7 "prediction experiment for "$1
   echo "-------------------------------------------------------------------------"

   if [[ "$7" == "multiple" ]]; then
      python $4/unified_experiments/1_million_prediction_experiment.py -p $p -r $1 -t $2 -o $3 -d $4 -i $5 -s $6 -e $7
   fi

   if [[ "$7" == "single" ]]; then
      python $4/unified_experiments/prediction_wth_timebudget_experiment.py -p $p -r $1 -t $2 -o $3 -d $4 -i $5 -s $6 -e $7
   fi

done

conda deactivate
echo "Experiments have concluded"
