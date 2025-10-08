#!/bin/bash

echo "Running the experiment"
./experiment_runner.sh --frameworks=csmartml \
                       --frameworks=ml2dac \
                       --frameworks=autocluster \
 		       --frameworks=automl4clust \
	               --cores=1 \
  		       --time_budgets=10 \
		       --time_budgets=30 \
		       --time_budgets=60 \
		       --time_budgets=300 \
		       --exp_hrs=72
