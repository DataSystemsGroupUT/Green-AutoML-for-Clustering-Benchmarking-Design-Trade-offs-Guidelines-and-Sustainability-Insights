import os
import time
from pathlib import Path
from timeout_decorator import timeout, TimeoutError

import pandas as pd
from sklearn import metrics
from autocluster import AutoCluster
from codecarbon import OfflineEmissionsTracker

# Define the relative path to the data folder
#RELATIVE_PATH_TO_DATASETS = "../datasets"

#N_LOOPS = 100000 # Number of optimizer loops

#Column of interest in DF
#COL_NAMES_DATAFRAME = ['dataset','framework','dbs','sil','ari','running_time_min', 'optimal_cfg']

#seed = [27, 1234, 99, 10, 1]


def run_framework(**argv):
    seed = argv["seed"]
    dataset = argv["dataset"]
    dataset_name = argv["dataset_name"]
    soft_time_budget = argv["soft_time_budget"]
    log_directory = argv["directory_results"]
    project_directory = argv["project_directory"]
    hard_time_budget = argv["hard_time_budget"]

    print(f"Running autocluster with seed: {seed}")

    @timeout(hard_time_budget)  # (in seconds)
    def fit_and_predict(seed, dataset, dataset_name, time_budget, output_dir, project_directory):
        st = time.time()
        res = AutoCluster.run_autocluster_experiments(dataset,
                                                      dataset_name,
                                                      time_budget,
                                                      output_dir,
                                                      project_directory,
                                                      seed
                                                     )
        predictions = res["labels"]
        et = time.time()
        elapsed_time = et - st
        return res, predictions, elapsed_time

    try:
        res, predictions, running_time = fit_and_predict(
                seed,
                dataset,
                dataset_name,
                soft_time_budget,
                log_directory,
                project_directory
        )

    except RuntimeError as e:
        print(f"A runtime exception happend during algorithm execution: {e}")
        return "", "", 0, 1
    except Exception as exc:
        print(f"Exception during the run of the algo: {exc}")
        return "", "", 0, 1
    except TimeoutError:
        print(f"Timeout: The fitting and predicting process for {dataset_name} exceeded 5 hours.")
        return "", "", 0, 1

    # Delete unnecessary files
    delete_log_cmd = "rm -rf " + log_directory + "/run_*.*"
    print(f"delete unnecesarry log files: {delete_log_cmd}")
    os.system(delete_log_cmd)

    return res['algorithm'], predictions, running_time, 0


if __name__ == '__main__':
    run_framework({})
