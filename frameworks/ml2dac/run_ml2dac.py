from pathlib import Path
import sys
import os
from timeout_decorator import timeout, TimeoutError
import pandas as pd
from MetaLearning import LearningPhase
from sklearn.preprocessing import StandardScaler

from ClusteringCS import ClusteringCS

from Experiments import DataGeneration

from MetaLearning import LearningPhase
from ClusterValidityIndices.CVIHandler import CVICollection
from Optimizer.OptimizerSMAC import SMACOptimizer
from neptune.utils import stringify_unsupported
from neptune import management
import neptune
import numpy as np
from sklearn import metrics
import csv
import subprocess

from MetaLearning.ApplicationPhase import ApplicationPhase
from MetaLearning import MetaFeatureExtractor
from pathlib import Path
from pandas.core.common import SettingWithCopyWarning
import warnings
warnings.filterwarnings(category=RuntimeWarning, action="ignore")
warnings.filterwarnings(category=SettingWithCopyWarning, action="ignore")
import numpy as np
import time

from pathlib import Path
import os

from codecarbon import OfflineEmissionsTracker
import argparse

#N_EXECUTIONS = 5
N_WARMSTART = 10 # Number of warmstart configurations (has to be smaller than n_loops)
N_LOOPS = 1000000 # Number of optimizer loops. This is n_loops = n_warmstarts + x
LIMIT_CS = True # Reduces the search space to suitable algorithms, dependening on warmstart configurations
#TIME_LIMIT = 10 #18000 # Time limit (s) of overall optimization --> Aborts earlier if n_loops not finished but time_limit reached
CVI = "predict" #predict a cvi based on our meta-knowledge

MF_INDEX_TO_USE = 5 # stats + general + theory

def run_framework(**argv):
    seed = argv["seed"]
    dataset = argv["dataset"]
    dataset_name = argv["dataset_name"]
    soft_time_budget = argv["soft_time_budget"]
    log_directory = argv["directory_results"]
    project_directory = argv["project_directory"]
    hard_time_budget = argv["hard_time_budget"]

    @timeout(hard_time_budget)  # (in seconds)
    def run_ml2dac_experiment(dataset: pd.DataFrame, dataset_name: str, mkr_path: str,
            mf_set: str, n_loops: int, cvi: str, time_limit: int, limit_cs: bool,
                              n_warmstarts: int, output_dir: str, seed: int):
        """
        Run ML2DAC experiment for a dataset.

        Args:
        - dataset: The dataset.
        - dataset_name (str): Name of the dataset.
        - mkr_path (str): Path to MKR files.
        - mf_set (str): Metafeature set.
        - n_loops (int): Number of optimizer loops.
        - cvi (str): Cross-validation index.
        - time_limit (int): Time limit for optimization.
        - limit_cs (bool): Limit of candidate solutions.
        - n_warmstarts (int): Number of warm starts.
        - output_dir (str): log directory

        Returns:
        - pd.Dataframe: Results of the experiment.
        """
        t0 = time.time()
        ML2DAC = ApplicationPhase(mkr_path=mkr_path, mf_set=mf_set, seed=seed)
        print(dataset)
        dataset = np.array(dataset)
        optimizer_result, additional_info = ML2DAC.optimize_with_meta_learning(dataset,
                                                                               n_optimizer_loops=n_loops, 
                                                                               cvi=cvi, time_limit=time_limit,
                                                                               limit_cs=limit_cs,
                                                                               dataset_name=dataset_name,
                                                                               n_warmstarts=n_warmstarts,
                                                                               output_dir=output_dir,
                                                                               seed=seed,
                                                                              )
        running_time = round(time.time() - t0, 2)

        online_opt_result_df = optimizer_result.get_runhistory_df()
        incumbent_stats = optimizer_result.get_incumbent_stats()
        incumbent = optimizer_result.get_incumbent()

        return dict(incumbent), incumbent_stats["labels"], running_time


    # Define the relative path to MetaKnowledgeRepository from the script directory
    RELATIVE_PATH_MKR = "MetaKnowledgeRepository/"
    # Define the relative path to related work from the script directory
    RELATIVE_PATH_RW = "RelatedWork/related_work"

    # Get the directory of the current script
    script_directory = Path(project_directory + "/frameworks/ml2dac/")

    # Set the mkr_path using the relative path
    mkr_path = script_directory / RELATIVE_PATH_MKR
    mf_set = MetaFeatureExtractor.meta_feature_sets[MF_INDEX_TO_USE]

    try:
        algo, labels, running_time = run_ml2dac_experiment(
                                       dataset,
                                       dataset_name,
                                       mkr_path,
                                       mf_set,
                                       N_LOOPS,
                                       CVI,
                                       soft_time_budget,
                                       LIMIT_CS,
                                       N_WARMSTART,
                                       log_directory,
                                       seed
                                     )

    except RuntimeError as e:
        print(f"A runtime exception happend during algorithm execution: {e}")
        return "", "", 0, 1
    except Exception as exc:
        print(f"Exception during the run of the algo: {exc}")
        return "", "", 0, 1
    except TimeoutError:
        print(f"Timeout: The fitting and predicting process for {dataset_name} exceeded hard time budget.")
        return "", "", 0, 1

    delete_log_cmd = "rm -rf " + log_directory + "/run_*.*"
    print(f"delete unnecesarry log files: {delete_log_cmd}")
    os.system(delete_log_cmd)

    return algo, labels, running_time, 0


if __name__ == '__main__':
    print("Experiments for ML2DAC starting")
    run_framework({})
