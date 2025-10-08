from pathlib import Path
import sys
import os
import pandas as pd
from src.MetaLearning import LearningPhase
from sklearn.preprocessing import StandardScaler

from src.ClusteringCS import ClusteringCS

from src.Experiments import DataGeneration

from src.MetaLearning import LearningPhase
from src.ClusterValidityIndices.CVIHandler import CVICollection
from src.Optimizer.OptimizerSMAC import SMACOptimizer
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

np.random.seed(9)

from pathlib import Path
import os

from codecarbon import OfflineEmissionsTracker
import argparse

N_EXECUTIONS = 5
N_WARMSTART = 10 # Number of warmstart configurations (has to be smaller than n_loops)
N_LOOPS = 1000000 # Number of optimizer loops. This is n_loops = n_warmstarts + x
LIMIT_CS = True # Reduces the search space to suitable algorithms, dependening on warmstart configurations
#TIME_LIMIT = 10 #18000 # Time limit (s) of overall optimization --> Aborts earlier if n_loops not finished but time_limit reached
CVI = "predict" #predict a cvi based on our meta-knowledge

MF_INDEX_TO_USE = 5 # stats + general + theory

# Define the relative path to MetaKnowledgeRepository from the script directory
RELATIVE_PATH_MKR = "src/MetaKnowledgeRepository/"
# Define the relative path to related work from the script directory
RELATIVE_PATH_RW = "src/Experiments/RelatedWork/related_work"

# Get the directory of the current script
script_directory = Path(__file__).resolve().parent

# Set the mkr_path using the relative path
mkr_path = script_directory / RELATIVE_PATH_MKR
mf_set = MetaFeatureExtractor.meta_feature_sets[MF_INDEX_TO_USE]

related_work_path = script_directory / RELATIVE_PATH_RW

#Datasets Path
RELATIVE_PATH_TO_DATASETS = "../datasets"

#Column of interest in DF
COL_NAMES_DATAFRAME = ['dataset','framework','dbs','sil','ari','running_time_min', 'optimal_cfg']

def parseArgs(arguments):
    parser = argparse.ArgumentParser(description='cSmartML experiment')
    parser.add_argument(
            '-t',
            '--timebudget',
            help='Budget time for the autocluster evaluations',
            choices=['10', '30', '60', '300'],
            default='10')
    parser.add_argument(
            '-l',
            '--logfolder',
            help='Log folder to save evaluation results',
            default='./')
    args = parser.parse_args(arguments)

    return args

# Parse the commands line
cli_args = sys.argv[1:]
args = parseArgs(cli_args)
 
TIME_BUDGET = int(args.timebudget) #10 #seconds
log_directory = args.logfolder
TIME_LIMIT = TIME_BUDGET

def prepare_dataset_decomm(relative_path: Path):
    """
    Read CSV files from a given directory and prepare datasets.

    Args:
    - relative_path (Path): The relative path to the directory containing CSV files.

    Returns:
    - datasets_to_use: List of datasets.
    - true_labels_to_use: List of true labels for each dataset.
    - dataset_names_to_use: List of dataset names.
    """

    if not relative_path.is_dir():
        raise ValueError("Provided path is not a directory.")

    dataset_files = list(relative_path.glob("*.csv"))
    if not dataset_files:
        raise ValueError("No CSV files found in the directory.")
       
    datasets_to_use = []
    true_labels_to_use = []
    dataset_names_to_use = []

    for file in dataset_files:
        filename = file.stem
        data = pd.read_csv(file)
        features = data.iloc[:, :-1].values.tolist()
        labels = data.iloc[:, -1].values.tolist()

        datasets_to_use.append(features)
        true_labels_to_use.append(labels)
        dataset_names_to_use.append(filename)

    return datasets_to_use, true_labels_to_use, dataset_names_to_use

def prepare_dataset(path:Path):
    dataset_dir = [f for f in path.iterdir()]
    #Read dataset names
    with open("../sorted_datasets_fn.txt", "r") as f:
        dataset_dir = []
        nfs = f.readlines()
        for nf in nfs:
            dataset_dir.append(nf[:-1])

    datasets_to_use = []
    true_labels_to_use = []
    dataset_names_to_use = []
    for idx, f in enumerate(dataset_dir):
        filename = f.split('.csv')[0]
        data = pd.read_csv(f'{path/f}')
        #datasets_to_use.append(data.iloc[:, :-1].copy())
        datasets_to_use.append(data.iloc[:, :-1].values.tolist())
        #true_labels_to_use.append(data.iloc[:, -1].copy())
        true_labels_to_use.append(data.iloc[:, -1].values.tolist())
        dataset_names_to_use.append(filename)
    return datasets_to_use, true_labels_to_use, dataset_names_to_use


def create_dataframe_if_not_exists(file_path: str, columns: list) -> pd.DataFrame:
    """
    Create a DataFrame with specified columns if the file does not exist.

    Args:
    - file_path (str): The path to the CSV file.
    - columns (list): List of column names for the DataFrame.

    Returns:
    - DataFrame: The initial DataFrame.
    """
    if not os.path.exists(file_path):
        initial_df = pd.DataFrame(columns=columns)
        initial_df.to_csv(file_path, index=False)
        print(f"CSV file '{file_path}' created with columns: {columns}")
        return initial_df
    else:
        print(f"CSV file '{file_path}' already exists.")
        return pd.read_csv(file_path)
    
def run_ml2dac_experiment(dataset: pd.DataFrame, dataset_name: str, dataset_labels: list, mkr_path: str,
        mf_set: str, n_loops: int, cvi: str, time_limit: int, limit_cs: bool, n_warmstarts: int, output_dir: str):
    """
    Run ML2DAC experiment for a dataset.

    Args:
    - dataset: The dataset.
    - dataset_name (str): Name of the dataset.
    - dataset_labels (list): True labels of the dataset.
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
    result = pd.DataFrame(columns=COL_NAMES_DATAFRAME)
    run = dict()
    run['dataset'] = dataset_name
    run['framework'] = 'ML2DAC'

    with OfflineEmissionsTracker(
            country_iso_code="EST",
            project_name=dataset_name,
            output_dir=log_directory,
            allow_multiple_runs=True
    ) as tracker:
        t0 = time.time()
        ML2DAC = ApplicationPhase(mkr_path=mkr_path, mf_set=mf_set)
        optimizer_result, additional_info = ML2DAC.optimize_with_meta_learning(dataset,
                                                                                n_optimizer_loops=n_loops, 
                                                                                cvi=cvi, time_limit=time_limit,
                                                                                limit_cs=limit_cs,
                                                                                dataset_name=dataset_name,
                                                                                n_warmstarts=n_warmstarts,
                                                                                output_dir=output_dir)
        running_time = round(time.time() - t0, 2)

    online_opt_result_df = optimizer_result.get_runhistory_df()
    incumbent_stats = optimizer_result.get_incumbent_stats()
    incumbent = optimizer_result.get_incumbent()

    run['optimal_cfg'] = dict(incumbent)
    run['sil'] = metrics.silhouette_score(dataset, incumbent_stats["labels"])
    run['dbs'] = metrics.davies_bouldin_score(dataset, incumbent_stats["labels"])
    run['ari'] = metrics.adjusted_rand_score(dataset_labels, incumbent_stats["labels"])
    run['running_time_min'] = round((running_time / 60), 3)

    result = result.append(run, ignore_index=True)

    return result

def save_run_to_csv(result: pd.DataFrame, file_path: str):
    """
    Save experiment results to a CSV file.

    Args:
    - results (pd.Dataframe): DF of experiment.
    - file_path (str): Path to the CSV file.
    """
    result.to_csv(file_path, mode='a', index=False, header=False)

def run_ml2dac_experiments():
    """

    Run ML2DAC experiments for multiple datasets.

    """
    data_path = script_directory / RELATIVE_PATH_TO_DATASETS
    print(f"Data path: {data_path}")

    datasets_to_use, true_labels_to_use, dataset_names_to_use = prepare_dataset(data_path)
    file_path = f'{log_directory}/ml2dac_experiments.csv'

    initial_df = create_dataframe_if_not_exists(file_path, COL_NAMES_DATAFRAME)

    for i in range(N_EXECUTIONS):
        for dataset, dataset_name, dataset_labels in zip(datasets_to_use, dataset_names_to_use, true_labels_to_use):
            result = run_ml2dac_experiment(dataset, dataset_name, dataset_labels, mkr_path, mf_set,
                                            N_LOOPS, CVI, TIME_LIMIT, LIMIT_CS, N_WARMSTART, log_directory)
            save_run_to_csv(result=result, file_path=file_path)
            delete_log_cmd = "rm -rf " + log_directory + '/run_1234.*'
            print(f"delete unnecesarry log files: {delete_log_cmd}")
            os.system(delete_log_cmd)
            #subprocess.run(['rm', '-rf', delete_log_cmd], check=True)


if __name__ == '__main__':
    print("Experiments for ML2DAC starting")
    run_ml2dac_experiments()
