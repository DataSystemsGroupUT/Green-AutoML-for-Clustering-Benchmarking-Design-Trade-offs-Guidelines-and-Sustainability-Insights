from pathlib import Path
import sys
# Get the directory of the current script
script_directory = Path(__file__).resolve().parent

# Add smac to sys path
paths = sys.path
if "autocluster" not in paths:
    sys.path.append(str(script_directory) + "/autocluster")
print("SYS PATHHHH:")
print(sys.path)

#import autocluster
#from sklearn import datasets
#from collections import Counter
#from sklearn.metrics.cluster import v_measure_score
import pandas as pd
#import neptune
from sklearn import metrics

# import necessary packages
#import glob
import os
#import logging
#import json
#import random
#import traceback
#import numpy as np
import pandas as pd
#import autocluster
from autocluster import AutoCluster #, PreprocessedDataset, get_evaluator, LogHelper, LogUtils, MetafeatureMapper, calculate_metafeatures

#from sklearn import datasets
#from collections import Counter
from sklearn.model_selection import train_test_split
from datetime import datetime

import time
from timeout_decorator import timeout, TimeoutError

from codecarbon import OfflineEmissionsTracker
import argparse



# Define the relative path to the data folder
RELATIVE_PATH_TO_DATASETS = "../datasets"

N_LOOPS = 100000 # Number of optimizer loops

#Column of interest in DF
COL_NAMES_DATAFRAME = ['dataset','framework','dbs','sil','ari','running_time_min', 'optimal_cfg']

seed = [27, 1234, 99, 10, 1]

def parseArgs(arguments):
    parser = argparse.ArgumentParser(description='Autocluster experiment')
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
    parser.add_argument(
            '-p',
            '--projectfolder',
            help='Project folder to find framework files and folders',
            default='./')

    args = parser.parse_args(arguments)

    return args

# Parse the commands line
cli_args = sys.argv[1:]
args = parseArgs(cli_args)

TIME_BUDGET = int(args.timebudget) #10 #seconds
log_directory = args.logfolder
project_directory = args.projectfolder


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
        datasets_to_use.append(data.iloc[:, :-1].copy())
        true_labels_to_use.append(data.iloc[:, -1].copy())
        dataset_names_to_use.append(filename)

    return datasets_to_use, true_labels_to_use, dataset_names_to_use

def prepare_dataset(path: Path):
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
        datasets_to_use.append(data.iloc[:, :-1].copy())
        true_labels_to_use.append(data.iloc[:, -1].copy())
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

@timeout(5 * 60 * 60)  # Timeout set to 5 hours (in seconds)
#def fit_and_predict(cluster, dataset, dataset_name, fit_params):
def fit_and_predict(dataset, dataset_name, time_budget, output_dir, project_directory):
    st = time.time()
    #res = cluster.fit(**fit_params)
    #predictions = cluster.predict(dataset, plot=False,
    #                              save_plot=False, file_path='{}/{}.png'.format(Path('images'), dataset_name))
    res = AutoCluster.run_autocluster_experiments(dataset, dataset_name, time_budget, output_dir, project_directory)
    predictions = res["labels"]
    et = time.time()
    elapsed_time = et - st
    return res, predictions, elapsed_time


def run_autocluster(argv):

    # Set the path to reach the data folder
    data_path = script_directory / RELATIVE_PATH_TO_DATASETS
    datasets_to_use, true_labels_to_use, dataset_names_to_use = prepare_dataset(data_path)

    file_path = log_directory + "/autocluster_experiments.csv"
    # Check if the file exists
    create_dataframe_if_not_exists(file_path=file_path, columns=COL_NAMES_DATAFRAME)

    for s in seed:
        for dataset, dataset_name, true_labels in zip(datasets_to_use, dataset_names_to_use, true_labels_to_use):
                print(dataset_name)     
                result = pd.DataFrame(columns=COL_NAMES_DATAFRAME)
                run = dict()
                run['dataset'] = dataset_name
                run['framework'] = 'Autocluster'

                #general_metafeatures = MetafeatureMapper.getGeneralMetafeatures()
                #numeric_metafeatures = MetafeatureMapper.getNumericMetafeatures()
                #benchmark_metafeatures_table_path = Path(
                #    f"{script_directory}/experiments/metaknowledge/benchmark_silhouette_metafeatures_table.csv")

                #metafeatures_table = pd.read_csv(benchmark_metafeatures_table_path, sep=',', header='infer')

                """
                fit_params = {
                "df": dataset,
                "cluster_alg_ls": ['KMeans', 'GaussianMixture', 'Birch', 'MiniBatchKMeans', 'AgglomerativeClustering', 'OPTICS', 'SpectralClustering', 'DBSCAN', 'MeanShift'],
                "dim_reduction_alg_ls": ["NullModel", "IncrementalPCA", "TruncatedSVD", "KernelPCA", "TSNE", "FastICA", "LatentDirichletAllocation", "PCA"],
                "optimizer": 'smac',
                "n_evaluations": N_LOOPS,
                "time_budget": TIME_BUDGET,
                "output_dir": log_directory,
                "shared_model": True,
                "input_psmac_dirs": log_directory + "/smac3-output*",
                "run_obj": 'quality',
                "seed": s,
                "cutoff_time": 600,
                "preprocess_dict": {
                    "numeric_cols": list(dataset.columns),
                    "categorical_cols": [],
                    "ordinal_cols": [],
                    "y_col": [],
                },
                "evaluator": get_evaluator(evaluator_ls=['silhouetteScore'], weights=[], clustering_num=None, min_proportion=.01),
                "verbose_level": 2,
                "n_folds": 3,
                "warmstart": True,
                "warmstart_datasets_dir": f'{script_directory}/experiments/metaknowledge/benchmark_silhouette/',
                "warmstart_metafeatures_table_path": f'{script_directory}/experiments/metaknowledge/benchmark_silhouette_metafeatures_table.csv',
                "warmstart_n_neighbors": 3,
                "warmstart_top_n": 10,
                "general_metafeatures": general_metafeatures,
                "numeric_metafeatures": numeric_metafeatures,
                "categorical_metafeatures": [],
                }

                cluster = AutoCluster()
                """


                try:
                    with OfflineEmissionsTracker(
                            country_iso_code="EST",
                            project_name=dataset_name,
                            output_dir=log_directory,
                            allow_multiple_runs=True
                    ) as tracker:
                        res, predictions, running_time = fit_and_predict(
                                dataset,
                                dataset_name,
                                TIME_BUDGET,
                                log_directory,
                                project_directory
                        )
                except TimeoutError:
                    print(f"Timeout: The fitting and predicting process for {dataset_name} exceeded 5 hours.")
                    # Handle the timeout as needed (e.g., log, continue with the next dataset, etc.)
                    continue

                #record = cluster.get_trajectory()
                run['optimal_cfg'] = dict(res['algorithm'])
                try:
                    sil = metrics.silhouette_score(dataset, predictions, metric='euclidean')
                    ari = metrics.adjusted_rand_score(true_labels, predictions)
                    dbs = metrics.davies_bouldin_score(dataset, predictions)
                    run['sil'] = sil
                    run['dbs'] = dbs
                    run['ari'] = ari
                except:
                    continue

                run['running_time_min'] = (round((running_time / 60), 3))
                result = result.append(run, ignore_index=True)
                result.to_csv(f'{log_directory}/autocluster_experiments.csv', mode='a', index=False, header=False)
                delete_log_cmd = "rm -rf " + log_directory + "/run_1234.*"
                print(f"delete unnecesarry log files: {delete_log_cmd}")
                os.system(delete_log_cmd)

if __name__ == '__main__':
    run_autocluster(cli_args)
