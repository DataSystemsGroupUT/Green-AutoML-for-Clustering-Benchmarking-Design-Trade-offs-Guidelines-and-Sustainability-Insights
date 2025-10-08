import os
import sys
import random
from pathlib import Path
import importlib

import pandas as pd
import numpy as np
from sklearn import metrics

from datetime import datetime
from sklearn.model_selection import train_test_split

import time

import argparse
from codecarbon import OfflineEmissionsTracker

#Column of interest in DF
COL_NAMES_DATAFRAME = ['dataset','framework','seed','dbs','sil','ari','running_time_min', 'optimal_cfg']

def parseArgs(arguments):
    parser = argparse.ArgumentParser(description='Autocluster experiment')

    parser.add_argument(
            '-q',
            '--directory_results',
            help='Log folder to save evaluation results',
            default='./')

    parser.add_argument(
            '-w',
            '--project_directory',
            help='Project directory path',
            default='./')

    parser.add_argument(
            '-e',
            '--dataset_directory',
            help='Dataset directory path',
            default='./')

    parser.add_argument(
            '-r',
            '--soft_time_budget',
            help='Main time budget that stops the search optimization',
            default=10)

    parser.add_argument(
            '-t',
            '--hard_time_budget',
            help='''Secondary time budget that stops the experiment
                    in case of soft time budget violation''',
            default=10)

    parser.add_argument(
            '-y',
            '--experiment_type',
            help='Type of experiment format',
            default=10)

    parser.add_argument(
            '-u',
            '--seeds',
            help='List of seeds for random numbers separeted by commas',
            default=10)

    parser.add_argument(
            '-i',
            '--all_datasets',
            help='''All dataset flag, when true all datasets .csv
                    inside folder dataset are included''',
            choices=["true","false"],
            default="true")

    parser.add_argument(
            '-o',
            '--dataset_names',
            help='List of dataset names separated by commas',
            default=10)

    parser.add_argument(
            '-p',
            '--framework',
            help='AutoML framework name in shortcase letters',
            default=10)

    parser.add_argument(
            '-a',
            '--sleep_time',
            help='Sleep time for taking EC values without any Framework load',
            default=10)


    args = parser.parse_args(arguments)

    return args



def prepare_dataset(path: Path, project_directory, all_datasets, dataset_names):
    if all_datasets:
        #dataset_dir = [f for f in path.iterdir()]
        #Read dataset names
        with open(project_directory + "/sorted_datasets_fn.txt", "r") as f:
            dataset_dir = []
            nfs = f.readlines()
            for nf in nfs:
                dataset_dir.append(nf[:-1])
    else:
        dataset_dir = dataset_names.split(',')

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


def run_framework(args):
    directory_results = args.directory_results
    project_directory = args.project_directory
    dataset_directory = args.dataset_directory
    soft_time_budget = args.soft_time_budget
    hard_time_budget = args.hard_time_budget
    experiment_type = args.experiment_type
    seeds = args.seeds
    all_datasets = True if args.all_datasets == "true" else False
    dataset_names = args.dataset_names
    framework = args.framework
    sleep_time = int(args.sleep_time)
    print(directory_results)
    print(project_directory)
    print(dataset_directory)
    print(soft_time_budget)
    print(hard_time_budget)
    print(experiment_type)
    print(seeds)
    print(all_datasets)
    print(dataset_names)
    print(framework)
    print(sleep_time)


    print(f"Running framework: {framework}")
    # Import framework's modules
    try:
        framework_module = importlib.import_module(framework + ".run_" + framework)

        # Set the path to reach the data folder
        print(f"Dataset path: {dataset_directory}")
        data_path = Path(dataset_directory)
        datasets_to_use, true_labels_to_use, dataset_names_to_use = prepare_dataset(data_path, project_directory, all_datasets, dataset_names)

        # CVS file to save the results
        file_path = directory_results + "/" + framework + "_experiments.csv"
        # Check if the file exists
        create_dataframe_if_not_exists(file_path=file_path, columns=COL_NAMES_DATAFRAME)
        # Get seed list
        seeds = seeds.split(",")

        # Run Codecarbon doing nothig before experiments
        print(f"Running the Codecarbon without load for {sleep_time} seconds")
        start = time.time()
        #for i in range(sleep_time):
        while True:
            with OfflineEmissionsTracker(
                country_iso_code="EST",
                project_name="sleep_time",
                output_dir=directory_results,
                allow_multiple_runs=True
            ) as tracker:
                    time.sleep(1)
                    end = time.time()
                    dif = end - start
                    if dif > sleep_time:
                        break

        print("Waking up to start running the experiments")

        for s in seeds:
            # Setting up random seeds for general modules
            sv = int(s)
            random.seed(sv)
            np.random.seed(sv)

            for dataset, dataset_name, true_labels in zip(datasets_to_use, dataset_names_to_use, true_labels_to_use):
                #try:
                print(f"Start processing dataset: {dataset_name}")
                result = pd.DataFrame(columns=COL_NAMES_DATAFRAME)
                run = dict()
                run['dataset'] = dataset_name
                run['framework'] = framework
                run['seed'] = sv
                run['ari'] = 0.0
                run['dbs'] = 0.0
                run['sil'] = 0.0


                with OfflineEmissionsTracker(
                        country_iso_code="EST",
                        project_name=dataset_name,
                        output_dir=directory_results,
                        allow_multiple_runs=True
                ) as tracker:
                    argv = {
                        "seed": int(sv),
                        "dataset": dataset,
                        "dataset_name": dataset_name,
                        "soft_time_budget": int(soft_time_budget),
                        "project_directory": project_directory,
                        "directory_results": directory_results,
                        "hard_time_budget": int(hard_time_budget)
                    }
                    algorithm_cfg, cluster_assigments, running_time, ef = framework_module.run_framework(**argv)

                if ef == 0: # exception flag not activated
                    #run['optimal_cfg'] = dict(algorithm_cfg)
                    run['optimal_cfg'] = algorithm_cfg
                    ca = cluster_assigments
                    try:
                        ari = metrics.adjusted_rand_score(true_labels, ca)
                        print(f"Calculated ARI: {ari}")
                        run['ari'] = ari
                        dbs = metrics.davies_bouldin_score(dataset, ca)
                        print(f"Calculated DBS: {dbs}")
                        run['dbs'] = dbs
                        sil = metrics.silhouette_score(dataset, ca, metric='euclidean')
                        print(f"Calculated SIL: {sil}")
                        run['sil'] = sil
                    except Exception as e:
                        print(f"Issue_CVI: calculating the CVIs: {e}")
                        print(f"Cluster assigments: {ca}")
                        continue

                    run['running_time_min'] = (round((running_time / 60), 3))
                    result = result.append(run, ignore_index=True)
                    result.to_csv(f'{directory_results}/{framework}_experiments.csv', mode='a', index=False, header=False)
                else:
                    print("Exception_run_framework: detected in run_framework, above the error msg")

                #except TimeoutError:
                #    print(f"Timeout: The fitting and predicting process for {dataset_name} exceeded 5 hours.")
                    # Handle the timeout as needed (e.g., log, continue with the next dataset, etc.)
                #    continue

        # Run Codecarbon doing nothing after experiments
        print(f"Running the Codecarbon without load for {sleep_time} seconds")
        start = time.time()
        #for i in range(sleep_time):
        while True:
            with OfflineEmissionsTracker(
                    country_iso_code="EST",
                    project_name="sleep_time",
                    output_dir=directory_results,
                    allow_multiple_runs=True
            ) as tracker:
                    time.sleep(1)
                    end = time.time()
                    dif = end - start
                    if dif > sleep_time:
                        break

        print("The experiments and last sleep time have been over")
    except ImportError as e:
        raise(f"Error importing framework module. {e}")

if __name__ == '__main__':
    # Parse the commands line
    cli_args = sys.argv[1:]
    args = parseArgs(cli_args)
    run_framework(args)
