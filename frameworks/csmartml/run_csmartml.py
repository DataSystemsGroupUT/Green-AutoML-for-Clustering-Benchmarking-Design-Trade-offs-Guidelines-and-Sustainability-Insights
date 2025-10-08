import os
from pathlib import Path
import time
import sys

import pandas as pd
from sklearn.decomposition import PCA
from csmartml import csmartml as csm
from collections import OrderedDict
from sklearn import metrics, manifold
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn import metrics
import csv
import numpy as np
import time
from timeout_decorator import timeout, TimeoutError
import os

from codecarbon import OfflineEmissionsTracker
import argparse

# Get the directory of the current script
script_directory = Path(__file__).resolve().parent
main_directory = script_directory.parent

POP = 2 # Number of warmstart configurations (has to be smaller than n_loops)
N_LOOPS = 3 # This is not used, is not influencing soft search time budget

def run_framework(**argv):
    seed = argv["seed"]
    dataset = argv["dataset"]
    dataset_name = argv["dataset_name"]
    soft_time_budget = argv["soft_time_budget"]
    log_directory = argv["directory_results"]
    project_directory = argv["project_directory"]
    hard_time_budget = argv["hard_time_budget"]

    @timeout(hard_time_budget)  # (in seconds)
    def execute_csmartml_run(dataset, dataset_name, time_budget, n_loops, population):
        st = time.time()
        comb = csm.CSmartML(
                filename=dataset_name,
                population=population,
                time_budget=time_budget,
                n_loops=n_loops,
                meta_cvi=True,
                dataset=dataset,
                result="single"
        )

        res, algorithm = comb.search()
        et = time.time()
        elapsed_time = et - st

        return res, algorithm, elapsed_time

    try:
        res, predictions, running_time = execute_csmartml_run(
                dataset,
                dataset_name,
                soft_time_budget,
                N_LOOPS,
                POP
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

    pop = res[0]
    cluster = pop[0].fit(dataset)

    return str(pop), cluster.labels_, running_time, 0

if __name__ == '__main__':
    run_framework({})
