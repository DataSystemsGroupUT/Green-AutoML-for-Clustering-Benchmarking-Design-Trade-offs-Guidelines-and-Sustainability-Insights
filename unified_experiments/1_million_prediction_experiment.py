import os
import sys
import ast
import argparse
import time
import random
import pandas as pd
import numpy as np
import glob
from sklearn import metrics
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans, Birch, DBSCAN, \
                            OPTICS, MiniBatchKMeans, \
                            AgglomerativeClustering, \
                            MeanShift, AffinityPropagation, \
                            SpectralClustering, ward_tree
from codecarbon import OfflineEmissionsTracker


def parseArgs(arguments):
    """ Parse the script input arguments to get the directory in which 
        results are going to be saved.
    """

    parser = argparse.ArgumentParser(description='1 trillion inference' +
                                     'experiment to evaluate autoclustering' +
                                     'framework performance and efficiency')

    parser.add_argument(
            '-p',
            '--nop',
            help='Number of predictions per framework',
            default=100)

    parser.add_argument(
            '-r',
            '--framework',
            help='framework to use for getting predictions',
            default='Autocluster')

    parser.add_argument(
            '-o',
            '--logpath',
            help='log path to save work progress',
            default='./')

    parser.add_argument(
            '-d',
            '--project_dir',
            help='log path to save work progress',
            default='./')

    parser.add_argument(
            '-t',
            '--time_budget',
            help='time budget for every framework execution',
            default=10)

    parser.add_argument(
            '-i',
            '--run_times',
            help='times each experiment should be run',
            default=5)

    parser.add_argument(
            '-s',
            '--dsfolder',
            help='dataset folder path to pick from',
            default='./')

    parser.add_argument(
            '-e',
            '--exptype',
            help='experiment type: single or multiple',
            default='./')

    args = parser.parse_args(arguments)

    return args


# Getting input arguments
cli_args = sys.argv[1:]
args = parseArgs(cli_args)
nop = int(args.nop)
frmrk = str(args.framework)
logpath = str(args.logpath)
project_dir = str(args.project_dir)
tb = int(args.time_budget)
exp_run_times = int(args.run_times)
ds_folder = str(args.dsfolder)
exptype = str(args.exptype)

# Importing necessary modules as per the framework to be executed
if frmrk == "AutoCluster":
    print("Importing modules for Autocluster experiment")
    sys.path.insert(0, "../autocluster")
    sys.path.insert(0, "../autocluster/autocluster")
    from autocluster import AutoCluster
elif frmrk == "AutoML4Clust":
    print("IMporting modules for AutoML4Clust experiment")
    sys.path.insert(0, "../automl4clust")
    sys.path.insert(0, "../automl4clust/src")
    from Metrics.MetricHandler import MetricCollection
    from sklearn_extra.cluster import KMedoids
    from Optimizer.Optimizer import SMACOptimizer
elif frmrk == "cSmartML":
    print("Improting modules for cSmartML experiment")
    sys.path.insert(0, "../csmartml/server")
    from csmartml import csmartml as csm
elif frmrk == "ML2DAC":
    print("Importin modules for ML2DAC experiment")
    sys.path.insert(0, "../ml2dac")
    sys.path.insert(0, "../ml2dac/src")
    from MetaLearning.ApplicationPhase import ApplicationPhase
    from MetaLearning import MetaFeatureExtractor
    from pathlib import Path
    LIMIT_CS = True # Reduces the search space to suitable algorithms, dependening on warmstart configurations
    CVI = "predict" # predict a cvi based on our meta-knowledge
    MF_INDEX_TO_USE = 5 # stats + general + theory
    # Define the relative path to MetaKnowledgeRepository from the script directory for framework ML2DAC
    RELATIVE_PATH_MKR = "src/MetaKnowledgeRepository/"
    # Define the relative path to related work from the script directory
    RELATIVE_PATH_RW = "src/Experiments/RelatedWork/related_work"
    # Get the directory of the current script
    script_directory = project_dir + "/ml2dac"
    # Set the mkr_path using the relative path
    mkr_path = Path(script_directory + "/" + RELATIVE_PATH_MKR)
    mf_set = MetaFeatureExtractor.meta_feature_sets[MF_INDEX_TO_USE]
    #related_work_path = script_directory / RELATIVE_PATH_RW


else:
    print("Incorrect framework name. It will fail")

# Extra constant parameters
N_LOOPS = 1000000
RUN_OBJ = "quality"
N_WARMSTART = 10 # Number of warmstart configurations (has to be smaller than n_loops)
POP = 2 # Number of model configurations for cSmartML

def get_model(model_name, hp):
    """ Build the model
    """
    def execute_autocluster(
        dataset=[],
        dataset_name=[],
        time_budget=10,
        output_dir="./",
        project_directory="./"):

        st = time.time()
        res = AutoCluster.run_autocluster_experiments(
            dataset,
            dataset_name,
            time_budget,
            output_dir,
            project_directory
        )
        predictions = res["labels"]
        et = time.time()
        elapsed_time = et - st

        return res, predictions, elapsed_time

    model = []
    if model_name == 'GMM' or model_name == 'GaussianMixture':
        model = GaussianMixture(**hp)
    elif model_name == 'DBSCAN' or model_name == 'dbscan':
        model = DBSCAN(**hp)
    elif model_name == 'KMeans':
        model = KMeans(**hp)
    elif model_name == 'Birch' or model_name == 'birch':
        model = Birch(**hp)
    elif model_name == 'OPTICS':
        model = OPTICS(**hp)
    elif model_name == 'MBKMeans' or model_name == 'MiniBatchKMeans':
        model = MiniBatchKMeans(**hp)
    elif model_name == 'AgglomerativeClustering' or model_name == 'ward':
        model = AgglomerativeClustering(**hp)
    elif model_name == 'MeanShift':
        model = MeanShift(**hp)
    elif model_name == 'AffinityPropagation':
        model = AffinityPropagation(**hp)
    elif model_name == 'KMedoids':
        model = KMedoids(**hp)
    elif model_name == 'SpectralClustering':
        model = SpectralClustering(**hp)
    elif model_name == 'NO_MODEL':
        # special case for AutoCluster, it does not work with a single model cfg
        model = execute_autocluster
    elif type(model_name) is list:
        # then it should be a model from cSmartML
        model = model_name[0][0]
        print(model)
    else:
        print(f"Model {model_name} is not registered to run inferences")
        print(type(model_name))

    return model


def parse_cfg(framework, cfg):
    """ get model name and HPs from cfg string
    """

    mn = ""
    hp = {}
    if framework == "AutoML4Clust":
        #ocfg = ast.literal_eval(cfg)
        mn = cfg['algorithm']
        cfgkeys = [k for k in cfg if k != 'algorithm']
        print(cfgkeys)
        for k in cfgkeys:
            if k == 'k':
                if mn == "GMM":
                    nk = "n_components"
                elif mn == "MBKMeans":
                    nk = "n_clusters"
                elif mn == "KMedoids":
                    nk = "n_clusters"
                elif mn == "KMeans":
                    nk = "n_clusters"
                else:
                    nk = k
            if "." in str(cfg[k]):
                hp[nk] = float(cfg[k])
            else:
                hp[nk] = int(cfg[k])
    elif framework == "ML2DAC":
        #ocfg = ast.literal_eval(cfg)
        mn = cfg['algorithm']
        cfgkeys = [k for k in cfg if k != 'algorithm']
        print(f"keeeeey: {cfgkeys}")
        for k in cfgkeys:
            if mn == "GMM":
                nk = "n_components"
            else:
                nk = k
            if "." in str(cfg[k]):
                hp[nk] = float(cfg[k])
            else:
                hp[nk] = int(cfg[k])
    elif framework == "AutoCluster":
        mn = "NO_MODEL"
        hp = {}
    elif framework == "cSmartML":
        mn = cfg
        hp = {}
    else:
        print(f"Something weird happend with framework choice: {frmrk}")

    return mn, hp


def run_framework(
    framework,
    dataset,
    dataset_name,
    tb,
    log_directory,
    project_directory):
    """ Run the framework to get best fitting model
    """

    r = []
    # What framework is it?
    if framework == "AutoCluster":
        print("AutoCluster framework")
        r = {"optimal_cfg": []}

    elif framework == "AutoML4Clust":
        print("AutoML4Clust framework")
        opt_instance = SMACOptimizer(
                            dataset=dataset,
                            metric=MetricCollection.SILHOUETTE,
                            n_loops=N_LOOPS,
                            run_obj=RUN_OBJ,
                            cutoff_time=tb,
                            time_budget=tb,
                            output_dir=log_directory
                       )
        opt_instance.optimize()
        r = {}
        r['optimal_cfg'] = dict(opt_instance.get_best_configuration())

    elif framework == "cSmartML":
        print("cSmartML framework")
        comb = csm.CSmartML(
                    filename=dataset_name,
                    population=POP,
                    time_budget=tb,
                    n_loops=N_LOOPS,
                    meta_cvi=True,
                    dataset=dataset,
                    result="single"
               )
        res, algorithm = comb.search()
        print(f"cSmartML algo: {algorithm}")
        print(f"result: {res}")
        r = {"optimal_cfg": res}

    elif framework == "ML2DAC":
        print("ML2DAC framework")
        ml2dac = ApplicationPhase(mkr_path=mkr_path, mf_set=mf_set)
        optimizer_result, additional_info = ml2dac.optimize_with_meta_learning(
                                                dataset.values.tolist(),
                                                n_optimizer_loops=N_LOOPS,
                                                cvi=CVI,
                                                limit_cs=LIMIT_CS,
                                                time_limit=tb,
                                                dataset_name=dataset_name,
                                                n_warmstarts=N_WARMSTART,
                                                output_dir=log_directory
                                            )
        incumbet = optimizer_result.get_incumbent()
        r = {'optimal_cfg': dict(incumbet)}
        incumbent_stats = optimizer_result.get_incumbent_stats()
        plabels = incumbent_stats['labels']
        print(f"PREDICTED LABELS DURING EXECUTION: {plabels}")

    else:
        print("No known framework set up")

    return r


def pickup_dataset(ds_folder_path):
    """Read a single dataset to begin executions and predictions
    """

    # List all the csv file names
    csvfilenames = list(glob.glob(ds_folder_path + "/*.csv")) # TODO: add Path()
    print(f"Datasets files found: {csvfilenames}")
    # Select randomly a single csv
    totf = len(csvfilenames)
    n = random.randint(1, totf)
    csvfilename = csvfilenames[n-1]
    data = pd.read_csv(csvfilename)
    dataset = data.iloc[:, :-1].copy()
    true_labels = data.iloc[:, -1].copy()
    if "/" in csvfilename:
        dataset_name = csvfilename.split("/")[1].split(".csv")[0]
    else:
        dataset_name = csvfilename.split(".csv")[0]

    return dataset, true_labels, dataset_name


def run_predictions():
    # Pick a random dataset up
    dataset, tl, dsname = pickup_dataset(ds_folder)
    framework = frmrk
    # Create new experiment folder
    pn = logpath + f'/nop_{str(nop)}'
    os.system(f'mkdir -p {pn}')

    for t in range(exp_run_times):
        np.random.seed(t)
        # Add here the codecarbon thing
        with OfflineEmissionsTracker(
            country_iso_code="EST",
            project_name=framework,
            output_dir=pn,
            allow_multiple_runs=True
        ) as tracker:
            # Run framework and get best conf
            r = run_framework(
                frmrk,
                dataset,
                dsname,
                tb,
                logpath,
                project_dir
            )

            print(f"results are: {r}")
            # Load the models with proper configs
            model_name, hp = parse_cfg(framework, r['optimal_cfg'])
            model = get_model(model_name, hp)

            # Execute prediction
            for j in range(nop):  # prediction j
                if framework == "AutoCluster":
                    p = model(dataset, dsname, tb, logpath, project_dir)
                else:
                    p = model.fit_predict(dataset)

        if framework != "cSmartML":
            if framework == "AutoML4Clust":
                delete_log_cmd = "rm -rf " + logpath + "/run_99.*"
            else:
                delete_log_cmd = "rm -rf " + logpath + "/run_1234.*"
            os.system(delete_log_cmd)


if __name__ == "__main__":
    # Parse the commands line
    run_predictions()
