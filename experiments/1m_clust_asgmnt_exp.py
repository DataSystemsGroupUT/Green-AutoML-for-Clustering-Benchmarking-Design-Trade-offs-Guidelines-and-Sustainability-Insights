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
from sklearn_extra.cluster import KMedoids
from sklearn.cluster import estimate_bandwidth

from codecarbon import OfflineEmissionsTracker

sys.path.insert(0, "../frameworks/autocluster")
import AutoCluster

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

    parser.add_argument(
            '-b',
            '--bestfmkconfigs',
            help='Best framework configuration results per time budget: best_framework_configs_per_tb.csv',
            default='./best_framework_configs_per_tb.csv')

    args = parser.parse_args(arguments)

    return args


def get_best_config_asper_tb(frmrk, tb, bfmkconf_fp, project_dir):

    # Load the best framework confs result per tb info
    bfmkconf_df = pd.read_csv(bfmkconf_fp)
    # Filter by framework and tb
    fdf = bfmkconf_df[
        (bfmkconf_df['framework']==frmrk) &
        (bfmkconf_df['time_budget']==tb)
    ]

    if len(fdf) > 0:
        maxval = fdf['ari'].max()
        res = fdf[fdf['ari']==maxval].reset_index()
        ocfg = res['optimal_cfg'][0]
        dataset_name = res['dataset'][0]

    else:
        raise("No framework and time budget matches on the given csv")

    r = {}
    r['optimal_cfg'] = ocfg
    r['dataset_name'] = dataset_name

    return r

def get_model_decom(model_name, hp, dataset):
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
    elif model_name == 'MeanShift' or model_name == 'means_shift':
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

def get_model(model_name, hp, dataset):
    """ Build the model
    """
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
    elif model_name == 'MeanShift' or model_name == 'meanshift' or model_name == 'means_shift':
        if model_name == 'means_shift':
            bandwidth = estimate_bandwidth(dataset, quantile=hp['quantile'])
            model = MeanShift(bandwidth=bandwidth)
        else:
            model = MeanShift(**hp)
    elif model_name == 'AffinityPropagation' or model_name == 'affinitypropagation' or model_name == 'affinity_propagation':
        model = AffinityPropagation(**hp)
    elif model_name == 'KMedoids':
        model = KMedoids(**hp)
    elif model_name == 'SpectralClustering':
        model = SpectralClustering(**hp)
    else:
        print(f"Model {model_name} is not registered to run inferences")

    return model




def parse_cfg_decom(framework, cfg):
    """ get model name and HPs from cfg string
        TO BE DECOMMISIONED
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

def parse_cfg(framework, cfg):
    """ get model name and HPs from cfg string
    """
    # To avoid issues with framework's capital letters
    framework = framework.lower()

    mn = ""
    hp = {}
    if framework == "automl4clust":
        ocfg = ast.literal_eval(cfg)
        mn = ocfg['algorithm']
        cfgkeys = [k for k in ocfg if k != 'algorithm']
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
            if "." in str(ocfg[k]):
                hp[nk] = float(ocfg[k])
            else:
                hp[nk] = int(ocfg[k])
    elif framework == "ml2dac":
        ocfg = ast.literal_eval(cfg)
        mn = ocfg['algorithm']
        cfgkeys = [k for k in ocfg if k != 'algorithm']
        #print(f"keeeeey: {cfgkeys}")
        for k in cfgkeys:
            if mn == "GMM":
                nk = "n_components"
            else:
                nk = k
            if "." in str(ocfg[k]):
                hp[nk] = float(ocfg[k])
            else:
                hp[nk] = int(ocfg[k])
    elif framework == "autocluster":
        try:
            """ confs are not always well formatted"""
            print("reading models from optimal cfs")
            mn = []
            hp = []
            # getting number of keys: should be three as three models considered
            cfg_dict = eval(cfg)
            keys = cfg_dict.keys()
            nok = len(keys)
            if nok < 3:
                raise("Algorithms in the cfg for AutoCluster are not 3")
            for a in cfg_dict:
                conf_dict = dict(cfg_dict[a])
                an = conf_dict['algorithm'].lower()
                mn.append(an)
                # algorithm list of keys
                akeys = conf_dict.keys()
                hps = {}
                for ak in akeys:
                    print(f"ak: {ak}, an: {an}")
                    if ak != 'algorithm': # if not the algo name then should be a HP
                        hps[ak] = float(conf_dict[ak])
                hp.append(hps)
        except Exception as e:
            print(f"Error reading cfs for Autocluster: {e}")
            mn = ""
            hp = []

    elif framework == "csmartml":
        ocfg = cfg
        mn = ocfg.split('(')[0][1:]
        hps = ocfg.split(mn + '(')[1].split(')]')[0] # getting things inside ()]
        p = 0
        for k in hps.split(","):
            if "=" in k:
                n = k.split("=")[0].strip()
                val = k.split("=")[1].strip()
                if val == 'None':
                    hp[n] = None
                else:
                    if "." in val:
                        hp[n] = float(val)
                    else:
                        try:
                            hp[n] = int(val)
                        except:
                            if "'" in val:
                                val = val.replace("'", "")
                            hp[n] = val
            else:
                hp = {}
    else:
        print(f"Something weird happend with framework choice: {framework}")

    return mn, hp


def predict_and_majority_voting(models, dataset):
    preds = []
    for model in models:
        p = model.fit_predict(dataset)
        preds.append(p)

    final_pred = AutoCluster.run_majority_voting_from_labels(preds)

    return final_pred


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
    # Read inputs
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
    bfmkconf_fp = str(args.bestfmkconfigs)

    # Create new experiment folder
    pn = logpath + f'/nop_{str(nop)}'
    os.system(f'mkdir -p {pn}')

    # Get best config for the framework as per time budget
    r = get_best_config_asper_tb(
                frmrk,
                tb,
                bfmkconf_fp,
                project_dir
        )
    print(f"""Optimal configurations for framework {frmrk},
          with tb {tb} with dataset name results are: {r}""")

    # Load dataset for meanshift-based algos
    dsn = project_dir + '/datasets/' + r['dataset_name'] + '.csv'
    dsdf = pd.read_csv(dsn)
    true_labels = np.array(dsdf.pop('y'))
    dataset = np.array(dsdf)

    # Load the models or models (for autocluster)
    model_name, hp = parse_cfg(frmrk, r['optimal_cfg'])
    models = []
    print(f"Model name: {model_name}, hp: {hp}")

    if frmrk.lower() == 'autocluster':
        for i, mn in enumerate(model_name):
            models.append(get_model(mn, hp[i], dataset))
    else:
        models.append(get_model(model_name, hp, dataset))

    print(f"Models loaded are: {models}")

    for t in range(exp_run_times):
        # Add here the codecarbon thing
        with OfflineEmissionsTracker(
            country_iso_code="EST",
            project_name=frmrk,
            output_dir=pn,
            allow_multiple_runs=True
        ) as tracker:
            # Execute prediction
            for j in range(nop):  # prediction j
                if len(models) > 1: # then it shoud be autocluster
                    p = predict_and_majority_voting(models, dataset)
                else:
                    p = models[0].fit_predict(dataset)


if __name__ == "__main__":
    # Parse the commands line
    run_predictions()
