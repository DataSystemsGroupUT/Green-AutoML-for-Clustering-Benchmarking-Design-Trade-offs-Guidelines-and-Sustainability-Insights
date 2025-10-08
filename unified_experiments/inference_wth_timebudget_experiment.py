import os
import sys
import ast
import argparse
import time

import pandas as pd
import numpy as np
from sklearn import metrics
from sklearn_extra.cluster import KMedoids
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans, Birch, DBSCAN, \
                            OPTICS, MiniBatchKMeans, \
                            AgglomerativeClustering, \
                            MeanShift, AffinityPropagation, \
                            SpectralClustering, ward_tree

import matplotlib.pyplot as plt
import seaborn as sns
from codecarbon import OfflineEmissionsTracker


sys.path.insert(0, "../autocluster")
sys.path.insert(0, "../autocluster/autocluster")
from autocluster import AutoCluster

def parseArgs(arguments):
    """ Parse the script input arguments to get the directory in which 
    results are going to be saved.
    """

    parser = argparse.ArgumentParser(description='Multiple inferences to ' +
                                     'get ARI and energy consumption per ' +
                                     'framework and time budget')

    parser.add_argument(
            '-f',
            '--filename',
            help='csv file name of the best framework configurations',
            default='./')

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

    args = parser.parse_args(arguments)

    return args


def get_model(model_name, hp):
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
    elif model_name == 'MeanShift':
        model = MeanShift(**hp)
    elif model_name == 'AffinityPropagation':
        model = AffinityPropagation(**hp)
    elif model_name == 'KMedoids':
        model = KMedoids(**hp)
    elif model_name == 'SpectralClustering':
        model = SpectralClustering(**hp)
    else:
        print(f"Model {model_name} is not registered to run inferences")

    return model


def parse_cfg(framework, cfg):
    """ get model name and HPs from cfg string
    """

    mn = ""
    hp = {}
    if framework == "AutoML4Clust":
        ocfg = ast.literal_eval(cfg)
        mn = ocfg['algorithm']
        cfgkeys = [k for k in ocfg if k != 'algorithm']
        #print(cfgkeys)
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
    elif framework == "ML2DAC":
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
    elif framework == "Autocluster":
        ocfg = ast.literal_eval(cfg)
        mn = ocfg['clustering_choice']
        cfgkeys = [k for k in ocfg if (k != 'clustering_choice' and (mn in k))]
        #print(cfgkeys)
        for k in cfgkeys:
            hpn = k.split('___')[0]
            print("$"*100)
            print(f"hpn: {hpn}")
            print(f"ocfg[k]: {ocfg[k]}")
            hp[hpn] = ocfg[k]
            #if "." in str(ocfg[k]):
            #    hp[hpn] = float(ocfg[k])
            #else:
            #    hp[hpn] = int(ocfg[k])
    elif framework == "cSmartML":
        ocfg = cfg
        mn = ocfg.split('(')[0][1:]
        #[OPTICS(min_samples=0.05922503084943002, xi=0.22420394217801545)]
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
        print(f"Something weird happend with framework choice: {frmrk}")

    return mn, hp


def plot_4d_chart(df, img_name, x, y, hue):
    """ ARI vs Energy Consumed vs Framework vs Time Budget
    """

    plt.clf()

    # Graph 
    golden_mean = (np.sqrt(5)-1.0)/2.0         # Aesthetic ratio
    fig_width = 4                           # width in inches
    fig_height = fig_width * golden_mean      # height in inches (4.5 for two vertical figures?)
    fig_size = [fig_width, fig_height]


    # Define format parameters
    paramsscreen = {'backend': 'ps',
                    'font.family': 'serif',
                    'axes.labelsize': 12,
                    'legend.fontsize': 8,
                    'xtick.labelsize': 12,
                    'ytick.labelsize': 12,
                    'figure.figsize': np.array(fig_size)}
    plt.rcParams.update(paramsscreen)


    kwargs = dict(
        linestyle='--',
        color='b',
        marker='o',
        linewidth=1,
        markersize=8,
        sort=False,
        style=hue
    )
    plt.grid(True, which="both")
    plt.yscale('log')
    df['time_budget'] = df['time_budget'].astype(int)
    df = df.sort_values(by=[hue, 'time_budget'], ascending=True)
    #print(df.dtypes)
    #print(df)
    line = sns.lineplot(
            x=x,
            y=y,
            data=df,
            hue=hue,
            **kwargs
    )
    for i, row in df.iterrows():
        line.annotate(
            str(row["time_budget"]) + "s",
            (row[x], row[y])
        )
    plt.savefig(img_name, format='png')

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

        #return res, predictions, elapsed_time
        return predictions

def run_predictions(args):
    # Getting input arguments
    args = parseArgs(args)
    csvfp = args.filename
    logpath = str(args.logpath)
    project_dir = str(args.project_dir)

    bfdf = pd.read_csv(str(csvfp))

    # Load the models with configs in bfdf
    models = []
    framework_names = []
    #for f in bfdf.unique():
    # Initial value for all rows
    bfdf['inference_ari'] = 0.0
    bfdf['energy_consumed'] = 0.0
    # Building up the model, getting predictions and update bfdf adding results
    num_of_rows = len(bfdf)
    for i, r in bfdf.iterrows():
        if i < num_of_rows:
            framework = r['framework']

            if framework != "Autocluster":
                model_name, hp = parse_cfg(framework, r['optimal_cfg'])
                model = get_model(model_name, hp)
            # Load dataset
            dsn = project_dir + '/datasets/' + r['dataset'] + '.csv'
            dsdf = pd.read_csv(dsn)
            true_labels = np.array(dsdf.pop('y'))
            dataset = np.array(dsdf)

            if dataset is None or true_labels is None:
                print(f"dataset name: {r['dataset']}")
            # Get prediction and measuring C02 emissions
            #pn = logpath + f'/nop_{str(nop)}'

            print(f" Dataset to be evaluated: {dsn} by framework: {framework}, row: {i}")
            try:
                tracker = OfflineEmissionsTracker(
                    country_iso_code="EST",
                    project_name="1-inference-experiment",
                    log_level="critical",
                    allow_multiple_runs=True
                )
                tracker.start_task("run prediction")
                try:
                    if framework == "AutoCluster" or framework == "Autocluster":
                        print("AUTOCLUSTER")
                        p = execute_autocluster(dataset, r['dataset'], r['time_budget'], './', '../')
                    else:
                        p = model.fit_predict(dataset)
                    pred_emi = tracker.stop_task()
                    print(f"pred_emi: {pred_emi.energy_consumed}")
                    bfdf.loc[i, 'inference_ari'] = metrics.adjusted_rand_score(true_labels, p)
                    bfdf.loc[i, 'energy_consumed'] = pred_emi.energy_consumed
                    if framework != "AutoCluster" and framework != "Autocluster":
                        bfdf.loc[i, 'model'] = model
                    else:
                        bfdf.loc[i, 'model'] = "AutoCluster"
                except Exception as e:
                    print(f"THERE WAS AN ISSUE WHEN INFERENCING: {e}")
            finally:
                _ = tracker.stop()
            # save dataframe
            bfdf.to_csv("bfdf_iwtbe_res.csv")
            # Delete unnecesary emissions files
            delete_log_cmd = "rm " + project_dir + "/unified_experiments/emissions*.csv"
            os.system(delete_log_cmd)
            delete_log_cmd = "rm -rf " + project_dir + "/unified_experiments/run_1234.*"
            os.system(delete_log_cmd)
        else:
            break

    #print(bfdf.to_string())
    # Generate image
    plot_4d_chart(
        bfdf,
        "inference_wth_tb_exp_img.png",
        'inference_ari',
        'energy_consumed',
        'framework'
    )

if __name__ == "__main__":
    # Parse the commands line
    cli_args = sys.argv[1:]
    run_predictions(cli_args)
