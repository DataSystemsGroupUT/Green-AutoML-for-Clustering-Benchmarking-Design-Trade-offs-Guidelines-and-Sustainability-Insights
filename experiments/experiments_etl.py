import os
import sys
import argparse

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import figure
#import plotly.express as px

#default_colors = px.colors.qualitative.G10
color_mapping = {
    'ML2DAC': 'tab:green',
    'ml2dac': 'tab:green',
    'AutoCluster': 'tab:orange',
    'Autocluster': 'tab:orange',
    'autocluster': 'tab:orange',
    'AutoML4Clust': 'tab:blue',
    'automl4clust': 'tab:blue',
    'cSmartML': 'tab:brown',
    'csmartml': 'tab:brown',
}

def parseArgs(arguments):
    """ Parse the script input arguments to get the directory in which 
    results are going to be saved.
    """

    parser = argparse.ArgumentParser(description='ETL of experiment results')

    parser.add_argument(
            '-d',
            '--wdirectory',
            help='folder where results were saves',
            default='.')

    parser.add_argument(
            '-o',
            '--outputfiles',
            help='folder where etl results are saved',
            default='.')
    args = parser.parse_args(arguments)

    return args

def find_best_framework_configuration(frdf, metrics='ari'):
    """ Getting the framework register dataframe that gets
    all the framework execution results
    """
    reslst = []
    basic_dataset = "dim2-clusters15-instances200-overlap1e-06-1e-05-aspectref3-aspectmaxmin3-radius5-imbalance1-rep1"
    for framework in frdf['framework'].unique():
        res_df = frdf[(frdf.framework == framework) &
                      (frdf.dataset == basic_dataset)]
        res_df = res_df.loc[res_df[metrics].idxmax()]
        reslst.append([framework, res_df['dataset'], res_df[metrics], res_df['optimal_cfg']])

    result_df = pd.DataFrame(
        reslst,
        columns=['framework', 'dataset', metrics, 'optimal_cfg']
    )

    return result_df


def find_best_conf_per_framework_timebudget(df, metrics='ari'):
    """ Search for best configurations of frameworks per time budget
    """

    reslst = []
    print(df.columns)
    datasets = [d for d in os.listdir("../datasets")]
    for f in df['framework'].unique():
        for tb in df['time_budget'].unique():
            for dataset in datasets:
                res_df = df[
                    (df.framework == f) &
                    (df.time_budget == tb) &
                    (df.dataset == dataset.split('.csv')[0])
                ]
                if len(res_df) > 1:
                    res_df = res_df.loc[res_df[metrics].idxmax()]
                    #if f != "Autocluster":
                    ocfg = res_df['optimal_cfg']
                    #else:
                    #    ocfg = "AutoCluster"
                    reslst.append([
                        f,
                        res_df['dataset'],
                        res_df[metrics],
                        ocfg,
                        res_df['time_budget']
                    ])
                else:
                    print(f"This dataset {dataset} was not evaluated by {f} on time budget {tb}")

    result_df = pd.DataFrame(
        reslst,
        columns=['framework', 'dataset', metrics, 'optimal_cfg', 'time_budget']
    )

    return result_df


def average_df_grouping_by_dataset(df, gb, avr_col):
    """ as there are more than one evaluations with one dataset,
    we should average the results to leave on one dataset in the DF.
    """
    ren = df.groupby(gb).mean([avr_col])
    res = ren.reset_index()
    return res


def columnname_correction(path):
    change = False
    with open(path, 'r') as f:
        fl = f.readline()
        if fl[:7] != 'dataset':
            change = True
        f.close()

    return change


def plot_3d_deviations_chart(df, img_name, x, y, hue, time_budget_lable=False, outputpath='.'):
    """ Charts with deviations only 3 variables to be depicted
    """

    plt.clf()

    # Graph
    fig_width = 6.7
    fig_height = 5.4
    plt.figure(figsize=(fig_width, fig_height), dpi=250)

    # Define format parameters
    paramsscreen = {'backend': 'ps',
                    'font.family': 'serif',
                    'axes.labelsize': 16,
                    'legend.fontsize': 13,
                    'xtick.labelsize': 16,
                    'ytick.labelsize': 16}

    plt.rcParams.update(paramsscreen)

    cs = False # Change scale and order rows as per time budget
    if hue == "framework":
        cm = color_mapping
        cs = True
    else:
        if hue == "cores":
            cs = True
        cm = sns.color_palette("mako_r", 4)

    kwargs = dict(
        color='b',
        marker='o',
        linewidth=1,
        markersize=8,
        sort=True,
        palette=cm
    )
    df['time_budget'] = df['time_budget'].astype(int)
    if cs:
        plt.yscale('log')
        df = df.sort_values(by=[hue, 'time_budget'], ascending=True)
    else:
        df['time_budget'] = df['time_budget'].astype(str)
        df['time_budget'] = df['time_budget'] + "s"

    plt.grid(True, which="both")

    line = sns.lineplot(
            x=x,
            y=y,
            hue=hue,
            data=df,
            estimator=np.mean,
            errorbar='sd',
            legend=True,
            **kwargs
    )

    #line.get_legend().set_title(None)

    #plt.subplots_adjust(right=0.75)
    #plt.legend(bbox_to_anchor=(1.37, 0), loc="lower right", borderaxespad=0)
    #plt.legend(bbox_to_anchor=(0, 1.02, 1, 0.2), loc="lower left", mode="expand", borderaxespad=0, ncol=4)
    plt.savefig(outputpath + "/" + img_name, format='png')


def offset_ai_aj(ai, aj, f):
    if f != "insclu":
        if ai == 0 and aj == 0:
            ai += 2
        elif ai == 1 and aj == 0:
            ai += 1
            aj += 1
        elif ai == 2 and aj == 0:
            aj += 2
        elif ai == 0 and aj == 1:
            ai += 1
            aj -= 1
        elif ai == 1 and aj == 1:
            ai = ai
        elif ai == 2 and aj == 1:
            ai -= 1
            aj += 1
        elif ai == 0 and aj == 2:
            aj -= 2
        elif ai == 1 and aj == 2:
            ai -= 1
            aj -= 1
        elif ai == 2 and aj == 2:
            ai -= 2
    else:
        if aj == 0 and ai == 0:
            ai += 2
        elif aj == 1 and ai == 0:
            ai += 2
        elif aj == 2 and ai == 0:
            ai += 2
        elif aj == 0 and ai == 1:
            ai += 0
            aj -= 0
        elif aj == 1 and ai == 1:
            ai = ai
        elif aj == 2 and ai == 1:
            ai -= 0
            aj += 0
        elif aj == 0 and ai == 2:
            ai -= 2
        elif aj == 1 and ai == 2:
            ai -= 2
        elif aj == 2 and ai == 2:
            ai -= 2

    return ai, aj


def plot_4d_chart(
    df=[],
    img_name="",
    x=[],
    y=[],
    hue=[],
    time_budget_lable=True,
    splots=True,
    ax=None,
    ai=0,
    aj=0,
    last_plot=False,
    fig=None,
    frmwk="",
    outputpath="./"
):
    """ ARI vs Energy Consumed vs Framework vs Time Budget
    """

    if not splots:
        plt.clf()
        # Graph
        fig_width = 6.7
        fig_height = 5.4
        plt.figure(figsize=(fig_width, fig_height), dpi=250)

        # Define format parameters
        paramsscreen = {'backend': 'ps',
                        'font.family': 'serif',
                        'axes.labelsize': 16,
                        'legend.fontsize': 14,
                        'xtick.labelsize': 16,
                        'ytick.labelsize': 16}
        plt.rcParams.update(paramsscreen)

    cs = False # Change scale and order rows as per time budget
    if hue == "framework":
        cm = color_mapping
        cs = True
    else:
        if hue == "cores":
            cs = True
        cm = sns.color_palette("mako_r", 4)

    kwargs = dict(
        linestyle='--',
        color='b',
        marker='o',
        linewidth=2,
        markersize=4,
        sort=False,
        style=hue,
        palette=cm
    )
    if cs:
        df['time_budget'] = df['time_budget'].astype(int)
        df = df.sort_values(by=[hue, 'time_budget'], ascending=True)
    if not splots:
        if cs:
            plt.yscale('log')
            #plt.ylim(0.001, 0.1)
        plt.grid(True, which="both")
        line = sns.lineplot(
                x=x,
                y=y,
                data=df,
                hue=hue,
                legend=True,
                **kwargs
        )
        #line.get_legend().set_title(None)
        #handels, labels = plt.gca().get_legend_handles_labels()
        #plt.gca().legend(handels, labels, loc='lower right')
        #plt.subplots_adjust(right=0.75)
        #plt.legend(bbox_to_anchor=(1.37, 0), loc="lower right", borderaxespad=0)
        #plt.legend(bbox_to_anchor=(0, 1.02, 1, 0.2), loc="lower left", mode="expand", borderaxespad=0, ncol=4)
    else:
        rm = False
        if ai != 0:
            rm = True
        ai, aj = offset_ai_aj(ai, aj, frmwk)
        ax[ai, aj].set_ylabel("Energy Consumption (KWh)")
        ax[ai, aj].set_xlabel("ARI")
        ax[ai, aj].set_yscale('log')
        ax[ai, aj].grid(True, which="both")
        line = sns.lineplot(
                ax=ax[ai, aj],
                x=x,
                y=y,
                data=df,
                hue=hue,
                **kwargs
        )
        # Removing tick labels if necessary
        if rm:
            line.set(ylabel=None)
        # 1 legend only at the last image
        ax[ai, aj].get_legend().remove()
        #if last_plot:
            #line.get_legend().set_title(None)
            #handels, labels = ax[ai, aj].get_legend_handles_labels()
            #fig.legend(handels, labels, loc='lower right')

    print("Saving dataframe for further analysis")
    df.to_csv(f"{outputpath}/{img_name}.csv")

    print("ADDING TIME BUDGET LABELS")
    if time_budget_lable:
        for i, row in df.iterrows():
            line.annotate(
                str(row["time_budget"]) + "s",
                (row[x], row[y])
            )
    plt.savefig(outputpath + "/" + img_name, format='png')


def calculate_metrics_mean_values(df):
    frameworks = df['framework'].unique()
    general_res = []
    for f in frameworks:
        frdf = df[df.framework == f]
        experiments = frdf['experiment'].unique()
        for e in experiments:
            general_res.append(
                    [f,
                     df[
                         (df.framework == f) &
                         (df.experiment == e)]['ari'].mean(),
                     df[
                         (df.framework == f) &
                         (df.experiment == e)]['emissions'].mean(),
                     df[
                         (df.framework == f) &
                         (df.experiment == e)]['energy_consumed'].mean(),
                     e,
                     e.split('s')[0],
                     e.split('-')[1].split('c')[0]]
            )
    cols = ['framework', 'ari', 'emissions', 'energy_consumed',
            'experiment', 'time_budget', 'cores']
    general_res_df = pd.DataFrame(data=general_res, columns=cols)
    keys = ['framework', 'experiment', 'time_budget', 'cores']
    general_res_df = general_res_df.groupby(keys, as_index=False).mean()
    onec_exp_res_df = general_res_df[general_res_df.cores == "1"]

    # Fix the Autocluster framework name
    onec_exp_res_df.loc[onec_exp_res_df['framework'] == 'Autocluster', 'framework'] = 'AutoCluster'

    #print(onec_exp_res_df)
    return onec_exp_res_df


def run_etl_process(args):
    args = parseArgs(args)
    # Getting path of directory in which results are saved 
    w_directory = args.wdirectory
    outputpath = args.outputfiles

    cols = ["dataset", "country_name", "cpu_model", "duration_cc_min",
            "emissions", "cpu_power", "ram_power", "cpu_energy", "ram_energy",
            "cpu_count", "energy_consumed", "framework", "dbs", "sil", "ari",
            "running_time_min", "experiment"]
    frameworks_results_df = pd.DataFrame(data=[], columns=cols)
    complete_fres_emi_df = pd.DataFrame(
        data=[], columns=cols.append(['experiment',
                                      'time_budget',
                                      'cores'])
    )
    dfcols = ['dataset',
              'framework',
              'dbs',
              'sil',
              'ari',
              'running_time_min',
              'optimal_cfg']
    framework_register_df = pd.DataFrame(data=[], columns=dfcols)
    loegd = os.listdir(w_directory)
    print(f"list of experiment group folders: {loegd}")
    for experiment_group in [f for f in loegd]:
        print(f"Experiment group: {experiment_group}")
        print("-------------------------------------")
        eg_path = w_directory + "/" + experiment_group
        lofd = os.listdir(eg_path)
        for framework_dir_name in [f for f in lofd]:
            print(f"Framework: {framework_dir_name}")
            print("--------------------------------")
            f_dir_path = eg_path + "/" + framework_dir_name
            loed = os.listdir(f_dir_path)
            print(f"list of experiment folders: {loed}")
            for edn in loed: #[e for e in loed]:
                print(f"Experiment: {edn}")
                print("------------------")
                edn_path = f_dir_path + "/" + edn
                for ss in os.listdir(edn_path):
                    print(f"Seed group: {ss}")
                    print("-----------------")
                    ssg_file_path = edn_path + "/" + ss
                    for dsg in os.listdir(ssg_file_path):
                        print(f"Dataset group: {dsg}")
                        print("--------------------")
                        emissions_file_path = ssg_file_path + "/" + dsg + "/emissions.csv"
                        frfp = framework_dir_name + "_experiments.csv"
                        experiment_res_file_path = ssg_file_path + "/" + dsg + "/" + frfp
                        file_exists = True
                        # Get dataframes
                        try:
                            print(f"Emissions file to be read: {emissions_file_path}")
                            framework_emissions_df = pd.read_csv(emissions_file_path)
                            print(f"Experiment results csv file: {experiment_res_file_path}")
                            change = columnname_correction(experiment_res_file_path)
                            if change:
                                framework_results_df = pd.read_csv(
                                    experiment_res_file_path,
                                    names=dfcols,
                                    header=None
                                )
                            else:
                                framework_results_df = pd.read_csv(experiment_res_file_path)
                        except Exception as e:
                            print(f"No files encountered for the current experiment: {e}")
                            file_exists = False
                            #break

                        if file_exists:
                            # Change the emission's column name to dataset
                            print("Change emission's column name to dataset")
                            framework_emissions_df.rename(
                                    columns={'project_name': 'dataset'},
                                    inplace=True
                            )

                            # Change duration column in secs to mins
                            print("Change duration column in secs to minutes")
                            framework_emissions_df['duration'] = framework_emissions_df['duration']/60

                            # Change the column name duration to duration_cc_min
                            print("Change the column name from duration to duration_cc_min")
                            framework_emissions_df.rename(
                                    columns={'duration': 'duration_cc_min'},
                                    inplace=True
                            )

                            # Getting average values for emission results
                            framework_emi_df = framework_emissions_df.copy()
                            gb = ["dataset", "country_name", "cpu_model"]
                            avr_cols = [
                                    "duration_cc_min",
                                    "emissions",
                                    "cpu_power",
                                    "ram_power",
                                    "cpu_energy",
                                    "ram_energy",
                                    "cpu_count",
                                    "energy_consumed"
                            ]
                            framework_emissions_df = framework_emissions_df[gb + avr_cols]
                            framework_emissions_df = average_df_grouping_by_dataset(
                                    framework_emissions_df,
                                    gb,
                                    avr_cols
                            )

                            # Save framework results in a dataframe register for later
                            framework_register_df = pd.concat(
                                    [framework_results_df, framework_register_df],
                                    ignore_index=True
                            )

                            # Getting average value for the framework
                            framework_res_df = framework_results_df.copy()
                            framework_results_df.pop("optimal_cfg")
                            gb = ['dataset', 'framework']
                            avr_cols = ["dbs", "sil", "ari", "running_time_min"]

                            #framework_results_df["dbs", "sil", "ari", "running_time_min"] = pd.to_numeric(framework_results_df["dbs", "sil", "ari", "running_time_min"])

                            framework_results_df = framework_results_df.astype({'dataset': 'object', 'framework': 'object', 'dbs': 'float', 'sil': 'float', 'ari': 'float', 'running_time_min': 'float'})



                            print(framework_results_df.dtypes)
                            framework_results_df = average_df_grouping_by_dataset(
                                    framework_results_df,
                                    gb,
                                    avr_cols
                            )

                            # Merging both dataframes results and carbon emissions
                            res_df = pd.merge(
                                    framework_emissions_df,
                                    framework_results_df,
                                    on=['dataset']
                            )

                            # Mergin two other dfs for another use case
                            fres_emi_df = pd.merge(
                                framework_res_df,
                                framework_emi_df,
                                on=['dataset']
                            )

                            # Adding experiment type (time budget and number of cores) to DF
                            tb = edn.split("s")[0]
                            cores = edn.split("-")[1].split("c")[0]
                            res_df["experiment"] = edn
                            res_df["time_budget"] = int(tb)
                            res_df["cores"] = cores
                            fres_emi_df["experiment"] = edn
                            fres_emi_df["time_budget"] = int(tb)
                            fres_emi_df["cores"] = cores

                            # Appending to general framework
                            frameworks_results_df = pd.concat(
                                    [res_df, frameworks_results_df],
                                    ignore_index=True
                            )
                            complete_fres_emi_df = pd.concat(
                                    [fres_emi_df, complete_fres_emi_df],
                                    ignore_index=True

                            )

    print("Dataframe with all framework results")
    print(frameworks_results_df)

    # Saving framework results df for later use
    #  but fix the autocluster type, should be AutoCluster instead
    frameworks_results_df.loc[frameworks_results_df['framework'] == 'Autocluster', 'framework'] = 'AutoCluster'
    frameworks_results_df.to_csv(outputpath + "/framework_results_df.csv")

    print("Making up proper graphs")
    print("-----------------------")
    frameworks = frameworks_results_df['framework'].unique()
    general_res = []
    for f in frameworks:
        frdf = frameworks_results_df[frameworks_results_df.framework == f]
        experiments = frdf['experiment'].unique()
        for e in experiments:
            general_res.append(
                    [f,
                     frameworks_results_df[
                         (frameworks_results_df.framework == f) & \
                         (frameworks_results_df.experiment == e)]['ari'].mean(),
                     frameworks_results_df[
                         (frameworks_results_df.framework == f) & \
                         (frameworks_results_df.experiment == e)]['emissions'].mean(),
                     frameworks_results_df[
                         (frameworks_results_df.framework == f) & \
                         (frameworks_results_df.experiment == e)]['energy_consumed'].mean(),
                     e,
                     e.split('s')[0],
                     e.split('-')[1].split('c')[0]]
            )
    cols = ['framework', 'ari', 'emissions', 'energy_consumed',
            'experiment', 'time_budget', 'cores']
    general_res_df = pd.DataFrame(data=general_res, columns=cols)
    print("Before getting average on experiments")
    print(general_res_df)

    # Getting mean for each experiment group
    #general_res_df["ari", "emissions", "energy_consumed"] = pd.to_numeric(general_res_df["ari", "emissions", "energy_consumed"])
    general_res_df= general_res_df.astype({'framework': 'object', 'ari': 'float', 'emissions': 'float', 'energy_consumed': 'float', 'experiment': 'object', 'time_budget': 'int', 'cores': 'int'})

    print(general_res_df)
    keys = ['framework', 'experiment', 'time_budget', 'cores']
    general_res_df = general_res_df.groupby(keys, as_index=False).mean()

    print("Printing the final fkn results")
    print(general_res_df)

    # Making charts up
    #    1core experiments
    general_res_df.loc[general_res_df['framework'] == 'Autocluster', 'framework'] = 'AutoCluster'
    #general_res_df.loc[general_res_df['framework'] == 'Autocluster', 'framework'] = 'autocluster'
    onec_exp_res_df = general_res_df[general_res_df.cores == "1"]

    plot_4d_chart(
        onec_exp_res_df,
        "acc-vs-emi.png",
        "ari",
        "energy_consumed",
        "framework",
        False,
        False,
        outputpath=outputpath
    )

    #   multi-core experiments
    #plt.clf()
    multic_exp_res_df = general_res_df[general_res_df.framework == "cSmartML"]
    print("Multi-core experiment result dataframe")
    print(multic_exp_res_df)
    #line = sns.lineplot(
    #        x="ari",
    #        y="energy_consumed",
    #        data=multic_exp_res_df,
    #        hue="cores",
    #        **kwargs
    #)
    #for i, row in multic_exp_res_df.iterrows():
    #    line.annotate(str(row["time_budget"]) + "s", (row["ari"], row["energy_consumed"]))
    #plt.savefig("acc-vs-ec-mc-exp.png", format='png')
    plot_4d_chart(
        multic_exp_res_df,
        "acc-vs-ec-mc-exp.png",
        "ari",
        "energy_consumed",
        "cores",
        True,
        False,
        outputpath=outputpath
    )

    #   charts with uncertainties: experiment vs energy
    #plt.clf()
    no_dataset_fr_df = frameworks_results_df[frameworks_results_df.cores == "1"].copy()
    no_dataset_fr_df.pop('dataset')
    plot_4d_chart(
        no_dataset_fr_df,
        "ari-vs-ec-sc-exp-sd-exp-vs-energy-1.png",
        "experiment",
        "energy_consumed",
        "framework",
        False,
        False,
        outputpath=outputpath
    )
    #line = sns.lineplot(
    #        x="experiment",
    #        y="energy_consumed",
    #        hue="framework",
    #        data=no_dataset_fr_df,
    #        marker='o',
    #        estimator=np.mean,
    #        errorbar='sd'
    #) 
    #line.get_legend().set_title(None)
    #for i, row in multic_exp_res_df.iterrows():
    #    line.annotate(str(row["time_budget"]) + "s", (row["ari"], row["energy_consumed"]))
    #plt.savefig("ari-vs-ec-sc-exp-sd-exp-vs-energy-1.png", format='png')

    #   charts with uncertainties: experiment vs ari
    #plt.clf()
    no_dataset_fr_df = frameworks_results_df[frameworks_results_df.cores == "1"].copy()
    no_dataset_fr_df.pop('dataset')
    plot_4d_chart(
        no_dataset_fr_df,
        "ari-vs-ec-sc-exp-sd-exp-vs-ari-1.png",
        "experiment",
        "ari",
        "framework",
        False,
        False,
        outputpath=outputpath
    )
    #line = sns.lineplot(
    #        x="experiment",
    #        y="ari",
    #        hue="framework",
    #        data=no_dataset_fr_df,
    #        marker='o',
    #        estimator=np.mean,
    #        errorbar='sd'
    #)
    #for i, row in multic_exp_res_df.iterrows():
    #    line.annotate(str(row["time_budget"]) + "s", (row["ari"], row["energy_consumed"]))
    #plt.savefig("ari-vs-ec-sc-exp-sd-exp-vs-ari-1.png", format='png')



    #   charts with uncertainties: core vs ari
    #plt.clf()
    no_dataset_fr_df = frameworks_results_df[frameworks_results_df.framework == "cSmartML"].copy()
    no_dataset_fr_df.pop('dataset')
    no_dataset_fr_df['cores'] = pd.to_numeric(no_dataset_fr_df['cores'])
    print(no_dataset_fr_df)
    plot_3d_deviations_chart(
        no_dataset_fr_df,
        "ari-vs-ec-sc-exp-sd-core-vs-ari-1.png",
        "cores",
        "ari",
        "time_budget",
        outputpath=outputpath
    )
    #line = sns.lineplot(
    #        x="cores",
    #        y="ari",
    #        hue="time_budget",
    #        data=no_dataset_fr_df,
    #        marker='o',
    #        estimator=np.mean,
    #        errorbar='sd'
    #)
    #for i, row in multic_exp_res_df.iterrows():
    #    line.annotate(str(row["time_budget"]) + "s", (row["ari"], row["energy_consumed"]))
    #plt.savefig("ari-vs-ec-sc-exp-sd-core-vs-ari-1.png", format='png')

    #   charts with uncertainties: core vs energy consumption
    #nodsfr_df = no_dataset_fr_df.copy()
    #nodsfr_df = nodsfr_df['experiment'].str.split('s').str[0]
    #plt.clf()
    no_dataset_fr_df = frameworks_results_df[frameworks_results_df.framework == "cSmartML"].copy()
    no_dataset_fr_df.pop('dataset')
    no_dataset_fr_df['cores'] = pd.to_numeric(no_dataset_fr_df['cores'])
    print(no_dataset_fr_df)
    plot_4d_chart(
        no_dataset_fr_df,
        "ari-vs-ec-sc-exp-sd-core-vs-ec-1c.png",
        "time_budget",
        "energy_consumed",
        "cores",
        False,
        False,
        outputpath=outputpath
    )
    #line = sns.lineplot(
    #        x="time_budget",
    #        y="energy_consumed",
    #        hue="cores",
    #        data=no_dataset_fr_df,
    #        marker='o',
    #        estimator=np.mean,
    #        errorbar='sd'
    #)
    #for i, row in multic_exp_res_df.iterrows():
    #    line.annotate(str(row["time_budget"]) + "s", (row["ari"], row["energy_consumed"]))
    #plt.savefig("ari-vs-ec-sc-exp-sd-core-vs-ec-1c.png", format='png')

    #   charts with uncertainties: core vs ari
    #plt.clf()
    no_dataset_fr_df = frameworks_results_df[
        frameworks_results_df.framework == "cSmartML"
    ].copy()
    no_dataset_fr_df.pop('dataset')
    no_dataset_fr_df['cores'] = pd.to_numeric(no_dataset_fr_df['cores'])
    print(no_dataset_fr_df)
    plot_3d_deviations_chart(
        no_dataset_fr_df,
        "ari-vs-ec-sc-exp-sd-core-vs-energy-1.png",
        "cores",
        "energy_consumed",
        "time_budget",
        outputpath=outputpath
    )
    #line = sns.lineplot(
    #        x="cores",
    #        y="energy_consumed",
    #        hue="time_budget",
    #        data=no_dataset_fr_df,
    #        marker='o',
    #        estimator=np.mean,
    #        errorbar='sd'
    #)
    #for i, row in multic_exp_res_df.iterrows():
    #    line.annotate(str(row["time_budget"]) + "s", (row["ari"], row["energy_consumed"]))
    #plt.savefig("ari-vs-ec-sc-exp-sd-core-vs-energy-1.png", format='png')

    #   charts considering dimensions (features) and samples (instances)
    #      Let's first consider dim vs sam
    #         parse dimensions
    frameworks_results_df['dimensions'] = frameworks_results_df['dataset'].str.split(
        'dim'
    ).str[1].str.split('-clusters').str[0].astype(int)
    frameworks_results_df['clusters'] = frameworks_results_df['dataset'].str.split(
        '-clusters'
    ).str[1].str.split('-instances').str[0].astype(int)
    frameworks_results_df['instances'] = frameworks_results_df['dataset'].str.split(
        '-instances'
    ).str[1].str.split('-overlap').str[0].astype(int)
    #         sort out according to dimensions and instances
    range_dim_1 = [2, 35]
    range_dim_2 = [36, 69]
    range_dim_3 = [70, 100]
    dim_ranges = [range_dim_1, range_dim_2, range_dim_3]
    range_ins_1 = [150, 1767]
    range_ins_2 = [1768, 3335]
    range_ins_3 = [3336, 5000]
    ins_ranges = [range_ins_1, range_ins_2, range_ins_3]
    lp = False
    img_name = "ari-vs-ec-fdim-fins.png"
    # Clean up the image before creating a big plot wth subplots
    plt.clf()
    paramsscreen = {'backend': 'ps',
                    'font.family': 'serif',
                    'axes.labelsize': 29,
                    'legend.fontsize': 25,
                    'xtick.labelsize': 27,
                    'ytick.labelsize': 27}

    plt.rcParams.update(paramsscreen)
    fig, ax = plt.subplots(3, 3, figsize=(25, 25), dpi=250, sharey=False)
    for d in range(len(dim_ranges)):
        for n in range(len(ins_ranges)):
            df = frameworks_results_df[
                (frameworks_results_df['dimensions'] > dim_ranges[d][0]) &
                (frameworks_results_df['dimensions'] <= dim_ranges[d][1]) &
                (frameworks_results_df['instances'] > ins_ranges[n][0]) &
                (frameworks_results_df['instances'] <= ins_ranges[n][1])
            ]
            onec_exp_res_df = calculate_metrics_mean_values(df)
            if d == 2 and n == 2:
                lp = True
            plot_4d_chart(
                onec_exp_res_df,
                img_name,
                "ari",
                "energy_consumed",
                "framework",
                True,
                splots=True,
                ax=ax,
                ai=d,
                aj=n,
                last_plot=lp,
                fig=fig,
                frmwk="dimins",
                outputpath=outputpath
            )
    """
    #      Let's consider second sam vs clusters
    range_clu_1 = [2, 9]
    range_clu_2 = [10, 15]
    range_clu_3 = [16, 21]
    clu_ranges = [range_clu_1, range_clu_2, range_clu_3]
    range_ins_1 = [150, 1767]
    range_ins_2 = [1768, 3335]
    range_ins_3 = [3336, 5000]
    ins_ranges = [range_ins_1, range_ins_2, range_ins_3]
    img_name = "ari-vs-ec-fins-fclu.png"
    # Clean up the image before creating a big plot wth subplots
    plt.clf()
    paramsscreen = {'backend': 'ps',
                    'font.family': 'serif',
                    'axes.labelsize': 18,
                    'legend.fontsize': 15,
                    'xtick.labelsize': 18,
                    'ytick.labelsize': 18}

    plt.rcParams.update(paramsscreen)
    #fig, ax = plt.subplots(3, 3, figsize=(25, 25), dpi=250, sharey=False)
    lp = False
    for c in range(len(ins_ranges)):
        for n in range(len(clu_ranges)):
            df = frameworks_results_df[
                (frameworks_results_df['clusters'] > clu_ranges[c][0]) &
                (frameworks_results_df['clusters'] <= clu_ranges[c][1]) &
                (frameworks_results_df['instances'] > ins_ranges[n][0]) &
                (frameworks_results_df['instances'] <= ins_ranges[n][1])
            ]
            onec_exp_res_df = calculate_metrics_mean_values(df)
            if c == 2 and n == 2:
                lp = True
            plot_4d_chart(
                onec_exp_res_df,
                img_name,
                "ari",
                "energy_consumed",
                "framework",
                True,
                splots=True,
                ax=ax,
                ai=c,
                aj=n,
                last_plot=lp,
                fig=fig,
                frmwk="insclu",
                outputpath=outputpath
            )

    #       considering features vs clusters
    range_dim_1 = [2, 35]
    range_dim_2 = [36, 69]
    range_dim_3 = [70, 100]
    dim_ranges = [range_dim_1, range_dim_2, range_dim_3]
    range_clu_1 = [2, 9]
    range_clu_2 = [10, 15]
    range_clu_3 = [16, 21]
    clu_ranges = [range_clu_1, range_clu_2, range_clu_3]
    img_name = "ari-vs-ec-fdim-fclu.png"
    plt.clf()
    paramsscreen = {'backend': 'ps',
                    'font.family': 'serif',
                    'axes.labelsize': 18,
                    'legend.fontsize': 15,
                    'xtick.labelsize': 18,
                    'ytick.labelsize': 18}

    plt.rcParams.update(paramsscreen)
    fig, ax = plt.subplots(3, 3, figsize=(25, 25), dpi=250, sharey=False)
    lp = False
    for d in range(len(dim_ranges)):
        for c in range(len(clu_ranges)):
            df = frameworks_results_df[
                (frameworks_results_df['clusters'] > clu_ranges[c][0]) &
                (frameworks_results_df['clusters'] <= clu_ranges[c][1]) &
                (frameworks_results_df['dimensions'] > dim_ranges[d][0]) &
                (frameworks_results_df['dimensions'] <= dim_ranges[d][1])
            ]
            onec_exp_res_df = calculate_metrics_mean_values(df)
            try:
                # clean up the image before creating a big plot wth subplots
                if d == 2 and c == 2:
                    lp = True
                plot_4d_chart(
                    onec_exp_res_df,
                    img_name,
                    "ari",
                    "energy_consumed",
                    "framework",
                    True,
                    splots=True,
                    ax=ax,
                    ai=d,
                    aj=c,
                    last_plot=lp,
                    fig=fig,
                    frmwk="dimclu",
                    outputpath=outputpath
                )
            except Exception as e:
                print(f"Issues when creating the cluster vs dimensions chart: {e}")
    """

    # Searching for the best configuration on each framework
    #best_framework_configs = find_best_framework_configuration(framework_register_df)
    #print("######### Best framework configurations #########")
    #print(best_framework_configs.to_string())
    #best_framework_configs.to_csv(outputpath + "/best_framework_configs.csv")

    # Searching for the best configuration of framework per time budget
    complete_fres_emi_df.loc[complete_fres_emi_df['framework'] == 'Autocluster', 'framework'] = 'AutoCluster'
    best_cfg_per_tb = find_best_conf_per_framework_timebudget(complete_fres_emi_df)
    print("######### Best framework configurations per time budget#########")
    print(best_cfg_per_tb.to_string())
    best_cfg_per_tb.to_csv(outputpath + "/best_framework_configs_per_tb.csv")

    # Saving general_res_df for another script calculation
    general_res_df.to_csv(outputpath + "/general_res_df.csv")


if __name__ == "__main__":
    # Parse the commands line
    cli_args = sys.argv[1:]
    run_etl_process(cli_args)
