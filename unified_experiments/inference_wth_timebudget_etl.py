import os
import sys
import argparse

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


color_mapping = {
    'ML2DAC': 'tab:green',
    'AutoCluster': 'tab:orange',
    'AutoML4Clust': 'tab:blue',
    'cSmartML': 'tab:brown',
}

def parseArgs(arguments):
    """ Parse the script input arguments to get the directory in which
    results are going to be saved.
    """

    parser = argparse.ArgumentParser(description='Inference with time budget' +
                                     'ETL jobs')

    parser.add_argument(
            '-f',
            '--folder',
            help='folder where experiment directories are saved',
            default='./trillion_pred_res')

    parser.add_argument(
            '-o',
            '--outputpath',
            help='folder where etl results are saved',
            default='.')

    args = parser.parse_args(arguments)

    return args


def plot_4d_chart(df, img_name, x, y, hue, time_budget_label=False, outputpath='.'):
    """ ARI vs Energy Consumed vs Framework vs Time Budget
    """

    plt.clf()

    # Graph
    fig_width = 6.7
    fig_height = 5.4
    plt.figure(figsize=(fig_width, fig_height), dpi=1000)

    # Define format parameters
    paramsscreen = {'backend': 'ps',
                    'font.family': 'serif',
                    'axes.labelsize': 16,
                    'legend.fontsize': 13,
                    'xtick.labelsize': 14,
                    'ytick.labelsize': 14}

    plt.rcParams.update(paramsscreen)

    kwargs = dict(
        color='b',
        marker='o',
        linewidth=1,
        markersize=8,
        sort=False,
        palette=color_mapping,
        style=hue
    )
    plt.grid(True, which="both")
    plt.yscale('log')
    #plt.ylim([10**-5, 10**-4])
    df['time_budget'] = df['time_budget'].astype(int)
    df = df.sort_values(by=[hue, 'time_budget'], ascending=True)
    print(df.dtypes)
    print(df)
    line = sns.lineplot(
            x=x,
            y=y,
            data=df,
            hue=hue,
            legend=False,
            **kwargs
    )
    if time_budget_label:
        for i, row in df.iterrows():
            line.annotate(
                str(row["time_budget"]) + "s",
                (row[x], row[y])
            )
    #line.get_legend().set_title(None)
    currval = plt.gca().get_yticks()
    plt.gca().set_yticklabels(['{:}'.format(x) for x in currval])
    #plt.ticklabel_format(axis='y', style='plain')
    plt.savefig(outputpath + "/" + img_name, format='png')


def plot_3d_chart(df, img_name, x, y, hue, outputpath):
    """ Time budget vs inference ari vs framework
    """

    plt.clf()

    # Graph
    fig_width = 6.7
    fig_height = 5.4
    plt.figure(figsize=(fig_width, fig_height), dpi=1000)

    # Define format parameters
    paramsscreen = {'backend': 'ps',
                    'font.family': 'serif',
                    'axes.labelsize': 16,
                    'legend.fontsize': 13,
                    'xtick.labelsize': 16,
                    'ytick.labelsize': 16}
    plt.rcParams.update(paramsscreen)

    kwargs = dict(
        color='b',
        marker='o',
        linewidth=1,
        markersize=8,
        sort=False,
        palette=color_mapping,
        style=hue
    )
    plt.grid(True, which="both")
    df['time_budget'] = df['time_budget'].astype(int)
    df = df.sort_values(by=[hue, 'time_budget'], ascending=True)
    line = sns.lineplot(
            x=x,
            y=y,
            data=df,
            hue=hue,
            estimator=np.mean,
            errorbar='sd',
            legend=False,
            **kwargs
    )

    #line.get_legend().set_title(None)
    plt.savefig(outputpath + "/" + img_name, format='png')


def calculate_metrics_mean_values(df):
    frameworks = df['framework'].unique()
    general_res = []
    for f in frameworks:
        frdf = df[df.framework == f]
        experiments = frdf['time_budget'].unique()
        for e in experiments:
            general_res.append(
                    [f,
                     df[
                         (df.framework == f) &
                         (df.time_budget == e)]['inference_ari'].mean(),
                     df[
                         (df.framework == f) &
                         (df.time_budget == e)]['energy_consumed'].mean(),
                     e]
            )
    cols = ['framework', 'inference_ari', 'energy_consumed',
            'time_budget']
    general_res_df = pd.DataFrame(data=general_res, columns=cols)

    return general_res_df



def run_etl(args):
    args = parseArgs(args)
    expfn = args.folder
    outputpath = args.outputpath

    # Gather info of experiment results which is in an specific folder
    # it should be the -f argument
    #all_exp_results_df = get_all_exp_results(expfn)
    #print(all_exp_results_df)

    # Load experiment data
    bfdf = pd.read_csv(expfn)

    # Remove DBSCAN inference results
    bfdf = bfdf[~bfdf.optimal_cfg.str.contains("DBSCAN")]
    bfdf = bfdf[~bfdf.optimal_cfg.str.contains("dbscan")]

    # Calculate mean
    print(bfdf.columns)
    nbfdf = calculate_metrics_mean_values(bfdf)
    #Change scale to improve carht visualization
    #nbfdf["energy_consumed"] = nbfdf["energy_consumed"] * 1000000

    print(nbfdf)

    # Create charts
    plot_4d_chart(nbfdf, "1inference_res_4d_img.png", "inference_ari", "energy_consumed", "framework", True, outputpath)
    plot_3d_chart(bfdf, "iari-y_1inference_res_3d_img.png", "time_budget", "inference_ari", "framework", outputpath)
    plot_3d_chart(bfdf, "ec-y_1inference_res_3d_img.png", "time_budget", "energy_consumed", "framework", outputpath)

if __name__ == "__main__":
    # Parse the commands line
    cli_args = sys.argv[1:]
    run_etl(cli_args)
