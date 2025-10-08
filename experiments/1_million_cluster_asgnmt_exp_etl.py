import os
import sys
import argparse

import pandas as pd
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

    parser = argparse.ArgumentParser(description='1 million inference' +
                                     'ETL jobs')

    parser.add_argument(
            '-f',
            '--folder',
            help='folder where experiment directories are saved',
            default='./million_pred_res')

    parser.add_argument(
            '-o',
            '--outputpath',
            help='folder where etl results are saved',
            default='.')

    args = parser.parse_args(arguments)

    return args


def create_charts(df, img_name, outputpath):
    """ Displaying results in charts, generates an image and save it
    """

    print(f"Chart of prediction vs energy vs framework, image: {img_name}")

    plt.clf()
    # Graph
    fig_width = 6.7
    fig_height = 5.4
    plt.figure(figsize=(fig_width, fig_height), dpi=1000)

    # Define format parameters
    paramsscreen = {'backend': 'ps',
                    'font.family': 'serif',
                    'axes.labelsize': 12,
                    'legend.fontsize': 14,
                    'xtick.labelsize': 12,
                    'ytick.labelsize': 12}
    plt.rcParams.update(paramsscreen)

    kwargs = dict(
        color='b',
        marker='o',
        linewidth=1,
        markersize=8,
        sort=True,
        palette=color_mapping,
        style='project_name'
    )

    plt.xscale('log')
    plt.yscale('log')
    line = sns.lineplot(
        x='exp_group',
        y='energy_consumed',
        data=df,
        hue='project_name',
        **kwargs
    )
    line.get_legend().set_title(None)
    #plt.legend(bbox_to_anchor=(0, 1.02, 1, 0.2), loc="lower left", mode="expand", borderaxespad=0, ncol=4)
    plt.savefig(outputpath + "/" + img_name, format='png')


def get_all_exp_results(aexpfn):
    cols = ['project_name', 'emissions', 'energy_consumed',
            'cpu_energy', 'ram_energy', 'exp_group', 'time_budget']
    exp_res_df = pd.DataFrame(data=[], columns=cols)

    # All experiment folder names
    all_experiment_folder_names = [ef for ef in os.listdir(aexpfn)]
    print(f"List of folder experiment names: {all_experiment_folder_names}")
    for expfn in all_experiment_folder_names:
        expfp = aexpfn + "/" + expfn
        list_of_frameworks = [f for f in os.listdir(expfp)]
        print(f"List of frameworks: {list_of_frameworks}")
        for f in list_of_frameworks:
            egfp = expfp + "/" + f
            for eg in os.scandir(egfp):
                if eg.is_dir():
                    print(f"Experiment group: {eg.name}")
                    print("-------------------------------------")
                    eg_fn = egfp + '/' + eg.name
                    for e in os.scandir(eg_fn):
                        if e.is_dir() and e.name[0] == 'n':
                            print(f"Experiment: {e.name}")
                            print("------------------")
                            efn = eg_fn + '/' + e.name
                            emi_file = [emi for emi in os.listdir(efn)]
                            if len(emi_file) > 0:
                                for emi in emi_file:
                                    ef = efn + '/' + emi
                                    print(f"Emission file found: {ef}")
                                    ce_df = pd.read_csv(ef)
                                    # build a complete dataframe considering all nop
                                    ce_df['exp_group'] = e.name
                                    ce_df['time_budget'] = eg.name.split('s')[0]
                                    ce_df = ce_df[cols]

                                exp_res_df = pd.concat(
                                    [ce_df, exp_res_df],
                                    ignore_index=True
                                )
                            else:
                                print(f"No files in {efn}")

    return exp_res_df


def run_etl(args):
    args = parseArgs(args)
    aexpfn = args.folder
    outputpath = args.outputpath

    # Search for folders and load csv of n-predction experiment results
    all_exp_df = get_all_exp_results(aexpfn)

    # The average number of instances per dataset calculated
    # in the notebook cluster_assignment_etl.ipynb
    dataset_instances_avrg = 1747.52

    # Change exp_group column format to be int
    all_exp_df['exp_group'] = all_exp_df['exp_group'].replace(
        {'nop_': ''}, regex=True
    ).astype(int)

    # Save dataframe as csv for later use
    all_exp_df.to_csv(outputpath + "/1_million_exp_res_df.csv")

    # Create charts with all_exp_df whitout using time_budget as deviation
    all_exp_df = all_exp_df.groupby(
        ['exp_group',
         'project_name'])['energy_consumed'].mean().reset_index()

    # Calculate EC values per instance
    per_ins_all_exp_df = all_exp_df.copy()
    per_ins_all_exp_df['energy_consumed'] = per_ins_all_exp_df['energy_consumed']/dataset_instances_avrg
    create_charts(per_ins_all_exp_df, "pred-vs-energy-vs-framework-mean.png", outputpath)


if __name__ == "__main__":
    # Parse the commands line
    cli_args = sys.argv[1:]
    run_etl(cli_args)
