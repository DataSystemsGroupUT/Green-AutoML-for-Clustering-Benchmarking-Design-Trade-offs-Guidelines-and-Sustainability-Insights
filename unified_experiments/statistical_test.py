import sys
import numpy as np
import argparse
import pandas as pd
import matplotlib.pyplot as plt
from autorank import autorank, plot_stats

np.random.seed(321)


def parseArgs(arguments):
    """ Parse the script input arguments to get the csv file
        with info about execution of AutoML frameworks
    """

    parser = argparse.ArgumentParser(
        description='''Run statistical test. It should be imported
                       CSV file with AutoML framework execution results'''
    )

    parser.add_argument(
            '-c1',
            '--csvfile1',
            help='''Framework results DF CSV file path
                    framework_results_df.csv, got after
                    running script experiments_etl.py''',
            default='./framework_results_df.csv')

    parser.add_argument(
            '-c2',
            '--csvfile2',
            help='''Predictions with timebudget results DF
                 CSV file path bfdf_iwtbe_res.csv, got it
                 when running script inference_wth_timebudget_experiment.py''',
            default='./bfdf_iwtbe_res.csv')

    parser.add_argument(
            '-o',
            '--outputpath',
            help='Results of statistical test to saved in this directory',
            default='./')

    args = parser.parse_args(arguments)

    return args


def get_table_for_statistical_test(df, c):
    """ transform df for performing statistical test
    """
    df = df.groupby(['dataset', 'framework'])[c].mean().reset_index()
    df = df.pivot(index='dataset', columns='framework', values=c).reset_index()
    # Removing rows with not inclued datasets
    rdf = open('../not_included_datasets_fn.txt', 'r')
    rdl = rdf.readlines()
    for d in rdl:
        idx_names = df[df['dataset'] == d.rstrip()].index
        df.drop(idx_names, inplace=True)
    # remove NaNs
    df = df[df['AutoCluster'].notna()]
    df = df[df['AutoML4Clust'].notna()]
    df = df[df['cSmartML'].notna()]
    df = df[df['ML2DAC'].notna()]

    return df


def run_statistical_test(args):
    """ Run statistical test job
    """
    args = parseArgs(args)
    framework_results_df_path = args.csvfile1
    bfdf_iwtbe_res_path = args.csvfile2
    outputpath = args.outputpath

    # Getting dataframes
    framework_results_df = pd.read_csv(framework_results_df_path)
    bfdf_iwtbe_res_df = pd.read_csv(bfdf_iwtbe_res_path)

    # Format data before triggering autorank lib
    # Group by dataset, framework, and calculate mean ARI for Execution phase
    ari_df = get_table_for_statistical_test(
        framework_results_df, 'ari'
    )

    # Group by dataset, framework, and calculate mean EC
    ec_df = get_table_for_statistical_test(
        framework_results_df, 'energy_consumed'
    )

    frameworks = framework_results_df['framework'].unique()
    # Run autorank for ari
    ari_res = autorank(ari_df[frameworks], alpha=0.05, verbose=False)
    plot_stats(ari_res)
    plt.savefig(outputpath + '/exec_ari_cd.png', format='png')

    # Run autorank for ec
    ec_res = autorank(ec_df[frameworks], alpha=0.05, verbose=False)
    plot_stats(ec_res)
    plt.savefig(outputpath + '/exec_ec_cd.png', format='png')

    # Group by dataset, framework, and calculate mean ARI for Inference phase
    inf_ari_df = get_table_for_statistical_test(
        bfdf_iwtbe_res_df, 'inference_ari'
    )

    # Group by dataset, framework, and calculate mean ARI for Inference phase
    inf_ec_df = get_table_for_statistical_test(
        bfdf_iwtbe_res_df, 'energy_consumed'
    )

    # Run autorank for inference ari
    ari_res = autorank(inf_ari_df[frameworks], alpha=0.05, verbose=False)
    plot_stats(ari_res)
    plt.savefig(outputpath + '/inf_ari_cd.png', format='png')

    # Run autorank for inference ari
    ec_res = autorank(inf_ec_df[frameworks], alpha=0.05, verbose=False)
    plot_stats(ec_res)
    plt.savefig(outputpath + '/inf_ec_cd.png', format='png')


if __name__ == "__main__":
    cli_args = sys.argv[1:]
    run_statistical_test(cli_args)
