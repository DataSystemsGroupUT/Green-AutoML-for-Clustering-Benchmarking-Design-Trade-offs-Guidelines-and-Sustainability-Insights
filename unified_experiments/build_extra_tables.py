import os
import sys
import argparse

import pandas as pd
import numpy as np

def parseArgs(arguments):
    """ Parse the script input arguments to get the csv filewith info about execution of AutoML frameworks and building stats table.
    """

    parser = argparse.ArgumentParser(description='CSV file with AutoML framework execution results')

    parser.add_argument(
            '-c1',
            '--csvfile1',
            help='General result DF CSV file path general_res_df.csv, got after running script experiments_etl.py',
            default='./')

    parser.add_argument(
            '-c2',
            '--csvfile2',
            help='Framework results DF CSV file path framework_results_df.csv, got after running script experiments_etl.py',
            default='./')

    parser.add_argument(
            '-c3',
            '--csvfile3',
            help='1 trillion experiment result dataframe csv file path 1_trillion_exp_res_df.csv, after running 1_trillion_experiment_etl_hpc.py',
            default='./')

    parser.add_argument(
            '-o',
            '--outputpath',
            help='Results of table generation to saved in this directory',
            default='./')


    args = parser.parse_args(arguments)

    return args


def calculate_val_per_prediction(f, df):
    # Getting mean values of emissions as per project_name (framework)
    # and experiment group: exp_group (1 pred, 10 pred, 100 pred,...)
    emi_means = df.groupby(['project_name', 'exp_group'])['emissions'].mean()
    # Get groups of exp_group
    egs = emi_means[f].keys().values
    # Get emis per prediction as list according to experiment group
    emis_pp = np.array([emi_means[f][eg]/eg for eg in egs])
    # Final mean emi per prediction
    emi_pp = emis_pp.sum()/len(egs)

    # Same for energy consumption
    ec_means = df.groupby(['project_name', 'exp_group'])['energy_consumed'].mean()
    egs = ec_means[f].keys().values
    ecs_pp = np.array([ec_means[f][eg]/eg for eg in egs])
    ec_pp = ecs_pp.sum()/len(egs)

    return emi_pp, ec_pp


def run_build_extra_tables(args):
    args = parseArgs(args)
    general_res_df_path = args.csvfile1
    framework_results_df_path = args.csvfile2
    a_trillion_exp_res_df_path = args.csvfile3
    outputpath = args.outputpath

    # Geting dataframes
    general_res_df = pd.read_csv(general_res_df_path)
    a_trillion_exp_res_df = pd.read_csv(a_trillion_exp_res_df_path)
    framework_results_df = pd.read_csv(framework_results_df_path)

    # Calculate average of KWh and CO2 per framework during execution
    general_res_df.pop('experiment')
    general_res_means_df = general_res_df.groupby(['framework'], as_index=False).mean()
    print(general_res_means_df)
    frameworks = general_res_means_df["framework"].unique()
    print(frameworks)
    nous = len(frameworks)
    m = []
    for j in range(nous):
        n = []
        for i in range(nous):
            fstr = frameworks[i]
            df = general_res_means_df[general_res_means_df['framework']==fstr].reset_index()
            f1 = df["energy_consumed"][0]
            fstr = frameworks[j]
            df = general_res_means_df[general_res_means_df['framework']==fstr].reset_index()
            f2 = df["energy_consumed"][0]
            r = f1/f2
            n.append(r)
        m.append(n)

    print(m[0])
    matrix = {
        'F1': pd.Series(m[0], index=['F1', 'F2', 'F3', 'F4']),
        'F2': pd.Series(m[1], index=['F1', 'F2', 'F3', 'F4']),
        'F3': pd.Series(m[2], index=['F1', 'F2', 'F3', 'F4']),
        'F4': pd.Series(m[3], index=['F1', 'F2', 'F3', 'F4']),
    }
    frel_df = pd.DataFrame(matrix)
    frel_df["framework"] = frameworks

    # Calculate the average kWh and CO2 per predictions
    # And calculate KWh and CO2 per 1 Million predictions
    ftec = []
    dtco2 = []
    tec = []
    temi = []
    frameworks = frel_df['framework'].unique()

    for f in frameworks:
        print(f"FRAMEWORK: {f}")
        # Getting final mean ec and emi
        sp_emi, sp_ec = calculate_val_per_prediction(f, a_trillion_exp_res_df)
        # Search for the million energy consumed and CO2 emissions
        df = a_trillion_exp_res_df[
                (a_trillion_exp_res_df['project_name'] == f) &
                (a_trillion_exp_res_df['exp_group'] == 1000000)
            ].reset_index()
        if len(df) > 0:
            # Framework reached 1m predictions, then save the ec and emi
            # but as there are two experiment groups: 10s and 300s, use mean
            ec = df['energy_consumed'].mean()
            emi = df['emissions'].mean()
        else:
            # Framework did not reach 1m predictions, there should be less
            # Then calculate 1m prediction ec and emi using ep_ec and _sp_emi
            ec = sp_ec * 1000000
            emi = sp_emi * 1000000

        tec.append(ec)
        temi.append(emi)
        ftec.append(sp_ec)
        dtco2.append(sp_emi)

    frel_df['energy_consumed_pp'] = ftec
    frel_df['emissions_pp'] = dtco2
    frel_df['energy_consumed_pm'] = tec
    frel_df['emissions_pm'] = temi

    # Calculate 1 million costs
    frel_df['costs_eur'] = frel_df['energy_consumed_pm'] * 0.20 # eur/kWh

    # Calculate actual execution time of each framework
    #  but make sure framework_results_df uses well-written framework AutoCluster
    framework_results_df 
    time_budgets = framework_results_df['time_budget'].unique()
    for tb in time_budgets:
        rtm_l = []
        rmd_l = []
        for f in frameworks:
            df = framework_results_df[(framework_results_df['framework']==f) &
                                      (framework_results_df['time_budget']==tb)]
            rtm = df['running_time_min'].mean() * 60. # segs
            rmd = df['running_time_min'].std() * 60 # segs
            rtm_l.append(rtm)
            rmd_l.append(rmd)

        frel_df[str(tb)+"_segs"] = rtm_l
        frel_df[str(tb)+"_dev"] = rmd_l

    print(frel_df)
    frel_df.to_csv(outputpath + "/execution_and_prediction_results.csv")


if __name__ == "__main__":
    cli_args = sys.argv[1:]
    run_build_extra_tables(cli_args)
