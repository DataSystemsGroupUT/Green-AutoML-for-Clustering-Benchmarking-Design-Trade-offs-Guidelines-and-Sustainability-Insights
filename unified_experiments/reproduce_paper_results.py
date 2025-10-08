# Reproduce paper results
import argparse
import pandas as pd
import numpy as np


def parseArgs(arguments):
    """ Parse the script input arguments to get reproduce paper results
    """

    parser = argparse.ArgumentParser(
        description='''Reproduce paper results input arguments'''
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

    args = parser.parse_args(arguments)

    return args


