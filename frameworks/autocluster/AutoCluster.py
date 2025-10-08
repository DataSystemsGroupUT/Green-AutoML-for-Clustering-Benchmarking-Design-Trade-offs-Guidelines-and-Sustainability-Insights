import ast
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ClusteringCS import ClusteringCS
#from Experiments.RelatedWork.AutoClust import related_work_result_path
from MetaLearning import MetaFeatureExtractor
#from Experiments import DataGeneration

from MetaLearning.MetaFeatureExtractor import extract_all_datasets, load_kdtree, query_kdtree
from ClusterValidityIndices.CVIHandler import CVICollection
from Optimizer.OptimizerSMAC import SMACOptimizer
import os
from collections import Counter

#from Experiments.RelatedWork import AutoClust

n_loops = 1000000  # Note: we do not care about loops, time_budget only

# We only use the three CVIs defined in the Paper of Liu et al.
# Otherwise, it would be infeasible to run an optimizer loop for seven CVIs
cvis = [CVICollection.CALINSKI_HARABASZ, CVICollection.SILHOUETTE, CVICollection.DAVIES_BOULDIN]

#related_work_path = AutoClust.related_work_path

# files = [f for f in os.listdir('../MetaLearning') if os.path.isfile(f)]
# for file in files:
#     print(file)


#def rw_run_offline_phase():
#    extract_all_datasets(datasets=datasets, path=related_work_path, mf_Set="autocluster", d_names=d_names,
#                         save_metafeatures=True)


def run_online_phase_for_cvi(cvi, kbdataset, dataset, d_name, d_names, time_budget, output_dir, related_work_path, seed):
    related_work_online_result_all_datasets = pd.DataFrame()
    related_work_offline_result = kbdataset
    #for i in range(len(datasets)):

    # First, use one specific dataset for online phase
    #dataset = datasets[i]
    #y_true = true_label_set[i]
    y_true = None  # we do not want to calculate ani ARI at this stage
    #d_name = d_names[i]  # dataset names from meta-knowledge

    # Format dataset
    dataset = np.array(dataset)

    ###################################################################
    # 1.) Algorithm Selection
    # find most similar dataset
    print(f"Using dataset to query: {d_name}")

    # 1.1) extract meta-features
    t0 = time.time()
    names, meta_features = MetaFeatureExtractor.extract_autocluster_mfes(dataset)
    mf_time = time.time() - t0

    # 1.2) load kdtree
    tree = load_kdtree(path=related_work_path, mf_set='autocluster')

    # 1.3) find nearest neighbors
    dists, inds = query_kdtree(meta_features, tree, k=len(d_names))
    # This shows the distance of input dataset and each KB dataset
    print(f"most similar datasets are: {[d_names[ind] for ind in inds[0]]}")

    # Get distances and indexes of inputa dataset and KB dataset
    inds = inds[0]
    dists = dists[0]

    #1.4) assign distance column and filter such that the same dataset is not used. Note that for mf extraction,
    # the same dataset does not necessarily have distance=0

    #  Personal note: Following line is not taking the correct index of the dataset as enumerate is 
    #                 just giving numbers from 0 to k-th dataset disregarding the order
    #                 retrieved by querying the kdtree model
    #dataset_name_to_distance = {d_name: dists[ind] for ind, d_name in enumerate(d_names)}
    # Proposed fix:
    dataset_name_to_distance = {}
    for j in range(len(inds)):
        kbd_name = d_names[inds[j]]
        dataset_name_to_distance[kbd_name] = dists[j]

    print(dataset_name_to_distance)

    rw_opt_result_for_dataset = related_work_offline_result[related_work_offline_result['dataset'] != d_name]
    #print("List of unique KB datasets")
    #print(rw_opt_result_for_dataset['dataset'].unique())
    rw_opt_result_for_dataset['distance'] = [dataset_name_to_distance[dataset_name] for dataset_name
                                             in rw_opt_result_for_dataset['dataset']]

    # assign algorithm column
    rw_opt_result_for_dataset["algorithm"] = rw_opt_result_for_dataset.apply(
        lambda x: ast.literal_eval(x["config"])["algorithm"],
        axis="columns")
    # sort first for distance and then for the best ARI score
    rw_opt_result_for_dataset = rw_opt_result_for_dataset.sort_values(['distance', cvi.get_abbrev()],
                                                                      ascending=[True, False])

    # 1.5) get best algorithm
    algorithms = rw_opt_result_for_dataset['algorithm'].unique()
    if dataset.shape[0] <= 20000 and algorithms[0] == ClusteringCS.SPECTRAL_ALGORITHM:
        best_algorithm = algorithms[1]  # what does this mean?
    else:
        best_algorithm = algorithms[0]

    print("Before going through HPO, best algo after warmstarting is:")
    print(best_algorithm)
    ###############################################################################
    # 2.) HPO with/for best algorithm
    # 2.1) build config space for algo
    # Note: this CS is not considering KB algorithm HPs?
    best_algo_cs = ClusteringCS.build_paramter_space_per_algorithm()[best_algorithm]

    # 2.3) Optimize Hyperparameters with the mlp metric
    opt_instance = SMACOptimizer(dataset=dataset, true_labels=y_true,
                                 cvi=cvi,
                                 n_loops=n_loops,
                                 wallclock_limit=time_budget,
                                 cutoff_limit=time_budget,
                                 output_dir=output_dir,
                                 cs=best_algo_cs,
                                 seed=seed
                                )
    opt_instance.optimize()

    # 3.) Retrieving and storing result of optimization
    related_work_online_result_df = opt_instance.get_runhistory_df()
    #print(related_work_online_result_df.to_string())
    # The last iteration should be the best one to get the best result 
    related_work_online_result_df = related_work_online_result_df.tail(1)
    print(related_work_online_result_df.to_string())

    related_work_online_result_df['iteration'] = [i + 1 for i in range(len(related_work_online_result_df))]
    related_work_online_result_df['metric'] = cvi.get_abbrev()
    related_work_online_result_df['metric score'] = related_work_online_result_df[cvi.get_abbrev()].cummin()
    related_work_online_result_df['wallclock time'] = related_work_online_result_df['runtime'].cumsum()

    related_work_online_result_df['algorithm'] = best_algorithm
    #opt_result = opt_instance.get_best_configuration()
    #related_work_online_result_df['algorithm'] = opt_result['algorithm']
    #related_work_online_result_df['algorithm_bc'] = opt_result['algorithm']

    # set max_iteration --> need this to check for timeouts
    #max_iteration = related_work_online_result_df['iteration'].max()
    max_iteration = len(related_work_online_result_df)
    related_work_online_result_df['max iteration'] = max_iteration

    max_wallclock_time = related_work_online_result_df['wallclock time'].max()
    related_work_online_result_df['max wallclock'] = max_wallclock_time
    # we only want to look at, where the incumbent changes! so where we get better metric values. Hence, the result
    # will not contain all performed iterations!
    related_work_online_result_df = related_work_online_result_df[
        related_work_online_result_df[cvi.get_abbrev()] == related_work_online_result_df['metric score']]

    # Note: We do not need to calculate ARI during this stage
    #related_work_online_result_df['ARI'] = [CVICollection.ADJUSTED_RAND.score_cvi(data=None, labels=labels,
    #                                                                              true_labels=y_true) for
    #                                        labels
    #                                        in related_work_online_result_df['labels']]
    """
    iterations = related_work_online_result_df["iteration"].values
    if len(iterations > 0):
        print(iterations)
        last_iteration = 0
        for i in range(1, 101):
            if i in iterations:
                last_iteration = i
            else:
                it_filtered = related_work_online_result_df[
                    related_work_online_result_df["iteration"] == last_iteration]
                it_filtered["iteration"] = i
                print(it_filtered)
                related_work_online_result_df = pd.concat([related_work_online_result_df, it_filtered])
    """

    related_work_online_result_df = related_work_online_result_df.drop(
        [cvi.get_abbrev(),
         # 'labels', For AutoCluster we need the labels for consensus (majority voting)
         ],
        axis=1)

    #print(related_work_online_result_df['ARI'])
    related_work_online_result_df['dataset'] = d_name
    related_work_online_result_df['mf time'] = mf_time

    print(related_work_online_result_df.head())
    print(related_work_online_result_df.columns)

    #related_work_online_result_all_datasets = pd.concat(
    #    [related_work_online_result_all_datasets, related_work_online_result_df])
    #related_work_online_result_all_datasets.to_csv(related_work_result_path / "autocluster_online.csv")
    #return related_work_online_result_all_datasets
    return related_work_online_result_df


def rw_run_online_phase(kbdataset, dataset, d_name, d_names, time_budget,
                        output_dir, related_work_path, seed):
    # for each dataset:
    results = pd.DataFrame()
    for cvi in cvis:
        online_result_cvi_all_datasets = run_online_phase_for_cvi(cvi, kbdataset, dataset, d_name, d_names, time_budget, output_dir, related_work_path, seed)
        results = pd.concat([results, online_result_cvi_all_datasets])
        #results.to_csv(related_work_result_path / "autocluster_online.csv")

    return results


def run_majority_voting(online_result, d_name):
    #online_result = pd.read_csv(related_work_result_path / "autocluster_online.csv")
    # Note: following 2 lines not necessary for any log
    #online_result["type"] = online_result["dataset"].apply(lambda data: data.split("-")[0].split("=")[1])
    #online_result["Method"] = online_result["metric"].apply(lambda x: "AutoCluster - {}".format(x))
    #piv_table = online_result.pivot(index=["dataset", "iteration"], columns=['metric'],
    #                                values=['labels', 'wallclock time'])
    #piv_table = online_result.pivot(index=["dataset"], columns=['metric'],
    #                                values=['labels', 'wallclock time'])
    online_result_copy = online_result.copy()
    runtime_overhead = 0

    #for i in range(1, 101):
    #i = 1  # Last iteration
    #for k in range(len(datasets)):  # Note: there sould be one dataset only here
    y_true = None #true_label_set[k]
    data = d_name #d_names[k]

    #print(f"Processing line {i * d_name.index(data)} of {len(piv_table)}")
    new_data_row = {"dataset": data,
                    "wallclock time": 0, #piv_table["wallclock time"].loc[(data, i)].sum(),
                    "iteration": 1, "metric": "MV"}  # iteration dummy value

    #true_labels = y_true
    #sil_labels = ast.literal_eval(piv_table["labels"]["SIL"].loc[(data, i)])
    sil_labels = online_result[online_result["metric"] == "SIL"]["labels"].values[0]
    #ch_labels = ast.literal_eval(piv_table["labels"]["CH"].loc[(data, i)])
    ch_labels = online_result[online_result["metric"] == "CH"]["labels"].values[0]
    #dbi_labels = ast.literal_eval(piv_table["labels"]["DBI"].loc[(data, i)])
    dbi_labels = online_result[online_result["metric"] == "DBI"]["labels"].values[0]
    # print(ch_labels)

    start = time.time()
    labels = np.array([sil_labels, ch_labels, dbi_labels])
    co_assoc_matrix = labels
    final_result = []

    print("metric values")
    print(co_assoc_matrix)
    for j in range(len(co_assoc_matrix[0])):
        cluster_labels = co_assoc_matrix[:, j]
        idx = np.argmax(list(Counter(cluster_labels).values()))
        final_result.append(cluster_labels[idx])
    # final_result = [ for i in range()],
    # np.array(final_result)

    #from sklearn.metrics import adjusted_rand_score
    #ari = adjusted_rand_score(final_result, true_labels)
    runtime = time.time() - start
    runtime_overhead += runtime
    #new_data_row["ARI"] = ari * -1

    online_result_copy = online_result_copy.append(new_data_row, ignore_index=True)
    #online_result_copy["final_result"] = final_result
    result = {}
    result["labels"] = final_result
    result["algorithm"] = online_result["config"]

    print(f"Overall Runtime overhead for majority voting: {runtime_overhead}")
    #online_result_copy.to_csv(related_work_path / "autocluster_mv.csv", index=None)
    #return online_result_copy
    return result

def run_majority_voting_from_labels(labels):
    """ Labels include cluster assigments from three models"""

    labels = np.array(labels)
    final_result = []
    for j in range(len(labels[0])):
        cluster_labels = labels[:, j]
        idx = np.argmax(list(Counter(cluster_labels).values()))
        final_result.append(cluster_labels[idx])

    return final_result

def run_autocluster_experiments(
    dataset=[],
    dataset_name="",
    time_budget=0,
    output_dir=None,  # SMAC optimization output dir
    project_directory=None,
    seed=99
):
    related_work_path = Path(project_directory + "/frameworks/autocluster/Experiments/RelatedWork/related_work")
    Path(related_work_path).mkdir(exist_ok=True, parents=True)
    #related_work_offline_result = pd.read_csv(related_work_path / 'related_work_offline_opt.csv', index_col=None)
    kbdataset = pd.read_csv(related_work_path / 'related_work_offline_opt.csv', index_col=None)
    print("KB dataset uploaded:")
    print(kbdataset.head())
    # Get the KB dataset names
    #d_names = related_work_offline_result["dataset"].unique()
    d_names = kbdataset["dataset"].unique()
    #different_shape_sets = DataGeneration.generate_datasets()

    #d_names = list(different_shape_sets.keys())
    #datasets = [X for X, y in different_shape_sets.values()]
    #true_label_set = [y for X, y in different_shape_sets.values()]
    d_name = dataset_name
    print(f"Dataset name to be processed by AutoCluster: {d_name}")
    #print(len(d_names))
    #print(len(datasets))

    ################## Online Phase #####################################

    #####################################################################

    results = rw_run_online_phase(kbdataset, dataset, d_name, d_names,
                                  time_budget, output_dir, related_work_path,
                                  seed
                                 )
    results = run_majority_voting(results, d_names)

    return results


#related_work_offline_result = pd.read_csv(related_work_path / 'related_work_offline_opt.csv', index_col=None)
#different_shape_sets = DataGeneration.generate_datasets()
#d_names = list(different_shape_sets.keys())
#datasets = [X for X, y in different_shape_sets.values()]
#true_label_set = [y for X, y in different_shape_sets.values()]

if __name__ == '__main__':
    print("It is not an script, it should be used as a module")
    #run_autocluster_experiments()
