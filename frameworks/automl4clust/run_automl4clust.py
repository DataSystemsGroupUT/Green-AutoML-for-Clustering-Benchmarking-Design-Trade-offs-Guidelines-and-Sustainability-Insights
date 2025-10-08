import time
import os
from timeout_decorator import timeout, TimeoutError

from Algorithm import ClusteringAlgorithms
from Metrics.MetricHandler import MetricCollection
from Optimizer.Optimizer import SMACOptimizer
import ConfigSpace.hyperparameters as CSH

from codecarbon import OfflineEmissionsTracker

N_LOOPS = 1000000
RUN_OBJ = "quality"

def run_framework(**argv):
    seed = argv["seed"]
    dataset = argv["dataset"]
    dataset_name = argv["dataset_name"]
    soft_time_budget = argv["soft_time_budget"]
    log_directory = argv["directory_results"]
    project_directory = argv["project_directory"]
    hard_time_budget = argv["hard_time_budget"]

    @timeout(hard_time_budget)  # (in seconds)
    def fit_and_predict(dataset,metric,n_loops, run_obj,
                        cutoff_time, time_budget, output_dir, seed):

        opt_instance = SMACOptimizer(
                            dataset=dataset,
                            metric=MetricCollection.SILHOUETTE,
                            n_loops=N_LOOPS,
                            run_obj=RUN_OBJ,
                            cutoff_time=soft_time_budget,
                            time_budget=soft_time_budget,
                            output_dir=log_directory,
                            seed=seed
                       )
        opt_instance.optimize()

        return opt_instance


    try:
        t0 = time.time()
        opt_instance = fit_and_predict(
                dataset=dataset,
                metric=MetricCollection.SILHOUETTE,
                n_loops=N_LOOPS,
                run_obj=RUN_OBJ,
                cutoff_time=hard_time_budget,
                time_budget=soft_time_budget,
                output_dir=log_directory,
                seed=seed
        )
        running_time = round(time.time() - t0, 3)
    except RuntimeError as e:
        print(f"A runtime exception happend during algorithm execution: {e}")
        return "", "", 0, 1
    except Exception as exc:
        print(f"Exception during the run of the algo: {exc}")
        return "", "", 0, 1
    except TimeoutError:
        print(f"Timeout: The fitting and predicting process for {dataset_name} exceeded hard time budget.")
        return "", "", 0, 1

    opt_result = opt_instance.get_best_configuration()
    labels = ClusteringAlgorithms.run_algorithm(
        algorithm_name=opt_result['algorithm'],
        data_without_labels=dataset,
        k=opt_result['k']
    ).labels
    print(f"labels: {labels}")

    # Delete unnecesary files
    delete_log_cmd = "rm -rf " + log_directory + '/run_*.*'
    print(f"delete unnecesarry log files: {delete_log_cmd}")
    os.system(delete_log_cmd)

    algo = dict(opt_instance.get_best_configuration())
    return algo, labels, running_time, 0

if __name__ == '__main__':
    run_framework({})
