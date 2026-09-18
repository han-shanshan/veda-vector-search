# =============================================================================
# REFERENCE ONLY — NOT WIRED INTO THIS REPO
# Included so reviewers can inspect the HoneyBee comparison baseline.
# This code has not yet been plugged into the repository's imports, build,
# or benchmark entry points, so it is not runnable here.
# =============================================================================
"""
HoneyBee core algorithm functions.

Adapted from VectorSearch-RBAC (https://github.com/rjzhb/VectorSearch-RBAC)
[SIGMOD '26] Role-based Access Control for Vector Databases via Dynamic Partitioning

Translated from database-backed implementation to in-memory exclusive-lattice based,
compatible with the GateRag project infrastructure.

NOTE: Reference only. This file is not wired into this repository yet.
"""
import heapq
import json
import math
import os
import time
from collections import defaultdict
from itertools import combinations
import numpy as np
from sklearn.preprocessing import normalize
from tools.cpp_tools.functions import (
    compute_sel_whole, evaluate_candidate_splits,
)


# ============================================================================
# Parameter estimation
# Replaces the original database-dependent get_recall_parameters /
# get_QPS_parameters with in-memory HNSW estimation that follows the
# same logic (build HNSW, measure recall/timing, fit model).
#
# Usage (mirrors original flow):
#   params_recall = get_recall_parameters(dataset_name, M)
#   params_qps    = get_QPS_parameters(dataset_name, M)
# ============================================================================

def prepare_estimation_index(vectors, M=16, ef_construction=200):
    """
    Build a shared temporary HNSW index for parameter estimation.

    This replaces the database setup (init_user_role_combination_data,
    enable_row_level_security, create_indexes) in the original code.
    Must be called before get_recall_parameters / get_QPS_parameters.

    Args:
        vectors: numpy array (n, dim) of dataset vectors
        M: HNSW M parameter
        ef_construction: HNSW ef_construction parameter
    """
    # global _estimation_index, _estimation_vectors_norm, _estimation_config
    import hnswlib_custom as hnswlib
    from constants import DEFAULT_NUM_INDEX_CONSTRUCTION_THREADS

    n, dim = vectors.shape

    print(f"  Preparing estimation index: n={n}, dim={dim}, M={M}, "
          f"ef_construction={ef_construction}")
    build_start = time.time()

    index = hnswlib.Index(space="l2", dim=dim)
    index.init_index(max_elements=n, ef_construction=ef_construction, M=M)
    index.set_num_threads(DEFAULT_NUM_INDEX_CONSTRUCTION_THREADS)

    # Normalize vectors (matching project convention in VectorDBEngineHNSWLIB)
    vectors_norm = normalize(vectors, norm="l2")

    batch_size = 50000
    for i in range(0, n, batch_size):
        end = min(i + batch_size, n)
        index.add_items(vectors_norm[i:end], np.arange(i, end))

    estimation_index = index
    estimation_vectors_norm = vectors_norm
    estimation_config = {"M": M, "ef_construction": ef_construction, "n": n, "dim": dim}
    print(f"  Estimation index built in {time.time() - build_start:.2f}s")
    return estimation_index, estimation_vectors_norm, estimation_config


def piecewise_recall_model(ef_search, k, beta, sel=1.0, topk=10):
    """
    Piecewise (sigmoid) recall model used by HoneyBee.

    recall = 1 / (1 + exp(-4 * beta * (ef_search * sel / topk - k)))

    This is the same model as in the original VectorSearch-RBAC code
    (plot_average_recall_with_piecewise_fit).

    Args:
        ef_search: ef_search value(s), scalar or numpy array
        k: critical-point parameter (fitted)
        beta: steepness parameter (fitted)
        sel: selectivity (fraction of data accessible), default 1.0
        topk: number of nearest neighbors

    Returns:
        recall value(s), same shape as ef_search
    """
    x = np.asarray(ef_search, dtype=float)
    arg = -4.0 * beta * (x * sel / topk - k)
    # Clip to avoid overflow in exp
    arg = np.clip(arg, -500, 500)
    return 1.0 / (1.0 + np.exp(arg))


def fit_piecewise_model(ef_search_values, average_recalls, sel=1.0, topk=10):
    """
    Fit the piecewise recall model to measured (ef_search, recall) data.

    Mirrors the original fit_piecewise_model from VectorSearch-RBAC.

    Args:
        ef_search_values: list of ef_search values tested
        average_recalls: list of corresponding average recall values
        sel: selectivity used during measurement (1.0 for unfiltered)
        topk: number of nearest neighbors

    Returns:
        tuple: (k, beta) fitted parameters
    """
    from scipy.optimize import curve_fit

    ef_arr = np.array(ef_search_values, dtype=float)
    recall_arr = np.array(average_recalls, dtype=float)

    def model(ef, k, beta):
        return piecewise_recall_model(ef, k, beta, sel=sel, topk=topk)

    try:
        popt, _ = curve_fit(
            model, ef_arr, recall_arr,
            p0=[0.5, 1.0],
            bounds=([0.001, 0.001], [100.0, 100.0]),
            maxfev=10000
        )
        return popt[0], popt[1]
    except Exception as e:
        print(f"Warning: curve_fit failed ({e}), using defaults k=0.4, beta=1.0")
        return 0.4, 1.0


def get_recall_parameters(dataset_name, M, query_sensitivity = 1.0, ac_data_match_pct = 1.0, ac_type = "single",
                          query_distribution = "avg", query_num = 100, topk=10):
    """
    Return recall model parameters (k, beta).

    Args:
        index_type: "hnsw" (only hnsw supported)
        estimation_index: hnswlib index from prepare_estimation_index (legacy)
        estimation_vectors_norm: normalized vectors from prepare_estimation_index (legacy)
        estimation_config: config dict from prepare_estimation_index (legacy)
        dataset_name: name of the dataset to load the global index for
        M: HNSW M parameter used when building the global index

    Returns:
        tuple: (k, beta)
    """
    from methods.neurips23.filter.global_index.global_index import GlobalIndex
    from methods.neurips23.filter.brute_force.brute_force import BruteForce
    from methods.benchmark.dataset_classes.dataset_class_util import get_dataset_class
    from tools.statistic_tool import compute_recall
    from tools.file_name_util import FilePathUtils
    from tools.meta_storage_util import MetaUtils

    query_args = {
        "query_ac_type": ac_type,
        "query_distribution": query_distribution,
        "query_num": query_num,
        "query_sensitivity": query_sensitivity,
    }

    ds = get_dataset_class(dataset_name)
    ds.set_query_meta(query_args)
    ds.prepare()
    query_acs, query_vectors = ds.create_queries(
        ac_data_match_pct=ac_data_match_pct, ac_type=ac_type,
        query_distribution=query_distribution, query_num=query_num,
    )

    # 1. Ensure brute-force ground truth file exists
    bf_file = FilePathUtils.get_query_result_fn(
        solution_type="brute_force", dataset_name=dataset_name,
        query_type=ac_type, query_distribution=query_distribution,
        query_num=query_num, query_sensitivity=query_sensitivity,
    )
    if not os.path.exists(bf_file):
        print(f"  Brute-force ground truth not found, generating...")
        bf = BruteForce(None, index_params={})
        bf.fit(dataset=dataset_name)
        bf.load_index(dataset_name)
        bf.set_query_arguments(query_args)
        bf.filtered_query(X=query_vectors, filter=query_acs, k=topk)
        print(f"  Brute-force ground truth saved to {bf_file}")
    else:
        print(f"  Brute-force ground truth found at {bf_file}")

    ground_truth = MetaUtils.read_query_results(
        solution_type="brute_force", dataset_name=dataset_name,
        query_type=ac_type, query_distribution=query_distribution,
        query_num=query_num, query_sensitivity=query_sensitivity,
    )

    # 2. Load global index
    global_idx = GlobalIndex(None, index_params={'M': M})
    global_idx.fit(dataset=dataset_name)
    global_idx.load_index(dataset_name)

    # 3. Run filtered_query at various ef_search values, compute recall from files
    ef_search_values = [1, 3, 5, 7, 10, 20, 30, 40, 50, 75, 100, 150, 200, 300, 400, 800, 1000]
    average_recalls = []

    print(f"  Measuring recall at {len(ef_search_values)} ef_search values using GlobalIndex...")
    for ef in ef_search_values:
        result_file = FilePathUtils.get_query_result_fn(
            solution_type="global_index", dataset_name=dataset_name,
            query_type=ac_type, query_distribution=query_distribution,
            query_num=query_num, ef_search=ef,
            query_sensitivity=query_sensitivity, M=M,
        )
        if not os.path.exists(result_file):
            query_args_ef = {**query_args, "ef_search": ef}
            global_idx.set_query_arguments(query_args_ef)
            global_idx.filtered_query(X=query_vectors, filter=query_acs, k=topk)

        results = MetaUtils.read_query_results(
            solution_type="global_index", dataset_name=dataset_name,
            query_type=ac_type, query_distribution=query_distribution,
            query_num=query_num, ef_search=ef,
            query_sensitivity=query_sensitivity, M=M,
        )
        recall = compute_recall(results, ground_truth)
        average_recalls.append(recall)
        print(f"    ef={ef}: recall={recall:.4f}")

    recall_summary = ", ".join(
        f"ef={ef}:{r:.3f}" for ef, r in zip(ef_search_values, average_recalls)
    )
    print(f"  Recall measurements: [{recall_summary}]")

    k, beta = fit_piecewise_model(ef_search_values, average_recalls, sel=1.0, topk=topk)
    print(f"  Estimated recall parameters: k={k:.4f}, beta={beta:.4f}")
    return k, beta


def get_QPS_parameters(dataset_name, M, repetitions=2, ac_type = "single", query_distribution = "avg",
    query_num = 100, query_sensitivity = 1.0, ac_data_match_pct = 1.0, topk = 5):
    """
    Return QPS model parameters ((a, b), join_times).

    Mirrors the reference `get_hnsw_qps_parameters` flow without a DB connection:
    uses the pre-built GlobalIndex and dataset query vectors instead.

    Calls three sub-steps that match the reference 1-to-1:
      1. run_experiment_on_ef_search
      2. fit_query_time_function_with_log
      3. run_experiment_on_join_time

    The QPS model is:
        query_time = log(N) * (a * ef_search + b)

    Args:
        dataset_name: name of the dataset to load the global index for
        M: HNSW M parameter used when building the global index
        repetitions: number of times each query is run; only the last counts

    Returns:
        tuple: ((a, b), join_times)
    """
    from methods.neurips23.filter.global_index.global_index import GlobalIndex
    from methods.benchmark.dataset_classes.dataset_class_util import get_dataset_class
    from vector_operators.db_engines.vector_db_engine_hnswlib import VectorDBEngineHNSWLIB

    query_args = {
        "query_ac_type": ac_type,
        "query_distribution": query_distribution,
        "query_num": query_num,
        "query_sensitivity": query_sensitivity,
    }

    ds = get_dataset_class(dataset_name)
    ds.set_query_meta(query_args)
    ds.prepare()
    _, query_vectors = ds.create_queries(
        ac_data_match_pct=ac_data_match_pct, ac_type=ac_type,
        query_distribution=query_distribution, query_num=query_num,
    )

    global_idx = GlobalIndex(None, index_params={'M': M})
    global_idx.fit(dataset=dataset_name)
    global_idx.load_index(dataset_name)
    index = global_idx.index

    n = index.get_current_count()
    print(f"  Using global index for QPS estimation (n={n})")

    db_engine = VectorDBEngineHNSWLIB()
    ef_search_values = [20, 40, 60, 80, 100, 120, 140, 160, 180, 200]

    # Step 1: run timing experiment across ef_search values (mirrors run_experiment_on_ef_search)
    print(f"  Starting QPS ef_search experiment")
    results = run_experiment_on_ef_search(
        query_vectors, index, db_engine, n, ef_search_values, topk, repetitions
    )

    # Step 2: fit the QPS model (mirrors fit_query_time_function_with_log)
    print(f"  Fitting QPS model")
    fit_start = time.perf_counter()
    fitted_params = fit_query_time_function_with_log(results)
    fit_elapsed = time.perf_counter() - fit_start
    print(f"  QPS model fit completed in {fit_elapsed:.2f}s")

    # Step 3: measure join overhead (mirrors run_experiment_on_join_time)
    join_times = run_experiment_on_join_time(
        query_vectors, index, db_engine, topk, repetitions
    )

    print(f"  Fitted Function Parameters: a={fitted_params[0]:.6f}, b={fitted_params[1]:.6f}")
    print(f"  join_times={join_times:.6f}")

    return fitted_params, join_times


def run_experiment_on_ef_search(query_vectors, index, db_engine, n,
                                ef_search_values, topk, repetitions=2):
    """
    In-memory equivalent of the DB-based run_experiment_on_ef_search.

    Runs each (ef_search, query) pair `repetitions` times; only the final
    repetition's time is recorded (all prior runs serve as warmup).

    In the DB version, each query calls search_documents_role_partition_analysis
    which returns (query_time_ns, n_total_rows) from EXPLAIN ANALYZE across
    role-partition tables.  Here we use a single global HNSW index via
    db_engine.hnsw_search and measure wall-clock time in seconds.

    Args:
        query_vectors: array of query vectors to time
        index: hnswlib index to search against
        db_engine: VectorDBEngineHNSWLIB instance
        n: total vector count in the index (used as n_total_rows)
        ef_search_values: list of ef_search values to sweep
        topk: k for the kNN search
        repetitions: warmup depth; only the last repetition is recorded

    Returns:
        list of dicts with keys matching the DB version:
            ef_search, avg_k, k_values,
            avg_query_time, query_times,
            avg_total_rows, total_rows
    """
    start = time.perf_counter()
    ef_search_results = {ef: [] for ef in ef_search_values}   # k = time / log(n) per query
    actual_query_times = {ef: [] for ef in ef_search_values}
    total_rows_by_ef_search = {ef: [] for ef in ef_search_values}

    for ef_search in ef_search_values:
        print(f"    Processing ef_search={ef_search} across {len(query_vectors)} queries")
        for qv in query_vectors:
            for rep in range(repetitions):
                query_start = time.perf_counter()
                db_engine.hnsw_search(query_vector=qv, k=topk, index=index, efSearch=ef_search)
                query_time = time.perf_counter() - query_start
                n_total_rows = n

                if rep == repetitions - 1 and n_total_rows > 0:
                    actual_query_times[ef_search].append(query_time)
                    total_rows_by_ef_search[ef_search].append(n_total_rows)
                    k = query_time / np.log(n_total_rows)
                    ef_search_results[ef_search].append(k)

    results = []
    for ef_search in ef_search_values:
        avg_k = np.mean(ef_search_results[ef_search]) if ef_search_results[ef_search] else 0.0
        avg_query_time = np.mean(actual_query_times[ef_search]) if actual_query_times[ef_search] else 0.0
        avg_total_rows = np.mean(total_rows_by_ef_search[ef_search]) if total_rows_by_ef_search[ef_search] else float(n)
        results.append({
            "ef_search": ef_search,
            "avg_k": avg_k,
            "k_values": ef_search_results[ef_search],
            "avg_query_time": avg_query_time,
            "query_times": actual_query_times[ef_search],
            "avg_total_rows": avg_total_rows,
            "total_rows": total_rows_by_ef_search[ef_search],
        })

    elapsed = time.perf_counter() - start
    print(f"  ef_search experiment completed in {elapsed / 60:.2f} min")
    return results


def fit_query_time_function_with_log(results):
    """
    In-memory equivalent of the DB-based fit_query_time_function_with_log.

    Fits a linear model  time/log(N) = a * ef_search + b  to the measured
    average query times, saves a plot and a JSON data file alongside this
    module, and returns the fitted parameters (a, b).

    Note: times here are in seconds (from time.perf_counter), whereas the
    DB version uses nanoseconds.  This only affects the absolute scale of
    (a, b) -- the partitioning algorithm uses relative comparisons so the
    unit difference is harmless.

    Args:
        results: list of dicts as returned by run_experiment_on_ef_search

    Returns:
        numpy array [a, b]
    """
    from scipy.optimize import curve_fit

    ef_search_values = np.array([r["ef_search"] for r in results])
    avg_query_times = np.array([r["avg_query_time"] for r in results])
    avg_total_rows = np.array([r["avg_total_rows"] for r in results])

    logn_values = np.log(avg_total_rows)
    normalized_query_times = avg_query_times / logn_values

    def func(x, a, b):
        return a * x + b

    initial_params = [1.0, 1.0]
    params, _ = curve_fit(func, ef_search_values, normalized_query_times, p0=initial_params)

    # import matplotlib
    # matplotlib.use("Agg")
    # import matplotlib.pyplot as plt

    # fitted_query_times = func(ef_search_values, *params) * logn_values

    # # Plot (times are in seconds; convert to ms for display)
    # avg_query_times_ms = avg_query_times * 1_000.0
    # fitted_query_times_ms = fitted_query_times * 1_000.0

    # plt.figure(figsize=(8, 6), dpi=600)
    # plt.grid(True, linestyle="--", linewidth=0.8, alpha=0.6, zorder=0)
    # plt.plot(
    #     ef_search_values,
    #     fitted_query_times_ms,
    #     color="#d1495b",
    #     linewidth=2.5,
    #     label=f"Model Fit\n$a={params[0]:.2f}, b={params[1]:.2f}$",
    #     zorder=2,
    # )
    # plt.scatter(
    #     ef_search_values,
    #     avg_query_times_ms,
    #     color="#1d3557",
    #     marker="o",
    #     s=140,
    #     edgecolors="white",
    #     linewidths=1.2,
    #     label="Measured",
    #     zorder=3,
    # )
    # plt.xlabel("ef_search", fontsize=28, fontweight="normal")
    # plt.ylabel("Query Time (ms)", fontsize=28, fontweight="normal")
    # plt.xticks(ef_search_values, fontsize=26)
    # plt.yticks(fontsize=26)
    # plt.legend(fontsize=22, loc="upper left")
    # plt.tight_layout()
    # output_dir = os.path.dirname(os.path.abspath(__file__))
    # plot_path = os.path.join(output_dir, "query_time_analysis.pdf")
    # plt.savefig(plot_path, dpi=600, bbox_inches="tight")
    # plt.close()
    # print(f"  QPS fit plot saved to {plot_path}")

    # import json as _json
    # data_path = os.path.join(output_dir, "query_time_analysis_data.json")
    # with open(data_path, "w") as _f:
    #     _json.dump({
    #         "ef_search_values": ef_search_values.tolist(),
    #         "avg_query_times_s": avg_query_times.tolist(),
    #         "avg_total_rows": avg_total_rows.tolist(),
    #         "fitted_query_times_s": fitted_query_times.tolist(),
    #         "params": {"a": float(params[0]), "b": float(params[1])},
    #     }, _f, indent=4)
    # print(f"  QPS fit data saved to {data_path}")

    # print(f"  Fitted parameters: a={params[0]:.6f}, b={params[1]:.6f}")
    return params


def run_experiment_on_join_time(query_vectors, index, db_engine, topk, repetitions=2):
    """
    In-memory equivalent of the DB-based run_experiment_on_join_time.

    In the DB version this measures the SQL join overhead (merging rows from
    multiple role-partition tables without the vector search).  With a single
    hnswlib global index there are no partitions to join, so we approximate the
    join overhead as the minimum per-query search time observed at the lowest
    ef_search setting (ef_search=1), which captures only the graph-traversal
    base cost with negligible candidate-list work.

    Args:
        query_vectors: array of query vectors
        index: hnswlib index
        db_engine: VectorDBEngineHNSWLIB instance
        topk: k for the kNN search
        repetitions: warmup depth; only the last repetition is recorded

    Returns:
        float: estimated join overhead in seconds
    """
    ef_search_join = 1
    join_times_list = []
    for qv in query_vectors:
        for rep in range(repetitions):
            t0 = time.perf_counter()
            db_engine.hnsw_search(query_vector=qv, k=topk, index=index, efSearch=ef_search_join)
            elapsed = time.perf_counter() - t0
            if rep == repetitions - 1:
                join_times_list.append(elapsed)
    join_times = float(np.min(join_times_list)) if join_times_list else 0.0
    print(f"  Estimated join_times={join_times:.6f}s (ef_search={ef_search_join})")
    return join_times



# ============================================================================
# Data preparation helpers
# ============================================================================


def prepare_honeybee_data_from_lattice(role_to_documents_index, ex_lattice):
    """
    Convert the project's exclusive lattice into HoneyBee-compatible data structures.

    The exclusive lattice maps role-tuples to sets of data IDs:
        {(role1, role2): {id1, id2, ...}, (role3,): {id3, id4, ...}, ...}

    This function extracts:
    - role_combinations: set of all role tuples (including single-role ones)
    - combination_roles_to_documents: role_tuple -> union of documents for all roles in tuple
    - comb_role_weights: uniform weights for each combination
    - single_role_weights: uniform weights for each single role

    Args:
        role_to_documents_index: single role -> set of all document IDs accessible by that role
        ex_lattice: dict mapping role tuples to sets of data IDs

    Returns:
        tuple: (role_combinations,
                combination_roles_to_documents, comb_role_weights, single_role_weights)
    """
    # 1. Extract single role -> documents mapping
    # role_to_documents_index = {}
    # for role_tuple, data_ids in ex_lattice.items():
    #     for role in role_tuple:
    #         if role not in role_to_documents_index:
    #             role_to_documents_index[role] = set()
    #         role_to_documents_index[role].update(data_ids)

    # # 2. Build role combinations from ex_lattice keys + individual roles
    # role_combinations = set()
    # for role_tuple in ex_lattice.keys():
    #     role_combinations.add(role_tuple)
    #     for role in role_tuple:
    #         role_combinations.add((role,))

    # 3. Build combination -> documents mapping
    combination_roles_to_documents = {}
    for comb in ex_lattice:
        all_docs = set()
        for role in comb:
            if role in role_to_documents_index:
                all_docs.update(role_to_documents_index[role])
        combination_roles_to_documents[comb] = all_docs

    # 3b. Extend with individual roles (matches original VectorSearch-RBAC logic)
    all_roles = {role for comb in ex_lattice for role in comb}
    for role in all_roles:
        if (role,) not in combination_roles_to_documents:
            combination_roles_to_documents[(role,)] = role_to_documents_index.get(role, set())

    # 4. Compute weights (uniform over all entries in combination_roles_to_documents)
    n_combs = max(len(combination_roles_to_documents), 1)
    comb_role_weights = {comb: 1.0 / n_combs for comb in combination_roles_to_documents}

    single_roles = {(role,) for role in role_to_documents_index.keys()}
    n_roles = max(len(single_roles), 1)
    single_role_weights = {role_key: 1.0 / n_roles for role_key in single_roles}

    return combination_roles_to_documents, comb_role_weights, single_role_weights


# ============================================================================
# Storage computation
# ============================================================================


def compute_logical_storage(partition_assignment, documents_number, vector_dimension, M=16):
    """
    Compute storage ratio for logical partition mode.

    In logical partition mode:
    - Vectors are stored once in a shared table
    - Each partition has its own HNSW graph structure (only pointers, no vectors)
    - Baseline (1x) = shared vectors + single HNSW graph for all documents

    Storage ratio = (shared_vectors + sum_of_partition_graphs) / baseline

    Args:
        partition_assignment: dict mapping partition_id -> set of document indices
        documents_number: total number of documents
        vector_dimension: dimension of vectors
        M: HNSW M parameter (max connections per node), default 16

    Returns:
        float: storage ratio (>= 1.0)
    """

    # Shared vector table storage (stored once, regardless of partitions)
    shared_vector_storage = documents_number * vector_dimension * 4  # float32

    # HNSW graph: M * 3 * 4 bytes per node
    # Base layer: up to 2M edges, upper layers: up to M edges
    bytes_per_node_in_graph = M * 3 * 4

    total_graph_storage = 0
    for pid, docs in partition_assignment.items():
        total_graph_storage += len(docs) * bytes_per_node_in_graph

    total_storage = shared_vector_storage + total_graph_storage
    baseline_storage = shared_vector_storage + documents_number * bytes_per_node_in_graph

    if baseline_storage == 0:
        return 1.0
    return total_storage / baseline_storage


def compute_raw_duplication(partition_assignment, documents_number):
    """Raw data duplication ratio: total doc appearances / unique doc count."""
    total = sum(len(docs) for docs in partition_assignment.values())
    return total / documents_number if documents_number > 0 else 1.0


def compute_sa(partition_assignment, documents_number, vector_dimension, M=16,
               use_raw_sa=False):
    """Dispatch to raw duplication or logical storage based on use_raw_sa."""
    if use_raw_sa:
        return compute_raw_duplication(partition_assignment, documents_number)
    return compute_logical_storage(partition_assignment, documents_number,
                                   vector_dimension, M)


# ============================================================================
# Selectivity and query time estimation
# ============================================================================



def compute_query_time(comb_trackers, loads, sel_whole, topk, k, beta, a, b, comb_to_update,
                       role_weights=None, recall=None):
    """
    Compute estimated query time based on role combinations and their weights.

    Uses the HoneyBee query time model:
        ef_search is derived from the recall model parameters and selectivity,
        then query_time ~ log(N) * (a * ef_search + b)

    Args:
        comb_trackers: dict mapping comb -> {partition_id -> set(roles)}
        loads: dict mapping partition_id -> document count
        sel_whole: overall selectivity (from compute_sel_whole)
        topk: number of top results
        k, beta: recall model parameters
        a, b: QPS model parameters
        comb_to_update: set of combinations to consider
        role_weights: dict mapping comb -> weight
        recall: optional target recall

    Returns:
        float: estimated total weighted query time
    """
    # Calculate dynamic recall target
    if recall is None:
        x = 3
        while (1 + x / 10) - k >= 1:
            x -= 1
        dynamic_value = 1 + x / 10
    else:
        dynamic_value = recall + 0.5

    # Compute ef_search from selectivity and recall parameters
    safe_sel = max(sel_whole, 1e-6)
    delta = max(dynamic_value - k, 1e-6)
    inner = 1 / delta - 1
    if inner <= 0:
        inner = 1e-6
    safe_beta = beta if abs(beta) > 1e-6 else 1e-6

    ef_search = math.log(inner) / (-4 * safe_beta * safe_sel) * topk + k * topk / safe_sel

    total_query_time = 0.0
    for comb in comb_to_update:
        weight = 1.0
        if role_weights:
            weight = role_weights.get(comb, 0)
            if weight == 0:
                weight = role_weights.get(next(iter(comb)), 1) if comb else 0
        tracked_partitions = comb_trackers.get(comb, {})

        for partition in tracked_partitions:
            if partition in loads and loads[partition] > 0:
                n = loads[partition]
                total_query_time += weight * math.log(n) * (a * ef_search + b)

    return total_query_time


# ============================================================================
# Role tracker update functions
# ============================================================================


def update_comb_role_tracker_stage1(comb, target_partition_id, temp_comb_trackers, max_partition_id):
    """
    Update trackers when splitting a single-role combination (stage 1, non-combination mode).

    Forcefully reassigns all roles involved in `comb` from `max_partition_id`
    to `target_partition_id`.

    Args:
        comb: the role combination being split (typically single-role)
        target_partition_id: the new partition to assign to
        temp_comb_trackers: dict mapping comb -> {partition_id -> set(roles)}
        max_partition_id: the source partition being split from
    """
    affected_combs = set()

    # Identify all affected combs that contain any role from `comb`
    for affected_comb in temp_comb_trackers.keys():
        if any(role in comb for role in affected_comb):
            affected_combs.add(affected_comb)

    # Force update all affected combs
    for affected_comb in affected_combs:
        new_partition_mapping = {}
        moved_roles = set()

        for partition_id, roles in temp_comb_trackers[affected_comb].items():
            if partition_id != max_partition_id:
                new_partition_mapping[partition_id] = roles
                continue
            roles_to_move = roles & set(comb)

            if roles_to_move:
                moved_roles.update(roles_to_move)
                updated_roles = roles - roles_to_move
                if updated_roles:
                    new_partition_mapping[partition_id] = updated_roles
            else:
                new_partition_mapping[partition_id] = roles

        # Assign all moved roles to target_partition_id
        if moved_roles:
            new_partition_mapping[target_partition_id] = moved_roles

        temp_comb_trackers[affected_comb] = new_partition_mapping


def update_comb_role_tracker_stage2(comb, target_partition_id, comb_role_trackers, partition_assignment,
                                    role_to_documents_index, topk, k, beta, a, b):
    """
    Update trackers when splitting a multi-role combination (stage 2, combination mode).

    Selects the optimal partition assignment for affected combinations by evaluating
    all possible partition subsets.

    Args:
        comb: the multi-role combination being split
        target_partition_id: the new partition to assign to
        comb_role_trackers: dict mapping comb -> {partition_id -> set(roles)}
        partition_assignment: dict mapping partition_id -> set of doc IDs
        role_to_documents_index: dict mapping role -> set of doc IDs
        topk, k, beta, a, b: model parameters
    """
    # Calculate dynamic recall target
    x = 3
    while (1 + x / 10) - k >= 1:
        x -= 1
    dynamic_value = 1 + x / 10

    # Retrieve all documents required by `comb`
    comb_docs = set()
    for role in comb:
        comb_docs.update(role_to_documents_index.get(role, set()))

    # Identify all affected combs
    affected_combs = {other_comb for other_comb in comb_role_trackers
                      if any(role in other_comb for role in comb)}
    affected_combs.add(comb)

    for affected_comb in affected_combs:
        # Retrieve all documents required by affected_comb
        affected_comb_docs = set()
        for role in affected_comb:
            affected_comb_docs.update(role_to_documents_index.get(role, set()))

        # Only consider partitions that affected_comb was previously assigned to + target
        original_partitions = set(comb_role_trackers[affected_comb].keys())
        if {target_partition_id} == original_partitions:
            continue

        candidate_partitions = original_partitions | {target_partition_id}

        # Find the best partition combination
        best_partitions = None
        best_query_time = float('inf')
        found_valid = False

        for r in range(1, len(candidate_partitions) + 1):
            for partition_subset in combinations(candidate_partitions, r):
                # Check document coverage
                covered_docs = set()
                for pid in partition_subset:
                    covered_docs.update(partition_assignment.get(pid, set()))

                if not affected_comb_docs.issubset(covered_docs):
                    continue

                rows_product = 1
                total_sel = 0.0
                for pid in partition_subset:
                    partition_docs = partition_assignment.get(pid, set())
                    if len(partition_docs) > 0:
                        sel = len(affected_comb_docs & partition_docs) / len(partition_docs)
                        total_sel += sel
                    rows_product *= max(len(partition_docs), 1)
                avg_sel = total_sel / len(partition_subset) if partition_subset else 0
                found_valid = True

                # Compute estimated query time for this partition subset
                safe_sel = max(avg_sel, 1e-6)
                safe_delta = max(dynamic_value - k, 1e-6)
                inner_val = 1 / safe_delta - 1
                if inner_val <= 0:
                    inner_val = 1e-6
                safe_beta = beta if abs(beta) > 1e-6 else 1e-6
                ef_search = (math.log(inner_val) / (-4 * safe_beta * safe_sel) * topk
                             + k * topk / safe_sel)
                query_time = math.log(max(rows_product, 1)) * (a * ef_search + b)

                if query_time < best_query_time:
                    best_query_time = query_time
                    best_partitions = partition_subset

        # Update comb_role_trackers
        if best_partitions:
            comb_role_trackers[affected_comb] = {pid: set() for pid in best_partitions}

            for role in affected_comb:
                role_docs = role_to_documents_index.get(role, set())

                # Find partitions that fully cover role_docs
                candidate_pids = {pid for pid in best_partitions
                                  if role_docs.issubset(partition_assignment.get(pid, set()))}

                if candidate_pids:
                    best_pid = min(candidate_pids,
                                   key=lambda pid: len(partition_assignment.get(pid, set())))
                    if best_pid not in comb_role_trackers[affected_comb]:
                        comb_role_trackers[affected_comb][best_pid] = set()
                    comb_role_trackers[affected_comb][best_pid].add(role)
                else:
                    # Assign role to all best_partitions as fallback
                    for pid in best_partitions:
                        if pid not in comb_role_trackers[affected_comb]:
                            comb_role_trackers[affected_comb][pid] = set()
                        comb_role_trackers[affected_comb][pid].add(role)
        elif not found_valid:
            print(f"Warning: No valid partition set found for comb {affected_comb}")