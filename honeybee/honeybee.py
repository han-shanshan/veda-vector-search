# =============================================================================
# REFERENCE ONLY — NOT WIRED INTO THIS REPO
# Included so reviewers can inspect the HoneyBee comparison baseline.
# This code has not yet been plugged into the repository's imports, build,
# or benchmark entry points, so it is not runnable here.
# =============================================================================

import os
import math
from abc import ABC
import numpy as np
import pandas as pd
import time
from methods.neurips23.filter.honeybee.honeybee_functions import (
    get_recall_parameters, get_QPS_parameters,
    prepare_honeybee_data_from_lattice,
)
from tools.cpp_tools.functions import split_comb_roles_logical, prepare_vectors_for_storage
from strategies.strategy_utils import build_exclusive_lattice_from_filters
from tools.file_name_util import FilePathUtils
from tools.meta_storage_util import MetaUtils
from vector_operators.vector_data_operator import VecDataOperator
from vector_operators.db_engines.vector_db_engine_hnswlib import VectorDBEngineHNSWLIB
from collections import defaultdict
from methods.neurips23.filter.base import BaseFilterANN
from methods.benchmark.datasets import DATASETS
from constants import IDX_TYPE_HNSW, HNSW_ENGINE_TYPE_HNSWLIB
from tools.statistic_tool import StatisticTool


class HoneyBee(BaseFilterANN, ABC):
    """
    HoneyBee: Role-based Access Control via Dynamic Logical Partitioning.

    Adapted from VectorSearch-RBAC (https://github.com/rjzhb/VectorSearch-RBAC).
    Instead of using a database for HNSW index creation, this implementation uses
    the project's in-memory exclusive lattice and VecDataOperator infrastructure.

    The key idea: greedily split role combinations into separate HNSW partitions
    to minimize query time while respecting a storage budget (desired_sa).
    """

    def __init__(self, metric, index_params):
        self.dimension = None
        self.additional_ds_info = None
        self.query_sensitivity = None
        self.query_num = None
        self.query_distribution = None
        self.query_ac_type = None
        self.ope = None
        self.idx_info = None
        self.policy_data_ids_dict = None
        self.policy_data_area_dict = None
        self.M = int(index_params['M'])
        self.ef_search = int(index_params.get('ef_search', 100))
        self.strategy_type = 99  # HoneyBee uses strategy_type=99 (distinct from GateRag's 75)
        self.engine_type = str(index_params.get('engine_type', HNSW_ENGINE_TYPE_HNSWLIB))
        # HoneyBee creates partitions that all get HNSW indices; use dominant_size=1
        # so prepare_vectors() classifies all partitions as "dominant" (HNSW).
        self.desired_sa = float(index_params['desired_sa'])
        self.gpu_id = int(index_params.get('gpu_id', 0))
        self.initiated_for_queries = False
        self.dataset_name = None
        self.dominant_size = 1
        self.use_cpp = bool(index_params.get('use_cpp', True))
        self.use_raw_sa = True # original method: False; but we want to match the SA of our approach so we uses raw SA. 
        self.desired_recall = index_params.get('desired_recall', None)
        if self.desired_recall:
            self.desired_recall = float(self.desired_recall)

    def set_dataset_name(self, dataset_name):
        self.dataset_name = dataset_name

    def translate_dist_fn(self, metric):
        if metric == 'euclidean':
            return 'Euclidian'
        elif metric == 'ip':
            return 'mips'
        else:
            raise Exception('Invalid metric')

    def translate_dtype(self, dtype):
        if 'float32' in str(dtype):
            return 'float'
        return dtype

    def fit(self, dataset, force_rebuild=False):
        """
        Build HoneyBee partitioned indices for the given dataset.

        Steps:
        1. Build the exclusive lattice from the dataset metadata (filter matrix)
        2. Extract role-to-document mappings for HoneyBee
        3. Get model parameters (recall, QPS)
        4. Run the HoneyBee logical partitioning algorithm
        5. Convert partition results to the project's lattice format
        6. Build HNSW indices and store metadata
        """
        ds = DATASETS[dataset]()

        idx_folder = FilePathUtils.get_folder_path_for_indices(
            dataset_name=ds.get_dataset_name(), strategy_type=self.strategy_type, dominant_size=self.dominant_size,
            idx_type=IDX_TYPE_HNSW, desired_sa=self.desired_sa, engine_type=self.engine_type, M=self.M,
            supplementary_info=self.desired_recall)

        partition_path = FilePathUtils.get_data_partition_file_path(
            ds.get_dataset_name(), self.strategy_type, self.dominant_size, 
            desired_sa=self.desired_sa, supplementary_info=self.desired_recall)
        idx_exists = os.path.exists(idx_folder) and os.path.isdir(idx_folder) and len(os.listdir(idx_folder)) > 0
        partition_exists = os.path.exists(partition_path)
       

        if idx_exists and partition_exists and not force_rebuild:
            print(f"Index folder and data partition file already exist. Skipping rebuild.")
            print(f"  Index folder: {idx_folder}")
            print(f"  Data partition file: {partition_path}")
            return
        fit_start_time = time.time()

        # ---- Step 1: Build exclusive lattice from dataset filter matrix ----
        print("Building exclusive lattice from dataset metadata...")
        lattice_start = time.time()
        ex_lattice = build_exclusive_lattice_from_filters(ds.get_dataset_metadata())
        print(f"Exclusive lattice built in {time.time() - lattice_start:.3f}s, "
              f"{len(ex_lattice)} unique role combinations")

        # ---- Step 2: Extract HoneyBee-compatible data structures ----
        role_to_documents_index_raw = ds.get_single_role_to_data_ids()
        role_to_documents_index = {
            k[0] if isinstance(k, tuple) else k: v
            for k, v in role_to_documents_index_raw.items()
        }
        print("Preparing HoneyBee data from lattice...")
        (combination_roles_to_documents, comb_role_weights, single_role_weights) = prepare_honeybee_data_from_lattice(role_to_documents_index, ex_lattice)

        vector_dim = ds.get_dimension()
        alpha = self.desired_sa
        topk = 10

        print(f"  Roles: {len(role_to_documents_index)}, Combinations: {len(ex_lattice)}, "
              f"Dimension: {vector_dim}, Alpha: {alpha}")

        # ---- Step 3: Get model parameters (estimated from data, cached) ----
        #   Mirrors the original HoneyBee flow:
        #   - Check if parameter_hnsw.json exists -> load cached params
        #   - Otherwise build a temp HNSW index, measure recall/QPS, fit models, cache
        print("Estimating HNSW model parameters...")
        # Define the JSON file path (mirrors original parameter_hnsw.json)
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../cache")
        json_file_path = os.path.join(cache_dir, f"metadata/{ds.get_dataset_name()}_honeybee_hnsw_M{self.M}.json")

        result_data = {}

        # Check if the file already exists (same pattern as original code)
        if os.path.exists(json_file_path):
            import json
            with open(json_file_path, "r") as json_file:
                result_data = json.load(json_file)
            print(f"  Data loaded from {json_file_path}")
        else:
            k, beta = get_recall_parameters(dataset_name=ds.get_dataset_name(), M=self.M)
            params_qps, join_times = get_QPS_parameters(dataset_name=ds.get_dataset_name(),
                                                        M=self.M)
            a = params_qps[0]
            b = params_qps[1]

            print("  Parameters:")
            print(f"    k: {k}")
            print(f"    beta: {beta}")
            print(f"    a: {a}")
            print(f"    b: {b}")
            print(f"    join_times: {join_times}")

            result_data = {
                "k": k, "beta": beta,
                "a": a, "b": b,
                "join_times": join_times
            }

            # Write the results to the JSON file
            import json
            os.makedirs(os.path.dirname(json_file_path), exist_ok=True)
            with open(json_file_path, "w") as json_file:
                json.dump(result_data, json_file, indent=4)
            print(f"  Data written to {json_file_path}")

        k_param = result_data["k"]
        beta_param = result_data["beta"]
        a_param = result_data["a"]
        b_param = result_data["b"]
        print(f"  Model params: k={k_param}, beta={beta_param}, a={a_param}, b={b_param}")

        # ---- Step 4: Run HoneyBee partitioning ----
        print("Running HoneyBee logical partitioning...")
        partition_start = time.time()
        partition_assignment, comb_role_trackers = split_comb_roles_logical(
            role_to_documents_index, alpha, topk, k_param, beta_param, a_param, b_param, combination_roles_to_documents,
            comb_role_weights, single_role_weights, vector_dim,
            combination_mode=False, recall=self.desired_recall, M=self.M,
            use_cpp=self.use_cpp, use_raw_sa=self.use_raw_sa
        )
        # converted_comb_role_trackers = {
        #     comb: set(partition_roles.keys())  # Take the keys of partition_roles as the set of partition_ids
        #     for comb, partition_roles in comb_role_trackers.items()
        # }  # query plan for each combination
        data_partition_time_s = time.time() - partition_start
        StatisticTool().set_data_partition_time(data_partition_time_s)
        print(f"Partitioning completed in {data_partition_time_s:.3f}s, "
              f"{len(partition_assignment)} partitions")
        for pid, docs in sorted(partition_assignment.items()):
            print(f"  Partition {pid}: {len(docs)} documents")

        query_plan = {
            comb: [(-(pid + 1),) for pid in partition_map
                   if pid in partition_assignment and len(partition_assignment[pid]) > 0]
            for comb, partition_map in comb_role_trackers.items()
        }
        MetaUtils.save_searching_meta(
            ds.get_dataset_name(), self.strategy_type, dominant_size=1, query_plan=query_plan,
            desired_sa=self.desired_sa, supplementary_info=self.desired_recall)

        # ---- Step 5: Build query plan and dominant areas ----
        # comb_role_trackers[("role_A", "role_B")] = {
        #     0: {"role_A"},       # role_A's docs remain in partition 0
        #     1: {"role_A", "role_B"}  # role_B's docs moved to partition 1 (along with role_A's overlap)
        # }
        id_vector_dict = ds.read_data_id_to_vector_dict()
        lattice = {
            (-(pid + 1),): {did for did in doc_ids if did in id_vector_dict}
            for pid, doc_ids in partition_assignment.items() if len(doc_ids) > 0
        }
        print(f"  {len(lattice)} data areas, {len(query_plan)} query plan entries")
        MetaUtils.save_data_partition(ds.get_dataset_name(), self.strategy_type, self.dominant_size, lattice,
                                      desired_sa=self.desired_sa, supplementary_info=self.desired_recall)
        print("Building vector indices...")
        storage_start = time.time()
        dominant_areas, _ = prepare_vectors_for_storage(
            lattice, dominant_size=self.dominant_size,
            data_id_vector_map=id_vector_dict, use_cpp=self.use_cpp)
        self.ope = VecDataOperator(dataset_name=ds.get_dataset_name(), engine_type=self.engine_type)
        self.ope.store_dominant_area_knowledge_with_hnsw(
            areas=dominant_areas, strategy_type=self.strategy_type,
            dominant_size=self.dominant_size, is_plaintext_data=False,
            desired_sa=self.desired_sa, M=self.M, supplementary_info=self.desired_recall,
            use_cpp=self.use_cpp)
        print(f"  HNSW index construction time: {time.time() - storage_start:.3f}s")
        
        total_build_time_s = time.time() - fit_start_time
        print(f"Total build time: {total_build_time_s:.3f}s")
        StatisticTool().set_total_build_time(total_build_time_s)

    def create_indices(self, dataset_name):
        """
        Create HoneyBee HNSW indices from an already-saved data partition.

        The partition file stores the lattice as area -> data ids. This method
        reloads that lattice, attaches vectors from the dataset, and builds the
        same HNSW indices that fit() creates after partitioning.
        """
        ds = DATASETS[dataset_name]()
        self.dataset_name = ds.get_dataset_name()
        self.dimension = ds.get_dimension()

        lattice = MetaUtils.load_data_partition(
            self.dataset_name, self.strategy_type, self.dominant_size,
            desired_sa=self.desired_sa, supplementary_info=self.desired_recall)
        if not lattice:
            raise ValueError(f"Data partition file is empty")

        print(f"Loaded HoneyBee lattice ---")
        print(FilePathUtils.get_data_partition_file_path(self.dataset_name, self.strategy_type, self.dominant_size, desired_sa=self.desired_sa,supplementary_info=self.desired_recall))
        print(f"  {len(lattice)} nodes in the lattice")

        id_vector_dict = ds.read_data_id_to_vector_dict()

        print("Building vector indices...")
        storage_start = time.time()
        dominant_areas, _ = prepare_vectors_for_storage(
            lattice, dominant_size=self.dominant_size,
            data_id_vector_map=id_vector_dict, use_cpp=self.use_cpp)
        self.ope = VecDataOperator(dataset_name=self.dataset_name, engine_type=self.engine_type)
        self.ope.store_dominant_area_knowledge_with_hnsw(
            areas=dominant_areas, strategy_type=self.strategy_type,
            dominant_size=self.dominant_size, is_plaintext_data=False,
            desired_sa=self.desired_sa, M=self.M, supplementary_info=self.desired_recall,
            use_cpp=self.use_cpp)
        print(f"  HNSW index construction time: {time.time() - storage_start:.3f}s")

    def load_index(self, dataset):
        ds = DATASETS[dataset]()
        self.load_index_with_a_ds_object(ds)

    def load_index_with_a_ds_object(self, ds):
        self.dataset_name = ds.get_dataset_name()
        self.dimension = ds.get_dimension()
        folder_path = FilePathUtils.get_folder_path_for_indices(
            dataset_name=self.dataset_name, strategy_type=self.strategy_type, dominant_size=self.dominant_size,
            idx_type=IDX_TYPE_HNSW, desired_sa=self.desired_sa, engine_type=self.engine_type, 
            M=self.M, supplementary_info=self.desired_recall)
        if not os.path.exists(folder_path):
            raise ValueError(f"Index files not found at {folder_path}")

    def get_areas_to_retrieve(self, ac_info):
        if len(ac_info) == 1:
            return self.policy_data_area_dict[ac_info]
        areas_to_retrieve = set()
        for role in ac_info:
            role_key = (role,)
            for area in self.policy_data_area_dict[role_key]:
                area_key = tuple(area) if not isinstance(area, tuple) else area
                areas_to_retrieve.add(area_key)
        return list(areas_to_retrieve)

    def filtered_query(self, X, filter, k):
        """
        Execute filtered k-NN queries using the HoneyBee partitioned indices.

        For each query, consults the query plan to determine which partition
        indices to search, performs HNSW search on each partition index
        independently, and merges the results.
        """
        if not self.initiated_for_queries:
            self.db_engine = VectorDBEngineHNSWLIB(gpu_id=0)
            self.policy_data_area_dict = MetaUtils.load_searching_meta(
                self.dataset_name, self.strategy_type, self.dominant_size, desired_sa=self.desired_sa,
                supplementary_info=self.desired_recall)
            self.individual_ac_area_data = MetaUtils.read_single_roles_to_data_ids(self.dataset_name)
            self._hnsw_index_cache = {}
            self.initiated_for_queries = True

        StatisticTool().initiate_lists()
        rows, cols = filter.nonzero()
        filter_dict = defaultdict(list)
        for row, col in zip(rows, cols):
            filter_dict[row].append(col)

        self.res = np.full((X.shape[0], k), -1, dtype=np.int32)
        for row_id in filter_dict:
            ac_info = tuple(filter_dict[row_id])
            areas_to_retrieve = self.get_areas_to_retrieve(ac_info)
            valid_ids = MetaUtils.union_data_ids_for_roles(ac_info, self.individual_ac_area_data)

            area_indices = []
            total_index_count = 0
            for area in areas_to_retrieve:
                index_path = FilePathUtils.get_idx_file_path(
                    ac_tuple=area, strategy_type=self.strategy_type,
                    dominant_size=1, dataset_name=self.dataset_name,
                    idx_type=IDX_TYPE_HNSW, desired_sa=self.desired_sa,
                    engine_type=self.engine_type, M=self.M, supplementary_info=self.desired_recall)
                if area not in self._hnsw_index_cache:
                    self._hnsw_index_cache[area] = self.db_engine.read_an_hnsw_index(index_path, dim=self.dimension)
                index = self._hnsw_index_cache[area]
                total_index_count += index.get_current_count()
                area_indices.append((area, index))

            groundtruth_size = len(valid_ids)
            scale = total_index_count / max(groundtruth_size, k)
            if k > groundtruth_size:
                scale = scale / (k / groundtruth_size)
            
            # have to scale k and ef in honeybee otherwise the recall will be very low.
            scaled_k = int(math.ceil(k * scale))
            scaled_ef = int(math.ceil(self.ef_search * scale))

            duration = 0
            area_results = []
            for area, index in area_indices:
                idx_size = index.get_current_count()
                if total_index_count > 0: # apply the same logic as SIEVE
                    per_idx_ef = VecDataOperator.downscaled_ef_search(idx_size, total_index_count, scaled_ef, scaled_k)
                else:
                    per_idx_ef = scaled_ef
                start_time = time.time()
                distances, item_ids = self.db_engine.hnsw_search(
                    query_vector=X[row_id], index=index, k=scaled_k, efSearch=per_idx_ef)
                delta = time.time() - start_time
                result_df = pd.DataFrame({"distances": distances, "item_id": item_ids})
                area_results.append(result_df)
                duration += delta

            # I tried to use the C++ implementation of honeybee_merge_and_filter_results, but it was slower than the Python implementation with pd.
            start_time = time.time()
            if len(area_results) == 0:
                continue
            elif len(area_results) == 1:
                df = area_results[0]
            else:
                df = pd.concat(area_results, ignore_index=True)
            df = df.drop_duplicates(subset="item_id").reset_index(drop=True)
            skip_filtering = (len(valid_ids) == total_index_count)
            if not skip_filtering:
                valid_mask = np.isin(df['item_id'].values, list(valid_ids))
                df = df[valid_mask].reset_index(drop=True)
            res = df.nsmallest(k, 'distances')
            duration += time.time() - start_time

            if not res.empty:
                result_df = res.sort_values('distances', ascending=True)
                result_ids = result_df['item_id'].to_numpy(dtype=np.int64)
                if len(result_ids) < k:
                    result_ids = np.pad(result_ids, (0, k - len(result_ids)), constant_values=-1)
                self.res[row_id] = result_ids[:k]
            # StatisticTool().add_a_callback_result(min(len(res), k) / k)
            StatisticTool().add_query_time(duration)

        StatisticTool().print_statistical_results()
        MetaUtils.store_query_results(
            solution_type=self.index_name(), dataset_name=self.dataset_name, query_ac_type=self.query_ac_type,
            query_distribution=self.query_distribution, query_num=self.query_num, rankings=self.res,
            ef_search=self.ef_search, query_sensitivity=self.query_sensitivity, desired_sa=self.desired_sa, M=self.M)
        import gc
        gc.collect()

    def clear_query_cache(self):
        self._hnsw_index_cache.clear()

    def get_results(self):
        return self.res

    def __str__(self):
        return f"HoneyBee"

    def index_name(self):
        return f"honeybee"
