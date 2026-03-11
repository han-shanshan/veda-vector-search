import math
import pandas as pd
from constants import IDX_TYPE_FLAT, IDX_TYPE_HNSW, LATTICE_CREATION_ORIGINAL, DEFAULT_EF_SEARCH, \
    HNSW_ENGINE_TYPE_HNSWLIB, HNSW_ENGINE_TYPE_FAISS
from data_operators.data_reader import DataReader
from tools.file_name_util import FilePathUtils
from tools.meta_storage_util import MetaUtils
from tools.query_plan_util import get_area_size
from tools.statistic_tool import StatisticTool
from vector_operators.db_engines.vector_db_engine_faiss import VectorDBEngineFaiss
import time
import heapq
from vector_operators.db_engines.vector_db_engine_hnswlib import VectorDBEngineHNSWLIB

RANDOM_SEED = 0


class VectorDataOperator:
    def __init__(self, dataset_name, engine_type, idx_type=IDX_TYPE_HNSW, gpu_id=0):
        self.dataset_name = dataset_name
        self.dataset_ids = []
        # self.vdb_ope = VectorDBOperator(idx_type, gpu_id=gpu_id)
        if idx_type in [IDX_TYPE_FLAT, IDX_TYPE_HNSW]:
            self.dominant_idx_type = idx_type
            self.leftover_idx_type = IDX_TYPE_FLAT
        self.engine_type = engine_type
        if engine_type == "faiss":
            self.db_engine = VectorDBEngineFaiss(gpu_id=gpu_id)
        elif engine_type == "hnswlib":
            self.db_engine = VectorDBEngineHNSWLIB(gpu_id=gpu_id)

    def store_dominant_area_knowledge(self, areas, strategy_type, dominant_size,
                                      lattice_strategy=LATTICE_CREATION_ORIGINAL, supplementary_info=-1,
                                      desired_sa=1.0, alpha=0.0):
        import gc
        for k in areas.keys():
            idx_file_path = FilePathUtils.get_idx_file_path(ac_tuple=k, dataset_name=self.dataset_name,
                                                            strategy_type=strategy_type, dominant_size=dominant_size,
                                                            idx_type=self.dominant_idx_type,
                                                            lattice_strategy=lattice_strategy,
                                                            supplementary_info=supplementary_info,
                                                            desired_sa=desired_sa, alpha=alpha,
                                                            engine_type=self.engine_type)
            print(f"idx_file_path = {idx_file_path}")
            self.db_engine.store_data_to_hnsw_index(idx_file_path=idx_file_path, data_list=list(areas[k].values()),
                                                    is_plaintext_data=True, data_ids=list(areas[k].keys()))

            gc.collect()
            MetaUtils.store_data_in_a_dominant_area(area_name=k, area_data=areas[k], dataset_name=self.dataset_name,
                                                    strategy_type=strategy_type, dominant_size=dominant_size,
                                                    lattice_creation_strategy=lattice_strategy,
                                                    supplementary_info=supplementary_info,
                                                    desired_sa=desired_sa, alpha=alpha)
            gc.collect()


    def store_leftover_area_knowledge(self, leftover_data, strategy_type, dominant_size,
                                      lattice_strategy=LATTICE_CREATION_ORIGINAL, supplementary_info=-1,
                                      desired_sa=1.0, alpha=0.0):
        # print(f"type: {type(leftover_data)}")
        leftover_ids = dict()
        for k in leftover_data.keys():
            idx_file_path = FilePathUtils.get_idx_file_path(k, dataset_name=self.dataset_name,
                                                            strategy_type=strategy_type, dominant_size=dominant_size,
                                                            idx_type=self.leftover_idx_type,
                                                            lattice_strategy=lattice_strategy,
                                                            supplementary_info=supplementary_info,
                                                            desired_sa=desired_sa)
            self.db_engine.store_leftover_data_as_vectors(idx_file_path=idx_file_path,
                                                          data_list=list(leftover_data[k].values()),
                                                          is_plaintext_data=True)
            leftover_ids[k] = list(leftover_data[k].keys())
        MetaUtils.store_leftover_area_data(leftover_data_ids=leftover_ids, dataset_name=self.dataset_name,
                                           strategy_type=strategy_type, dominant_size=dominant_size,
                                           lattice_strategy=lattice_strategy, supplementary_info=supplementary_info,
                                           desired_sa=desired_sa, engine_type=self.engine_type)
        import gc
        gc.collect()

    def search_on_hnsw_index(self, q_content, index, is_vector, output_size, efsearch=100, plaintext_data=None):
        return self.db_engine.hnsw_search(q_content, plaintext_data=plaintext_data, index=index,
                                          is_vector=is_vector, k=output_size, efSearch=efsearch)

    def search_in_vector_db_with_merged_index(self, query_text, plaintext_data_df, index, output_size, is_vector):
        results = self.db_engine.leftover_search(search_content=query_text, index=index,
                                                 plaintext_data_df=plaintext_data_df, is_vector=is_vector,
                                                 k=output_size)
        return results

    @staticmethod
    def get_area_query_size(ac, total_fetch_num, groundtruth_size, idx_area_size_info):
        area_query_size = -1
        for (temp_ac, temp_ac_size) in idx_area_size_info[ac]:
            if temp_ac == ac:
                area_query_size = int(math.ceil(total_fetch_num * (temp_ac_size / groundtruth_size)))
                break
        return area_query_size

    @staticmethod
    def get_retrieval_size_for_hnsw(queried_ac, node_ac, k, idx_info):
        node_size = get_area_size(idx_info[node_ac])
        pure_size = 0
        for (temp_ac, temp_ac_size) in idx_info[node_ac]:
            if any(r in temp_ac for r in queried_ac):
                pure_size += temp_ac_size
        return math.ceil(k * node_size / pure_size)

    def search(self, queried_ac, search_content: str, top_k: int, dataset_name: str, strategy_type: int,
               dominant_size: int, groundtruth_data: set, areas_to_retrieve: list, fetch_fector: float,
               idx_area_size_info: dict, is_vector: bool, lattice_strategy=LATTICE_CREATION_ORIGINAL,
               supplementary_info=-1, desired_sa=1.0, alpha=0.0):
        dominant_area_results = []
        leftover_idx = None
        leftover_data_dict = MetaUtils.read_leftover(dataset_name=dataset_name, strategy_type=strategy_type,
                                                     dominant_size=dominant_size, lattice_strategy=lattice_strategy,
                                                     supplementary_info=supplementary_info,
                                                     desired_sa=desired_sa, alpha=alpha)
        leftover_data_ids = []
        total_fetch_num = math.ceil(fetch_fector * top_k)

        for ac in areas_to_retrieve:
            area_size = get_area_size(idx_area_size_info[ac])
            if area_size >= dominant_size:
                # output_size = self.get_area_query_size(ac, total_fetch_num, groundtruth_size, idx_area_size_info)
                output_size = self.get_retrieval_size_for_hnsw(queried_ac, node_ac=ac, k=total_fetch_num,
                                                               idx_info=idx_area_size_info)

                index_path = FilePathUtils.get_idx_file_path(ac_tuple=ac, strategy_type=strategy_type,
                                                             dominant_size=dominant_size, dataset_name=dataset_name,
                                                             idx_type=self.dominant_idx_type,
                                                             lattice_strategy=lattice_strategy,
                                                             supplementary_info=supplementary_info,
                                                             desired_sa=desired_sa, alpha=alpha,
                                                             engine_type=self.engine_type)
                plaintext_file_path = FilePathUtils.get_data_file_path(ac_tuple=ac, strategy_type=strategy_type,
                                                                       dominant_size=dominant_size,
                                                                       dataset_name=dataset_name,
                                                                       lattice_strategy=lattice_strategy,
                                                                       supplementary_info=supplementary_info,
                                                                       desired_sa=desired_sa, alpha=alpha)
                if index_path is None:
                    raise Exception(f"index is {index_path}")
                df = DataReader().read_data_from_file(plaintext_file_path)
                index = self.db_engine.read_an_hnsw_index(index_path)
                result_df = self.search_on_hnsw_index(search_content, index, is_vector, output_size,
                                                      efsearch=DEFAULT_EF_SEARCH, plaintext_data=df)
                dominant_area_results.append(result_df)
            else:
                idx_path = FilePathUtils.get_idx_file_path(ac_tuple=ac, strategy_type=strategy_type,
                                                           dominant_size=dominant_size, dataset_name=dataset_name,
                                                           lattice_strategy=lattice_strategy,
                                                           supplementary_info=supplementary_info,
                                                           idx_type=self.leftover_idx_type,
                                                           desired_sa=desired_sa, alpha=alpha)
                leftover_idx = self.merge_index(leftover_idx, idx_path)
                leftover_data_ids = leftover_data_ids + list(leftover_data_dict[ac])
        leftover_df = None
        if leftover_idx:  # need to search in leftover data
            # retrieve_size = int(math.ceil(total_fetch_num * (len(leftover_data_ids) / groundtruth_size)))
            retrieve_size = total_fetch_num
            leftover_df = self.search_in_vector_db_with_merged_index(search_content, output_size=retrieve_size,
                                                                     index=leftover_idx,
                                                                     plaintext_data_df=pd.DataFrame({
                                                                         'id': leftover_data_ids, }),
                                                                     is_vector=is_vector)
            # 'info': leftover_data_values
            del leftover_idx
        # StatisticTool().add_a_big_idx_counter(big_idx_counter)
        # StatisticTool().add_a_big_idx_counter(len(dominant_area_results))
        start_time = time.time()
        # res = self.filter_and_merge_query_results(leftover_df=leftover_df,
        #                                           dominant_area_results=[results_in_big_indices], top_k=top_k,
        #                                           policy_data_id_set=groundtruth_data)
        res = self.filter_and_merge_query_results(leftover_df=leftover_df,
                                                  dominant_area_results=dominant_area_results, top_k=top_k,
                                                  policy_data_id_set=groundtruth_data)
        end_time = time.time()
        StatisticTool().add_filter_time(end_time - start_time)
        # avg_running_time = (end_time - start_time) / len(query_acs)  # * 1000  # Convert to milliseconds
        return res

    def coordinate_search(self, queried_ac, search_content: str, top_k: int, dataset_name: str, strategy_type: int,
                          dominant_size: int, groundtruth_data: set, areas_to_retrieve: list,
                          fetch_fector: float, idx_info: dict, is_vector: bool, lattice_strategy=LATTICE_CREATION_ORIGINAL,
                          supplementary_info=-1, desired_sa=1.0, alpha=0.0, optimized_hnsw_priority_queue=True):
        leftover_idx = None
        leftover_data_dict = MetaUtils.read_leftover(dataset_name=dataset_name, strategy_type=strategy_type,
                                                     dominant_size=dominant_size, lattice_strategy=lattice_strategy,
                                                     supplementary_info=supplementary_info,
                                                     desired_sa=desired_sa, alpha=alpha)
        leftover_data_ids = []
        min_heap = []
        hnsw_indices = []
        hnsw_plaintexts = []
        hnsw_output_sizes = []
        seen_ids = set()
        for ac in areas_to_retrieve:
            area_size = get_area_size(idx_info[ac])
            if area_size >= dominant_size:
                index_path = FilePathUtils.get_idx_file_path(ac_tuple=ac, strategy_type=strategy_type,
                                                             dominant_size=dominant_size, dataset_name=dataset_name,
                                                             idx_type=self.dominant_idx_type,
                                                             lattice_strategy=lattice_strategy,
                                                             supplementary_info=supplementary_info,
                                                             desired_sa=desired_sa, alpha=alpha,
                                                             engine_type=self.engine_type)
                plaintext_file_path = FilePathUtils.get_data_file_path(ac_tuple=ac, strategy_type=strategy_type,
                                                                       dominant_size=dominant_size,
                                                                       dataset_name=dataset_name,
                                                                       lattice_strategy=lattice_strategy,
                                                                       supplementary_info=supplementary_info,
                                                                       desired_sa=desired_sa, alpha=alpha)
                if index_path is None:
                    raise Exception(f"index is {index_path}")
                index = self.db_engine.read_an_hnsw_index(index_path)
                df = DataReader().read_data_from_file(plaintext_file_path)
                output_size = self.get_retrieval_size_for_hnsw(queried_ac, node_ac=ac, k=top_k, idx_info=idx_info)
                hnsw_output_sizes.append(output_size)
                hnsw_indices.append(index)
                hnsw_plaintexts.append(df)
            else:
                # print(f"    leftover: {ac} - {area_size}")
                idx_path = FilePathUtils.get_idx_file_path(ac_tuple=ac, strategy_type=strategy_type,
                                                           dominant_size=dominant_size, dataset_name=dataset_name,
                                                           lattice_strategy=lattice_strategy,
                                                           supplementary_info=supplementary_info,
                                                           idx_type=self.leftover_idx_type, desired_sa=desired_sa,
                                                           alpha=alpha)
                leftover_idx = self.merge_index(leftover_idx, idx_path)
                leftover_data_ids = leftover_data_ids + list(leftover_data_dict[ac])
        total_result_size, total_checked_size = 0, 0
        is_leftover_existing = False
        start_time = time.time()
        if leftover_idx:  # need to search in leftover data
            is_leftover_existing = True
            leftover_df = self.search_in_vector_db_with_merged_index(search_content, output_size=top_k,
                                                                     index=leftover_idx,
                                                                     plaintext_data_df=pd.DataFrame({
                                                                         'id': leftover_data_ids, }),
                                                                     is_vector=is_vector)
            total_result_size += len(leftover_df)
            total_checked_size += len(leftover_df)
            for dist, ann, rid in zip(leftover_df['distances'], leftover_df['ann'], leftover_df['id']):
                if ann not in seen_ids:
                    heapq.heappush(min_heap, (dist, ann, rid))
                    seen_ids.add(ann)
                if len(min_heap) > top_k:
                    heapq.heappop(min_heap)  # keep only top-k smallest
            del leftover_idx
        efsearch = DEFAULT_EF_SEARCH
        if optimized_hnsw_priority_queue:
            x = len(hnsw_indices)
            if is_leftover_existing:
                x += 1  # + 1 for leftover idx
            efsearch = int(math.ceil(DEFAULT_EF_SEARCH / x))
        for i in range(len(hnsw_indices)):
            output_size = top_k  # hnsw_output_sizes[i]
            # output_size = self.get_retrieval_size_for_hnsw(queried_ac, node_ac=hnsw_acs[i],
            #                                                total_fetch_num=total_fetch_num,
            #                                                idx_area_size_info=idx_area_size_info)
            big_df = self.search_on_hnsw_index(q_content=search_content, index=hnsw_indices[i], is_vector=is_vector,
                                               output_size=output_size, plaintext_data=hnsw_plaintexts[i],
                                               efsearch=math.ceil(efsearch * output_size / top_k))
            if self.engine_type == HNSW_ENGINE_TYPE_HNSWLIB:
                index_data_num = hnsw_indices[i].get_current_count()
            elif self.engine_type == HNSW_ENGINE_TYPE_FAISS:
                index_data_num = hnsw_indices[i].ntotal
            else:
                raise ValueError(f"Wrong engine type: {self.engine_type}")
            total_result_size += min(hnsw_output_sizes[i], index_data_num)  # len(big_df)
            if not big_df.empty:
                for dist, ann, rid in zip(big_df['distances'], big_df['ann'], big_df['id']):
                    total_checked_size += 1
                    if len(min_heap) == top_k and dist > heapq.nlargest(1, min_heap)[0][0]:
                        break
                    if rid in groundtruth_data and ann not in seen_ids:
                        heapq.heappush(min_heap, (dist, ann, rid))
                        seen_ids.add(ann)
                        if len(min_heap) > top_k:
                            heapq.heappop(min_heap)  # keep only top-k smallest
        results = pd.DataFrame(list(min_heap), columns=['distances', 'ann', 'id'])
        delta = time.time() - start_time
        StatisticTool().add_checked_percentage(total_checked_size / total_result_size)
        StatisticTool().add_a_callback_result(min(len(min_heap), top_k) / top_k)
        StatisticTool().add_query_time(delta)
        return results

    def search_for_baseline_methods(self, q_content: str, queried_ac,
                                    top_k: int, dataset_name: str, strategy_type: int,
                                    individual_ac_area_data: dict, fetch_factor: float, is_vector: bool):
        desired_policy_data = set()
        res = None
        id_to_cat = {}
        # id_to_cat = {id_: cat for cat, ids in individual_ac_area_data.items() for id_ in ids}
        for cat, ids in individual_ac_area_data.items():
            for rid in ids:
                if rid not in id_to_cat.keys():
                    id_to_cat[rid] = []
                if cat not in id_to_cat[rid]:
                    id_to_cat[rid].append(cat)
        if strategy_type == 111:
            for role in queried_ac:  # todo: compute output size when ac policy contains multiple roles
                desired_policy_data = desired_policy_data.union(set(individual_ac_area_data[role]))
            role = ("general",)
            if not is_vector:
                ac_part = ','.join(queried_ac) if len(queried_ac) > 1 else queried_ac[
                    0]  # Category_1,Category_4
                q_content = f"{ac_part} | {q_content}"
            # print(f"query text - {query_text}")
            # output_size = int(math.ceil(fetch_factor * top_k * data_size / len(desired_policy_data)))
            index_path = FilePathUtils.get_idx_file_path(ac_tuple=role, strategy_type=strategy_type,
                                                         dominant_size=-1, dataset_name=dataset_name,
                                                         idx_type=self.dominant_idx_type,
                                                         engine_type=self.engine_type)
            plaintext_file_path = FilePathUtils.get_data_file_path(ac_tuple=role, strategy_type=strategy_type,
                                                                   dominant_size=-1, dataset_name=dataset_name)
            if index_path is None:
                raise Exception(f"index is {index_path}")
            plaintext_data = DataReader().read_data_from_file(plaintext_file_path)
            index = self.db_engine.read_an_hnsw_index(index_path)
            start_time = time.time()
            df = self.search_on_hnsw_index(q_content=q_content, index=index, is_vector=is_vector,
                                           output_size=top_k, plaintext_data=plaintext_data, efsearch=top_k)
            res = df[df['id'].isin(desired_policy_data)].drop_duplicates(subset="id").reset_index(drop=True)
            # print(df.to_string())
            # StatisticTool().add_a_callback_result(min(len(res), top_k) / top_k)
            duration = time.time() - start_time
            StatisticTool().add_query_time(duration)
        elif strategy_type == 222:
            duration = 0
            area_results = []
            for role in queried_ac:
                index_path = FilePathUtils.get_idx_file_path(ac_tuple=(role,), strategy_type=strategy_type,
                                                             dominant_size=-1, dataset_name=dataset_name,
                                                             idx_type=self.dominant_idx_type,
                                                             engine_type=self.engine_type)
                plaintext_file_path = FilePathUtils.get_data_file_path(ac_tuple=(role,), strategy_type=strategy_type,
                                                                       dominant_size=-1, dataset_name=dataset_name)
                if index_path is None:
                    raise Exception(f"index is {index_path}")
                plaintext_data = DataReader().read_data_from_file(plaintext_file_path)
                index = self.db_engine.read_an_hnsw_index(index_path)
                start_time = time.time()
                result_df = self.search_on_hnsw_index(q_content=q_content, index=index, is_vector=is_vector,
                                                      output_size=int(math.ceil(fetch_factor * top_k)),
                                                      plaintext_data=plaintext_data)
                area_results.append(result_df)
                delta = time.time() - start_time
                duration = duration + delta
            start_time = time.time()
            if len(area_results) == 1:
                res = area_results[0]
            else:
                df = pd.concat(area_results).drop_duplicates()
                df = df.reset_index(drop=True).drop_duplicates()
                res = df.nsmallest(top_k, 'distances')  # Get top-k results based on 'distances'
            duration = duration + time.time() - start_time
            StatisticTool().add_a_callback_result(min(len(res), top_k) / top_k)
            StatisticTool().add_query_time(duration)
        return res

    @staticmethod
    def filter_and_merge_query_results(leftover_df: pd.DataFrame, dominant_area_results: list, top_k: int,
                                       policy_data_id_set: set):
        # if len(dominant_area_results) == 0:
        #     return leftover_df
        dominant_area_results.append(leftover_df)
        return VectorDataOperator.filter_query_result(dominant_area_results, policy_data_id_set, top_k)

    @staticmethod
    def filter_query_result(area_results, policy_data_id_set, top_k):
        df = pd.concat(area_results).drop_duplicates()
        df = df[df['id'].isin(policy_data_id_set)]
        df = df.reset_index(drop=True).drop_duplicates()
        StatisticTool().add_a_callback_result(min(len(df), top_k) / top_k)
        return df.nsmallest(top_k, 'distances')  # Get top-k results based on 'distances'

    def merge_index(self, index, to_merge_idx_path):
        to_merge_idx = self.db_engine.read_a_leftover_index(to_merge_idx_path)
        if not index:
            return to_merge_idx
        index.merge_from(to_merge_idx)
        return index
