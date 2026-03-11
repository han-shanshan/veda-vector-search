import os
import numpy as np
from constants import AMAZON_BOOK_REVIEW_DATA_NAMES, MOVIE_LENS_DATASET_NAMES, LATTICE_CREATION_ORIGINAL, \
    HNSW_ENGINE_TYPE_HNSWLIB
from data_operators.baseline_data_processor import BaselineDataProcessor
from data_operators.data_processor import ACDataProcessor
from tools.file_name_util import FilePathUtils
from tools.meta_storage_util import MetaUtils
from tools.paraphrase_util import ParaphraseUtil
from tools.statistic_tool import StatisticTool
from vector_operators.vector_data_operator import VectorDataOperator
import random
import time
from vector_operators.vector_operator_utils import Encoder

random.seed(0)


def clean_string(input_string):
    if input_string.startswith('[') and input_string.endswith(']'):
        cleaned_string = input_string[1:-1]  # Remove the first and last characters (the square brackets)
        cleaned_string = cleaned_string.replace("'", "")
        return cleaned_string
    else:
        return input_string


def generate_a_single_query(dataset_name: str, seleted_text: str, paraphrase_util: ParaphraseUtil):
    # s = random.choice(list(area_data))

    if AMAZON_BOOK_REVIEW_DATA_NAMES[0] in dataset_name:
        # Title|categories|description|authors|publisher|review_summaries|review_texts
        accurate_description = clean_string(
            seleted_text.split("|")[2].strip())  # description; if description is nan, then choose the later cell
        if accurate_description == "nan":
            accurate_description = clean_string(seleted_text.split("|")[5].strip())
        return paraphrase_util.rephrase(accurate_description)
    else:  # movie data: get an exact value
        valid = [item.strip() for item in seleted_text.split("|") if item.strip()]
        search_val = clean_string(random.choice(valid) if valid else "search test")
        return search_val


def create_queries(data_type: str, dataset_name: str, query_num: int, ac_data_match_percent: float,
                   rephrase_type: str, ac_type: str, query_distribution: str = "all"):
    if ac_type not in ["single", "mixed"]:
        raise ValueError(f"Unimplemented ac type: {ac_type}")
    q_ac_file_path = FilePathUtils.get_queried_ac_file_path(dataset_name, query_num, ac_data_match_percent,
                                                            ac_type, query_distribution=query_distribution)
    q_text_file_path = FilePathUtils.get_query_text_file_path(dataset_name, query_num, ac_data_match_percent,
                                                              ac_type, query_distribution=query_distribution)
    q_vector_file_path = FilePathUtils.get_query_vector_file_path(dataset_name, query_num, ac_data_match_percent,
                                                                  ac_type, query_distribution)
    # print(q_ac_file_path)
    # print(q_text_file_path)
    # print(q_vector_file_path)
    # print(os.path.exists(q_ac_file_path))
    # print(os.path.exists(q_text_file_path))
    # print(os.path.exists(q_vector_file_path))
    if os.path.exists(q_ac_file_path) and os.path.exists(q_text_file_path) and os.path.exists(q_vector_file_path):
        query_acs = MetaUtils.load_queries_for_ac_list(q_ac_file_path)
        query_acs = [(item,) if isinstance(item, str) else tuple(item) if isinstance(item, list) else item for item in
                     query_acs]
        return query_acs, MetaUtils.load_query_texts(q_text_file_path), MetaUtils.load_query_vectors(q_vector_file_path)

    paraphrase_util = None
    if len(rephrase_type) > 0:
        paraphrase_util = ParaphraseUtil(rephrase_type)
    data_id_knowledge_dictionary = ACDataProcessor(data_type=data_type).get_data_id_knowledge_dictionary()
    if ac_type == "single":
        if not os.path.exists(FilePathUtils.get_individual_ac_areas_cache_file_path(dataset_name)):
            BaselineDataProcessor(data_type=data_type).create_area_file(dataset_name=dataset_name)
        areas = MetaUtils.read_individual_ac_area_data(dataset_name)
    elif ac_type == "mixed":
        areas = MetaUtils.read_abs_area_data(dataset_name=dataset_name)
    else:
        raise ValueError(f"Unsupported ac type: {ac_type}")

    full_ac_lists = list(areas.keys())
    query_texts = []

    weights = [len(k) for k in areas.keys()]
    probabilities = np.array(weights) / sum(weights)

    if query_distribution == "all":
        query_acs = list(full_ac_lists)
        query_num = len(query_acs)
    else:
        if query_num <= len(full_ac_lists):
            if query_distribution == "avg":
                query_acs = random.sample(list(full_ac_lists), query_num)  # No duplicates
            elif query_distribution == "weighted":
                indices = np.random.choice(len(full_ac_lists), size=query_num, replace=True, p=probabilities)
                query_acs = [full_ac_lists[i] for i in indices]
                # query_acs = np.random.choice(list(full_ac_lists), size=query_num, replace=False, p=probabilities)
            else:
                raise ValueError(f"Unimplemented query distribution: {query_distribution}")
        else:
            if query_distribution == "avg":
                query_acs = random.choices(list(full_ac_lists), k=query_num)  # Duplicates allowed
            elif query_distribution == "weighted":
                query_acs = random.choices(list(full_ac_lists), weights=weights, k=query_num)
            else:
                raise ValueError(f"Unimplemented query distribution: {query_distribution}")
    match_query_num = int(ac_data_match_percent * query_num)
    for i in range(len(query_acs)):
        if i < match_query_num:
            area_for_ac = areas[query_acs[i]]
        else:
            j = (i + random.choice(range(1, query_num))) % query_num
            # print(f"original ac = {query_acs[i]}, data ac = {query_acs[j]}")
            area_for_ac = areas[query_acs[j]]
        selected_text_id = random.choice(list(area_for_ac))  # randomly select an id
        # print(f"before rephrasing: {data_id_knowledge_dictionary[selected_text_id]}")
        query_text = generate_a_single_query(dataset_name=dataset_name,
                                             seleted_text=data_id_knowledge_dictionary[selected_text_id],
                                             paraphrase_util=paraphrase_util)
        # print(f"after rephrasing:  = {query_acs[i]}; {query_text}")
        query_texts.append(query_text)
    query_vectors = Encoder().generate_vectors(query_texts)
    MetaUtils.store_queries_for_ac_list(query_acs, dataset_name, query_num, ac_data_match_percent, ac_type,
                                        query_distribution=query_distribution)
    MetaUtils.store_query_text_list(query_texts, dataset_name, query_num, ac_data_match_percent, ac_type,
                                    query_distribution=query_distribution)
    MetaUtils.store_queries_for_vector_list(query_vectors, dataset_name, query_num, ac_data_match_percent, ac_type,
                                            query_distribution=query_distribution)
    query_acs = [(item,) if isinstance(item, str) else item for item in query_acs]
    return query_acs, query_texts, query_vectors


def run_searching(dataset_name: str, strategy_type: int, dominant_size: int, query_num: int, top_k: int,
                  fetch_fector: float, idx_type: str, query_acs: list, search_contents: list, is_vector: bool,
                  lattice_strategy=LATTICE_CREATION_ORIGINAL, supplementary_info=-1,
                  desired_sa=1.2, alpha=0.0, optimized_hnsw_priority_queue=True, engine_type=HNSW_ENGINE_TYPE_HNSWLIB):
    operator = VectorDataOperator(dataset_name=dataset_name, idx_type=idx_type, engine_type=engine_type)
    policy_data_area_dict = MetaUtils.load_policy_to_searching_areas_meta(dataset_name, strategy_type, dominant_size,
                                                                          lattice_strategy=lattice_strategy,
                                                                          supplementary_info=supplementary_info,
                                                                          desired_sa=desired_sa, alpha=alpha)
    policy_data_ids_dict = MetaUtils.read_policy_data_ids_dict(dataset_name)
    idx_info = MetaUtils.read_idx_area_size_info(dataset_name, strategy_type, dominant_size,
                                                 lattice_strategy=lattice_strategy,
                                                 supplementary_info=supplementary_info, desired_sa=desired_sa,
                                                 alpha=alpha)
    StatisticTool().initiate_lists()
    for i in range(len(query_acs)):
        ac_info = query_acs[i]
        areas_to_retrieve = policy_data_area_dict[ac_info]
        # areas_to_retrieve = get_query_areas_for_ac_for_bounded_nodes(ac_info, policy_data_area_dict, sorted_keys)
        operator.coordinate_search(queried_ac=ac_info, search_content=search_contents[i], dataset_name=dataset_name,
                                   strategy_type=strategy_type, dominant_size=dominant_size, is_vector=is_vector,
                                   groundtruth_data=policy_data_ids_dict[ac_info], top_k=top_k,
                                   areas_to_retrieve=areas_to_retrieve, fetch_fector=fetch_fector, idx_info=idx_info,
                                   lattice_strategy=lattice_strategy, supplementary_info=supplementary_info,
                                   desired_sa=desired_sa, optimized_hnsw_priority_queue=optimized_hnsw_priority_queue)
        # operator.search(queried_ac=ac_info, search_content=query_texts[i], dataset_name=dataset_name,
        #                 strategy_type=strategy_type, dominant_size=dominant_size, is_vector=is_vector,
        #                 groundtruth_data=policy_data_ids_dict[ac_info], top_k=top_k,
        #                 areas_to_retrieve=areas_to_retrieve, fetch_fector=fetch_fector,
        #                 idx_area_size_info=idx_area_size_info, lattice_strategy=lattice_strategy,
        #                 supplementary_info=supplementary_info, desired_sa=desired_sa, alpha=alpha)
    StatisticTool().print_statistical_results()


def get_query_areas_for_ac_for_bounded_nodes(ac_info, policy_data_area_dict, sorted_keys):
    areas_to_retrieve = None
    if ac_info in policy_data_area_dict:
        areas_to_retrieve = policy_data_area_dict[ac_info]
    else:
        cache = set()
        for k in sorted_keys:
            if all(role in ac_info for role in k) and any(x not in cache for x in k):
                if not areas_to_retrieve:
                    areas_to_retrieve = policy_data_area_dict[k]
                else:
                    areas_to_retrieve = areas_to_retrieve + tuple([x for x in policy_data_area_dict[k]
                                                                   if x not in areas_to_retrieve])
                cache = cache | set(k)
            if len(cache) == len(ac_info):
                break
    if not areas_to_retrieve:
        raise ValueError(f"Fail to find areas for {ac_info}")
    return areas_to_retrieve


def run_searching_for_baselines(dataset_name: str, strategy_type: int, top_k: int, idx_type: str,
                                query_acs: list, q_contents: list, fetch_factor: float, is_vector: bool):
    operator = VectorDataOperator(dataset_name=dataset_name, idx_type=idx_type)
    individual_ac_area_data = MetaUtils.read_individual_ac_area_data(dataset_name)
    # for ac in individual_ac_area_data:
    #     print(f"ac = {ac}, len = {len(individual_ac_area_data[ac])}")
    # exit(0)
    StatisticTool().initiate_lists()
    # for i in range(len(query_acs)):
    for i in range(len(query_acs)):
        ac_info = query_acs[i]
        # ######### for testing: specify a query
        # ac_info = ('Category_19',)
        # ac_info = ('Category_43', )
        # i = query_acs.index(ac_info)
        # print(f"=========x = {x}========")
        res = operator.search_for_baseline_methods(q_content=q_contents[i], queried_ac=ac_info, top_k=top_k,
                                                   dataset_name=dataset_name, strategy_type=strategy_type,
                                                   individual_ac_area_data=individual_ac_area_data,
                                                   fetch_factor=fetch_factor, is_vector=is_vector)
    StatisticTool().print_statistical_results()
