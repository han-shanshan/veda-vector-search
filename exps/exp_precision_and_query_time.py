import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from constants import IDX_TYPE_HNSW, HNSW_ENGINE_TYPE_HNSWLIB
from pipeline.search import create_queries, run_searching, run_searching_for_baselines
from tools.file_name_util import FilePathUtils
from tools.meta_storage_util import MetaUtils
from datetime import datetime

ITE_NUM = 5


def evaluate_vary_sa_for_single_and_mixed_queries(query_num, is_vector):
    ac_data_match_percentage = 0.5
    data_type = "amazon-books-reviews"
    evaluate_vary_sa(data_type, query_num, ac_data_match_percentage, ac_type="single", query_distribution="avg",
                     is_vector=is_vector, query_engine=HNSW_ENGINE_TYPE_HNSWLIB)
    # evaluate_vary_sa(data_type, query_num, ac_data_match_percentage, ac_type="mixed", query_distribution="all",
    #                  is_vector=is_vector)


def evaluate_vary_sa(data_type, query_num, ac_data_match_percentage, ac_type, query_distribution, is_vector,
                     query_engine=HNSW_ENGINE_TYPE_HNSWLIB, optimized_hnsw_priority_queue=True):
    idx_type = IDX_TYPE_HNSW
    fetch_factor = 1.0
    dominant_size = 3000
    for desired_category_num in [50]:
        for strategy_type in [82]:  #[70, 73, 74, 75]:
            for desired_sa in [1.1]:
                dataset_name = FilePathUtils.get_dataset_name(data_type=data_type, category_num=desired_category_num)
                query_distribution = get_query_distribution(ac_type, desired_category_num, query_distribution, query_num)
                query_acs, query_texts, query_vectors = create_queries(data_type="amazon-books-reviews",
                                                                       dataset_name=dataset_name,
                                                                       query_num=query_num,
                                                                       ac_data_match_percent=ac_data_match_percentage,
                                                                       rephrase_type="summarization", ac_type=ac_type,
                                                                       query_distribution=query_distribution)
                if is_vector:
                    query_contents = query_vectors
                else:
                    query_contents = query_texts
                print(
                    f"\n {len(query_acs)} {dataset_name}: S{strategy_type}, Dominant size: {dominant_size}), "
                    f"fetch factor: {fetch_factor}, ac_match_percentage{ac_data_match_percentage}, ac_type = {ac_type},"
                    f"sa = {desired_sa}, distribution={query_distribution}, is vector = {is_vector}")
                for i in range(ITE_NUM):
                    run_searching(dataset_name=dataset_name, strategy_type=strategy_type, dominant_size=dominant_size,
                                  query_num=query_num, idx_type=idx_type, query_acs=query_acs,
                                  search_contents=query_contents, fetch_fector=fetch_factor, top_k=10,
                                  desired_sa=desired_sa, is_vector=is_vector,
                                  optimized_hnsw_priority_queue=optimized_hnsw_priority_queue)

if __name__ == '__main__':
    evaluate_vary_sa_for_single_and_mixed_queries(query_num=50, is_vector=True)
