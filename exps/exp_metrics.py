import math

from constants import AMAZON_BOOK_REVIEW_DATA_NAMES, MOVIE_LENS_DATASET_NAMES
from data_operators.baseline_data_processor import BaselineDataProcessor
from data_operators.data_processor import ACDataProcessor
from data_operators.data_reader import DataReader
from pipeline.prepare_vector_storage import run_strategy, compute_estimated_query_cost
from strategies.strategy_utils import CONSTANT_IN_COST_FUNCTION
from tools.file_name_util import FilePathUtils
from tools.meta_storage_util import MetaUtils
from datetime import datetime
import sys
from tools.statistic_tool import StatisticTool

# sys.stdout = open(
#     f"./running_logs/metrics_{datetime.now().strftime('%m-%d_%H-%M-%S')}.log", 'a')


def evaluate(dataset_name: str, strategy_type: int, dominant_size: int, desired_sa=1.1, alpha=0.0):
    # get_category_user_mapping("../data/ml-latest-small", k=5)
    # abs_area = MetaUtils.read_abs_area_data(dataset_name=dataset_name)
    # print(f"    original area num: {len(abs_area.keys())}")
    ##########################################################
    lattice = run_strategy(dataset_name, dominant_size, strategy_type, desired_sa=desired_sa, alpha=alpha)
    # StatisticTool().plot_abs_areas(abs_areas=lattice)
    policy_data_area_dict = MetaUtils.load_policy_to_searching_areas_meta(dataset_name, strategy_type, dominant_size,
                                                                          desired_sa=desired_sa, alpha=alpha)
    area_size_dict = MetaUtils.load_area_size_dict(dataset_name=dataset_name, strategy_type=strategy_type,
                                                   dominant_size=dominant_size, desired_sa=desired_sa, alpha=alpha)
    ##########################################################
    policy_data_ids_dict = MetaUtils.read_policy_data_ids_dict(dataset_name)
    individual_ac_area_data = MetaUtils.read_individual_ac_area_data(dataset_name)
    evaluate_authorization_relevance(policy_data_area_dict, area_size_dict, policy_data_ids_dict,
                                     searching_acs=policy_data_ids_dict.keys(), ac_type="mixed")
    individual_searching_acs = [(key,) for key in list(individual_ac_area_data.keys())]
    evaluate_authorization_relevance(policy_data_area_dict, area_size_dict, policy_data_ids_dict,
                                     searching_acs=individual_searching_acs, ac_type="single")
    evaluate_coverage(dominant_size, policy_data_area_dict, area_size_dict, lattice, policy_data_ids_dict,
                      searching_acs=policy_data_ids_dict.keys(), ac_type="mixed")
    evaluate_coverage(dominant_size, policy_data_area_dict, area_size_dict, lattice, policy_data_ids_dict,
                      searching_acs=individual_searching_acs, ac_type="single")
    evaluate_storage(dataset_name, dominant_size, area_size_dict=area_size_dict)


def evaluate_baselines(dataset_name: str):
    # Load all possible role combinations on the dataset; here the strategies generate the same searching key (i,e,,
    # ad policies; so we can select any of the strategies. We choose S1)
    dominant_size = 3000  # MetaUtils.get_dominant_sizes(dominant_size_params=[0.05], dataset_name=dataset_name)[0]
    # todo: change to ex lattice
    policy_to_searching_areas_meta = MetaUtils.load_policy_to_searching_areas_meta(dataset_name, 64,
                                                                                   dominant_size=dominant_size,
                                                                                   desired_sa=1.1)
    mixed_role_searching_acs = list(policy_to_searching_areas_meta.keys())
    individual_ac_area_data = MetaUtils.read_individual_ac_area_data(dataset_name)
    single_role_searching_acs = list(individual_ac_area_data.keys())
    print(f"single_role_searching_acs = {single_role_searching_acs}")
    single_role_searching_acs = [(ac,) if isinstance(ac, str) else ac for ac in single_role_searching_acs]
    policy_data_ids_dict = MetaUtils.read_policy_data_ids_dict(dataset_name)
    data_size = len(set().union(*individual_ac_area_data.values()))  # Count distinct values using set union
    # total_cost_with_constants_with_impure = 0
    # for ac in individual_ac_area_data.keys():
    #     total_cost_with_constants_with_impure = total_cost_with_constants_with_impure \
    #                                             + math.log2(data_size + 1) \
    #                                             + CONSTANT_IN_COST_FUNCTION * (data_size / len(individual_ac_area_data[ac]))
    # print(f"Estimated avg query cost estimated with constants with impure: "
    #       f"{total_cost_with_constants_with_impure / len(single_role_searching_acs)}")
    print(f"evaluate mixed queries...")
    baseline_metrics(data_size, individual_ac_area_data, searching_acs=mixed_role_searching_acs,
                     policy_data_ids_dict=policy_data_ids_dict, ac_type="mixed")
    print(f"evaluate single queries...")
    baseline_metrics(data_size, individual_ac_area_data, searching_acs=single_role_searching_acs,
                     policy_data_ids_dict=policy_data_ids_dict, ac_type="single")


def baseline_metrics(data_size, individual_ac_area_data, searching_acs, policy_data_ids_dict, ac_type):
    total_prefilter_acc = 0  # S222
    total_acc_postfiltering = 0  # S111
    for searching_ac in searching_acs:
        prefiltering_query_size = 0
        for area_name in searching_ac:
            prefiltering_query_size += len(individual_ac_area_data[area_name])
        total_prefilter_acc = total_prefilter_acc + len(policy_data_ids_dict[searching_ac]) / prefiltering_query_size
        total_acc_postfiltering = total_acc_postfiltering + len(policy_data_ids_dict[searching_ac]) / data_size
    print(f"    datasize = {data_size}")
    print(
        f"    S222-prefiltering - {ac_type} roles - authorization relevance: {total_prefilter_acc / len(searching_acs)}")
    print(
        f"    S222-prefiltering - {ac_type} roles - coverage: {total_prefilter_acc / len(searching_acs)}")  # accuracy = coverage in this case
    print(f"    original: {data_size} data points")
    print(
        f"    S222-prefiltering - {ac_type} roles - storage overhead:  {sum(len(value) for value in individual_ac_area_data.values()) / data_size}")
    print(
        f"    S222-prefiltering - {ac_type} roles - storage:  {sum(len(value) for value in individual_ac_area_data.values())}")
    print(
        f"    S111-postfiltering - {ac_type} roles - authorization relevance (postfiltering): {total_acc_postfiltering / len(searching_acs)}")
    print(f"    S111-postfiltering{ac_type} roles - coverage: 1.0")
    print(f"    S111-postfiltering{ac_type} roles - storage overhead:  1.0")


def evaluate_coverage(dominant_size, policy_data_area_dict, area_size_dict, merging_areas, policy_data_ids_dict,
                      searching_acs, ac_type="mixed"):
    coverage_sum = 0
    for query_ac in searching_acs:
        leftover_data = set()
        big_area_data = set()
        for area_name in policy_data_area_dict[query_ac]:
            if area_size_dict[area_name] >= dominant_size:
                big_area_data = big_area_data.union(merging_areas[area_name])
            else:
                leftover_data = leftover_data.union(merging_areas[area_name])
        coverage_sum = coverage_sum + len(policy_data_ids_dict[query_ac].intersection(big_area_data)) / len(
            policy_data_ids_dict[query_ac])
    print(f"    {ac_type} roles - coverage: {coverage_sum / len(searching_acs)}")


def evaluate_authorization_relevance(policy_data_area_dict, area_size_dict, policy_data_ids_dict, searching_acs,
                                     ac_type):
    total_acc = 0
    # print(f"searchign acs = {searching_acs}")
    for query_ac in searching_acs:
        counter = 0
        for area_name in policy_data_area_dict[query_ac]:
            counter += area_size_dict[area_name]
        total_acc = total_acc + len(policy_data_ids_dict[query_ac]) / counter
    print(f"    {ac_type} roles - authorization relevance: {total_acc / len(searching_acs)}")


def evaluate_storage(dataset_name, dominant_size, area_size_dict):
    from constants import MOVIE_LENS_DATASET_NAMES
    if dataset_name in MOVIE_LENS_DATASET_NAMES:
        data_subset_type = "movies"
        id_col = "movieId"
        data_type = dataset_name
    elif AMAZON_BOOK_REVIEW_DATA_NAMES[0] in dataset_name:
        data_subset_type = "books_data"
        id_col = "book_id"
        data_type = AMAZON_BOOK_REVIEW_DATA_NAMES[0]
    else:
        raise ValueError(f"Unimplemented data type: {dataset_name}")

    data = DataReader().read_category_ids_data(data_type, data_subset_type)
    total_num = 0
    id_set = set()
    for ids in data[id_col]:
        total_num += len(ids)
        id_set = id_set | set(ids)
    dominant_area_num = 0
    small_area_num = 0
    total_data_num_in_small_areas = 0
    total_data_num_in_big_areas = 0
    for key in area_size_dict.keys():
        if area_size_dict[key] >= dominant_size:
            dominant_area_num += 1
            total_data_num_in_big_areas += area_size_dict[key]
        else:
            small_area_num += 1
            total_data_num_in_small_areas += area_size_dict[key]
    print(f"    big areas: {dominant_area_num}; small areas: {small_area_num}")
    print(f"    leftover data = {total_data_num_in_small_areas}")
    print(f"    indexed data = {total_data_num_in_big_areas}")
    print(f"    original: {len(id_set)} data points")
    print(f"    storage overhead: {(total_data_num_in_big_areas + total_data_num_in_small_areas) / len(id_set)}")


def evaluate_strategies_vary_category_num_amazon_data():
    data_type = "amazon-books-reviews"
    desired_sa = 1.025
    dominant_size = 3000
    data_processor = ACDataProcessor(data_type)
    for strategy_type in [53, 58]:  # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 21, 26]:
        for desired_category_num in [10, 30, 50, 70, 100]:
            data_processor.build_exclusive_lattice_file(desired_category_num=desired_category_num)
            dataset_name = FilePathUtils.get_dataset_name(data_type=data_type, category_num=desired_category_num)
            print(f"dataset: {dataset_name}, category # = {desired_category_num}, strategy S{strategy_type}, "
                  f"dominant size:  {dominant_size}, desired sa = {desired_sa}")
            evaluate(dataset_name=dataset_name, strategy_type=strategy_type, dominant_size=dominant_size,
                     desired_sa=desired_sa)


def evaluate_strategies_vary_dominant_size_amazon_data():
    data_type = "amazon-books-reviews"
    desired_category_num = 50
    desired_sa = 1.0
    dominant_size_params = [0.01, 0.03, 0.05, 0.07]
    for strategy_type in [1, 2, 27]:  # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 21, 26]:
        data_processor = ACDataProcessor(data_type)
        data_processor.build_exclusive_lattice_file(desired_category_num=desired_category_num)
        dataset_name = FilePathUtils.get_dataset_name(data_type=data_type,
                                                      category_num=desired_category_num)
        for dominant_size_param in dominant_size_params:
            dominant_size = \
                MetaUtils.get_dominant_sizes(dominant_size_params=[dominant_size_param], dataset_name=dataset_name)[0]
            print(f"dataset: {dataset_name}, category # = {desired_category_num}, strategy S{strategy_type}, "
                  f"dominant size ({dominant_size_param}L):  {dominant_size}, sa = {desired_sa}")
            evaluate(dataset_name=dataset_name, strategy_type=strategy_type, dominant_size=dominant_size,
                     desired_sa=desired_sa)
    desired_sa = 1.025
    for strategy_type in [27]:  # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 21, 26]:
        data_processor = ACDataProcessor(data_type)
        data_processor.build_exclusive_lattice_file(desired_category_num=desired_category_num)
        dataset_name = FilePathUtils.get_dataset_name(data_type=data_type,
                                                      category_num=desired_category_num)
        for dominant_size_param in dominant_size_params:
            dominant_size = \
                MetaUtils.get_dominant_sizes(dominant_size_params=[dominant_size_param], dataset_name=dataset_name)[0]
            print(f"dataset: {dataset_name}, category # = {desired_category_num}, strategy S{strategy_type}, "
                  f"dominant size ({dominant_size_param}L):  {dominant_size}, sa = {desired_sa}")
            evaluate(dataset_name=dataset_name, strategy_type=strategy_type, dominant_size=dominant_size,
                     desired_sa=desired_sa)


def evaluate_baselines_amazon_data():
    data_type = "amazon-books-reviews"
    data_processor = BaselineDataProcessor(data_type)
    for desired_category_num in [10, 50]:
        dataset_name = FilePathUtils.get_dataset_name(data_type=data_type, category_num=desired_category_num)
        data_processor.create_area_file(dataset_name=dataset_name)
        print(f"Evaluate baselines: {dataset_name} {desired_category_num}")
        evaluate_baselines(dataset_name=dataset_name)  # 0.05D


def evaluate_baselines_amazon_data_zipf(zipf_param):
    data_type = "amazon-books-reviews"
    distribution = "zipf"
    allocation_type = "big_children"
    data_processor = BaselineDataProcessor(data_type)
    desired_category_nums = [50]  # [10, 30, 50, 70, 100]
    # desired_category_nums = [50]
    for category_num in desired_category_nums:
        dataset_name = FilePathUtils.get_dataset_name_zipf(data_type, category_num, distribution=distribution,
                                                           allocation_type=allocation_type, zipf_param=zipf_param)
        data_processor.create_area_file(dataset_name=dataset_name)
        print(f"====================Evaluate baselines: {dataset_name}; zipf: {zipf_param}=====================")
        evaluate_baselines(dataset_name=dataset_name)


def evaluate_strategies_vary_category_num_amazon_data_zipf(zipf_param):
    data_type = "amazon-books-reviews"
    dominant_size_param = 0.03
    distribution = "zipf"
    desired_sa = 1.0
    allocation_type = "big_children"
    data_processor = ACDataProcessor(data_type)
    for strategy_type in [1, 2, 21, 26]:  # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 21, 26]:
        for desired_category_num in [10, 30, 50, 70, 100]:
            abs_areas = data_processor.create_fake_abs_area_file(desired_category_num=desired_category_num,
                                                                 distribution=distribution,
                                                                 allocation_type=allocation_type,
                                                                 zipf_param=zipf_param)
            dataset_name = FilePathUtils.get_dataset_name_zipf(data_type=data_type,
                                                               category_num=desired_category_num,
                                                               distribution=distribution,
                                                               allocation_type=allocation_type,
                                                               zipf_param=zipf_param)
            dominant_size = MetaUtils.get_dominant_sizes(dominant_size_params=[0.05], dataset_name=dataset_name)[0]
            print(f"dataset: {dataset_name}, category # = {desired_category_num}, strategy S{strategy_type}, "
                  f"dominant size ({dominant_size_param}D):  {dominant_size}, sa={desired_sa}")
            evaluate(dataset_name=dataset_name, strategy_type=strategy_type, dominant_size=dominant_size,
                     desired_sa=desired_sa)
    desired_sa = 1.075
    for strategy_type in [21, 26]:  # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 21, 26]:
        for desired_category_num in [10, 30, 50, 70, 100]:
            abs_areas = data_processor.create_fake_abs_area_file(desired_category_num=desired_category_num,
                                                                 distribution=distribution,
                                                                 allocation_type=allocation_type,
                                                                 zipf_param=zipf_param)
            dataset_name = FilePathUtils.get_dataset_name_zipf(data_type=data_type,
                                                               category_num=desired_category_num,
                                                               distribution=distribution,
                                                               allocation_type=allocation_type,
                                                               zipf_param=zipf_param)
            dominant_size = MetaUtils.get_dominant_sizes(dominant_size_params=[0.05], dataset_name=dataset_name)[0]
            print(f"dataset: {dataset_name}, category # = {desired_category_num}, strategy S{strategy_type}, "
                  f"dominant size ({dominant_size_param}D):  {dominant_size}, sa={desired_sa}")
            evaluate(dataset_name=dataset_name, strategy_type=strategy_type, dominant_size=dominant_size,
                     desired_sa=desired_sa)


def evaluate_strategies_vary_dominant_size_amazon_data_zipf(zipf_param):
    data_type = "amazon-books-reviews"
    desired_category_num = 50
    distribution = "zipf"
    allocation_type = "big_children"
    desired_sa = 1.0
    data_processor = ACDataProcessor(data_type)
    data_processor.create_fake_abs_area_file(desired_category_num=desired_category_num, distribution=distribution,
                                             allocation_type=allocation_type, zipf_param=zipf_param)
    dataset_name = FilePathUtils.get_dataset_name_zipf(data_type=data_type, category_num=desired_category_num,
                                                       distribution=distribution, allocation_type=allocation_type,
                                                       zipf_param=zipf_param)
    for strategy_type in [1, 2, 27]:  # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 21, 26]:
        for dominant_size_param in [0.01, 0.03, 0.05, 0.07]:
            dominant_size = MetaUtils.get_dominant_sizes(dominant_size_params=[dominant_size_param],
                                                         dataset_name=dataset_name)[0]
            print(f"dataset: {dataset_name}, category # = {desired_category_num}, strategy S{strategy_type}, "
                  f"dominant size ({dominant_size_param}D):  {dominant_size}, zipf={zipf_param}, sa={desired_sa}")
            evaluate(dataset_name=dataset_name, strategy_type=strategy_type, dominant_size=dominant_size,
                     desired_sa=desired_sa)
    desired_sa = 1.025
    for strategy_type in [27]:  # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 21, 26]:
        for dominant_size_param in [0.01, 0.03, 0.05, 0.07]:
            dominant_size = MetaUtils.get_dominant_sizes(dominant_size_params=[dominant_size_param],
                                                         dataset_name=dataset_name)[0]
            print(f"dataset: {dataset_name}, category # = {desired_category_num}, strategy S{strategy_type}, "
                  f"dominant size ({dominant_size_param}D):  {dominant_size}, zipf={zipf_param}, sa={desired_sa}")
            evaluate(dataset_name=dataset_name, strategy_type=strategy_type, dominant_size=dominant_size,
                     desired_sa=desired_sa)


def evaluate_strategies_vary_zipf_param_amazon_data():
    data_type = "amazon-books-reviews"
    desired_category_num = 50
    distribution = "zipf"
    allocation_type = "big_children"
    desired_sa = 1.075
    dominant_size_param = 0.03
    data_processor = ACDataProcessor(data_type)

    for strategy_type in [1, 2, 21, 26]:  # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 21, 26]:
        for zipf_param in [1.1, 1.2, 1.3, 1.4, 1.5]:
            data_processor.create_fake_abs_area_file(desired_category_num=desired_category_num,
                                                     distribution=distribution,
                                                     allocation_type=allocation_type, zipf_param=zipf_param)
            dataset_name = FilePathUtils.get_dataset_name_zipf(data_type=data_type, category_num=desired_category_num,
                                                               distribution=distribution,
                                                               allocation_type=allocation_type,
                                                               zipf_param=zipf_param)
            dominant_size = MetaUtils.get_dominant_sizes(dominant_size_params=[dominant_size_param],
                                                         dataset_name=dataset_name)[0]
            print(f"dataset: {dataset_name}, category # = {desired_category_num}, strategy S{strategy_type}, "
                  f"dominant size ({dominant_size_param}D):  {dominant_size}, zipf={zipf_param}, sa={desired_sa}")
            evaluate(dataset_name=dataset_name, strategy_type=strategy_type, dominant_size=dominant_size,
                     desired_sa=desired_sa)
    desired_sa = 1.075
    for strategy_type in [21, 26]:  # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 21, 26]:
        for zipf_param in [1.1, 1.2, 1.3, 1.4, 1.5]:
            data_processor.create_fake_abs_area_file(desired_category_num=desired_category_num,
                                                     distribution=distribution,
                                                     allocation_type=allocation_type, zipf_param=zipf_param)
            dataset_name = FilePathUtils.get_dataset_name_zipf(data_type=data_type, category_num=desired_category_num,
                                                               distribution=distribution,
                                                               allocation_type=allocation_type,
                                                               zipf_param=zipf_param)
            dominant_size = MetaUtils.get_dominant_sizes(dominant_size_params=[dominant_size_param],
                                                         dataset_name=dataset_name)[0]
            print(f"dataset: {dataset_name}, category # = {desired_category_num}, strategy S{strategy_type}, "
                  f"dominant size ({dominant_size_param}D):  {dominant_size}, zipf={zipf_param}, sa={desired_sa}")
            evaluate(dataset_name=dataset_name, strategy_type=strategy_type, dominant_size=dominant_size,
                     desired_sa=desired_sa)


def evaluate_baselines_amazon_data_vary_zipf_param_amazon_data():
    data_type = "amazon-books-reviews"
    data_processor = BaselineDataProcessor(data_type)
    desired_category_num = 50
    distribution = "zipf"
    allocation_type = "big_children"
    for zipf_param in [1.1, 1.2, 1.3, 1.4, 1.5]:
        data_processor.create_fake_abs_area_file(desired_category_num=desired_category_num, distribution=distribution,
                                                 allocation_type=allocation_type, zipf_param=zipf_param)
        dataset_name = FilePathUtils.get_dataset_name_zipf(data_type=data_type, category_num=desired_category_num,
                                                           distribution=distribution, allocation_type=allocation_type,
                                                           zipf_param=zipf_param)
        data_processor.create_area_file(dataset_name=dataset_name)
        print(f"======Evaluate baselines: {dataset_name} {desired_category_num}; zipf: {zipf_param}==========")
        evaluate_baselines(dataset_name=dataset_name)  # 0.05D


if __name__ == '__main__':
    # pass
    # evaluate_strategies_vary_dominant_size_amazon_data()
    # evaluate_strategies_vary_category_num_amazon_data()
    evaluate_baselines_amazon_data()
    #
    # # ############################ Evaluate zipf distribution ############################
    # evaluate_strategies_vary_zipf_param_amazon_data()
    zipf_param = 1.2
    # evaluate_strategies_vary_dominant_size_amazon_data_zipf(zipf_param)
    # evaluate_strategies_vary_category_num_amazon_data_zipf(zipf_param)
    # evaluate_baselines_amazon_data_zipf(zipf_param)

    # evaluate_baselines_amazon_data_vary_zipf_param_amazon_data()
    ####################################################################################
