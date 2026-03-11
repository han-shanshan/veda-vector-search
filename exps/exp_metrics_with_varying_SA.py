import os
import sys

from pipeline.prepare_vector_storage import run_strategy

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from datetime import datetime
from data_operators.data_processor import ACDataProcessor
from exp_metrics import evaluate, evaluate_baselines_amazon_data_zipf
from tools.file_name_util import FilePathUtils
from tools.meta_storage_util import MetaUtils

sys.stdout = open(
    f"./running_logs/metrics/{datetime.now().strftime('%m-%d_%H-%M-%S')}_S70,72,74,75,80,81,82,83_50_roles.log", 'a')


def evaluate_strategies_vary_sa_amazon_data(desired_category_num):
    data_type = "amazon-books-reviews"
    ACDataProcessor(data_type).build_exclusive_lattice_file(desired_category_num=desired_category_num)
    dataset_name = FilePathUtils.get_dataset_name(data_type=data_type, category_num=desired_category_num)
    dominant_size = 3000
    # for strategy_type in [74, 75]:  # [67, 70, 72, 73]:
    for strategy_type in [80, 81, 82, 83]:  # 70, 72, 74, 75,
        for desired_sa in [1.0, 1.025, 1.05, 1.075, 1.1, 1.2]:
            print(f"dataset: {dataset_name}, category # = {desired_category_num}, strategy S{strategy_type}, "
                  f"dominant size:  {dominant_size}, sa = {desired_sa}")
            evaluate(dataset_name=dataset_name, strategy_type=strategy_type, dominant_size=dominant_size,
                     desired_sa=desired_sa)


def evaluate_strategies_vary_sa_amazon_data_zipf_with_seeds(desired_category_num):
    data_type = "amazon-books-reviews"
    distribution = "zipf"
    allocation_type = "big_children"
    zipf_param = 1.2
    dominant_size = 3000
    for seed in [1, 2, 3]:
        # print(f"===========================seed = {seed}===========================")
        ACDataProcessor(data_type).create_fake_abs_area_file(desired_category_num=desired_category_num,
                                                             distribution=distribution, allocation_type=allocation_type,
                                                             zipf_param=zipf_param, evenly_partition=False, seed=seed)
        dataset_name = FilePathUtils.get_dataset_name_zipf(data_type=data_type, category_num=desired_category_num,
                                                           distribution=distribution, allocation_type=allocation_type,
                                                           zipf_param=zipf_param)
        for strategy_type in [64]:
            for desired_sa in [1.0, 2.0, 3.0, 4.0, 4.5, 5, 10]:
                print(f"dataset: {dataset_name}, category # = {desired_category_num}, strategy S{strategy_type}, "
                      f"dominant size:  {dominant_size}, sa = {desired_sa}")
                evaluate(dataset_name=dataset_name, strategy_type=strategy_type, dominant_size=dominant_size,
                         desired_sa=desired_sa)


def evaluate_strategies_vary_sa_amazon_data_with_seeds(desired_category_num):
    data_type = "amazon-books-reviews"
    for seed in [1, 2, 3]:
        ACDataProcessor(data_type).build_exclusive_lattice_file(desired_category_num=desired_category_num,
                                                                evenly_partition=False, seed=seed,
                                                                recreate_each_time=True)
        dataset_name = FilePathUtils.get_dataset_name(data_type=data_type, category_num=desired_category_num)
        dominant_size = 3000
        for strategy_type in [64, 67]:
            for desired_sa in [1.0, 1.025, 1.05, 1.075, 1.1, 1.2, 1.5, 2, 5]:
                print(f"dataset: {dataset_name}, category # = {desired_category_num}, strategy S{strategy_type}, "
                      f"dominant size:  {dominant_size}, sa = {desired_sa}")
                evaluate(dataset_name=dataset_name, strategy_type=strategy_type, dominant_size=dominant_size,
                         desired_sa=desired_sa)


def evaluate_strategies_vary_sa_amazon_data_zipf_with_alpha(desired_category_num, zipf_param):
    data_type = "amazon-books-reviews"
    distribution = "zipf"
    allocation_type = "big_children"
    ACDataProcessor(data_type).create_fake_abs_area_file(desired_category_num=desired_category_num,
                                                         distribution=distribution,
                                                         allocation_type=allocation_type,
                                                         zipf_param=zipf_param)
    dataset_name = FilePathUtils.get_dataset_name_zipf(data_type=data_type, category_num=desired_category_num,
                                                       distribution=distribution, allocation_type=allocation_type,
                                                       zipf_param=zipf_param)
    dominant_size = 3000
    alpha = 0.005
    for strategy_type in [50, 53, 57, 58]:  # [24, 25, 26, 27, 28, 32, 33]:
        for desired_sa in [1.0, 1.5, 2.0, 3.0, 4.0, 4.5]:  # 1.0,  , 2.0, 3.0, 4.0, 4.5

            print(f"dataset: {dataset_name}, category # = {desired_category_num}, strategy S{strategy_type}, "
                  f"dominant size:  {dominant_size}, sa = {desired_sa}, alpha={alpha}")
            evaluate(dataset_name=dataset_name, strategy_type=strategy_type, dominant_size=dominant_size,
                     desired_sa=desired_sa, alpha=alpha)


def evaluate_strategies_vary_sa_amazon_data_zipf(desired_category_num, zipf_param):
    data_type = "amazon-books-reviews"
    distribution = "zipf"
    allocation_type = "big_children"
    ACDataProcessor(data_type).create_fake_abs_area_file(desired_category_num=desired_category_num,
                                                         distribution=distribution,
                                                         allocation_type=allocation_type,
                                                         zipf_param=zipf_param)
    dataset_name = FilePathUtils.get_dataset_name_zipf(data_type=data_type, category_num=desired_category_num,
                                                       distribution=distribution, allocation_type=allocation_type,
                                                       zipf_param=zipf_param)
    dominant_size = 3000
    for strategy_type in [64, 67]:  # [24, 25, 26, 27, 28, 32, 33]:
        for desired_sa in [1.0, 1.5, 2.0, 3.0, 4.0, 4.5, 5, 8, 10]:
            print(f"dataset: {dataset_name}, category # = {desired_category_num}, strategy S{strategy_type}, "
                  f"dominant size: {dominant_size}, sa = {desired_sa}")
            evaluate(dataset_name=dataset_name, strategy_type=strategy_type, dominant_size=dominant_size,
                     desired_sa=desired_sa)


def evaluate_strategies_vary_category_num_amazon_data_zipf(zipf_param):
    data_type = "amazon-books-reviews"
    dominant_size_param = 0.03
    distribution = "zipf"
    desired_sa = 1.075
    allocation_type = "big_children"
    data_processor = ACDataProcessor(data_type)
    for strategy_type in [1, 2, 9, 13, 21, 26]:  # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 21, 26]:
        for desired_category_num in [10, 30, 50, 70, 100]:
            abs_areas = data_processor.create_fake_abs_area_file(desired_category_num=desired_category_num,
                                                                 distribution=distribution,
                                                                 allocation_type=allocation_type,
                                                                 zipf_param=zipf_param)
            dataset_name = FilePathUtils.get_dataset_name_zipf(data_type=data_type,
                                                               category_num=desired_category_num,
                                                               distribution=distribution,
                                                               allocation_type=allocation_type,
                                                               ipf_param=zipf_param)
            dominant_size = MetaUtils.get_dominant_sizes(dominant_size_params=[0.05], dataset_name=dataset_name)[0]
            print(f"dataset: {dataset_name}, category # = {desired_category_num}, strategy S{strategy_type}, "
                  f"dominant size ({dominant_size_param}D):  {dominant_size}, sa={desired_sa}")
            evaluate(dataset_name=dataset_name, strategy_type=strategy_type, dominant_size=dominant_size,
                     desired_sa=desired_sa)


def evaluate_strategies_vary_sa_amazon_data_vary_category():
    data_type = "amazon-books-reviews"
    dominant_size = 3000
    for desired_sa in [1.025]:
        for strategy_type in [70]:
            for desired_category_num in [10, 30, 50, 70, 100]:
                ACDataProcessor(data_type).build_exclusive_lattice_file(desired_category_num=desired_category_num)
                dataset_name = FilePathUtils.get_dataset_name(data_type=data_type, category_num=desired_category_num)
                print(f"dataset: {dataset_name}, category # = {desired_category_num}, strategy S{strategy_type}, "
                      f"dominant size:  {dominant_size}, sa = {desired_sa}")
                evaluate(dataset_name=dataset_name, strategy_type=strategy_type, dominant_size=dominant_size,
                         desired_sa=desired_sa)
    # ['1.0', '1.025', '1.05', '1.075', '1.1', '1.2', '1.5', '2.0', '5.0']
    # desired_category_num = 50
    for strategy_type in [70]:  # [64, 67]:
        for desired_sa in [1.0, 1.025, 1.05, 1.075, 1.1, 1.2, 1.5, 2, 5]:
            ACDataProcessor(data_type).build_exclusive_lattice_file(desired_category_num=desired_category_num)
            dataset_name = FilePathUtils.get_dataset_name(data_type=data_type, category_num=desired_category_num)
            print(f"dataset: {dataset_name}, category # = {desired_category_num}, strategy S{strategy_type}, "
                  f"dominant size:  {dominant_size}, sa = {desired_sa}")
            evaluate(dataset_name=dataset_name, strategy_type=strategy_type, dominant_size=dominant_size,
                     desired_sa=desired_sa)


def evaluate_lattice_building_efficiency():
    data_type = "amazon-books-reviews"
    dominant_size = 3000
    desired_sa = 1.025
    for strategy_type in [70]:
        for desired_category_num in [10, 30, 50, 70, 100]:
            ACDataProcessor(data_type).build_exclusive_lattice_file(desired_category_num=desired_category_num)
            dataset_name = FilePathUtils.get_dataset_name(data_type=data_type, category_num=desired_category_num)
            print(f"dataset: {dataset_name}, category # = {desired_category_num}, strategy S{strategy_type}, "
                  f"dominant size:  {dominant_size}, sa = {desired_sa}")
            for i in range(5):
                lattice = run_strategy(dataset_name, dominant_size, strategy_type, desired_sa=desired_sa)
            print("========================================================================")
    desired_category_num = 50
    for strategy_type in [70]:  # [64, 67]:
        for desired_sa in [1.0, 1.025, 1.05, 1.075, 1.1, 1.2, 1.5, 2, 5]:
            ACDataProcessor(data_type).build_exclusive_lattice_file(desired_category_num=desired_category_num)
            dataset_name = FilePathUtils.get_dataset_name(data_type=data_type, category_num=desired_category_num)
            print(f"dataset: {dataset_name}, category # = {desired_category_num}, strategy S{strategy_type}, "
                  f"dominant size:  {dominant_size}, sa = {desired_sa}")
            for i in range(5):
                lattice = run_strategy(dataset_name, dominant_size, strategy_type, desired_sa=desired_sa)
            print("========================================================================")


if __name__ == '__main__':
    # evaluate_strategies_vary_sa_amazon_data_vary_category()
    # evaluate_lattice_building_efficiency()
    # for desired_category_num in [10, 30, 50, 70, 100]:
    for desired_category_num in [50]:
        evaluate_strategies_vary_sa_amazon_data(desired_category_num=desired_category_num)
    # for desired_category_num in [7, 15, 50]:
    #     evaluate_strategies_vary_sa_amazon_data_with_seeds(desired_category_num=desired_category_num)
    # for desired_category_num in [10, 30, 50, 70, 100]:
    #     evaluate_strategies_vary_sa_amazon_data_zipf_with_seeds(desired_category_num=desired_category_num)

    # for desired_category_num in [50]:
    #     evaluate_strategies_vary_sa_amazon_data_with_alpha(desired_category_num=desired_category_num)
    # evaluate_strategies_vary_sa_amazon_data_zipf_with_alpha(desired_category_num=50, zipf_param=1.2)
    # zipf_param = 1.2
    # # varying SA not suitable for zipf as it's hard to form dominant areas
    # evaluate_strategies_vary_sa_amazon_data_zipf(desired_category_num=50, zipf_param=1.2)
    # evaluate_strategies_vary_category_num_amazon_data_zipf(zipf_param=1.2)
    # evaluate_baselines_amazon_data_zipf(zipf_param)
####################################################################################
