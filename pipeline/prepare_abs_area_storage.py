from constants import LATTICE_WITH_BOUNDED_INTERSECTION_SIZE
from data_operators.data_processor import ACDataProcessor


def build_abs_areas_for_amazon_data_with_bounded_intersection_size():
    data_type = "amazon-books-reviews"
    desired_category_nums = [10, 30, 50, 70, 100]
    for desired_category_num in desired_category_nums:
        for bounded_node_size in [5, 10, 30, 50, 70, 100]:  # [10]:
            data_processor = ACDataProcessor(data_type)
            data_processor.build_exclusive_lattice_file(desired_category_num=desired_category_num,
                                                        lattice_strategy=LATTICE_WITH_BOUNDED_INTERSECTION_SIZE,
                                                        supplementary_info=bounded_node_size)


def build_abs_areas_for_amazon_data():
    data_type = "amazon-books-reviews"
    desired_category_nums = [10, 30, 50, 70, 100]
    for desired_category_num in desired_category_nums:
        data_processor = ACDataProcessor(data_type)
        data_processor.build_exclusive_lattice_file(desired_category_num=desired_category_num)


# def build_abs_areas_for_amazon_data_with_normal_distribution_big_children():
#     data_type = "amazon-books-reviews"
#     data_processor = ACDataProcessor(data_type)
#     distributions = {1: {"mu": 30000, "sigma": 100}, 2: {"mu": 30000, "sigma": 200}, 3: {"mu": 30000, "sigma": 300}}
#     for distribution in distributions.values():
#         print(f"\n\n build_abs_areas_for_amazon_data_with_normal_distribution_big_children: {data_type}, {distribution}")
#         data_processor.create_fake_abs_area(desired_category_num=50, batch_size=10, distribution="normal",
#                                             allocation_type="big_children", mu=distribution["mu"],
#                                             sigma=distribution["sigma"])


def build_abs_areas_for_amazon_data_with_zipf_distribution_big_children():
    data_type = "amazon-books-reviews"
    data_processor = ACDataProcessor(data_type)
    for zipf_param in [1.2, 1.5, 2, 2.5, 3]:
        print(f"\n\nbuild_abs_areas_for_amazon_data_with_zipf_distribution_big_children: {data_type}, {zipf_param}")
        data_processor.create_fake_abs_area_file(desired_category_num=50, distribution="zipf",
                                                 allocation_type="big_children", batch_size=10, zipf_param=zipf_param)


# def build_abs_areas_for_amazon_data_with_normal_distribution_random():
#     data_type = "amazon-books-reviews"
#     data_processor = ACDataProcessor(data_type)
#     distributions = {1: {"mu": 30000, "sigma": 100}, 2: {"mu": 30000, "sigma": 200}, 3: {"mu": 30000, "sigma": 300}}
#     for distribution in distributions.values():
#         print(f"\n\nbuild_abs_areas_for_amazon_data_with_normal_distribution_random: {data_type}, {distribution}")
#         data_processor.create_fake_abs_area(desired_category_num=50, distribution="normal",
#                                             allocation_type="random", batch_size=10, mu=distribution["mu"],
#                                             sigma=distribution["sigma"])


if __name__ == '__main__':
    # build_abs_areas_for_amazon_data()
    # build_abs_areas_for_amazon_data_with_bounded_intersection_size()
    # build_abs_areas_for_amazon_data_with_normal_distribution_big_children()

    # build_abs_areas_for_amazon_data_with_normal_distribution_random()

    build_abs_areas_for_amazon_data_with_zipf_distribution_big_children()
