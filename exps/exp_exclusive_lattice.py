import sys
import os

from data_operators.data_processor import ACDataProcessor

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from constants import LATTICE_CREATION_ORIGINAL
from tools.file_name_util import FilePathUtils
from tools.meta_storage_util import MetaUtils
from tools.statistic_tool import StatisticTool


def eva(desired_category_num):
    data_type = "amazon-books-reviews"
    ACDataProcessor(data_type).build_exclusive_lattice_file(desired_category_num=desired_category_num)
    dataset_name = FilePathUtils.get_dataset_name(data_type=data_type, category_num=desired_category_num)
    lattice = MetaUtils.read_abs_area_data(dataset_name=dataset_name,
                                           lattice_creation_strategy=LATTICE_CREATION_ORIGINAL)
    for t in [0, 1, 5, 10, 20, 50, 100]:
        StatisticTool().evaluate_abs_areas(lattice, t)


if __name__ == '__main__':
    eva(50)
