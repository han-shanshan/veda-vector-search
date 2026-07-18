from constants import IDX_TYPE_HNSW, IDX_TYPE_FLAT, HNSW_ENGINE_TYPE_HNSWLIB
from data_operators.baseline_data_processor import BaselineDataProcessor
from data_operators.data_processor import ACDataProcessor
from pipeline.prepare_vector_storage import create_vector_storage
from tools.file_name_util import FilePathUtils
from datetime import datetime
import sys
# sys.stdout = open(f"./exps/running_logs/build_storage/run1_{datetime.now().strftime('%m-%d_%H-%M-%S')}.log", 'a',
#                   buffering=1)
GPU_ID = 1


def build_storage_for_qa_vs_sa(desired_category_num):
    data_type = "amazon-books-reviews"
    data_processor = ACDataProcessor(data_type)
    dataset_name = FilePathUtils.get_dataset_name(data_type=data_type, category_num=desired_category_num)
    data_processor.build_exclusive_lattice_file(desired_category_num=desired_category_num)
    dominant_size = 3000
    for sa in [1.1, 1.05, 1.025, 1.075, 1.0, 1.2]:
        for strategy_type in [82]:
            print(f"=================={dataset_name}, S{strategy_type}, dominant size = {dominant_size}), sa = {sa}")
            create_vector_storage(data_type, dataset_name, strategy_type=strategy_type, dominant_size=dominant_size,
                                  idx_type=IDX_TYPE_HNSW, desired_sa=sa, gpu_id=GPU_ID,
                                  engine_type=HNSW_ENGINE_TYPE_HNSWLIB)
    print("\n\n")


if __name__ == '__main__':

    for desired_category_num in [50]:
        build_storage_for_qa_vs_sa(desired_category_num)
   
