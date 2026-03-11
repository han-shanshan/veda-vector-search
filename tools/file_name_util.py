import os
from constants import ABS_AREAS_FILE, LEFTOVER_DATA_FILE, POLICY_DATA_ID_DICT_FILE, INDIVIDUAL_AC_AREAS_FILE, \
    ID_TO_AC_POLICIES_FILE, LATTICE_CREATION_ORIGINAL, WITH_ALPHA_STRATEGIES


class FilePathUtils:

    @staticmethod
    def get_area_name_size_dict_file_path(data_type: str, strategy_type: int, dominant_size: int,
                                          lattice_strategy=LATTICE_CREATION_ORIGINAL,
                                          supplementary_info=-1, desired_sa=1.0,alpha=0.0):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = f"{current_dir}/../cache/metadata/{data_type}-S{strategy_type}-{dominant_size}"
        if lattice_strategy != LATTICE_CREATION_ORIGINAL and supplementary_info != -1:
            file_path = f"{file_path}-{lattice_strategy}-{supplementary_info}"
        if desired_sa > 1.0 and strategy_type > 20:
            file_path = f"{file_path}-{desired_sa}"
        if alpha > 0.0 and strategy_type in WITH_ALPHA_STRATEGIES:
            file_path = f"{file_path}-{alpha}"
        return f"{file_path}-area_size_dict"

    @staticmethod
    def get_policy_data_area_dict_file_path(data_type: str, strategy_type: int, dominant_size: int,
                                            lattice_strategy=LATTICE_CREATION_ORIGINAL,
                                            supplementary_info=-1, desired_sa=1.0,alpha=0.0):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = f"{current_dir}/../cache/metadata/{data_type}-S{strategy_type}-{dominant_size}"
        if lattice_strategy != LATTICE_CREATION_ORIGINAL and supplementary_info != -1:
            file_path = f"{file_path}-{lattice_strategy}-{supplementary_info}"
        if desired_sa > 1.0 and strategy_type > 20:
            file_path = f"{file_path}-{desired_sa}"
        if alpha > 0.0 and strategy_type in WITH_ALPHA_STRATEGIES:
            file_path = f"{file_path}-{alpha}"
        return f"{file_path}-key_area_dict.pkl"

    @staticmethod
    def get_idx_area_info_file_path(data_type: str, strategy_type: int, dominant_size: int,
                                    lattice_creation_strategy=LATTICE_CREATION_ORIGINAL, supplementary_info=-1,
                                    desired_sa=1.0,alpha=0.0):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = f"{current_dir}/../cache/metadata/{data_type}-S{strategy_type}-{dominant_size}"
        if lattice_creation_strategy != LATTICE_CREATION_ORIGINAL and supplementary_info != -1:
            file_path = f"{file_path}-{lattice_creation_strategy}-{supplementary_info}"
        if desired_sa > 1.0 and strategy_type > 20:
            file_path = f"{file_path}-{desired_sa}"
        if alpha > 0.0 and strategy_type in WITH_ALPHA_STRATEGIES:
            file_path = f"{file_path}-{alpha}"
        return f"{file_path}-idx_area_info"

    @staticmethod
    def get_ex_lattice_file_path(dataset_name, lattice_strategy=LATTICE_CREATION_ORIGINAL,
                                 supplementary_info=-1):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        if lattice_strategy == LATTICE_CREATION_ORIGINAL and supplementary_info == -1:
            return f"{current_dir}/../cache/abs_area/{dataset_name}-{ABS_AREAS_FILE}.pkl"
        return f"{current_dir}/../cache/abs_area/{dataset_name}-{ABS_AREAS_FILE}" \
               f"-{lattice_strategy}-{supplementary_info}.pkl"

    @staticmethod
    def get_individual_ac_areas_cache_file_path(dataset_name):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        return f"{current_dir}/../cache/individual_ac_area/{dataset_name}-{INDIVIDUAL_AC_AREAS_FILE}.json"

    @staticmethod
    def get_id_to_ac_policies_file_path(dataset_name):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        return f"{current_dir}/../cache/id_to_ac_policies/{dataset_name}-{ID_TO_AC_POLICIES_FILE}.json"

    @staticmethod
    def get_policy_data_ids_dict_file_path(dataset_name):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        return f"{current_dir}/../cache/policy_data_ids/{dataset_name}-{POLICY_DATA_ID_DICT_FILE}.dict"

    @staticmethod
    def get_leftover_data_file_path(dataset_name, strategy_type, dominant_size,
                                    lattice_strategy=LATTICE_CREATION_ORIGINAL, supplementary_info=-1,
                                    desired_sa=1.0, alpha=0.0):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = f"{current_dir}/../cache/leftover/{dataset_name}-S{strategy_type}-{dominant_size}"
        if lattice_strategy != LATTICE_CREATION_ORIGINAL and supplementary_info != -1:
            file_path = f"{file_path}-{lattice_strategy}-{supplementary_info}"
        if desired_sa > 1.0 and strategy_type > 20:
            file_path = f"{file_path}-{desired_sa}"
        if alpha > 0.0 and strategy_type in WITH_ALPHA_STRATEGIES:
            file_path = f"{file_path}-{alpha}"
        return f"{file_path}-{LEFTOVER_DATA_FILE}.json"

    @staticmethod
    def get_data_file_path(ac_tuple, dataset_name, strategy_type, dominant_size,
                           lattice_strategy=LATTICE_CREATION_ORIGINAL, supplementary_info=-1, desired_sa=1.0,alpha=0.0):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # if type(ac_tuple) == tuple:
        #     ac_tuple = "_".join(ac_tuple)
        # if type(ac_tuple) == str:
        ac_part = '_'.join(ac_tuple) if len(ac_tuple) > 1 else ac_tuple[0]
        file_path = f"{current_dir}/../cache/big_area_data/{dataset_name}-S{strategy_type}-{dominant_size}"
        if lattice_strategy != LATTICE_CREATION_ORIGINAL and supplementary_info != -1:
            file_path = f"{file_path}-{lattice_strategy}-{supplementary_info}"
        if desired_sa > 1.0 and strategy_type > 20:
            file_path = f"{file_path}-{desired_sa}"
        if alpha > 0.0 and strategy_type in WITH_ALPHA_STRATEGIES:
            file_path = f"{file_path}-{alpha}"
        return f"{file_path}/{ac_part}.csv"

    @staticmethod
    def get_idx_file_path(ac_tuple, dataset_name, strategy_type, dominant_size, idx_type,
                          lattice_strategy=LATTICE_CREATION_ORIGINAL, supplementary_info=-1,
                          desired_sa=1.0,alpha=0.0, engine_type=""):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        idx_folder = ""
        if idx_type == "hnsw":
            idx_folder = "hnsw_idxs"
        elif idx_type == "flat":
            idx_folder = "flat_idxs"

        ac_part = '_'.join(ac_tuple) if len(ac_tuple) > 1 else ac_tuple[0]
        file_path = f"{current_dir}/../cache/{idx_folder}/{dataset_name}-S{strategy_type}-{dominant_size}"
        if engine_type != "":
            file_path = f"{file_path}-{engine_type}"
        if lattice_strategy != LATTICE_CREATION_ORIGINAL and supplementary_info != -1:
            file_path = f"{file_path}-{lattice_strategy}-{supplementary_info}"
        if desired_sa > 1.0 and strategy_type > 20:
            file_path = f"{file_path}-{desired_sa}"
        if alpha > 0.0 and strategy_type in WITH_ALPHA_STRATEGIES:
            file_path = f"{file_path}-{alpha}"
        return f"{file_path}/{ac_part}_idx.bin"

    @staticmethod
    def get_dataset_max_category_dict_file_path():
        current_dir = os.path.dirname(os.path.abspath(__file__))
        return f"{current_dir}/../cache/dataset_max_category_dict.data"

    @staticmethod
    def get_dataset_name(data_type, category_num):
        dataset_name = data_type
        if category_num > 0:
            dataset_name = dataset_name + str(category_num)
        return dataset_name

    @staticmethod
    def get_dataset_name_zipf(data_type, category_num, **kwargs):
        dataset_name = FilePathUtils.get_dataset_name(data_type=data_type, category_num=category_num)
        dataset_name = dataset_name + "-" + "-".join(str(v) for v in kwargs.values())
        return dataset_name

    @staticmethod
    def get_queried_ac_file_path(data_type, query_num, ac_data_match_percentage, ac_type, query_distribution):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        path = f"{current_dir}/../exps/exp_cache/{data_type}/{ac_type}"
        if query_distribution in ["weighted", "all"]:
            path = f"{path}-{query_distribution}"
        if query_distribution == "all":
            return f"{path}-{ac_data_match_percentage}_ACs.json"
        return f"{path}-{ac_data_match_percentage}-{query_num}Q_ACs.json"

    @staticmethod
    def get_query_text_file_path(data_type, query_num, ac_data_match_percentage, ac_type, query_distribution):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        path = f"{current_dir}/../exps/exp_cache/{data_type}/{ac_type}"
        if query_distribution in ["weighted", "all"]:
            path = f"{path}-{query_distribution}"
        if query_distribution == "all":
            return f"{path}-{ac_data_match_percentage}_texts.json"
        return f"{path}-{ac_data_match_percentage}-{query_num}Q_texts.json"

    @staticmethod
    def get_query_vector_file_path(data_type, query_num, ac_data_match_percentage, ac_type, query_distribution):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        path = f"{current_dir}/../exps/exp_cache/{data_type}/{ac_type}"
        if query_distribution in ["weighted", "all"]:
            path = f"{path}-{query_distribution}"
        if query_distribution == "all":
            return f"{path}-{ac_data_match_percentage}_vectors.npy"
        return f"{path}-{ac_data_match_percentage}-{query_num}Q_vectors.npy"
