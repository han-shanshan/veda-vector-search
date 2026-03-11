import pickle
from ast import literal_eval
from constants import LATTICE_CREATION_ORIGINAL, HNSW_ENGINE_TYPE_HNSWLIB
from tools.file_name_util import FilePathUtils
from tools.utils import save_tuple_dict_dictionay_to_file, load_tupe_dict_dictionay_from_file, \
    save_tuple_int_dictionay_to_file, load_tupe_int_dictionay_from_file, \
    write_a_dictionary_to_file, read_a_dictionary_from_file, store_tuple_set_dictionary, write_a_df_to_csv_with_panda, \
    write_a_tuple_list_to_file, load_a_tuple_list_from_file, write_str_set_dict_to_file, read_str_set_dict_from_file
import os
import json
import pandas as pd
import numpy as np

class MetaUtils:
    @staticmethod
    def save_area_size_dict(data_type, strategy_type, dominant_size, area_size_dict,
                            lattice_strategy=LATTICE_CREATION_ORIGINAL, supplementary_info=-1,
                            desired_sa=1.0, alpha=0.0):
        file_path = FilePathUtils.get_area_name_size_dict_file_path(data_type, strategy_type, dominant_size,
                                                                    lattice_strategy=lattice_strategy,
                                                                    supplementary_info=supplementary_info,
                                                                    desired_sa=desired_sa, alpha=alpha)
        save_tuple_int_dictionay_to_file(file_path=file_path, dictionary=area_size_dict)

    @staticmethod
    def load_area_size_dict(dataset_name, strategy_type, dominant_size, lattice_strategy=LATTICE_CREATION_ORIGINAL,
                            supplementary_info=-1, desired_sa=1.0, alpha=0.0):
        file_path = FilePathUtils.get_area_name_size_dict_file_path(dataset_name, strategy_type, dominant_size,
                                                                    lattice_strategy=lattice_strategy,
                                                                    supplementary_info=supplementary_info,
                                                                    desired_sa=desired_sa, alpha=alpha)
        # print(f"load_area_size_dict: {file_path}")
        if not os.path.exists(file_path):
            return None
        return load_tupe_int_dictionay_from_file(file_path)

    @staticmethod
    def save_idx_area_size_info(dataset_name, strategy_type, dominant_size, idx_info,
                                lattice_strategy=LATTICE_CREATION_ORIGINAL, supplementary_info=-1, desired_sa=1.0,
                                alpha=0.0):
        file_path = FilePathUtils.get_idx_area_info_file_path(dataset_name, strategy_type, dominant_size,
                                                              lattice_creation_strategy=lattice_strategy,
                                                              supplementary_info=supplementary_info,
                                                              desired_sa=desired_sa, alpha=alpha)
        store_tuple_set_dictionary(file_path=file_path, dictionary=idx_info)

    @staticmethod
    def read_idx_area_size_info(dataset_name, strategy_type, dominant_size, lattice_strategy=LATTICE_CREATION_ORIGINAL,
                                supplementary_info=-1, desired_sa=1.0, alpha=0.0):
        file_path = FilePathUtils.get_idx_area_info_file_path(dataset_name, strategy_type, dominant_size,
                                                              lattice_creation_strategy=lattice_strategy,
                                                              supplementary_info=supplementary_info,
                                                              desired_sa=desired_sa, alpha=alpha)
        with open(file_path, 'rb') as file:
            idx_area_info = pickle.load(file)
        return idx_area_info

    @staticmethod
    def save_policy_to_searching_areas_meta(data_type, strategy_type, dominant_size, policy_to_searching_areas_meta,
                                            lattice_creation_strategy=LATTICE_CREATION_ORIGINAL,
                                            supplementary_info=-1, desired_sa=1.0, alpha=0.0):
        file_path = FilePathUtils.get_policy_data_area_dict_file_path(data_type, strategy_type, dominant_size,
                                                                      lattice_strategy=lattice_creation_strategy,
                                                                      supplementary_info=supplementary_info,
                                                                      desired_sa=desired_sa, alpha=alpha)
        save_tuple_dict_dictionay_to_file(file_path=file_path,
                                          dictionary=policy_to_searching_areas_meta)

    @staticmethod
    def load_policy_to_searching_areas_meta(data_type, strategy_type, dominant_size,
                                            lattice_strategy=LATTICE_CREATION_ORIGINAL,
                                            supplementary_info=-1, desired_sa=1.0, alpha=0.0):
        file_path = FilePathUtils.get_policy_data_area_dict_file_path(data_type, strategy_type, dominant_size,
                                                                      lattice_strategy=lattice_strategy,
                                                                      supplementary_info=supplementary_info,
                                                                      desired_sa=desired_sa, alpha=alpha)
        print(file_path)
        if not os.path.exists(file_path):
            return None
        return load_tupe_dict_dictionay_from_file(file_path=file_path)

    @staticmethod
    def store_abs_area_data(dataset_name, abs_areas, lattice_strategy=LATTICE_CREATION_ORIGINAL,
                            supplementary_info=-1, **args):
        if len(args.keys()) > 0:
            dataset_name + "-" + "-".join(str(v) for v in args.values())
        file_path = FilePathUtils.get_ex_lattice_file_path(dataset_name, lattice_strategy=lattice_strategy,
                                                           supplementary_info=supplementary_info)
        store_tuple_set_dictionary(file_path=file_path, dictionary=abs_areas)

    @staticmethod
    def read_abs_area_data(dataset_name, lattice_creation_strategy=LATTICE_CREATION_ORIGINAL,
                           supplementary_info=-1, args=None):
        if args is not None and len(args.keys()) > 0:
            dataset_name + "-" + "-".join(str(v) for v in args.values())
        file_path = FilePathUtils.get_ex_lattice_file_path(dataset_name, lattice_strategy=lattice_creation_strategy,
                                                           supplementary_info=supplementary_info)
        # print(f"read abs area file path = {file_path}")
        with open(file_path, 'rb') as file:
            abs_areas = pickle.load(file)
        return abs_areas

    @staticmethod
    def store_individual_ac_area_data(dataset_name, individual_ac_area_dict):
        file_path = FilePathUtils.get_individual_ac_areas_cache_file_path(dataset_name)
        write_str_set_dict_to_file(file_path=file_path, dictionary=individual_ac_area_dict)

    @staticmethod
    def read_individual_ac_area_data(dataset_name):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(current_dir, FilePathUtils.get_individual_ac_areas_cache_file_path(dataset_name))
        return read_str_set_dict_from_file(file_path)
        # with open(file_path, 'rb') as file:
        #     individual_ac_area_data = pickle.load(file)
        # return individual_ac_area_data

    @staticmethod
    def store_id_to_ac_policies_dict(dataset_name, id_to_ac_policies):
        file_path = FilePathUtils.get_id_to_ac_policies_file_path(dataset_name)
        write_a_dictionary_to_file(file_path=file_path, dictionary=id_to_ac_policies)

    @staticmethod
    def read_id_to_ac_policies_dict(dataset_name):
        file_path = FilePathUtils.get_id_to_ac_policies_file_path(dataset_name)
        if not os.path.exists(file_path):
            return {}
        dictionary = read_a_dictionary_from_file(file_path)
        return {int(key): value for key, value in dictionary.items()}

    @staticmethod
    def store_policy_data_ids_dict(dataset_name, policy_data_ids_dict):
        file_path = FilePathUtils.get_policy_data_ids_dict_file_path(dataset_name)
        store_tuple_set_dictionary(file_path=file_path, dictionary=policy_data_ids_dict)

    @staticmethod
    def read_policy_data_ids_dict(dataset_name):
        file_path = FilePathUtils.get_policy_data_ids_dict_file_path(dataset_name)
        # print(f"read_policy_data_ids_dict: {file_path}")
        with open(file_path, 'rb') as file:
            policy_data_ids_dict = pickle.load(file)
        return policy_data_ids_dict

    @staticmethod
    def store_leftover_area_data(dataset_name, leftover_data_ids, strategy_type, dominant_size,
                                 lattice_strategy=LATTICE_CREATION_ORIGINAL, supplementary_info=-1, desired_sa=1.0,
                                 alpha=0.0, engine_type=HNSW_ENGINE_TYPE_HNSWLIB):
        file_path = FilePathUtils.get_leftover_data_file_path(dataset_name, strategy_type, dominant_size,
                                                              lattice_strategy=lattice_strategy,
                                                              supplementary_info=supplementary_info,
                                                              desired_sa=desired_sa)
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'w') as file:
            json.dump({str(k): v for k, v in leftover_data_ids.items()}, file, indent=4)
            # json.dump(leftover_data_ids, file, indent=4)
            # pickle.dump(leftover_data_ids, file)  # overwrite if exists

    @staticmethod
    def read_leftover(dataset_name, strategy_type, dominant_size,
                      lattice_strategy=LATTICE_CREATION_ORIGINAL, supplementary_info=-1, desired_sa=1.0, alpha=0.0):
        file_path = FilePathUtils.get_leftover_data_file_path(dataset_name, strategy_type, dominant_size,
                                                              lattice_strategy=lattice_strategy,
                                                              supplementary_info=supplementary_info,
                                                              desired_sa=desired_sa, alpha=alpha)
        if os.path.exists(file_path):
            with open(file_path, 'r') as file:
                leftover_area_data = {literal_eval(k): v for k, v in json.load(file).items()}
            return leftover_area_data
        return {}

    @staticmethod
    def store_data_in_a_dominant_area(area_name, area_data, dataset_name, strategy_type, dominant_size,
                                      lattice_creation_strategy=LATTICE_CREATION_ORIGINAL, supplementary_info=-1,
                                      desired_sa=1.0, alpha=0.0):
        # data_df = pd.DataFrame({'id': area_data.keys(), 'info': area_data.values()})
        data_df = pd.DataFrame({'id': area_data.keys()})
        file_path = FilePathUtils.get_data_file_path(area_name, dataset_name=dataset_name, strategy_type=strategy_type,
                                                     dominant_size=dominant_size,
                                                     lattice_strategy=lattice_creation_strategy,
                                                     supplementary_info=supplementary_info,
                                                     desired_sa=desired_sa, alpha=alpha)
        write_a_df_to_csv_with_panda(data_df, file_path=file_path)

    @staticmethod
    def load_data_in_a_dominant_area(area_name, dataset_name, strategy_type, dominant_size):
        file_path = FilePathUtils.get_data_file_path(area_name, dataset_name=dataset_name, strategy_type=strategy_type,
                                                     dominant_size=dominant_size)
        return pd.read_csv(file_path)
        # return load_a_list(file_path=file_path)[1:]  # the first row is title

    @staticmethod
    def store_queries_for_ac_list(query_ac_list, dataset_name, query_num, ac_data_match_percentage,
                                  ac_type, query_distribution):
        file_path = FilePathUtils.get_queried_ac_file_path(dataset_name, query_num, ac_data_match_percentage,
                                                           ac_type, query_distribution)
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        write_a_tuple_list_to_file(tuple_list=query_ac_list, file_path=file_path)

    @staticmethod
    def load_queries_for_ac_list(file_path):
        # file_path = FilePathUtils.get_queried_ac_file_path(dataset_name, query_num, ac_data_match_percentage, ac_type)
        query_ac_list = load_a_tuple_list_from_file(file_path=file_path)
        return [(item,) if isinstance(item, str) else item for item in query_ac_list]
        # return [tuple(item) if len(item) > 1 else (item[0],) for item in query_ac_list]

    @staticmethod
    def store_query_text_list(query_text_list, dataset_name, query_num, ac_data_match_percentage,
                              ac_type, query_distribution):
        file_path = FilePathUtils.get_query_text_file_path(dataset_name, query_num, ac_data_match_percentage,
                                                           ac_type, query_distribution)
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        write_a_tuple_list_to_file(tuple_list=query_text_list, file_path=file_path)

    @staticmethod
    def load_query_texts(file_path):
        return load_a_tuple_list_from_file(file_path=file_path)

    @staticmethod
    def store_queries_for_vector_list(vector_list, dataset_name, query_num, ac_data_match_percentage,
                                      ac_type, query_distribution):
        file_path = FilePathUtils.get_query_vector_file_path(dataset_name, query_num, ac_data_match_percentage,
                                                             ac_type, query_distribution)
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        # write_a_tuple_list_to_file(tuple_list=query_ac_list, file_path=file_path)
        np.save(file_path, vector_list)
        # print(f"Vectors saved to {filename}.npy")

    @staticmethod
    def load_query_vectors(file_path):
        return np.load(file_path)

    @staticmethod
    def get_dominant_sizes(dominant_size_params, dataset_name):
        abs_areas = MetaUtils.read_abs_area_data(dataset_name=dataset_name)
        data_size = sum([len(x) for x in abs_areas.values()])
        dominant_sizes = [int(data_size * dominant_size_params[i]) for i in range(len(dominant_size_params))]
        return dominant_sizes

    # @staticmethod
    # def get_max_category(dataset_name):
    #     dataset_layer_dict = MetaUtils.read_dataset_max_category_dict()
    #     if dataset_name in dataset_layer_dict:
    #         return dataset_layer_dict[dataset_name]
    #     return -1
