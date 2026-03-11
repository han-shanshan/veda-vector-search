import math
import os
import random
from data_operators.data_reader import DataReader
import pandas as pd
from constants import MOVIE_LENS_DATASET_NAMES, AMAZON_BOOK_REVIEW_DATA_NAMES, LATTICE_CREATION_ORIGINAL, \
    LATTICE_WITH_BOUNDED_INTERSECTION_SIZE, LATTICE_CREATION_WITH_FIXED_NUMBER_OF_LAYERS
from tools.data_generation_tool import FakeDataTool
from tools.file_name_util import FilePathUtils
from tools.meta_storage_util import MetaUtils


class ACDataProcessor:
    def __init__(self, data_type):
        self.data_type = data_type

    def get_knowledge_data(self):
        if self.data_type in MOVIE_LENS_DATASET_NAMES:
            return self.get_movie_knowledge_data()
        elif self.data_type in AMAZON_BOOK_REVIEW_DATA_NAMES:
            return self.get_amazon_book_data()
        else:
            raise ValueError("Wrong")

    def get_amazon_book_data(self):
        book_df = DataReader().read_raw_data(self.data_type, "books_data")
        book_df = book_df[['Title', 'categories', 'description', 'authors', 'publisher']]
        rating_df = DataReader().read_raw_data(self.data_type, "Books_rating")
        rating_df = rating_df[['Title', 'review/summary', 'review/text']]
        grouped_rating_df = rating_df.groupby('Title').agg({
            'review/summary': lambda x: list(x),
            'review/text': lambda x: list(x)
        }).reset_index()
        grouped_rating_df = grouped_rating_df.rename(columns={
            'review/summary': 'review_summaries',
            'review/text': 'review_texts'
        })
        data = pd.merge(book_df, grouped_rating_df, on='Title', how='left')
        data.insert(0, 'id', range(1, len(data) + 1))  # add an id column
        return data

    def get_movie_knowledge_data(self):
        movies_df = DataReader().read_raw_data(self.data_type, "movies")
        tags_df = DataReader().read_raw_data(self.data_type, "tags")
        merged_df = pd.merge(movies_df, tags_df, on='movieId', how='left')
        merged_df['tags'] = merged_df.groupby('movieId')['tag'].transform(lambda x: '|'.join(x.dropna()))
        merged_df = merged_df[['movieId', 'title', 'genres', 'tags']].drop_duplicates()  # Drop duplicate rows
        return merged_df

    @staticmethod
    def get_top_avg_length(data, id_col_name, top: int):
        lengths = data[id_col_name].apply(len)
        if top > len(lengths):
            top = len(lengths)
        top_lengths = lengths.sort_values(ascending=False).head(top)
        avg = top_lengths.mean()
        return avg

    def build_exclusive_lattice_file(self, desired_category_num=-1, lattice_strategy=LATTICE_CREATION_ORIGINAL,
                                     supplementary_info=-1, evenly_partition=True, seed=0, recreate_each_time=False):
        dataset_name = FilePathUtils.get_dataset_name(data_type=self.data_type, category_num=desired_category_num)
        ex_lattice_file_path = FilePathUtils.get_ex_lattice_file_path(dataset_name, lattice_strategy=lattice_strategy,
                                                                      supplementary_info=supplementary_info)
        if not recreate_each_time and os.path.isfile(FilePathUtils.get_policy_data_ids_dict_file_path(dataset_name)) \
                and os.path.isfile(ex_lattice_file_path):
            return MetaUtils.read_abs_area_data(dataset_name=dataset_name, lattice_creation_strategy=lattice_strategy,
                                                supplementary_info=supplementary_info)
        data, category_col, id_col_name = self.get_categories_and_ids(desired_category_num,
                                                                      evenly_partition=evenly_partition, seed=seed)
        areas = self.get_area_name_and_data_ids(data, category_col_name=category_col, id_col_name=id_col_name,
                                                lattice_creation_strategy=lattice_strategy,
                                                supplementary_info=supplementary_info)
        abs_areas = self.compute_exclusive_lattice(areas)

        ##### for quick experiments: change distributions of ex lattice by switching data between two layers
        # two_role_acs = []
        # one_role_acs = []
        # for ac in abs_areas:
        #     if len(ac) == 2:
        #         two_role_acs.append(ac)
        #     if len(ac) == 1:
        #         one_role_acs.append(ac)
        # for i in range(3):
        #     temp_list2 = abs_areas[two_role_acs[i]]
        #     temp_list1 = abs_areas[one_role_acs[i]]
        #     abs_areas[two_role_acs[i]] = temp_list1
        #     abs_areas[one_role_acs[i]] = temp_list2

        if lattice_strategy == LATTICE_CREATION_ORIGINAL and supplementary_info == -1:
            # Abs areas are not accurate when lattice strategy is not the original one.
            # So if you want to build abs areas for other strategies, build abs areas for the original strategy first.
            policy_data_ids_dict = self.get_policy_data_ids_dict(category_groups=data, abs_areas=abs_areas,
                                                                 category_col=category_col, id_col_name=id_col_name)
            MetaUtils.store_policy_data_ids_dict(dataset_name, policy_data_ids_dict=policy_data_ids_dict)
        MetaUtils.store_abs_area_data(dataset_name=dataset_name, abs_areas=abs_areas, lattice_strategy=lattice_strategy,
                                      supplementary_info=supplementary_info)
        individual_ac_areas = dict()
        for area_name in abs_areas.keys():
            for role in area_name:
                if role not in individual_ac_areas:
                    individual_ac_areas[role] = set()
                individual_ac_areas[role] = individual_ac_areas[role] | abs_areas[area_name]
        # for k in individual_ac_areas.keys():
        #     print(f"k={k}, {len(individual_ac_areas[k])}")
        # flag_category_size = self.get_top_avg_length_with_individual_ac_areas(individual_ac_areas, top=5)
        # MetaUtils.store_dataset_max_category_dict(dataset_name, flag_category_size=flag_category_size)
        MetaUtils.store_individual_ac_area_data(dataset_name=dataset_name, individual_ac_area_dict=individual_ac_areas)
        return abs_areas

    def create_fake_abs_area_file(self, desired_category_num=-1, batch_size=10, evenly_partition=True, seed=0, **kwargs):
        dataset_name = FilePathUtils.get_dataset_name(data_type=self.data_type, category_num=desired_category_num)
        if os.path.isfile(FilePathUtils.get_ex_lattice_file_path(dataset_name)) and evenly_partition:
            abs_areas = MetaUtils.read_abs_area_data(dataset_name=dataset_name)
        elif evenly_partition:
            abs_areas = self.build_exclusive_lattice_file(desired_category_num=desired_category_num)
        else:
            abs_areas = self.build_exclusive_lattice_file(desired_category_num=desired_category_num,
                                                          evenly_partition=evenly_partition, seed=seed,
                                                          recreate_each_time=True)
        if len(kwargs.keys()) > 0:
            dataset_name = dataset_name + "-" + "-".join(str(v) for v in kwargs.values())
        # abs_area_file_path = FilePathUtils.get_ex_lattice_file_path(dataset_name)
        # policy_data_ids_dict_file_path = FilePathUtils.get_policy_data_ids_dict_file_path(dataset_name)
        # if os.path.isfile(policy_data_ids_dict_file_path) and os.path.isfile(abs_area_file_path):
        #     return MetaUtils.read_abs_area_data(dataset_name=dataset_name)
        # if not abs_areas:
        #     data, category_col_name, id_col_name = self.get_categories_and_ids(desired_category_num)
        #     areas = self.get_area_name_and_data_ids(data, category_col_name=category_col_name, id_col_name=id_col_name)
        #     abs_areas = self.compute_exclusive_lattice(areas)
        abs_areas = FakeDataTool().arrange_ids(abs_areas=abs_areas, batch_size=batch_size, kwargs=kwargs)
        policy_data_ids_dict = self.get_policy_data_ids_dict_based_in_abs_areas(abs_areas=abs_areas)
        MetaUtils.store_policy_data_ids_dict(dataset_name, policy_data_ids_dict=policy_data_ids_dict)
        MetaUtils.store_abs_area_data(dataset_name=dataset_name, abs_areas=abs_areas)
        individual_ac_areas = dict()
        for area_name in abs_areas.keys():
            for role in area_name:
                if role not in individual_ac_areas:
                    individual_ac_areas[role] = set()
                individual_ac_areas[role] = individual_ac_areas[role] | abs_areas[area_name]
        # for k in individual_ac_areas.keys():
        #     print(f"k={k}, {len(individual_ac_areas[k])}")
        MetaUtils.store_individual_ac_area_data(dataset_name=dataset_name, individual_ac_area_dict=individual_ac_areas)
        return abs_areas

    @staticmethod
    def get_top_avg_length_with_individual_ac_areas(individual_ac_areas, top=5):
        sizes = [len(x) for x in individual_ac_areas.values()]
        sizes = sorted(sizes, reverse=True)[:top]
        return sum(sizes) / top

    @staticmethod
    def partition_data_to_chunks(chunk_size: int, df):
        new_data = []
        for i in range(0, len(df), chunk_size):
            end_idx = i + chunk_size
            if end_idx >= len(df):
                end_idx = len(df)
            chunk = df.iloc[i:end_idx]
            new_data.append({
                'categories': f'Category_{i // chunk_size + 1}',
                'book_id': sum(chunk['book_id'], []),  # Flatten list of lists
                'num': chunk['num'].sum()
            })
        return pd.DataFrame(new_data)

    @staticmethod
    def partition_data_according_to_a_size_list(size_list, df):
        new_data = []
        i = 0
        group_id = 1
        idx = 0
        for i in range(len(size_list)):
            end_idx = idx + size_list[i]
            if end_idx >= len(df):
                end_idx = len(df)
            chunk = df.iloc[idx:end_idx]
            new_data.append({
                'categories': f'Category_{group_id}',
                'book_id': sum(chunk['book_id'], []),  # Flatten list of lists
                'num': chunk['num'].sum()
            })
            group_id += 1
            idx += size_list[i]
        return pd.DataFrame(new_data)

    def get_categories_and_ids(self, desired_category_num, evenly_partition=True, seed=0):
        if self.data_type in MOVIE_LENS_DATASET_NAMES:
            data = DataReader().read_category_ids_data(self.data_type, "movies")
            category_col_name, id_col_name = 'genres', 'movieId'
        elif self.data_type in AMAZON_BOOK_REVIEW_DATA_NAMES:
            data = DataReader().read_category_ids_data(self.data_type, "books_data")  # 205735
            if desired_category_num > 0:
                if evenly_partition:
                    data = self.partition_data_to_chunks(int(math.ceil(len(data) / desired_category_num)), data)
                else:  # for testing
                    random.seed(seed)
                    print(f"===============================seed = {seed}========================================")
                    rand_numbers = [random.random() for _ in range(desired_category_num)]
                    sum_rand = sum(rand_numbers)
                    size_list = [int(math.ceil(num * len(data) / sum_rand)) for num in rand_numbers]
                    size_list = [max(num, 1) for num in size_list]  # Ensure positive values
                    sum_normalized = sum(size_list)
                    if sum_normalized != len(data):
                        adjustment = sum_normalized - len(data)
                        print(adjustment)
                        # delta = int(math.ceil(adjustment/len(size_list)))
                        for i in range(len(size_list)):
                            if adjustment <= size_list[i] - 5:
                                size_list[i] -= adjustment
                                break
                            else:
                                delta = min(5, size_list[i] - 5, adjustment // 2)
                                size_list[i] = size_list[i] - delta
                                adjustment -= delta
                    data = self.partition_data_according_to_a_size_list(size_list, data)
            category_col_name, id_col_name = 'categories', 'book_id',
        else:
            raise ValueError(f"Unsupported dataset:: {self.data_type}")
        return data, category_col_name, id_col_name

    @staticmethod
    def get_policy_data_ids_dict(category_groups, abs_areas, category_col, id_col_name):  # todo: delete
        category_item_ids = category_groups[id_col_name].tolist()
        category_list = category_groups[category_col].tolist()
        policy_data_ids_dict = {}
        for i in range(len(category_list)):
            policy_data_ids_dict[(category_list[i],)] = set(category_item_ids[i])
        for policy in abs_areas.keys():
            policy = policy if isinstance(policy, tuple) else (policy,)
            if len(policy) > 1:
                policy_data_ids_dict[policy] = set()
                for ac_rule in policy:
                    policy_data_ids_dict[policy] = set(policy_data_ids_dict[policy]).union(
                        policy_data_ids_dict[(ac_rule,)])
        return policy_data_ids_dict

    @staticmethod
    def get_policy_data_ids_dict_based_in_abs_areas(abs_areas):
        policy_data_ids_dict = dict()
        for policy in abs_areas.keys():
            policy_data_ids_dict[policy] = set()
            for policy2 in abs_areas.keys():
                if any(element in policy2 for element in policy):
                    policy_data_ids_dict[policy] = policy_data_ids_dict[policy] | abs_areas[policy2]
        return policy_data_ids_dict

    @staticmethod
    def get_area_name_and_data_ids(category_groups, category_col_name, id_col_name,
                                   lattice_creation_strategy=LATTICE_CREATION_ORIGINAL, supplementary_info=-1):
        areas = {}
        cache1 = {}
        cache = {}
        category_item_ids = category_groups[id_col_name].tolist()
        category_list = category_groups[category_col_name].tolist()
        for i in range(len(category_list)):
            cache1[(category_list[i],)] = set(category_item_ids[i])
            cache[(category_list[i],)] = set(category_item_ids[i])
            areas[(category_list[i],)] = set(category_item_ids[i])

        desired_min_interaction_size = 0
        max_role_num_in_policy = len(category_list)
        if lattice_creation_strategy == LATTICE_CREATION_WITH_FIXED_NUMBER_OF_LAYERS and supplementary_info > 0:
            max_role_num_in_policy = supplementary_info  # supplementary_info is the desired num of layers
        elif lattice_creation_strategy == LATTICE_WITH_BOUNDED_INTERSECTION_SIZE and supplementary_info > 0:
            desired_min_interaction_size = supplementary_info
        elif lattice_creation_strategy != LATTICE_CREATION_ORIGINAL:
            raise ValueError(f"Unsupported configuration! lattice_creation_strategy: {lattice_creation_strategy}, "
                             f"supplementary_info: {supplementary_info}")

        for size in range(2, max_role_num_in_policy + 1):
            if len(cache) == 0:
                break
            print(f"size = {size}")
            keys = list(cache.keys())
            for t in keys:
                for single_cat in cache1:
                    if single_cat[0] not in t:
                        new_t = tuple(sorted(t + single_cat))
                        intersection = set(cache[t]).intersection(set(cache1[single_cat]))
                        if len(intersection) > desired_min_interaction_size:
                            cache[new_t] = intersection
                            areas[new_t] = intersection
                del cache[t]
        return areas

    @staticmethod
    def compute_exclusive_lattice(areas):
        """ genre groups:             genres          movieId  num
                                0     Action       [6, 9, 10]    3
                                1  Adventure    [1, 2, 8, 10]    4
                                2  Animation              [1]    1
                                3   Children        [1, 2, 8]    3
        areas = {('Action', 'Adventure'): {10}, ('Action', 'Crime'): {6}, ('Action', 'Thriller'): {10, 6},
                                ('Adventure', 'Animation'): {1}, ('Adventure', 'Children'): {8, 1, 2},
                                ('Adventure', 'Comedy'): {1}, ('Adventure', 'Fantasy'): {1, 2},
                                ('Adventure', 'Thriller'): {10}, ('Animation', 'Children'): {1},
                                ('Animation', 'Comedy'): {1}, ('Animation', 'Fantasy'): {1}, ('Children', 'Comedy'): {1},
                                ...}
        """
        sorted_keys = sorted(areas.keys(), key=lambda x: len(x), reverse=False)  # parents to children
        for i in range(len(sorted_keys)):
            for j in range(i + 1, len(sorted_keys)):
                if len(sorted_keys[j]) == len(sorted_keys[i]) + 1 and len(areas[sorted_keys[i]]) > 0 and all(
                        item in sorted_keys[j] for item in sorted_keys[i]):
                    areas[sorted_keys[i]] = areas[sorted_keys[i]] - areas[sorted_keys[j]]
            if len(areas[sorted_keys[i]]) == 0:
                del areas[sorted_keys[i]]
        return areas  # abs areas

    def prepare_knowledge(self, merging_areas, dominant_size):
        data_id_knowledge_dict = self.get_data_id_knowledge_dictionary()
        dominant_areas = {}
        leftovers = {}
        for key in merging_areas.keys():
            if len(merging_areas[key]) >= dominant_size:
                dominant_areas[key] = merging_areas[key]
            else:
                leftovers[key] = merging_areas[key]

        dominant_areas = {
            area_key: {id: data_id_knowledge_dict[id] for id in ids if id in data_id_knowledge_dict}
            for area_key, ids in dominant_areas.items()
        }
        leftovers = {
            area_key: {id: data_id_knowledge_dict[id] for id in ids if id in data_id_knowledge_dict}
            for area_key, ids in leftovers.items()
        }
        return dominant_areas, leftovers

    def get_data_id_knowledge_dictionary(self):
        knowledge_data = self.get_knowledge_data()  #
        data_id_knowledge_dict = self.get_data_id_knowledge_dict(knowledge_data)
        return data_id_knowledge_dict

    def get_data_id_knowledge_dict(self, data):
        if self.data_type in MOVIE_LENS_DATASET_NAMES:
            data_knowledge_dict = data.set_index('movieId').apply(
                lambda x: f"{x['title']}|{x['genres']}|{x['tags']}",
                axis=1).to_dict()

        elif self.data_type in AMAZON_BOOK_REVIEW_DATA_NAMES:
            # categories, description, authors, publisher, review_summaries, review_texts
            data_knowledge_dict = data.set_index('id').apply(
                lambda x: f"{x['Title']}|{x['categories']}|{x['description']}|{x['authors']}|{x['publisher']}|"
                          f"{x['review_summaries']}|{x['review_texts']}",
                axis=1).to_dict()
        else:
            raise ValueError(f"Unimplemented data type: {self.data_type}")
        return data_knowledge_dict
