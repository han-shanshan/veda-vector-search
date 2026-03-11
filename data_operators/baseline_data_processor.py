from data_operators.data_processor import ACDataProcessor
from tools.file_name_util import FilePathUtils
from tools.meta_storage_util import MetaUtils


class BaselineDataProcessor(ACDataProcessor):
    def __init__(self, data_type):
        super().__init__(data_type)

    # def create_area_file(self, desired_category_num=-1):
    #     data, category_col_name, id_col_name = self.get_categories_and_ids(desired_category_num)
    #     individual_ac_areas = self.get_individual_areas(data, category_col=category_col_name, id_col=id_col_name)
    #     id_to_ac_policies = self.get_id_to_ac_policies_mapping(individual_ac_areas)
    #     dataset_name = FilePathUtils.get_dataset_name(data_type=self.data_type, category_num=desired_category_num)
    #     MetaUtils.store_individual_ac_area_data(dataset_name=dataset_name, individual_ac_area_dict=individual_ac_areas)
    #     MetaUtils.store_id_to_ac_policies_dict(dataset_name=dataset_name, id_to_ac_policies=id_to_ac_policies)

    def create_area_file(self, dataset_name):
        abs_areas = MetaUtils.read_abs_area_data(dataset_name=dataset_name)
        individual_ac_areas = dict()
        for area_name in abs_areas.keys():
            for role in area_name:
                if role not in individual_ac_areas:
                    individual_ac_areas[role] = set()
                individual_ac_areas[role] = individual_ac_areas[role] | abs_areas[area_name]
        id_to_ac_policies = self.get_id_to_ac_policies_mapping(individual_ac_areas)
        MetaUtils.store_individual_ac_area_data(dataset_name=dataset_name, individual_ac_area_dict=individual_ac_areas)
        MetaUtils.store_id_to_ac_policies_dict(dataset_name=dataset_name, id_to_ac_policies=id_to_ac_policies)

    @staticmethod
    def get_individual_areas(category_groups, category_col, id_col):
        areas = {}
        category_item_ids = category_groups[id_col].tolist()
        category_list = category_groups[category_col].tolist()
        for i in range(len(category_list)):
            areas[category_list[i]] = set(category_item_ids[i])
        return areas

    @staticmethod
    def get_id_to_ac_policies_mapping(individual_ac_areas: dict):
        id_to_acs = dict()
        for ac in individual_ac_areas.keys():
            for item_id in individual_ac_areas[ac]:
                if item_id not in id_to_acs:
                    id_to_acs[item_id] = []
                id_to_acs[item_id].append(ac)
        for key in id_to_acs:
            id_to_acs[int(key)] = ",".join(id_to_acs[key])
        return id_to_acs

    def prepare_knowledge_storage_for_baselines(self, individual_ac_area_data, strategy_type,
                                                id_to_ac_policies_dict: dict = None):
        data = self.get_knowledge_data()  #
        # data.head(10).to_csv(f"{self.data_type}-testttt.csv", index=False)  #
        # print(f"top 10 knowledge data: {data.head(10)}")

        data_knowledge_dict = self.get_data_id_knowledge_dict(data)
        # print(f"data_knowledge_dict.keys()) = {data_knowledge_dict.keys()}")
        # print(f"total num of keys in data_knowledge_dict: {len(data_knowledge_dict.keys())}")
        # for k in individual_ac_area_data.keys():
        #     print(f"keys = {k}, len = {len(individual_ac_area_data[k])}")

        if strategy_type == 111:  # base1: mixed info
            if not id_to_ac_policies_dict:
                raise ValueError(f"Invalid supplementary info dict")
            # print(f"individual_ac_area_data = {individual_ac_area_data}")
            # print(f"========")
            temp_dictionary = {}
            for area_key, ids in individual_ac_area_data.items():
                for item_id in ids:
                    if item_id in data_knowledge_dict and item_id in id_to_ac_policies_dict:
                        temp_dictionary[item_id] = f"{id_to_ac_policies_dict[item_id]} | {data_knowledge_dict[item_id]}"
            areas = {("general",): temp_dictionary}
            # print(f"{area[('general',)].keys()}")
            # print(f"----{len(area[('general',)].keys())}")
        elif strategy_type in [222, 333]:
            areas = {
                (ac,): {id: data_knowledge_dict[id] for id in ids if id in data_knowledge_dict}
                for ac, ids in individual_ac_area_data.items()
            }
        else:
            raise ValueError(f"Unimplemented strategy type: {strategy_type}")
        return areas
