from abc import ABC, abstractmethod

from strategies.strategy_utils import add_area_info_to_idx_dict


class BaseStrategy(ABC):
    # @abstractmethod
    def __init__(self, dominant_size):
        self.dominant_size = dominant_size

    @abstractmethod
    def run(self, abs_area):
        pass

    def split_small_areas_into_leftovers(self, merging_areas, abs_area_archive, idx_area_info):
        # split small areas into leftovers
        area_name_list = list(merging_areas.keys())
        # for x in area_name_list:
        #     print(f"area name = {x}, {len(merging_areas[x])}")
        for area_name in area_name_list:
            # if area_name == ('Category_1', 'Category_10', 'Category_35'):
            #     print(f"aaa, {len(merging_areas[area_name])}")
            if len(merging_areas[area_name]) < self.dominant_size:
                sub_area_list = idx_area_info[area_name]
                del idx_area_info[area_name]
                del merging_areas[area_name]
                for (sub_area_name, sub_abs_area_size) in sub_area_list:
                    if sub_area_name not in merging_areas:
                        merging_areas[sub_area_name] = abs_area_archive[sub_area_name]
                        add_area_info_to_idx_dict(idx_info=idx_area_info, big_area_name=sub_area_name,
                                                  sub_area_name=sub_area_name, sub_abs_area_size=sub_abs_area_size)
        return merging_areas, idx_area_info