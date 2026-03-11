import copy
import math
from strategies.base_adaptive_strategy import BaseAdaptiveStrategy
from strategies.strategy_utils import initialize_idx_info_dict, find_selected_node_with_cost_function,\
    merge_node_with_selected_node


class S25DynamicGreedyPaddingCostMergingOverlappingPostprocessing(BaseAdaptiveStrategy):
    # goals: make more areas dominant; handle leftover properly
    def __init__(self, dominant_size, desired_sa=1.0):
        super().__init__(dominant_size, desired_sa)

    def run(self, abs_areas):
        idx_info = initialize_idx_info_dict(abs_areas)
        if self.desired_sa > 1:
            abs_area_archive = copy.deepcopy(abs_areas)
            # buffer_dictionary = build_buffer_dictionary(abs_areas)
            # if buffer_dictionary is {}:  # all areas are dominant
            #     return abs_areas, idx_info
            data_size = len(set().union(*abs_areas.values()))
            # data_size = sum(len(area_data) for area_data in abs_areas.values())
            buffer_size = int(math.ceil(data_size * (self.desired_sa - 1)))
            abs_areas, idx_info = self.pre_padding_greedy(abs_areas, idx_info, buffer_size,
                                                          ex_lattice=abs_area_archive)

        area_names_in_decreasing_size = sorted(list(abs_areas.keys()), key=lambda x: len(abs_areas[x]), reverse=True)
        sorted_keys_parent_first = sorted(list(abs_areas.keys()), key=lambda x: len(x), reverse=False)
        for i in range(len(area_names_in_decreasing_size)):
            area_name = area_names_in_decreasing_size[i]
            if area_name in abs_areas and len(abs_areas[area_name]) < self.dominant_size:
                #  area_name in abs_areas as the area might be deleted due to merging
                selected_node = find_selected_node_with_cost_function(abs_areas,
                                                                      area_name, idx_info, sorted_keys_parent_first)
                if selected_node:
                    merge_node_with_selected_node(abs_areas, area_name, idx_info, selected_node)
        return abs_areas, idx_info

    def post_processing(self, lattice, idx_info, ex_lattice):
        return self.post_processing_based_on_overlapping(lattice, idx_info, ex_lattice)
