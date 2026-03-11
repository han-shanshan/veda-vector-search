import copy
import math
from strategies.base_adaptive_strategy import BaseAdaptiveStrategy
from strategies.strategy_utils import initialize_idx_info_dict, find_selected_node_with_cost_function, \
    merge_node_with_selected_node, pre_padding_greedy_original, get_single_key_query_plans, \
    find_selected_node_with_benefit_ratio, update_query_plan


class S23GreedyPaddingBenefitRatioMergingOriginal(BaseAdaptiveStrategy):
    # goals: make more areas dominant; handle leftover properly
    def __init__(self, dominant_size, desired_sa=1.0):
        super().__init__(dominant_size, desired_sa)

    def run(self, abs_areas):
        idx_info = initialize_idx_info_dict(abs_areas)
        if self.desired_sa > 1:
            abs_area_archive = copy.deepcopy(abs_areas)
            data_size = len(set().union(*abs_areas.values()))
            buffer_size = int(math.ceil(data_size * (self.desired_sa - 1)))
            abs_areas, idx_info = pre_padding_greedy_original(abs_areas, idx_info, buffer_size,
                                                              abs_area_axiv=abs_area_archive,
                                                              dominant_size=self.dominant_size)
        area_names_in_decreasing_size = sorted(list(abs_areas.keys()), key=lambda x: len(abs_areas[x]), reverse=True)
        sorted_keys_parent_first = sorted(list(abs_areas.keys()), key=lambda x: len(x), reverse=False)
        query_plan = get_single_key_query_plans(idx_info)
        for i in range(len(area_names_in_decreasing_size)):
            area_name = area_names_in_decreasing_size[i]
            if area_name in abs_areas and len(abs_areas[area_name]) < self.dominant_size:
                #  area_name in abs_areas as the area might be deleted due to merging
                selected_node = find_selected_node_with_benefit_ratio(abs_areas,
                                                                      area_name, query_plan, sorted_keys_parent_first)
                if selected_node:
                    eating_node, eaten_node = merge_node_with_selected_node(abs_areas, area_name, idx_info,
                                                                            selected_node)
                    query_plan = update_query_plan(query_plan, eating_node=eating_node, eaten_node=eaten_node,
                                                   operation_type="merge", new_node_size=len(abs_areas[eating_node]))
        return abs_areas, idx_info

    def post_processing(self, lattice, idx_info, ex_lattice):
        lattice, idx_info = self.split_small_areas_into_leftovers(lattice, ex_lattice, idx_info)
        return lattice, idx_info
        # return self.post_processing_based_on_overlapping_original(lattice, idx_info, abs_area_axiv)