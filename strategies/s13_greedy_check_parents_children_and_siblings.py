from strategies.base_strategy import BaseStrategy
from strategies.strategy_utils import initialize_idx_info_dict, merge_node_with_selected_node, \
    find_selected_node_with_cost_function


class S13GreedyStrategyCheckParentsChildrenAndRelatives(BaseStrategy):  # goals: make more areas dominant; handle leftover properly
    def __init__(self, dominant_size):
        super().__init__(dominant_size)

    def run(self, abs_areas):
        idx_info = initialize_idx_info_dict(abs_areas)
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

