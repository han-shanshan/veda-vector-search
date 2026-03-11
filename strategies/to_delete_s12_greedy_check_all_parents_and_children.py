from strategies.base_strategy import BaseStrategy
from strategies.strategy_utils import initialize_idx_info_dict, get_cost, find_children_on_adjacent_layers, get_parents_on_adjacent_layers, absorb


class S12GreedyStrategyCheckParentsAndChildren(BaseStrategy):  # goals: make more areas dominant; handle leftover properly
    def __init__(self, dominant_size):
        super().__init__(dominant_size)

    def run(self, abs_areas):
        abs_area_keys = list(abs_areas.keys())
        area_names_in_decreasing_size = sorted(abs_area_keys, key=lambda x: len(abs_areas[x]), reverse=True)
        sorted_keys = sorted(abs_area_keys, key=lambda x: len(x), reverse=False)  # sorted(abs_area_keys)
        idx_info = initialize_idx_info_dict(abs_areas)
        for i in range(len(area_names_in_decreasing_size)):
            area_name = area_names_in_decreasing_size[i]
            if area_name in abs_areas and len(abs_areas[area_name]) < self.dominant_size:
                #  area_name in abs_areas as the area might be deleted due to merging
                children = find_children_on_adjacent_layers(lattice=area_name, parent_to_children_keys=sorted_keys, start_idx=0,
                                                            abs_areas=abs_areas)
                parents = get_parents_on_adjacent_layers(key=area_name, abs_areas=abs_areas)
                flag_area_name, selected_node, flag_cost = None, None, -1
                candidates = [item for item in children + parents if item in abs_areas]
                for candiate_node in candidates:
                    cost = get_cost(area_name1=area_name, area_name2=candiate_node, idx_info=idx_info)
                    if flag_cost == -1 or flag_cost > cost:
                        flag_cost = cost
                        selected_node = candiate_node
                if selected_node:
                    # if len(abs_areas[selected_node]) + len(abs_areas[area_name]) >= self.dominant_size:  # absorb
                    if len(abs_areas[selected_node]) >= len(abs_areas[area_name]):
                        eating_area_name, eaten_area_name = selected_node, area_name
                    else:
                        eating_area_name, eaten_area_name = area_name, selected_node
                    absorb(eating_area_name, eaten_area_name, abs_areas, idx_info)
        return abs_areas, idx_info
