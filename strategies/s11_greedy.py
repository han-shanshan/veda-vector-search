from strategies.base_strategy import BaseStrategy
from strategies.strategy_utils import add_area_info_to_idx_dict, initialize_idx_info_dict, \
    get_best_fit_and_largest_child, get_best_fit_and_largest_parent, get_cost, absorb


class S11GreedyStrategy(BaseStrategy):  # goals: make more areas dominant; handle leftover properly
    def __init__(self, dominant_size):
        super().__init__(dominant_size)

    def run(self, abs_areas):
        abs_area_keys = list(abs_areas.keys())
        area_names_in_decreasing_size = sorted(abs_area_keys, key=lambda x: len(abs_areas[x]), reverse=True)
        sorted_keys = sorted(abs_area_keys, key=lambda x: len(x), reverse=False) # sorted(abs_area_keys)
        idx_info = initialize_idx_info_dict(abs_areas)
        for i in range(len(area_names_in_decreasing_size)):
            area_name = area_names_in_decreasing_size[i]
            if area_name in abs_areas and len(abs_areas[area_name]) < self.dominant_size:
                #  area_name in abs_areas as the area might be deleted due to merging
                best_fit_child, largest_child = get_best_fit_and_largest_child(key=area_name,
                                                                               parent_to_children_keys=sorted_keys,
                                                                               abs_areas=abs_areas,
                                                                               start_idx=0,
                                                                               dominant_size=self.dominant_size)
                best_fit_parent, largest_parent = get_best_fit_and_largest_parent(key=area_name, abs_areas=abs_areas,
                                                                                  dominant_size=self.dominant_size)
                selected_child = best_fit_child if best_fit_child else largest_child
                selected_parent = best_fit_parent if best_fit_parent else largest_parent
                selected_node = None
                if selected_parent and selected_child:  # choose one between the two
                    parent_cost = get_cost(area_name1=area_name, area_name2=selected_parent, idx_info=idx_info)
                    child_cost = get_cost(area_name1=area_name, area_name2=selected_child, idx_info=idx_info)
                    selected_node = selected_child if child_cost <= parent_cost else selected_parent
                elif selected_parent:
                    selected_node = selected_parent
                elif selected_child:
                    selected_node = selected_child
                if selected_node:
                    if len(abs_areas[selected_node]) >= len(abs_areas[area_name]):
                        eating_area_name, eaten_area_name = selected_node, area_name
                    else:
                        eating_area_name, eaten_area_name = area_name, selected_node
                    absorb(eating_area_name, eaten_area_name, abs_areas, idx_info)
        return abs_areas, idx_info
