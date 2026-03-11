import copy
import math
from strategies.base_adaptive_strategy import BaseAdaptiveStrategy
from strategies.strategy_utils import initialize_idx_info_dict, find_children_on_adjacent_layers, get_parents_on_adjacent_layers, find_siblings, \
    merge_node_with_selected_node


class S21GreedyWithUtilityFixedSA(BaseAdaptiveStrategy):  # goals: make more areas dominant; handle leftover properly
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
            buffer_size = int(math.ceil(data_size * (self.desired_sa - 1)))
            abs_areas, idx_info = self.pre_padding_greedy(abs_areas, idx_info, buffer_size,
                                                          ex_lattice=abs_area_archive)

        sorted_keys_parent_first = sorted(list(abs_areas.keys()), key=lambda x: len(x), reverse=False)
        counter_dict = {}
        for i in range(len(sorted_keys_parent_first)):
            area_name = sorted_keys_parent_first[i]
            e_count = len(abs_areas[area_name])
            sup_count = 0
            for j in range(i, len(sorted_keys_parent_first)):
                area_name2 = sorted_keys_parent_first[j]
                # find descendants
                if all(element in area_name2 for element in
                       (area_name if isinstance(area_name, tuple) else (area_name,))):
                    sup_count += len(abs_areas[area_name2])
            counter_dict[area_name] = {"eCount": e_count, "supCount": sup_count}

        area_names_in_decreasing_size = sorted(list(abs_areas.keys()), key=lambda x: len(abs_areas[x]), reverse=True)
        for i in range(len(area_names_in_decreasing_size)):
            area_name = area_names_in_decreasing_size[i]
            if area_name in abs_areas and len(abs_areas[area_name]) < self.dominant_size:
                #  area_name in abs_areas as the area might be deleted due to merging
                children = find_children_on_adjacent_layers(lattice=area_name, parent_to_children_keys=sorted_keys_parent_first,
                                                            start_idx=0, abs_areas=abs_areas)
                parents = get_parents_on_adjacent_layers(key=area_name, abs_areas=abs_areas)
                siblings = find_siblings(key=area_name, parent_to_child_keys=sorted_keys_parent_first, start_idx=0)
                candidates = [item for item in children + parents + siblings if item in abs_areas]
                max_utility = -1
                selected_node = None
                # for candidate_node in candidates:  # compute new utility for candidate node
                #     utility = counter_dict[candidate_node]["eCount"]
                #     if all(element in area_name for element in candidate_node):
                #         utility = utility + counter_dict[area_name]["eCount"]
                #     utility /= (counter_dict[candidate_node]["supCount"] + counter_dict[area_name]["eCount"])
                #     if utility > max_utility:
                #         max_utility = utility
                #         selected_node = candidate_node
                for candidate_node in candidates:
                    utility = counter_dict[candidate_node]["eCount"] + counter_dict[area_name]["eCount"]
                    utility /= (counter_dict[candidate_node]["supCount"] + counter_dict[area_name]["eCount"])
                    if utility > max_utility:
                        max_utility = utility
                        selected_node = candidate_node
                if selected_node:
                    eating_area_name, eaten_area_name = merge_node_with_selected_node(abs_areas, area_name,
                                                                                      idx_info, selected_node)
                    # if parents absorb children
                    if all(element in eaten_area_name for element in
                           (eating_area_name if isinstance(eating_area_name, tuple) else (eating_area_name,))):
                        counter_dict[eating_area_name]["eCount"] += counter_dict[eaten_area_name]["eCount"]
                    counter_dict[eating_area_name]["supCount"] += counter_dict[eaten_area_name]["eCount"]
                    del counter_dict[eaten_area_name]
        return abs_areas, idx_info
