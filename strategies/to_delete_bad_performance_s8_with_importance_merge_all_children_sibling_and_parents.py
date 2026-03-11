from strategies.base_strategy import BaseStrategy
from strategies.strategy_utils import initialize_idx_info_dict, find_children_on_adjacent_layers, absorb, get_parents_on_adjacent_layers, find_siblings

# todo: upd according to s9
# Goal: keep purity of original areas
class S8WithImportanceMergingAllChildrenParentsAndSiblings(BaseStrategy):
    def __init__(self, dominant_size):
        super().__init__(dominant_size)

    def run(self, abs_areas):
        abs_area_keys = list(abs_areas.keys())
        p_first_area_names = sorted(abs_area_keys, key=lambda x: len(x), reverse=False)  # sorted(abs_area_keys)  # Increasing order, parents to children
        idx_info = initialize_idx_info_dict(abs_areas)
        if all(len(area_data) > self.dominant_size for area_data in abs_areas.values()):
            return abs_areas, idx_info

        # Compute counter dictionary
        counter_dictionary = {}
        small_area_name_list = []
        for i in range(len(p_first_area_names)):
            area_name = p_first_area_names[i]
            e_count = len(abs_areas[area_name])
            sup_count = 0
            for j in range(i, len(p_first_area_names)):
                area_name2 = p_first_area_names[j]
                # find descendants
                if all(element in area_name2 for element in
                       (area_name if isinstance(area_name, tuple) else (area_name,))):
                    sup_count += len(abs_areas[area_name2])
            counter_dictionary[area_name] = {"eCount": e_count, "supCount": sup_count}
            if e_count < self.dominant_size:
                small_area_name_list.append(area_name)

        # merge with children as this would not impact the purity of children # ascending order
        small_area_names_sorted_by_importance = sorted(small_area_name_list,
                                                       key=lambda x: counter_dictionary[x]["eCount"] /
                                                                     counter_dictionary[x]["supCount"], reverse=False)
        for small_area_name in small_area_names_sorted_by_importance:
            if small_area_name in abs_areas:
                children = find_children_on_adjacent_layers(lattice=small_area_name, parent_to_children_keys=p_first_area_names,
                                                            start_idx=0, abs_areas=abs_areas)
                parents = get_parents_on_adjacent_layers(key=small_area_name, abs_areas=abs_areas)
                siblings = find_siblings(key=small_area_name, parent_to_child_keys=p_first_area_names, start_idx=0)
                candidates = [item for item in children + parents + siblings if item in abs_areas]
                utilities = {}
                for candidate_node in candidates:
                    if candidate_node in counter_dictionary:  # this node is not deleted
                        utility = counter_dictionary[candidate_node]["eCount"] + counter_dictionary[small_area_name][
                            "eCount"]
                        utility = utility / counter_dictionary[candidate_node]["supCount"]
                        utilities[candidate_node] = utility
                    else:
                        utilities[candidate_node] = -1
                candidates = [candidate for candidate in candidates if utilities[candidate] > 0]
                candidates = sorted(candidates, key=lambda x: utilities[x], reverse=True)
                for candidate in candidates:
                    absorb(eating_area_name=small_area_name, eaten_area_name=candidate, lattice=abs_areas, idx_info=idx_info)
                    if all(element in candidate for element in
                           (small_area_name if isinstance(small_area_name, tuple) else (small_area_name,))):
                        counter_dictionary[small_area_name]["eCount"] += counter_dictionary[candidate]["eCount"]
                    else:
                        counter_dictionary[small_area_name]["supCount"] += counter_dictionary[candidate]["eCount"]
                    del counter_dictionary[candidate]
                    if len(abs_areas[small_area_name]) >= self.dominant_size:
                        break
        return abs_areas, idx_info
