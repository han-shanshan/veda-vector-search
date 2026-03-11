from strategies.base_strategy import BaseStrategy
from strategies.strategy_utils import add_area_info_to_idx_dict, initialize_idx_info_dict, get_parents_on_adjacent_layers, \
    get_best_fit_and_largest_child, absorb, copy_data_to_parents


class S6ParentFirstStrategyS1HybridOptimized(BaseStrategy):
    # Strategy 1 Opt1: Ancestor first; each time find a child that after
    # absorbing the area would become dominant; if no such child, duplicate the area and merge to its parents
    def __init__(self, dominant_size):
        super().__init__(dominant_size)

    def run(self, abs_areas):
        abs_area_keys = list(abs_areas.keys())
        sorted_category_keys = sorted(abs_area_keys, key=lambda x: len(x), reverse=False)  # ascending order
        idx_info = initialize_idx_info_dict(abs_areas)
        for i in range(0, len(sorted_category_keys)):  # ancestors to offsprings
            key = sorted_category_keys[i]
            # print(f"    process key {key}; size: {len(abs_areas[key])}")

            # Small areas → find largest child to merge. Prefer a non-dominant child; if not, randomly select one
            if len(abs_areas[key]) < self.dominant_size:
                potential_dominant_child, _ = get_best_fit_and_largest_child(key, sorted_category_keys, abs_areas,
                                                                             start_idx=i + 1,
                                                                             dominant_size=self.dominant_size)
                if potential_dominant_child:  # merge to the child to form a dominant area
                    absorb(eating_area_name=potential_dominant_child,
                           eaten_area_name=key, lattice=abs_areas, idx_info=idx_info)
                else:  # find non-dominant parents to see if can form a dominant area
                    parents = get_parents_on_adjacent_layers(key, abs_areas)
                    if len(parents) > 0:
                        copy_data_to_parents(key, abs_areas, parents, idx_info)
        return abs_areas, idx_info

    def get_potential_dominant_parent(self, key, abs_areas):
        parents = get_parents_on_adjacent_layers(key, abs_areas)
        if len(parents) == 0:
            return None
        for p in parents:
            current_size = len(abs_areas[p])
            if current_size + abs_areas[key] >= self.dominant_size:
                return p
        return None
