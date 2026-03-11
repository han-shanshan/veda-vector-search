from strategies.base_strategy import BaseStrategy
from strategies.strategy_utils import initialize_idx_info_dict, get_best_fit_and_largest_child, absorb


class S4ParentFirstStrategyS1Opt1(BaseStrategy):  # Strategy 1 Opt1: Ancestor first; each time find the child that after
    # absorbing the area would become dominant; if no such child, find the largest child
    def __init__(self, dominant_size):
        super().__init__(dominant_size)

    def run(self, abs_areas):
        abs_area_keys = list(abs_areas.keys())
        sorted_genre_keys = sorted(abs_area_keys, key=lambda x: len(x), reverse=False)  # ascending order
        idx_info = initialize_idx_info_dict(abs_areas)
        for i in range(0, len(sorted_genre_keys)):  # ancestors to offsprings
            key = sorted_genre_keys[i]
            # Small areas → find largest child to merge. Prefer a non-dominant child; if not, randomly select one
            if len(abs_areas[key]) < self.dominant_size:
                best_fit_child, largest_child = get_best_fit_and_largest_child(key, sorted_genre_keys, abs_areas, start_idx=i+1, dominant_size=self.dominant_size)
                selected_child = best_fit_child if best_fit_child else largest_child
                if selected_child:
                    absorb(eating_area_name=selected_child, eaten_area_name=key, lattice=abs_areas, idx_info=idx_info)
        return abs_areas, idx_info
