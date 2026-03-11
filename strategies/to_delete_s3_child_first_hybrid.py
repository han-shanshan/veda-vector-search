from strategies.base_strategy import BaseStrategy
from strategies.strategy_utils import initialize_idx_info_dict, add_area_info_to_idx_dict, get_parents_on_adjacent_layers, \
    copy_data_to_parents, absorb


# If current area not dominant: find all parents; duplicates and merge
# If dominant: merge all non - dominant parents areas
class S3ChildFirstHybridStrategy(BaseStrategy):
    def __init__(self, dominant_size):
        super().__init__(dominant_size)

    def run(self, abs_areas):
        sorted_genre_keys = sorted(list(abs_areas.keys()), key=lambda x: len(x), reverse=True)  # descending order
        idx_info = initialize_idx_info_dict(abs_areas)
        i = 0
        while i < len(sorted_genre_keys):
            k = sorted_genre_keys[i]
            # print(f"    process key {k}; size: {len(abs_areas[k])}")
            if len(abs_areas[k]) < self.dominant_size:  # Small areas: find all parents; duplicates and merge
                parents = get_parents_on_adjacent_layers(k, abs_areas)
                if len(parents) > 0:
                    copy_data_to_parents(area_name=k, abs_areas=abs_areas, parents=parents, idx_info=idx_info)
            else:  # If dominant: merge all non - dominant parents areas
                parents = get_parents_on_adjacent_layers(k, abs_areas)
                for p in parents:
                    if len(abs_areas[p]) < self.dominant_size:  # only select small parents
                        absorb(eating_area_name=k, eaten_area_name=p, lattice=abs_areas, idx_info=idx_info)
                        sorted_genre_keys.remove(p)  # todo: might be errors
            i += 1
        return abs_areas, idx_info
