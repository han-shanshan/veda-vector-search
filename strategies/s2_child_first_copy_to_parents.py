from strategies.base_strategy import BaseStrategy
from strategies.strategy_utils import initialize_idx_info_dict, add_area_info_to_idx_dict, get_parents_on_adjacent_layers, \
    copy_data_to_parents


class S2ChildFirstStrategy(BaseStrategy):
    def __init__(self, dominant_size):
        super().__init__(dominant_size)

    def run(self, abs_areas):
        chlid_first_keys = sorted(list(abs_areas.keys()), key=lambda x: len(x), reverse=True)  # descending order
        idx_info = initialize_idx_info_dict(abs_areas)
        i = 0
        while i < len(chlid_first_keys):
            k = chlid_first_keys[i]
            # print(f"    process key {k}; size: {len(abs_areas[k])}")
            # Small areas →  find all parents; duplicates and merge
            if len(abs_areas[k]) < self.dominant_size:
                parents = get_parents_on_adjacent_layers(k, abs_areas)
                if len(parents) > 0:
                    copy_data_to_parents(area_name=k, abs_areas=abs_areas, parents=parents, idx_info=idx_info)
                    # print(f"    copy {k} to parents {parents}")
            i += 1
        return abs_areas, idx_info
