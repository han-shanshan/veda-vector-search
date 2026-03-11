from strategies.base_strategy import BaseStrategy
from strategies.strategy_utils import initialize_idx_info_dict, get_largest_child, absorb


class S1ParentFirstStrategy(BaseStrategy):  # Strategy 1: Ancestor first; each time merge into the largest child
    def __init__(self, dominant_size):
        super().__init__(dominant_size)

    def run(self, abs_areas):
        abs_area_keys = list(abs_areas.keys())
        sorted_genre_keys = sorted(abs_area_keys, key=lambda x: len(x), reverse=False)  # ascending order
        idx_info = initialize_idx_info_dict(abs_areas)
        for i in range(0, len(sorted_genre_keys)):  # ancestors to offsprings
            key = sorted_genre_keys[i]
            # print(f"    process key {key}; size: {len(abs_areas[key])}")
            # Small areas → find largest child to merge. Prefer a non-dominant child; if not, randomly select one
            if len(abs_areas[key]) < self.dominant_size:
                largest_child_key = get_largest_child(key, sorted_genre_keys, abs_areas, start_idx=i + 1)
                if largest_child_key:
                    absorb(eating_area_name=largest_child_key, eaten_area_name=key, lattice=abs_areas,
                           idx_info=idx_info)
        return abs_areas, idx_info



# class S1ParentFirstStrategyOptimized(BaseStrategy):  # Strategy 1: Ancestor first; each time merge into the largest child
#     def __init__(self, dominant_size):
#         super().__init__(dominant_size)
#
#     def run(self, abs_areas):
#         abs_area_keys = list(abs_areas.keys())
#         sorted_genre_keys = sorted(abs_area_keys, key=lambda x: len(x), reverse=False)  # ascending order
#         layer_dictionary = {}
#         for genre_key in abs_area_keys:
#             layer = len(genre_key)
#             if layer not in layer_dictionary:
#                 layer_dictionary[layer] = []
#             layer_dictionary[layer].append(genre_key)
#         for layer in layer_dictionary.keys():
#             layer_dictionary[layer] = sorted(layer_dictionary[layer], key=lambda x: len(abs_areas[x]), reverse=True)
#         parent_first_layers = sorted(list(layer_dictionary.keys()))
#         idx_info = initialize_idx_info_dict(abs_areas)
#         for i in range(len(parent_first_layers)):  # ancestors to offsprings
#             layer = parent_first_layers[i]
#             for key in layer_dictionary[layer]:
#                 # print(f"    process key {key}; size: {len(abs_areas[key])}")
#                 # Small areas → find largest child to merge. Prefer a non-dominant child; if not, randomly select one
#                 if len(abs_areas[key]) < self.dominant_size:
#                     if i < len(parent_first_layers) - 1:
#                         child_layer = parent_first_layers[i+1]
#                         largest_child_key = get_largest_child(key, layer_dictionary[child_layer], abs_areas, start_idx=0)
#                         if largest_child_key:
#                             absorb(eating_area_name=largest_child_key, eaten_area_name=key, abs_areas=abs_areas, idx_info=idx_info)
#         return abs_areas, idx_info
