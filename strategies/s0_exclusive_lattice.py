from strategies.base_strategy import BaseStrategy
from strategies.strategy_utils import initialize_idx_info_dict, add_area_info_to_idx_dict, get_parents_on_adjacent_layers, \
    copy_data_to_parents


class S0ExclusiveLattice(BaseStrategy):
    def __init__(self, dominant_size):
        super().__init__(dominant_size)

    def run(self, abs_areas):
        idx_info = initialize_idx_info_dict(abs_areas)
        return abs_areas, idx_info
