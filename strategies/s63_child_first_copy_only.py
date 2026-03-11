import copy
import math
from strategies.base_adaptive_strategy import BaseAdaptiveStrategy
from strategies.strategy_utils import initialize_idx_info_dict, get_single_key_query_plans, find_ancestors, \
    get_total_benefit_for_merge, absorb, get_total_benefit_for_merging_with_renewed_plan, \
    get_total_benefit_for_merge_with_renewed_plan_hnsw_only


class S63ChildFirstCopyOnly(BaseAdaptiveStrategy):
    def __init__(self, dominant_size, desired_sa=1.0, alpha=0.0):
        super().__init__(dominant_size, desired_sa)
        self.set_alpha(alpha)

    def run(self, lattice):
        idx_info = initialize_idx_info_dict(lattice)
        if self.desired_sa > 1:
            # ex_lattice = copy.deepcopy(lattice)
            data_size = sum(len(v) for v in lattice.values())
            buffer_size = int(math.ceil(data_size * (self.desired_sa - 1)))
            lattice, idx_info = self.pre_padding_with_child_first(lattice, idx_info, buffer_size)
            print(f"after COPY, SA = {sum([len(x) for x in lattice.values()]) / 171205}")
        return lattice, idx_info

    def post_processing(self, lattice, idx_info, ex_lattice):
        return self.split_small_areas_into_leftovers(lattice, ex_lattice, idx_info)
