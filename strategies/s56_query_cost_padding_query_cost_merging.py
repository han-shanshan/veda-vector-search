import copy
import math
from strategies.base_adaptive_strategy import BaseAdaptiveStrategy
from strategies.strategy_utils import initialize_idx_info_dict, get_single_key_query_plans, find_ancestors, \
    get_total_benefit_for_merge, absorb


class S56TotalQueryCostPaddingTotalQueryCostMerging(BaseAdaptiveStrategy):
    def __init__(self, dominant_size, desired_sa=1.0, alpha=0.0):
        super().__init__(dominant_size, desired_sa)
        self.set_alpha(alpha)

    def run(self, lattice):
        idx_info = initialize_idx_info_dict(lattice)
        if self.desired_sa > 1:
            ex_lattice = copy.deepcopy(lattice)
            data_size = sum(len(v) for v in lattice.values())
            buffer_size = int(math.ceil(data_size * (self.desired_sa - 1)))
            lattice, idx_info = self.copy_with_total_benefit_with_deletion(lattice, idx_info, buffer_size,
                                                                           ex_lattice=ex_lattice)
            print(f"after COPY, SA = {sum([len(x) for x in lattice.values()]) / 171205}")

        ###########
        children_to_parents_keys = sorted(list(lattice.keys()), key=lambda x: len(x), reverse=True)  # descending order
        ancestors = find_ancestors(children_to_parents_keys)
        while True:
            merge_pairs = {}
            query_plan = get_single_key_query_plans(idx_info)
            for child in ancestors:
                for ancestor in ancestors[child]:
                    if child in lattice and ancestor in lattice:
                        if len(lattice[child]) > len(lattice[ancestor]):
                            eating_node, eaten_node = child, ancestor
                        else:
                            eating_node, eaten_node = ancestor, child
                        # todo: remove sizes in query plan
                        merge_pairs[(eating_node, eaten_node)] = get_total_benefit_for_merge(self.dominant_size,
                                                                                             self.alpha, lattice,
                                                                                             query_plan, eating_node,
                                                                                             eaten_node)
            if merge_pairs == {}:
                break
            (eating_node, eaten_node) = max(merge_pairs, key=merge_pairs.get)
            if merge_pairs[(eating_node, eaten_node)] <= 0:
                break
            absorb(eating_area_name=eating_node, eaten_area_name=eaten_node, lattice=lattice, idx_info=idx_info)
            del ancestors[eaten_node]
        return lattice, idx_info

    def post_processing(self, lattice, idx_info, ex_lattice):
        return self.post_processing_based_on_overall_benefits(lattice, idx_info, ex_lattice)
