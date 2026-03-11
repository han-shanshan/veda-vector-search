import copy
import math
import time
from strategies.base_adaptive_strategy import BaseAdaptiveStrategy
from strategies.strategy_utils import initialize_idx_info_dict, get_single_key_query_plans, find_ancestors, \
    absorb, get_total_benefit_for_merge_with_renewed_plan_hnsw_only
from tools.statistic_tool import StatisticTool


class S68IterativeTotalQueryBenefitRatioPaddingExclusiveOnlyS61WithDeletion(BaseAdaptiveStrategy):
    def __init__(self, dominant_size, desired_sa=1.0, alpha=0.0):
        super().__init__(dominant_size, desired_sa)
        self.set_alpha(alpha)

    def run(self, lattice):
        idx_info = initialize_idx_info_dict(lattice)
        data_size_before_copy = -1
        ex_lattice = copy.deepcopy(lattice)
        ex_lattice_size = len(set().union(*ex_lattice.values()))

        while True:
            if self.desired_sa > 1:
                data_size = sum(len(v) for v in lattice.values())
                buffer_size = int(math.ceil(ex_lattice_size * self.desired_sa)) - data_size
                run_strategy_start_time = time.time()
                lattice, idx_info = self.copy_with_total_benefit_with_deletion(lattice, idx_info, buffer_size,
                                                                               ex_lattice=ex_lattice,
                                                                               is_complete_version=True,
                                                                               is_hnsw_only=True,
                                                                               is_ex_node_only=True,
                                                                               divided_by_storage=True)
                print(f"after COPY, SA = {sum([len(x) for x in lattice.values()]) / data_size}")
                print(f"copy time: {time.time() - run_strategy_start_time} s ")
            # print("==============lattice after copying===============")
            # StatisticTool().plot_abs_areas(abs_areas=lattice)

            data_size_after_copy = len(set().union(*lattice.values()))
            if data_size_after_copy == data_size_before_copy:
                break
            data_size_before_copy = data_size_after_copy
            ###########
            children_to_parents_keys = sorted(list(lattice.keys()), key=lambda x: len(x), reverse=True)  # descending
            ancestors = find_ancestors(children_to_parents_keys)
            is_merge_applied = False
            run_strategy_start_time = time.time()
            merge_counter = 0
            while True:
                merge_pairs = {}
                query_plan = get_single_key_query_plans(idx_info)
                for child in ancestors:
                    for ancestor in ancestors[child]:
                        if child in lattice and ancestor in lattice:
                            # if len(lattice[child]) > len(lattice[ancestor]):
                            #     eating, eaten = child, ancestor
                            # else:
                            #     eating, eaten = ancestor, child
                            eating, eaten = ancestor, child
                            merge_pairs[(eating, eaten)] = get_total_benefit_for_merge_with_renewed_plan_hnsw_only(
                                lattice=lattice, query_plan=query_plan,
                                eating_node=eating, eaten_node=eaten, idx_area_info=idx_info)
                if merge_pairs == {}:
                    break
                (eating, eaten) = max(merge_pairs, key=merge_pairs.get)
                if merge_pairs[(eating, eaten)] <= 0:
                    break
                absorb(eating_area_name=eating, eaten_area_name=eaten, lattice=lattice, idx_info=idx_info)
                # print(f"    merge {eaten} to {eating}")
                is_merge_applied = True
                merge_counter += 1
                del ancestors[eaten]
            if not is_merge_applied:
                break
            print(f"merge time: {time.time() - run_strategy_start_time} s; {merge_counter} merged ")
        return lattice, idx_info

    def post_processing(self, lattice, idx_info, ex_lattice):
        return self.split_small_areas_into_leftovers(lattice, ex_lattice, idx_info)