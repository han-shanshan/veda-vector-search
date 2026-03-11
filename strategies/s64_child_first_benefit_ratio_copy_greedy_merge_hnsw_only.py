import math
from strategies.base_adaptive_strategy import BaseAdaptiveStrategy
from strategies.merge_ope_utils import update_node_combinations
from strategies.strategy_utils import initialize_idx_info_dict, absorb, get_key_areas_dict_without_sizes
from tools.query_plan_util import get_single_key_query_plans
from tools.statistic_tool import StatisticTool


class S64ChildFirstCopyBenefitRatioGreedyMerge(BaseAdaptiveStrategy):
    def __init__(self, dominant_size, desired_sa=1.0, alpha=0.0):
        super().__init__(dominant_size, desired_sa)
        self.set_alpha(alpha)

    def run(self, lattice):
        idx_info = initialize_idx_info_dict(lattice)
        if self.desired_sa > 1:
            # ex_lattice = copy.deepcopy(lattice)
            data_size = sum(len(v) for v in lattice.values())
            buffer_size = int(math.ceil(data_size * (self.desired_sa - 1)))
            lattice, idx_info = self.pre_padding_with_child_first_by_layers(lattice, idx_info, buffer_size,
                                                                            divided_by_storage=True)
            print(f"after COPY, SA = {sum([len(x) for x in lattice.values()]) / data_size}")
        query_plan = get_single_key_query_plans(idx_info, is_ilp=True)
        print(f"=========pure idx obtained after copy: {all(len(query_plan[x]) == 1 for x in query_plan.keys())}=========")
        # StatisticTool().print_full_query_plan(query_plan)
        key_area_dict = get_key_areas_dict_without_sizes(idx_info)
        lattice_nodes_in_decreasing_sizes = sorted(list(lattice.keys()), key=lambda x: len(lattice[x]), reverse=True)
        parent_to_child_nodes = sorted(list(lattice.keys()), key=lambda x: len(x), reverse=False)
        i = 0
        ################
        pure_node_combinations, pure_node_sizes = initiate_cache_for_merging(lattice)
        ################
        while i < len(lattice_nodes_in_decreasing_sizes):
            current_node = lattice_nodes_in_decreasing_sizes[i]
            if current_node in lattice and len(lattice[current_node]) < self.dominant_size:
                selected_node = find_selected_node_with_merging(lattice, current_node, parent_to_child_nodes,
                                                                pure_node_sizes=pure_node_sizes,
                                                                pure_node_combinations=pure_node_combinations,
                                                                with_siblings=True)
                if selected_node: # currently select the one with highest non-zero benefit; potential optimization:
                    # combine selection based on benefit & node size to find a best fit one
                    if len(selected_node) < len(current_node):
                        eating, eaten = selected_node, current_node
                    else:
                        eating, eaten = current_node, selected_node
                    ex_nodes_in_eaten = [ex_node for (ex_node, ex_size) in idx_info[eaten]]
                    # print(f"ex_nodes_in_eaten = {ex_nodes_in_eaten}")
                    for ex_node in ex_nodes_in_eaten:
                        index = key_area_dict[ex_node].index(eaten)  # find first occurrence
                        key_area_dict[ex_node][index] = eating
                    absorb(eating_area_name=eating, eaten_area_name=eaten, lattice=lattice, idx_info=idx_info)
                    ###############
                    update_node_combinations(pure_node_combinations, eating, eaten)
                    ###############
                    print(f"merge: {eaten} to {eating}")
                    if len(lattice[eating]) < self.dominant_size:
                        if eating != current_node:
                            lattice_nodes_in_decreasing_sizes[i] = eating
                        i -= 1  # need to process this node again
            i += 1
        query_plan = get_single_key_query_plans(idx_info, is_ilp=True)
        print(f"=========pure idx obtained: {all(len(query_plan[x]) == 1 for x in query_plan.keys())}=========")
        # StatisticTool().print_full_query_plan(query_plan)
        return lattice, idx_info

    def post_processing(self, lattice, idx_info, ex_lattice):
        return self.split_small_areas_into_leftovers(lattice, ex_lattice, idx_info)
