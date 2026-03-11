import copy
import math
from strategies.base_adaptive_strategy import BaseAdaptiveStrategy
from strategies.strategy_utils import initialize_idx_info_dict, merge_node_with_selected_node, get_single_key_query_plans, update_query_plan, \
    find_selected_node_with_total_query_benefit


class S52GreedyPaddingTotalBenefitMergingNoSiblingsHNSWOnly(BaseAdaptiveStrategy):
    # goals: make more areas dominant; handle leftover properly
    def __init__(self, dominant_size, desired_sa=1.0,alpha=0.0):
        super().__init__(dominant_size, desired_sa)
        self.set_alpha(alpha)

    def run(self, lattice):
        idx_info = initialize_idx_info_dict(lattice)
        if self.desired_sa > 1:
            abs_area_archive = copy.deepcopy(lattice)
            data_size = sum(len(v) for v in lattice.values())
            buffer_size = int(math.ceil(data_size * (self.desired_sa - 1)))
            lattice, idx_info = self.pre_padding_greedy(lattice, idx_info, buffer_size, ex_lattice=abs_area_archive)
            print(f"after COPY, SA = {sum([len(x) for x in lattice.values()]) / 171205}")

        area_names_in_decreasing_size = sorted(list(lattice.keys()), key=lambda x: len(lattice[x]), reverse=True)
        sorted_keys_parent_first = sorted(list(lattice.keys()), key=lambda x: len(x), reverse=False)
        query_plan = get_single_key_query_plans(idx_info)
        for i in range(len(area_names_in_decreasing_size)):
            area_name = area_names_in_decreasing_size[i]
            if area_name in lattice and len(lattice[area_name]) < self.dominant_size:
                #  area_name in abs_areas as the area might be deleted due to merging
                selected_node = find_selected_node_with_total_query_benefit(self.dominant_size, self.alpha, lattice,
                                                                            area_name, query_plan,
                                                                            sorted_keys_parent_first,
                                                                            with_siblings=False)
                if selected_node:
                    eating_node, eaten_node = merge_node_with_selected_node(lattice, area_name, idx_info, selected_node)
                    query_plan = update_query_plan(query_plan, eating_node=eating_node, eaten_node=eaten_node,
                                                   operation_type="merge", new_node_size=len(lattice[eating_node]))
                    # for role in query_plan:
                    #     if eaten_node in query_plan[role] or eating_node in query_plan[role]:
                    #         query_plan[role] = get_query_plan_for_a_single_key(all_policies=new_key_area_dict.keys(),
                    #                                                     key_area_dict=new_key_area_dict, role=role)
        return lattice, idx_info

    def post_processing(self, lattice, idx_info, ex_lattice):
        return self.post_processing_based_on_overall_benefits(lattice, idx_info, ex_lattice,
                                                              is_complete_version=False, is_hnsw_only=True)
