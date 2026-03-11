import copy
import math
import time
from strategies.base_adaptive_strategy import BaseAdaptiveStrategy
from strategies.strategy_utils import initialize_idx_info_dict, absorb, \
    get_total_benefit_for_merge_with_renewed_plan_hnsw_only, get_single_key_query_plans, find_ancestors, \
    get_key_areas_dict
from tools.statistic_tool import StatisticTool

# is_complete_version=True, is_hnsw_only=True, is_ex_node_only=True, divided_by_storage=True
class S70ModifiedTotalQueryBenefitRatioPaddingExclusiveOnlyS61WithoutDeletionWithPostprocessing(BaseAdaptiveStrategy):
    def __init__(self, dominant_size, desired_sa=1.0, alpha=0.0):
        super().__init__(dominant_size, desired_sa)
        self.set_alpha(alpha)

    def run(self, lattice):
        idx_info = initialize_idx_info_dict(lattice)
        data_size_before_copy = -1
        ex_lattice = copy.deepcopy(lattice)
        ex_lattice_size = len(set().union(*ex_lattice.values()))
        total_budget = int(math.ceil(ex_lattice_size * self.desired_sa))
        query_plan = None

        while True:
            if self.desired_sa > 1:
                data_size = sum(len(v) for v in lattice.values())
                buffer_size = total_budget - data_size
                run_strategy_start_time = time.time()
                lattice, idx_info = self.copy_with_benefit_ratio_no_deletion(lattice, idx_info, buffer_size,
                                                                             exausted_explore_ancestor=False,
                                                                             ex_lattice=ex_lattice)
                print(f"after COPY, SA = {sum([len(x) for x in lattice.values()]) / data_size}")
                print(f"copy time: {time.time() - run_strategy_start_time} s ")
            # print("==============lattice after copying===============")
            # StatisticTool().plot_abs_areas(abs_areas=lattice)
            data_size_after_copy = len(set().union(*lattice.values()))
            if data_size_after_copy == data_size_before_copy:
                break
            data_size_before_copy = data_size_after_copy
            is_merge_applied = False
            ##########
            children_to_parents_keys = sorted(list(lattice.keys()), key=lambda x: len(x), reverse=True)  # descending
            ancestors = find_ancestors(children_to_parents_keys)
            query_plan = get_single_key_query_plans(idx_info, is_ilp=False)
            print(
                f"=========pure idx obtained after copy: {all(len(query_plan[x]) == 1 for x in query_plan.keys())}=========")
            # print("==============query_plan after copying===============")
            # StatisticTool().print_full_query_plan(query_plan)
            key_area_dict = get_key_areas_dict(idx_info)
            run_strategy_start_time = time.time()
            merge_counter = 0
            candidate_pairs = {}
            for child in ancestors:
                for anc in ancestors[child]:
                    candidate_pairs[(child, anc)] = -1
            last_ancestor, last_child = None, None
            while True:
                candidate_pair_list = list(candidate_pairs.keys())
                for (child, anc) in candidate_pair_list:
                    if child not in lattice or anc not in lattice:
                        # print(f"del {(child, anc)}")
                        del candidate_pairs[(child, anc)]
                    elif child in lattice and anc in lattice:
                        if (last_child is None and last_ancestor is None) \
                                or (anc == last_ancestor or child == last_ancestor):
                            candidate_pairs[(child, anc)] = get_total_benefit_for_merge_with_renewed_plan_hnsw_only(
                                lattice=lattice, query_plan=query_plan, eating_node=anc, eaten_node=child,
                                idx_area_info=idx_info)
                if candidate_pairs == {}:
                    break
                (eaten, eating) = max(candidate_pairs, key=candidate_pairs.get)
                if candidate_pairs[(eaten, eating)] <= 0:
                    break
                # print(f"---------------candidate_pairs---------------")
                # top_10_candidates = sorted(candidate_pairs.items(), key=lambda x: x[1], reverse=True)[:10]
                # for (k1, k2), v in top_10_candidates:
                #     print(f"    {(k1, k2)}: {v}")
                for ex_node in key_area_dict:
                    key_area_dict[ex_node] = [(node, size) if node != eating else
                                              (node, len(lattice[eating]|lattice[eaten]))
                                              for (node, size) in key_area_dict[ex_node]]
                for (small_node, size) in idx_info[eaten]:
                    key_area_dict[small_node].remove((eaten, len(lattice[eaten])))
                    key_area_dict[small_node].append((eating, len(lattice[eating] | lattice[eaten])))
                absorb(eating_area_name=eating, eaten_area_name=eaten, lattice=lattice, idx_info=idx_info)
                # query_plan = update_single_role_query_plans_after_merge(eaten, eating, query_plan, key_area_dict)
                query_plan = get_single_key_query_plans(idx_info, is_ilp=False)
                # print(f"merge: {eating} eats {eaten}; ({eaten}, {eating}), {candidate_pairs[(eaten, eating)]} ")
                last_child, last_ancestor = eaten, eating
                is_merge_applied = True
                merge_counter += 1
            if not is_merge_applied:
                break
            data_size_after_merge = sum(len(v) for v in lattice.values())
            if data_size_after_merge == data_size_after_copy:
                break
            # print(f"merge time: {time.time() - run_strategy_start_time} s; {merge_counter} merged ")
        # print(f"=========pure idx obtained: {all(len(query_plan[x]) == 1 for x in query_plan.keys())}=========")
        # print("==============lattice after applying strategy===============")
        # StatisticTool().plot_abs_areas(abs_areas=lattice)
        return lattice, idx_info

    def post_processing(self, lattice, idx_info, ex_lattice):
        lattice, idx_info = self.split_small_areas_into_leftovers(lattice, ex_lattice, idx_info)
        lattice_size = sum(len(v) for v in lattice.values())
        ex_lattice_size = sum(len(v) for v in ex_lattice.values())
        buffer_size = int(math.ceil(ex_lattice_size * self.desired_sa)) - lattice_size
        print(f"post-processing: after split_small_areas_into_leftovers, datasize = {lattice_size}, "
              f"size = {lattice_size / ex_lattice_size}")
        if buffer_size > 0:
            lattice, idx_info = self.copy_with_benefit_ratio_no_deletion(lattice, idx_info, buffer_size,
                                                                         exausted_explore_ancestor=False,
                                                                         ex_lattice=ex_lattice, is_post=True)
        return lattice, idx_info

