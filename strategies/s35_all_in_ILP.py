import math
import pulp
from strategies.base_adaptive_strategy import BaseAdaptiveStrategy
from strategies.strategy_utils import initialize_idx_info_dict, get_benefit_ratio_for_copying, get_delta_size, \
    add_area_info_to_idx_dict, get_benefit_ratio_for_merging, absorb, get_single_key_query_plans, find_ancestors


class S35AllInILP(BaseAdaptiveStrategy):  # goals: make more areas dominant; handle leftover properly
    def __init__(self, dominant_size, desired_sa=1.0):
        super().__init__(dominant_size, desired_sa)

    # copying: copy children to parents
    # merging: children absorb parents
    def run(self, lattice):
        print(f"('Category_1', 'Category_2') = {lattice[('Category_1', 'Category_2')]}")
        idx_info = initialize_idx_info_dict(lattice)
        data_size = sum(len(v) for v in lattice.values())
        buffer_size = int(math.ceil(data_size * (self.desired_sa - 1)))
        # print(f"total buffer size = {buffer_size}")
        children_to_parents_keys = sorted(list(lattice.keys()), key=lambda x: len(x), reverse=True)  # descending
        ancestors = find_ancestors(children_to_parents_keys)
        query_plan = get_single_key_query_plans(idx_info)
        while True:
            prob = pulp.LpProblem("Lattice_Copy_Optimization", pulp.LpMaximize)
            copy_pairs = [(child, ancestor) for child in ancestors for ancestor in ancestors[child] if
                          child in lattice and ancestor in lattice]
            merging_pairs = [(ancestor, child) for child in ancestors for ancestor in ancestors[child] if
                             child in lattice and ancestor in lattice]
            x_copy = pulp.LpVariable.dicts("copy", copy_pairs, cat='Binary')
            x_merge = pulp.LpVariable.dicts("merge", merging_pairs, cat='Binary')
            copy_benefit_ratios = dict()
            for (child, ancestor) in x_copy.keys():
                br = get_benefit_ratio_for_copying(lattice, query_plan, ancestor, child, eaten_data=lattice[child])
                copy_benefit_ratios[(child, ancestor)] = br
            merge_benefit_ratios = dict()
            for (ancestor, child) in x_merge.keys():
                br = get_benefit_ratio_for_merging(lattice, query_plan, eating_node=child, eaten_node=ancestor)
                merge_benefit_ratios[(ancestor, child)] = br

            # Objective function
            prob += pulp.lpSum(copy_benefit_ratios[(child, ancestor)] * x_copy[child, ancestor] for (child, ancestor) in
                               copy_benefit_ratios) + \
                    pulp.lpSum(
                        merge_benefit_ratios[(ancestor, child)] * x_merge[ancestor, child] for (ancestor, child) in
                        merge_benefit_ratios)
            # Constraints:
            # 1. Don't select operations with non-positive benefit
            for (child, ancestor) in copy_benefit_ratios:
                if copy_benefit_ratios[(child, ancestor)] <= 0:
                    prob += x_copy[child, ancestor] == 0
            for (ancestor, child) in merge_benefit_ratios:
                if merge_benefit_ratios[(ancestor, child)] <= 0:
                    prob += x_merge[ancestor, child] == 0
            for (child, ancestor) in copy_benefit_ratios:
                # if 0 < copy_benefit_ratios[(child, ancestor)]:
                #     prob += x_merge[ancestor, child] == 0
                if 0 <= copy_benefit_ratios[(child, ancestor)] <= merge_benefit_ratios[(ancestor, child)] != 0:
                    prob += x_copy[child, ancestor] == 0
            storage_deltas = [pulp.LpAffineExpression(constant=get_delta_size(lattice[ancestor], lattice[child]))
                              for (child, ancestor) in copy_pairs]
            prob += pulp.lpSum(storage_deltas[i] * x_copy[child, ancestor]  # Only count if x=1
                               for i, (child, ancestor) in enumerate(copy_pairs)) <= buffer_size
            status = prob.solve()

            if status != pulp.LpStatusOptimal:
                break  # No feasible solution
            selected_copy = [pair for pair in copy_pairs if x_copy[pair].value() == 1]  # Apply selected copies
            selected_merge = [pair for pair in merging_pairs if x_merge[pair].value() == 1]  # Apply selected merges
            if not selected_copy and not selected_merge:
                break
            selected = sorted(selected_merge + selected_copy,
                              key=lambda x: copy_benefit_ratios[x] if x in copy_benefit_ratios else
                              merge_benefit_ratios[x], reverse=True)
            # print(f"buffer size = {buffer_size}")
            # Update lattice and track storage
            for (node_a, node_b) in selected:
                if node_a in lattice and node_b in lattice:
                    if len(node_a) > len(node_b):  # copy
                        (child, ancestor) = (node_a, node_b)
                        buffer_size -= get_delta_size(eating_area=lattice[ancestor], eaten_area=lattice[child])
                        # print(f"    In loop: buffer size = {buffer_size}")
                        lattice[ancestor] = lattice[ancestor] | lattice[child]
                        add_area_info_to_idx_dict(idx_info, ancestor, child, len(lattice[child]))
                        for role in query_plan:
                            if child in query_plan[role]:
                                if ancestor in query_plan[role]:
                                    query_plan[role][ancestor] = query_plan[role][ancestor] + query_plan[role][child]
                                    del query_plan[role][child]
                    else:
                        (ancestor, child) = (node_a, node_b)
                        # new_set_len = len(lattice[node_b]|lattice[node_a])
                        absorb(eating_area_name=child, eaten_area_name=ancestor, lattice=lattice, idx_info=idx_info)
                        for role in query_plan:
                            if child in query_plan[role]:
                                query_plan[role][child] = len(lattice[child])
                                if ancestor in query_plan[role]:
                                    del query_plan[role][ancestor]
                            else:
                                if ancestor in query_plan[role]:
                                    query_plan[role][child] = len(lattice[child])
                                    del query_plan[role][ancestor]
            print(f"buffer size: {buffer_size}; selected copying: {selected}")
        parent_role_set = dict()
        for child_node in children_to_parents_keys:
            parent_role_set[child_node] = set()
        for key in idx_info:
            for (area_name, size) in idx_info[key]:
                parent_role_set[area_name].update((key))
        # for child_node in parent_role_set:
        #     if child_node in lattice and len(idx_info[child_node]) == 1 and all(role in parent_role_set[child_node] for role in child_node):
        #         del lattice[child_node]
        #         del idx_info[child_node]
        return lattice, idx_info
