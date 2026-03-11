import math

import pulp


def get_area_size(l):
    size_of_area = 0
    for (a1, s1) in l:
        size_of_area += s1
    return size_of_area


def get_key_areas_dict(idx_area_info):
    exclusive_nodes_to_their_places = dict()  # go to which node to find the key
    for abs_area_name in idx_area_info.keys():  # (area_name, [(key, size)])
        # abs_area_name = abs_area_name if isinstance(abs_area_name, tuple) else (abs_area_name,)
        size_of_area = get_area_size(idx_area_info[abs_area_name])
        for (sub_key, size_of_subkey) in idx_area_info[abs_area_name]:
            # if sub_key != abs_area_name:  # not in idx_area_info:
            sub_key = sub_key if isinstance(sub_key, tuple) else (sub_key,)
            if sub_key not in exclusive_nodes_to_their_places:  # only store merged keys or duplicated keys
                exclusive_nodes_to_their_places[sub_key] = []
            exclusive_nodes_to_their_places[sub_key].append((abs_area_name, size_of_area))
    for areas in exclusive_nodes_to_their_places.values():
        areas.sort(key=lambda x: x[1])
    return exclusive_nodes_to_their_places


def create_query_plan(idx_area_info, is_ilp):  # {area_name, [(key, size)]}
    key_area_dict = get_key_areas_dict(idx_area_info)  # go to which area to find the auxiliary data
    # auxiliary_key: [(abs_area_name, size_of_subkey, size_of_area)]
    full_query_plans = dict()  # dictionary for finding areas according to p_j
    # all_keys = list(key_area_dict.keys())
    for policy in key_area_dict.keys():
        full_query_plans[policy] = get_coverage_for_a_single_policy(policy, key_area_dict, is_ilp=is_ilp)
    return full_query_plans


def update_single_role_query_plans_after_copy(child, ancestor, single_role_query_plan, key_area_dict):
    for r in single_role_query_plan:
        if child in single_role_query_plan[r] and ancestor in single_role_query_plan[r]:
            single_role_query_plan[r].remove(child)
        elif ancestor in single_role_query_plan[r]:
            single_role_query_plan[r] = get_coverage_for_a_single_policy(r, key_area_dict, is_ilp=True)
    return single_role_query_plan


def update_single_role_query_plans_after_merge(eaten, eating, single_role_query_plan, key_area_dict):
    for r in single_role_query_plan:
        if eaten in single_role_query_plan[r] and eating in single_role_query_plan[r]:
            single_role_query_plan[r].remove(eaten)
        elif eating in single_role_query_plan[r] or eaten in single_role_query_plan[r]:
            single_role_query_plan[r] = get_coverage_for_a_single_policy(r, key_area_dict, is_ilp=True)
    return single_role_query_plan


def get_single_key_query_plans(idx_area_info, is_ilp=True):
    key_area_dict = get_key_areas_dict(idx_area_info)
    # key_area_dict --- {policy: [node_name, node_size]} (go to which area to find the auxiliary data)
    query_plan = dict()  # dictionary for finding areas according to p_j
    all_policies = list(key_area_dict.keys())
    single_roles = []  # [r[0] for r in all_policies if len(r) == 1]
    for policy in all_policies:
        for role in policy:
            if role not in single_roles:
                single_roles.append(role)
    for role in single_roles:
        query_plan[role] = get_coverage_for_a_single_policy(role, key_area_dict, is_ilp=is_ilp)
        # get_query_plan_for_a_single_key(all_policies, key_area_dict, role)
    return query_plan


#
# def get_single_key_query_plans(idx_area_info):
#     key_area_dict = get_key_areas_dict(idx_area_info)
#     # key_area_dict --- {policy: [node_name, node_size]} (go to which area to find the auxiliary data)
#     query_plan = dict()  # dictionary for finding areas according to p_j
#     all_policies = list(key_area_dict.keys())
#     single_roles = []  # [r[0] for r in all_policies if len(r) == 1]
#     for policy in all_policies:
#         for role in policy:
#             if role not in single_roles:
#                 single_roles.append(role)
#     for role in single_roles:
#         query_plan[role] = get_query_plan_for_a_single_key(all_policies, key_area_dict, role)
#     return query_plan


def get_query_plan_for_a_single_key(all_policies, key_area_dict, role):
    query_plan_for_role = {}
    potential_areas = []
    for area_name in all_policies:
        if role in area_name:
            if len(key_area_dict[area_name]) == 1:
                if key_area_dict[area_name][0][0] not in query_plan_for_role:
                    query_plan_for_role[key_area_dict[area_name][0][0]] = key_area_dict[area_name][0][1]
            else:
                temps = [tpl for tpl in key_area_dict[area_name]]
                potential_areas.append(temps)  # already in increasing order based on sizes
    to_delete_idx = []
    for i in range(len(potential_areas)):
        area_names = [t[0] for t in potential_areas[i]]
        if any(area_name in query_plan_for_role for area_name in area_names):
            to_delete_idx.append(i)
    potential_areas = [potential_areas[i] for i in range(len(potential_areas)) if i not in to_delete_idx]
    # (abs_area_name, size_of_subkey, size_of_area)
    sorted_areas = sorted(potential_areas, key=lambda x: x[0][1], reverse=True)
    for area_list in sorted_areas:
        if not any(area_info[0] in query_plan_for_role for area_info in area_list):
            query_plan_for_role[area_list[0][0]] = area_list[0][1]
    return query_plan_for_role


def get_coverage_for_a_single_policy(policy, key_area_dict, is_ilp):
    # print(f"key_area_dict.keys() = {key_area_dict.keys()}")
    coverage, uncovered_areas, potential_nodes = add_mandatory_indices_to_query_plan(key_area_dict, policy)
    to_delete_idx = []
    for i in range(len(potential_nodes)):
        area_names = [t[0] for t in potential_nodes[i]]
        if any(area_name in coverage for area_name in area_names):
            to_delete_idx.append(i)
    potential_nodes = [potential_nodes[i] for i in range(len(potential_nodes)) if i not in to_delete_idx]
    uncovered_areas = [uncovered_areas[i] for i in range(len(uncovered_areas)) if i not in to_delete_idx]

    if not is_ilp:
        select_indices_greedily(coverage, potential_nodes)
    else:
        UC = {}
        for i in range(len(uncovered_areas)):
            UC[uncovered_areas[i]] = potential_nodes[i]
        get_optimal_coverage_for_multiple_choice_indices_with_ilp(UC, coverage)
    return coverage


def get_optimal_coverage_for_multiple_choice_indices_with_ilp(UC, coverage):
    prob = pulp.LpProblem("Optimal_Coverage", pulp.LpMinimize)
    # Decision variables: x[area] = 1 if area is selected, 0 otherwise
    x = {}
    area_costs = {}
    for exclusive_node in UC:
        for (node, size) in UC[exclusive_node]:
            if node not in x:
                x[node] = pulp.LpVariable(f"x_{node}", cat='Binary')
                area_costs[node] = math.log2(size + 1)
    # Objective function: minimize total cost (sum of area sizes)
    prob += pulp.lpSum([area_costs[node] * x[node] for node in x])
    # Constraints: each remaining sub-area must be covered by at least one selected area
    for exclusive_node in UC:
        prob += pulp.lpSum([x[node] for (node, _) in UC[exclusive_node]]) >= 1
    try:
        prob.solve(pulp.PULP_CBC_CMD(msg=False))  # msg=0 suppresses output
        if prob.status == pulp.LpStatusOptimal:
            for node in x:
                if x[node].value() == 1:
                    coverage.append(node)
            # selected_areas = list(forced_areas)
            # for area in remaining_areas:
            #     if x[area].varValue and x[area].varValue > 0.5:  # Account for floating point precision
            #         selected_areas.append(area)
            # return selected_areas
        else:
            # Fallback to greedy if ILP fails
            print(f"ILP failed with status {pulp.LpStatus[prob.status]}, falling back to greedy")
            select_indices_greedily(coverage, list(UC.values()))
    except Exception as e:
        # Fallback to greedy if ILP encounters an error
        print(f"ILP error: {e}, falling back to greedy")
        select_indices_greedily(coverage, list(UC.values()))


def select_indices_greedily(coverage, potential_areas):
    sorted_areas = sorted(potential_areas, key=lambda x: x[0][1], reverse=True)
    for area_list in sorted_areas:
        if not any(area_info[0] in coverage for area_info in area_list):
            coverage.append(area_list[0][0])


def add_mandatory_indices_to_query_plan(key_area_dict, policy):
    policy = policy if isinstance(policy, tuple) else (policy,)
    coverage = []
    uncovered_areas = []
    potential_areas = []
    for area_name in key_area_dict.keys():
        area_name = area_name if isinstance(area_name, tuple) else (area_name,)
        if any(element in policy for element in area_name):
            if len(key_area_dict[area_name]) == 1:
                if key_area_dict[area_name][0][0] not in coverage:
                    coverage.append(key_area_dict[area_name][0][0])
            else:
                uncovered_areas.append(area_name)
                potential_areas.append(key_area_dict[area_name])  # already in increasing order based on sizes
    return coverage, uncovered_areas, potential_areas


# idx_info is None in pre-padding
def update_query_plan(query_plan, eating_node, eaten_node, operation_type, new_node_size, idx_info=None):
    if operation_type == "merge":
        for role in query_plan:
            if eating_node in query_plan[role] or eaten_node in query_plan[role]:
                query_plan[role][eating_node] = new_node_size
                if eaten_node in query_plan[role]:
                    del query_plan[role][eaten_node]
    elif operation_type == "copy":
        for role in query_plan:
            if eating_node in query_plan[role]:
                query_plan[role][eating_node] = new_node_size
                if eaten_node in query_plan[role] and (idx_info is None or len(idx_info[eaten_node]) == 1):
                    del query_plan[role][eaten_node]
    else:
        raise ValueError(f"Unsupported operation type: {operation_type}")
    return query_plan
