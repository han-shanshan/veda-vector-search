import copy
import math
from itertools import combinations
import pulp
from constants import CONSTANT_IN_COST_FUNCTION, M_FOR_LOG_D, DEFAULT_EF_SEARCH
from tools.query_plan_util import get_single_key_query_plans, update_query_plan, get_query_plan_for_a_single_key, \
    get_coverage_for_a_single_policy, get_key_areas_dict


def absorb(eating_area_name, eaten_area_name, lattice, idx_info):
    add_area_info_to_idx_dict(idx_info, eating_area_name, eaten_area_name,
                              len(lattice[eaten_area_name]))
    lattice[eating_area_name] = lattice[eating_area_name] | lattice[eaten_area_name]
    del lattice[eaten_area_name]
    del idx_info[eaten_area_name]
    # print(f"    {eating_area_name} eats {eaten_area_name}")


def find_non_matching_roles(parents, area_name):
    all_categories_in_parents = set()
    for p in parents:
        all_categories_in_parents.update(p)
    non_matching = [s for s in area_name if s not in all_categories_in_parents]
    return tuple(sorted(non_matching))


def copy_data_to_parents(area_name, abs_areas, parents, idx_info, buffer_size=-1):
    delta = 0
    selected_parents = []
    if buffer_size > 0 and len(parents) * len(abs_areas[area_name]) > buffer_size:
        parents = sorted(parents, key=lambda x: len(abs_areas[x]), reverse=True)  # big to small
    for p in parents:
        # there might be duplicates, so sum of counts in idx_info may not be equal to size of area p
        original_size = len(abs_areas[p])
        if buffer_size == -1 or len(abs_areas[p] | abs_areas[area_name]) - original_size <= buffer_size:
            abs_areas[p] = abs_areas[p] | abs_areas[area_name]
            add_area_info_to_idx_dict(idx_info, p, area_name, len(abs_areas[area_name]))
            delta = delta + len(abs_areas[p]) - original_size
            selected_parents.append(p)
    non_matching = find_non_matching_roles(selected_parents, area_name)
    if len(non_matching) == 0:
        delta -= len(abs_areas[area_name])
        del abs_areas[area_name]
        del idx_info[area_name]
    # else:
    #     offsprings = find_offsprings(non_matching, abs_areas, reference=area_name)
    #     # print(f"{area_name}  non matching = {non_matching}, {len(offsprings)}, offsprings = {offsprings}")
    #     if len(offsprings) > 0:
    #         offspring = find_largest_candidate(abs_areas, offsprings)
    #         original_size = len(abs_areas[offspring])
    #         absorb(eating_area_name=offspring, eaten_area_name=area_name, abs_areas=abs_areas, idx_info=idx_info)
    #         delta = delta + len(abs_areas[offspring]) - original_size
    elif non_matching in abs_areas:
        delta -= len(abs_areas[area_name])
        original_size = len(abs_areas[non_matching])
        # print(f"non_matching in abs_areas: delta = {delta}, {original_size}")
        absorb(eating_area_name=non_matching, eaten_area_name=area_name, lattice=abs_areas, idx_info=idx_info)
        delta = delta + len(abs_areas[non_matching]) - original_size
        # print(f"non_matching in abs_areas: {delta}, {len(abs_areas[non_matching])}")
    return delta


def find_offsprings(area_name, abs_areas, reference=None):  # keys are sorted by number of categories
    # Issue: there might be a gap between ``generations'', e.g., ab, ac, acde,
    # so + ranking, selecting from ab, ac, bc, abc,..
    # Different from constraint searching: access control may overlap
    area_names = abs_areas.keys()
    offsprings = []
    for node in area_names:
        if len(node) > len(area_name) and all(r in node for r in area_name) \
                and (any(item not in node for item in reference) or any(item not in reference for item in node)):
            offsprings.append(node)

    return offsprings


def initialize_idx_info_dict(abs_areas):
    idx_info = dict()
    for key in abs_areas.keys():
        add_area_info_to_idx_dict(idx_info, key, key, len(abs_areas[key]))
    return idx_info


def add_area_info_to_idx_dict(idx_info, big_area_name, sub_area_name, sub_abs_area_size, is_ex_node_only=False):
    if big_area_name not in idx_info:
        if sub_area_name in idx_info:
            idx_info[big_area_name] = idx_info[sub_area_name]
            # del idx_info[sub_area_name]
        else:
            idx_info[big_area_name] = [(sub_area_name, sub_abs_area_size)]
    else:
        if sub_area_name not in idx_info:
            if sub_area_name not in [k for (k, size) in idx_info[big_area_name]]:
                idx_info[big_area_name].append((sub_area_name, sub_abs_area_size))
        elif big_area_name != sub_area_name:
            if not is_ex_node_only:
                for (k, size) in idx_info[sub_area_name]:
                    if k not in [k2 for (k2, size2) in idx_info[big_area_name]]:
                        idx_info[big_area_name].append((k, size))
            elif sub_area_name not in [k for (k, size) in idx_info[big_area_name]]:
                idx_info[big_area_name].append((sub_area_name, sub_abs_area_size))


def get_parents_on_adjacent_layers(key, abs_areas):
    parents = []
    if len(key) == 1:
        return parents

    for x in range(1, len(key)):
        # Generate all possible combinations of indices to remove
        indices_to_remove = combinations(range(len(key)), x)
        for indices in indices_to_remove:
            new_tuple = tuple(value for index, value in enumerate(key) if index not in indices)
            if new_tuple in abs_areas:
                parents.append(new_tuple)
        if len(parents) > 0:
            break
    return parents


def get_dominant_ancestors_from_a_same_layer(key, abs_areas, dominant_size):
    dominant_parents = []
    if len(key) == 1:
        return dominant_parents

    for x in range(1, len(key)):
        # Generate all possible combinations of indices to remove
        indices_to_remove = combinations(range(len(key)), x)
        for indices in indices_to_remove:
            new_tuple = tuple(value for index, value in enumerate(key) if index not in indices)
            if new_tuple in abs_areas and len(abs_areas[new_tuple]) >= dominant_size:
                dominant_parents.append(new_tuple)
        if len(dominant_parents) > 0:
            break
    return dominant_parents


def get_best_fit_and_largest_parent(key, abs_areas, dominant_size):
    parents = get_parents_on_adjacent_layers(key, abs_areas)
    return get_best_fit_and_largest_fit(parents, abs_areas, key, dominant_size)


def get_best_fit_and_largest_child(key, parent_to_child_keys, abs_areas, start_idx, dominant_size, max_child_size=-1):
    # Issue: there might be a gap between ``generations'', e.g., ab, ac, acde,
    # so + ranking, selecting from ab, ac, bc, abc,..
    # Different from constraint searching: access control may overlap
    children = find_children_on_adjacent_layers(key, parent_to_child_keys, start_idx, abs_areas=abs_areas)
    return get_best_fit_and_largest_fit(children, abs_areas, key, dominant_size, max_child_size=max_child_size)


def get_best_fit_and_largest_fit(item_list, abs_areas, key, dominant_size, max_child_size=-1):
    best_fit_item, largest_item = None, None
    if len(item_list) == 0:
        return best_fit_item, largest_item
    item_list = [item for item in item_list if item in abs_areas]
    sorted_items = sorted(item_list, key=lambda x: len(abs_areas[x]), reverse=False)  # small to large
    largest_item = sorted_items[-1] if len(sorted_items) > 0 else None
    for item in sorted_items:
        if item in abs_areas and len(abs_areas[item]) + len(abs_areas[key]) >= dominant_size:
            if max_child_size == -1 or max_child_size >= len(abs_areas[item]):
                best_fit_item = item
                break
    return best_fit_item, largest_item


def get_largest_child(key, sorted_genre_keys, abs_areas, start_idx):
    # Issue: there might be a gap between ``generations'', e.g., ab, ac, acde,
    # so + ranking, selecting from ab, ac, bc, abc,..
    # Different from constraint searching: access control may overlap
    children = find_children_on_adjacent_layers(key, sorted_genre_keys, start_idx, abs_areas=abs_areas)
    if len(children) == 0:
        return None
    return find_largest_candidate(abs_areas, children)


def find_largest_candidate(abs_areas, candidates):
    largest = None
    max_size = 0
    for candidate in candidates:
        current_size = len(abs_areas[candidate])
        if current_size > max_size:
            largest = candidate
            max_size = current_size
    return largest


def find_siblings(key, parent_to_child_keys, start_idx=0):  # keys are sorted by number of categories
    # There might be a gap between ``generations'', e.g., ab, ac, acde,
    # so + ranking, selecting from ab, ac, bc, abc,..
    # Different from constraint searching: access control may overlap
    siblings = []
    for i in range(start_idx, len(parent_to_child_keys)):
        if len(parent_to_child_keys[i]) > len(key):
            break
        if len(parent_to_child_keys[i]) == len(key) and set(parent_to_child_keys[i]) & set(key) and \
                parent_to_child_keys[i] != key:
            siblings.append(parent_to_child_keys[i])
    return siblings


def find_children_on_adjacent_layers(lattice, parent_to_children_keys, start_idx,
                                     abs_areas):  # keys are sorted by number of categories
    # Issue: there might be a gap between ``generations'', e.g., ab, ac, acde,
    # so + ranking, selecting from ab, ac, bc, abc,..
    # Different from constraint searching: access control may overlap
    children = []
    desired_key_size = len(lattice) + 1
    for i in range(start_idx, len(parent_to_children_keys)):
        if len(children) > 0 and len(parent_to_children_keys[i]) > desired_key_size:
            break
        if len(children) == 0 and len(parent_to_children_keys[i]) > desired_key_size:
            desired_key_size = len(parent_to_children_keys[i])
        if parent_to_children_keys[i] in abs_areas \
                and len(parent_to_children_keys[i]) > len(lattice) \
                and all(r in parent_to_children_keys[i] for r in lattice):
            children.append(parent_to_children_keys[i])
    return children


def get_cost(area_name1, area_name2, idx_info):
    # by default, new_size_of_area < 0: when the strategy does not produce duplicates, no need to pass the size
    # idx_info: {key, [(sub_area_key, sub_abs_area_size)]}
    new_node_size = 0
    temp_area_name_list = []
    key_list_for_new_merging_node = idx_info[area_name1] + idx_info[area_name2]
    role_data_counts = dict()
    for (sub_area_name, sub_abs_area_size) in key_list_for_new_merging_node:
        sub_area_name = sub_area_name if isinstance(sub_area_name, tuple) else (sub_area_name,)
        if sub_area_name not in temp_area_name_list:
            new_node_size += sub_abs_area_size
            temp_area_name_list.append(sub_area_name)
            for role in sub_area_name:
                if role not in role_data_counts:
                    role_data_counts[role] = 0
                role_data_counts[role] += sub_abs_area_size
    return sum((new_node_size - v) / new_node_size for v in role_data_counts.values()) / len(role_data_counts.keys())


def build_buffer_dictionary(abs_areas):
    # area_names_in_increasing_size = sorted(list(abs_areas.keys()), key=lambda x: len(abs_areas[x]), reverse=False)
    buffer_dictionary = {}
    for area_name in list(abs_areas.keys()):  # process from small nodes to large nodes
        # if len(abs_areas[area_name]) >= dominant_size:
        #     break
        parents = get_parents_on_adjacent_layers(area_name, abs_areas)
        if len(parents) > 0:
            add_on_size = 0
            add_on_size = add_on_size + len(parents) * len(abs_areas[area_name])
            non_matching = find_non_matching_roles(parents, area_name)
            if len(non_matching) == 0:
                add_on_size = add_on_size - len(abs_areas[area_name])
            buffer_dictionary[area_name] = add_on_size
    return buffer_dictionary


def merge_node_with_selected_node(abs_areas, area_name, idx_info, selected_node):
    if len(abs_areas[selected_node]) >= len(abs_areas[area_name]):
        eating_area_name, eaten_area_name = selected_node, area_name
    else:
        eating_area_name, eaten_area_name = area_name, selected_node
    # if all(element in selected_node for element in area_name):
    #     eating_area_name, eaten_area_name = area_name, selected_node
    # elif all(element in area_name for element in selected_node):
    #     eating_area_name, eaten_area_name = selected_node, area_name
    # else:
    #     if len(abs_areas[selected_node]) >= len(abs_areas[area_name]):
    #         eating_area_name, eaten_area_name = selected_node, area_name
    #     else:
    #         eating_area_name, eaten_area_name = area_name, selected_node
    # if not all(element in eating_area_name for element in eaten_area_name):
    #     non_matching = [s for s in eaten_area_name if s not in eating_area_name]
    # else:
    #     offsprings = find_offsprings(non_matching, abs_areas, reference=area_name)
    #     # print(f"{area_name}  non matching = {non_matching}, {len(offsprings)}, offsprings = {offsprings}")
    #     if len(offsprings) > 0:
    #         offspring = find_largest_candidate(abs_areas, offsprings)
    #         original_size = len(abs_areas[offspring])
    #         absorb(eating_area_name=offspring, eaten_area_name=area_name, abs_areas=abs_areas, idx_info=idx_info)
    #         delta = delta + len(abs_areas[offspring]) - original_size
    absorb(eating_area_name, eaten_area_name, abs_areas, idx_info)
    return eating_area_name, eaten_area_name


def find_selected_node_with_cost_function(abs_areas, area_name, idx_info, sorted_keys_parent_first):
    children = find_children_on_adjacent_layers(lattice=area_name, parent_to_children_keys=sorted_keys_parent_first,
                                                start_idx=0,
                                                abs_areas=abs_areas)
    parents = get_parents_on_adjacent_layers(key=area_name, abs_areas=abs_areas)
    siblings = find_siblings(key=area_name, parent_to_child_keys=sorted_keys_parent_first, start_idx=0)
    flag_area_name, selected_node, flag_cost = None, None, -1
    candidates = [item for item in children + parents + siblings if item in abs_areas]
    for candiate_node in candidates:
        cost = get_cost(area_name1=area_name, area_name2=candiate_node, idx_info=idx_info)
        if flag_cost == -1 or flag_cost > cost:
            flag_cost = cost
            selected_node = candiate_node
    return selected_node


def find_selected_node_with_benefit_ratio(abs_areas, area_name, query_plan, sorted_keys_parent_first):
    children = find_children_on_adjacent_layers(lattice=area_name, parent_to_children_keys=sorted_keys_parent_first,
                                                start_idx=0,
                                                abs_areas=abs_areas)
    parents = get_parents_on_adjacent_layers(key=area_name, abs_areas=abs_areas)
    siblings = find_siblings(key=area_name, parent_to_child_keys=sorted_keys_parent_first, start_idx=0)
    flag_area_name, selected_node, flag_benefit_ratio = None, None, None
    candidates = [item for item in children + parents + siblings if item in abs_areas]
    for candiate_node in candidates:
        if len(abs_areas[candiate_node]) > len(abs_areas[area_name]):
            eating_node, eaten_node = candiate_node, area_name
        else:
            eating_node, eaten_node = area_name, candiate_node
        benefit_ratio = get_benefit_ratio_for_merging(abs_areas, query_plan, eating_node, eaten_node)
        if flag_benefit_ratio is None or flag_benefit_ratio < benefit_ratio:
            flag_benefit_ratio = benefit_ratio
            selected_node = candiate_node
    return selected_node


def find_selected_node_with_total_query_benefit(dominant_size, alpha, abs_areas, area_name, query_plan,
                                                sorted_keys_parent_first, with_siblings=True, hnsw_only=False):
    children = find_children_on_adjacent_layers(lattice=area_name, parent_to_children_keys=sorted_keys_parent_first,
                                                start_idx=0, abs_areas=abs_areas)
    parents = get_parents_on_adjacent_layers(key=area_name, abs_areas=abs_areas)
    siblings = []
    if with_siblings:
        siblings = find_siblings(key=area_name, parent_to_child_keys=sorted_keys_parent_first, start_idx=0)
    flag_area_name, selected_node, flag_query_c = None, None, None
    candidates = [item for item in children + parents + siblings if item in abs_areas]
    if hnsw_only:
        merge_benefit_function = get_total_benefit_for_merge_hnsw_only
    else:
        merge_benefit_function = get_total_benefit_for_merge
    for candiate_node in candidates:
        if len(abs_areas[candiate_node]) > len(abs_areas[area_name]):
            eating_node, eaten_node = candiate_node, area_name
        else:
            eating_node, eaten_node = area_name, candiate_node
        total_query_c = merge_benefit_function(dominant_size, alpha, abs_areas, query_plan, eating_node, eaten_node)
        if flag_query_c is None or flag_query_c > total_query_c:
            flag_query_c = total_query_c
            selected_node = candiate_node
    return selected_node


def pre_padding_greedy_original(lattice, idx_info, buffer_size, abs_area_axiv, dominant_size):
    sorted_keys_by_sizes = sorted(list(abs_area_axiv.keys()), key=lambda x: len(abs_area_axiv[x]), reverse=True)
    for area_name in sorted_keys_by_sizes:
        if area_name in lattice and buffer_size >= len(abs_area_axiv[area_name]):
            # if area_name in lattice and len(abs_area_axiv[area_name]) < dominant_size \
            #         and buffer_size >= len(abs_area_axiv[area_name]):
            parents, _ = get_parents_with_bfs(area_name, lattice, prefer_non_dom=True, dominant_size=dominant_size)
            if len(parents) > 0:
                # we prefer non-dominant parents
                if len(parents) > 1:
                    parents = sorted(parents, key=lambda x: len(lattice[x]), reverse=True)
                    for i in range(len(parents)):
                        if len(lattice[parents[i]]) < dominant_size:
                            parents = parents[i:] + parents[:i]
                            break
                buffer_size = copy_area_to_some_parents_original(lattice, area_name, parents, idx_info, buffer_size,
                                                                 abs_area_axiv, is_pre_padding=True)
    return lattice, idx_info


def get_query_cost_reduction(lattice, query_plan, eating_node, eaten_node):
    query_cost_delta = 0
    for role in query_plan:
        if eaten_node in query_plan[role]:
            if eating_node in query_plan[role]:
                query_cost_delta = query_cost_delta + math.log2(query_plan[role][eating_node] + 1)
                query_cost_delta = query_cost_delta + math.log2(query_plan[role][eaten_node] + 1)
                query_cost_delta -= math.log2(len(lattice[eaten_node] | lattice[eating_node]) + 1)
    return query_cost_delta


def get_benefit_ratio_for_merging(lattice, query_plan, eating_node, eaten_node):
    query_cost_delta = 0
    for role in query_plan:
        if eaten_node in query_plan[role]:
            if eating_node in query_plan[role]:
                query_cost_delta = query_cost_delta + math.log2(query_plan[role][eating_node] + 1)
                query_cost_delta = query_cost_delta + math.log2(query_plan[role][eaten_node] + 1)
                query_cost_delta -= math.log2(len(lattice[eaten_node] | lattice[eating_node]) + 1)
            else:
                query_cost_delta = query_cost_delta - (
                        math.log2(len(lattice[eaten_node] | lattice[eating_node]) + 1) - math.log2(
                    query_plan[role][eaten_node] + 1))
        else:
            if eating_node in query_plan[role]:
                query_cost_delta = query_cost_delta - (
                        math.log2(len(lattice[eaten_node] | lattice[eating_node]) + 1) - math.log2(
                    query_plan[role][eating_node] + 1))
    storage_delta = get_delta_size(lattice[eating_node], lattice[eaten_node]) + 1
    benefit_ratio = query_cost_delta / storage_delta
    return benefit_ratio


def get_benefit_ratio_for_copying(lattice, query_plan, eating_node, eaten_node, eaten_data):
    query_cost_delta = 0
    for role in query_plan:
        if eaten_node in query_plan[role] and eating_node in query_plan[role]:
            query_cost_delta = query_cost_delta + math.log2(query_plan[role][eating_node] + 1) \
                               + math.log2(query_plan[role][eaten_node] + 1) \
                               - math.log2(len(eaten_data | lattice[eating_node]) + 1)
        elif eating_node in query_plan[role]:
            query_cost_delta = query_cost_delta - math.log2(
                len(eaten_data | lattice[eating_node]) + 1) + math.log2(query_plan[role][eating_node] + 1)
    storage_delta = get_delta_size(lattice[eating_node], eaten_data) + 1
    benefit_ratio = query_cost_delta / storage_delta
    return benefit_ratio


# get_coverage_for_a_single_policy(policy, key_area_dict)
def get_total_benefit_for_merge(dominant_size, alpha, lattice, query_plan, eating_node, eaten_node):
    query_cost_delta = 0  # todo: get total benefit merging/copying all need to compare between old/new query plans,
    # todo: (continued) as a good plan for previous lattice might not be good for the current one.
    if len(lattice[eaten_node] | lattice[eating_node]) < dominant_size:
        return 0  # no index selection change
    for role in query_plan:
        if eaten_node in query_plan[role] and eating_node in query_plan[role]:
            query_cost_delta -= math.log2(len(lattice[eaten_node] | lattice[eating_node]) + 1)
            if len(lattice[eaten_node]) >= dominant_size:
                query_cost_delta = query_cost_delta + math.log2(len(lattice[eaten_node]) + 1)
            else:
                query_cost_delta = query_cost_delta + alpha * len(lattice[eaten_node])
            if len(lattice[eating_node]) >= dominant_size:
                query_cost_delta = query_cost_delta + math.log2(len(lattice[eating_node]) + 1)
            else:
                query_cost_delta = query_cost_delta + alpha * len(lattice[eating_node])
        elif eaten_node in query_plan[role]:
            #  here we do not re-compute query plan; we use a worst case,
            #  i.e., the harmed node can only be queried by the merging nodes
            # merging will not benefit until it forms a big node; this info is represented in the code
            if len(lattice[eaten_node]) >= dominant_size:
                query_cost_delta = query_cost_delta + math.log2(len(lattice[eaten_node]) + 1)
            else:
                query_cost_delta = query_cost_delta + alpha * len(lattice[eaten_node])
            query_cost_delta = query_cost_delta - math.log2(len(lattice[eaten_node] | lattice[eating_node]) + 1)
        elif eating_node in query_plan[role]:
            if len(lattice[eating_node]) >= dominant_size:
                query_cost_delta = query_cost_delta + len(lattice[eating_node])
            else:
                query_cost_delta = query_cost_delta + alpha * len(lattice[eating_node])
            query_cost_delta = query_cost_delta - math.log2(len(lattice[eaten_node] | lattice[eating_node]) + 1)
    return query_cost_delta


# get_coverage_for_a_single_policy(policy, key_area_dict)
def get_total_benefit_for_merge_hnsw_only(dominant_size, alpha, lattice, query_plan, eating_node, eaten_node):
    query_cost_delta = 0
    for role in query_plan:
        if eaten_node in query_plan[role] and eating_node in query_plan[role]:
            query_cost_delta -= math.log2(len(lattice[eaten_node] | lattice[eating_node]) + 1)
            query_cost_delta += math.log2(len(lattice[eaten_node]) + 1)
            query_cost_delta += math.log2(len(lattice[eating_node]) + 1)
        elif eaten_node in query_plan[role]:
            #  here we do not re-compute query plan; we use a worst case,
            #  i.e., the harmed node can only be queried by the merging nodes
            # merging will not benefit until it forms a big node; this info is represented in the code
            query_cost_delta += math.log2(len(lattice[eaten_node]) + 1)
            query_cost_delta -= math.log2(len(lattice[eaten_node] | lattice[eating_node]) + 1)
        elif eating_node in query_plan[role]:
            query_cost_delta += len(lattice[eating_node])
            query_cost_delta -= math.log2(len(lattice[eaten_node] | lattice[eating_node]) + 1)
    return query_cost_delta


# get_coverage_for_a_single_policy(policy, key_area_dict)
def get_total_benefit_for_merging_with_renewed_plan(dominant_size, alpha, lattice, query_plan,
                                                    eating_node, eaten_node, idx_area_info):
    if len(lattice[eaten_node] | lattice[eating_node]) < dominant_size:
        return 0  # no index selection change
    query_cost_delta = 0
    new_idx_area_info = copy.deepcopy(idx_area_info)
    add_area_info_to_idx_dict(new_idx_area_info, big_area_name=eating_node, sub_area_name=eaten_node,
                              sub_abs_area_size=len(lattice[eaten_node]))
    del new_idx_area_info[eaten_node]
    new_key_area_dict = get_key_areas_dict(new_idx_area_info)
    for role in query_plan:
        if eaten_node in query_plan[role] and eating_node in query_plan[role]:
            # if len(lattice[eaten_node] | lattice[eating_node]) >= dominant_size:
            if len(lattice[eaten_node]) >= dominant_size:
                query_cost_delta = query_cost_delta + math.log2(len(lattice[eaten_node]) + 1)
            else:
                query_cost_delta = query_cost_delta + alpha * len(lattice[eaten_node])
            if len(lattice[eating_node]) >= dominant_size:
                query_cost_delta = query_cost_delta + math.log2(len(lattice[eating_node]) + 1)
            else:
                query_cost_delta = query_cost_delta + alpha * len(lattice[eating_node])
            query_cost_delta -= math.log2(len(lattice[eaten_node] | lattice[eating_node]) + 1)
        elif eaten_node in query_plan[role] or eating_node in query_plan[role]:
            # if len(lattice[eaten_node] | lattice[eating_node]) >= dominant_size:
            old_plan_for_role = query_plan[role]
            new_plan_for_role = get_query_plan_for_a_single_key(all_policies=new_key_area_dict.keys(),
                                                                key_area_dict=new_key_area_dict, role=role)
            query_cost_delta = compute_delta_cost_with_updated_plan(alpha, dominant_size, lattice,
                                                                    new_plan_for_role,
                                                                    old_plan_for_role, query_cost_delta,
                                                                    eating_node,
                                                                    eaten_data=lattice[eaten_node],
                                                                    is_hnsw_only=False)
    return query_cost_delta


def get_scale_of_ef_by_purity(role, pure_sizes, pure_node_comb, change_ef_with_purity, node_size):
    if not change_ef_with_purity:
        return 1
    pure_num = sum([pure_sizes[sub_node] for sub_node in pure_node_comb if role in sub_node])
    return node_size / pure_num


# get_coverage_for_a_single_policy(policy, key_area_dict)
def get_total_benefit_for_merge_with_renewed_plan_hnsw_only(lattice, query_plan,
                                                            eating_node, eaten_node, idx_area_info):
    query_cost_delta = 0
    new_idx_area_info = copy.deepcopy(idx_area_info)
    add_area_info_to_idx_dict(new_idx_area_info, big_area_name=eating_node, sub_area_name=eaten_node,
                              sub_abs_area_size=len(lattice[eaten_node]))
    del new_idx_area_info[eaten_node]
    new_key_area_dict = get_key_areas_dict(new_idx_area_info)
    # print(f"===========({eaten_node}, {eating_node})=============")
    for role in query_plan:
        # print(f"    role = {role}")
        if eaten_node in query_plan[role] and eating_node in query_plan[role]:
            query_cost_delta += math.log2(len(lattice[eaten_node]) + 1)
            query_cost_delta += math.log2(len(lattice[eating_node]) + 1)
            query_cost_delta -= math.log2(len(lattice[eaten_node] | lattice[eating_node]) + 1)
            # print(
            #     f"        + {math.log2(len(lattice[eaten_node]) + 1):.3f} + {math.log2(len(lattice[eating_node]) + 1):.3f} - {math.log2(len(lattice[eaten_node] | lattice[eating_node]) + 1):.3f}")
        elif eaten_node in query_plan[role] or eating_node in query_plan[role]:
            old_plan_for_role = query_plan[role]
            new_plan_for_role = get_query_plan_for_a_single_key(all_policies=new_key_area_dict.keys(),
                                                                key_area_dict=new_key_area_dict, role=role)
            query_cost_delta = compute_delta_cost_with_updated_plan(alpha=-1, dominant_size=-1, lattice=lattice,
                                                                    new_plan_for_role=new_plan_for_role,
                                                                    old_plan_for_role=old_plan_for_role,
                                                                    query_cost_delta=query_cost_delta,
                                                                    eating_node=eating_node,
                                                                    eaten_data=lattice[eaten_node],
                                                                    is_hnsw_only=True)

    return query_cost_delta


def get_total_benefit_for_merge_with_renewed_plan_hnsw_only_with_constant(lattice, query_plan,
                                                                          eating_node, eaten_node, idx_area_info):
    query_cost_delta = 0
    new_idx_area_info = copy.deepcopy(idx_area_info)
    add_area_info_to_idx_dict(new_idx_area_info, big_area_name=eating_node, sub_area_name=eaten_node,
                              sub_abs_area_size=len(lattice[eaten_node]))
    del new_idx_area_info[eaten_node]
    new_key_area_dict = get_key_areas_dict(new_idx_area_info)
    # print(f"===========({eaten_node}, {eating_node})=============")
    for role in query_plan:
        # print(f"    role = {role}")
        if eaten_node in query_plan[role] and eating_node in query_plan[role]:
            query_cost_delta = query_cost_delta + M_FOR_LOG_D * math.log2(
                len(lattice[eaten_node]) + 1) + CONSTANT_IN_COST_FUNCTION
            query_cost_delta = query_cost_delta + M_FOR_LOG_D * math.log2(
                len(lattice[eating_node]) + 1) + CONSTANT_IN_COST_FUNCTION
            query_cost_delta = query_cost_delta - M_FOR_LOG_D * math.log2(
                len(lattice[eaten_node] | lattice[eating_node]) + 1) - CONSTANT_IN_COST_FUNCTION
        elif eaten_node in query_plan[role] or eating_node in query_plan[role]:
            old_plan_for_role = query_plan[role]
            new_plan_for_role = get_query_plan_for_a_single_key(all_policies=new_key_area_dict.keys(),
                                                                key_area_dict=new_key_area_dict, role=role)
            query_cost_delta = compute_delta_cost_with_updated_plan_with_constant(lattice=lattice,
                                                                                  new_plan_for_role=new_plan_for_role,
                                                                                  old_plan_for_role=old_plan_for_role,
                                                                                  query_cost_delta=query_cost_delta,
                                                                                  eating_node=eating_node,
                                                                                  eaten_data=lattice[eaten_node])
    return query_cost_delta


def get_merge_benefit_with_renewed_plan_with_const(lattice, query_plan, eating_node,
                                                   eaten_node, idx_info, is_changing=False):
    query_cost_delta = 0
    new_idx_info = copy.deepcopy(idx_info)
    add_area_info_to_idx_dict(new_idx_info, big_area_name=eating_node, sub_area_name=eaten_node,
                              sub_abs_area_size=len(lattice[eaten_node]))
    del new_idx_info[eaten_node]
    new_key_area_dict = get_key_areas_dict(new_idx_info)
    # print(f"===========({eaten_node}, {eating_node})=============")
    for role in query_plan:
        # print(f"    role = {role}")
        if eaten_node in query_plan[role] and eating_node in query_plan[role]:
            query_cost_delta = query_cost_delta + math.log2(len(lattice[eaten_node]) + 1) \
                               + get_const(len(lattice[eaten_node]), change_with_node_size=is_changing,
                                           inflation_with_impure=False)
            query_cost_delta = query_cost_delta + math.log2(len(lattice[eating_node]) + 1) \
                               + get_const(len(lattice[eating_node]), change_with_node_size=is_changing,
                                           inflation_with_impure=False)
            query_cost_delta = query_cost_delta - math.log2(len(lattice[eaten_node] | lattice[eating_node]) + 1) \
                               - get_const(len(lattice[eaten_node] | lattice[eating_node]),
                                           change_with_node_size=is_changing,
                                           inflation_with_impure=False)
        elif eaten_node in query_plan[role] or eating_node in query_plan[role]:
            old_plan_for_role = query_plan[role]
            new_plan_for_role = get_query_plan_for_a_single_key(all_policies=new_key_area_dict.keys(),
                                                                key_area_dict=new_key_area_dict, role=role)
            query_cost_delta = compute_delta_cost_with_updated_plan_with_constant(lattice,
                                                                                  new_plan_for_role=new_plan_for_role,
                                                                                  old_plan_for_role=old_plan_for_role,
                                                                                  query_cost_delta=query_cost_delta,
                                                                                  eating_node=eating_node,
                                                                                  eaten_data=lattice[eaten_node],
                                                                                  is_changing_constant=is_changing)
    return query_cost_delta


def get_merge_benefit_with_renewed_plan_hnsw_only_with_constant_with_scale(lattice, query_plan, eating_node,
                                                                           eaten_node, idx_info,
                                                                           is_changing_const=False):
    query_cost_delta = 0
    new_idx_info = copy.deepcopy(idx_info)
    add_area_info_to_idx_dict(new_idx_info, big_area_name=eating_node, sub_area_name=eaten_node,
                              sub_abs_area_size=len(lattice[eaten_node]))
    del new_idx_info[eaten_node]
    new_key_area_dict = get_key_areas_dict(new_idx_info)
    # print(f"===========({eaten_node}, {eating_node})=============")
    for role in query_plan:
        # print(f"    role = {role}")
        if eaten_node in query_plan[role] and eating_node in query_plan[role]:
            original_pure_num_eating = get_pure_num_and_whole_num(eating_node, role, idx_info=idx_info)
            original_whole_num_eating = len(lattice[eating_node])
            ori_pure_num_eaten = get_pure_num_and_whole_num(eaten_node, role, idx_info=idx_info)
            original_whole_num_eaten = len(lattice[eaten_node])
            new_pure_num_eating = get_pure_num_and_whole_num(eating_node, role, idx_info=new_idx_info)
            new_whole_num_eating = len(lattice[eating_node] | lattice[eaten_node])
            query_cost_delta = query_cost_delta + math.log2(len(lattice[eaten_node]) + 1) \
                               + get_const(len(lattice[eaten_node]),
                                           change_with_node_size=is_changing_const, inflation_with_impure=True,
                                           inflation_factor=original_whole_num_eaten / ori_pure_num_eaten)
            query_cost_delta = query_cost_delta + math.log2(len(lattice[eating_node]) + 1) \
                               + get_const(len(lattice[eating_node]),
                                           change_with_node_size=is_changing_const, inflation_with_impure=True,
                                           inflation_factor=original_whole_num_eaten / ori_pure_num_eaten)
            query_cost_delta = query_cost_delta - math.log2(len(lattice[eaten_node] | lattice[eating_node]) + 1) \
                               - get_const(len(lattice[eaten_node] | lattice[eating_node]),
                                           change_with_node_size=is_changing_const, inflation_with_impure=True,
                                           inflation_factor=original_whole_num_eaten / ori_pure_num_eaten)
        elif eaten_node in query_plan[role] or eating_node in query_plan[role]:
            old_plan_for_role = query_plan[role]
            new_plan_for_role = get_query_plan_for_a_single_key(all_policies=new_key_area_dict.keys(),
                                                                key_area_dict=new_key_area_dict, role=role)
            query_cost_delta = get_delta_cost_with_plan_with_constant_with_scale(lattice=lattice,
                                                                                 new_plan_for_role=new_plan_for_role,
                                                                                 old_plan_for_role=old_plan_for_role,
                                                                                 query_cost_delta=query_cost_delta,
                                                                                 eating_node=eating_node,
                                                                                 eaten_data=lattice[eaten_node],
                                                                                 role=role, idx_info=idx_info,
                                                                                 new_idx_info=new_idx_info,
                                                                                 is_changing_const=is_changing_const)
    return query_cost_delta


def get_pure_num_and_whole_num(node, role, idx_info):
    pure_num = 0
    for (sub_ac, size) in idx_info[node]:
        if role in sub_ac:
            pure_num += size
    return pure_num


def get_copy_benefit_with_renewed_plan(lattice, query_plan, eating_node, eaten_node,
                                       eaten_data, dominant_size, alpha, idx_info=None, is_post=False):
    # save eaten data as we might only copy exclusive values
    if len(eaten_data | lattice[eating_node]) < dominant_size:
        return 0  # no index selection change
    query_cost_delta = 0
    new_idx_area_info = copy.deepcopy(idx_info)
    add_area_info_to_idx_dict(new_idx_area_info, big_area_name=eating_node,
                              sub_area_name=eaten_node, sub_abs_area_size=len(eaten_data))
    new_key_area_dict = get_key_areas_dict(new_idx_area_info)
    for role in query_plan:
        # here we do a simplification for post-processing: if the role is in the policy, we say copying benefits.
        if eaten_node in query_plan[role] and eating_node in query_plan[role] and (not is_post or role in eaten_node):
            if len(lattice[eating_node]) >= dominant_size:
                query_cost_delta += math.log2(len(lattice[eating_node]) + 1)
            else:
                query_cost_delta = query_cost_delta + alpha * len(lattice[eating_node])
            if len(lattice[eaten_node]) >= dominant_size:
                query_cost_delta += math.log2(len(lattice[eaten_node]) + 1)
            else:
                query_cost_delta = query_cost_delta + alpha * len(lattice[eaten_node])
            query_cost_delta -= math.log2(len(eaten_data | lattice[eating_node]) + 1)
        elif eating_node in query_plan[role]:
            old_plan_for_role = query_plan[role]
            new_plan_for_role = get_query_plan_for_a_single_key(all_policies=new_key_area_dict.keys(),
                                                                key_area_dict=new_key_area_dict, role=role)
            query_cost_delta = compute_delta_cost_with_updated_plan(alpha, dominant_size, lattice, new_plan_for_role,
                                                                    old_plan_for_role, query_cost_delta, eating_node,
                                                                    eaten_data, is_hnsw_only=False)
    return query_cost_delta


def get_copy_benefit_complete_hnsw_only(lattice, query_plan, eating_node, eaten_node, eaten_data, key_area_dict,
                                        is_exclusive_copy, is_post=False, divided_by_storage=False, idx_info=None):
    if not is_exclusive_copy:
        raise ValueError(f"Unsupported configurations: is_exclusive_copy = {is_exclusive_copy}")
    # save eaten data as we might only copy exclusive values
    query_cost_delta = 0
    new_key_area_dict = copy.deepcopy(key_area_dict)
    new_key_area_dict[eaten_node].append((eating_node, len(lattice[eating_node])))
    for role in query_plan:
        # here we do a simplification for post-processing: if the role is in the policy, we say copying benefits.
        # if eaten_node in query_plan[role] and eating_node in query_plan[role] and (not is_post or role in eaten_node):
        if eaten_node in query_plan[role] and eating_node in query_plan[role] and (not is_post):
            query_cost_delta = query_cost_delta + math.log2(len(lattice[eating_node]) + 1)
            query_cost_delta = query_cost_delta + math.log2(len(eaten_data) + 1)
            query_cost_delta = query_cost_delta - math.log2(len(eaten_data | lattice[eating_node]) + 1)
        # elif eating_node in query_plan[role]:
        elif eating_node in query_plan[role] or role in eaten_node:
            old_plan_for_role = query_plan[role]
            # new_plan_for_role = get_coverage_for_a_single_policy(role, new_key_area_dict, is_ilp=True)
            new_plan_for_role = get_coverage_for_a_single_policy(role, new_key_area_dict, is_ilp=False)
            # print(f"new_plan_for_role2 == new_plan_for_role?: {new_plan_for_role2 == new_plan_for_role}")
            query_cost_delta = compute_delta_cost_with_updated_plan_hnsw_only(lattice, new_plan_for_role,
                                                                              old_plan_for_role, query_cost_delta,
                                                                              eating_node,
                                                                              eaten_data)
    if divided_by_storage:
        storage_delta = len(lattice[eating_node] | eaten_data) - len(lattice[eating_node]) + 1
    else:
        storage_delta = 1
    return query_cost_delta / storage_delta


def get_copy_benefit_complete_hnsw_only_with_constant(lattice, query_plan, eating_node, eaten_node,
                                                      eaten_data, key_area_dict, is_exclusive_copy, is_post=False,
                                                      divided_by_storage=False, idx_info=None):
    if not is_exclusive_copy:
        raise ValueError(f"Unsupported configurations: is_exclusive_copy = {is_exclusive_copy}")
    # save eaten data as we might only copy exclusive values
    query_cost_delta = 0
    new_key_area_dict = copy.deepcopy(key_area_dict)
    new_key_area_dict[eaten_node].append((eating_node, len(lattice[eating_node])))
    for role in query_plan:
        # here we do a simplification for post-processing: if the role is in the policy, we say copying benefits.
        if eaten_node in query_plan[role] and eating_node in query_plan[role] and (not is_post):
            query_cost_delta = query_cost_delta + math.log2(len(lattice[eating_node]) + 1) + CONSTANT_IN_COST_FUNCTION
            query_cost_delta = query_cost_delta + math.log2(len(eaten_data) + 1) + CONSTANT_IN_COST_FUNCTION
            query_cost_delta = query_cost_delta - math.log2(
                len(eaten_data | lattice[eating_node]) + 1) - CONSTANT_IN_COST_FUNCTION
        elif eating_node in query_plan[role] or role in eaten_node:
            # considering pre-copy and post-processing at the same time.
            old_plan_for_role = query_plan[role]
            # new_plan_for_role = get_coverage_for_a_single_policy(role, new_key_area_dict, is_ilp=True)
            new_plan_for_role = get_coverage_for_a_single_policy(role, new_key_area_dict, is_ilp=False)
            # print(f"new_plan_for_role2 == new_plan_for_role?: {new_plan_for_role2 == new_plan_for_role}")
            query_cost_delta = compute_delta_cost_with_updated_plan_with_constant(lattice, new_plan_for_role,
                                                                                  old_plan_for_role, query_cost_delta,
                                                                                  eating_node, eaten_data,
                                                                                  is_changing_constant=False)
    if divided_by_storage:
        storage_delta = len(lattice[eating_node] | eaten_data) - len(lattice[eating_node]) + 1
    else:
        storage_delta = 1
    return query_cost_delta / storage_delta


def get_const(node_size, change_with_node_size, inflation_with_impure, inflation_factor=-1.0):
    ef = DEFAULT_EF_SEARCH
    if inflation_with_impure:
        if inflation_factor < 0:
            raise ValueError(f"Wrong inflation factor: {inflation_factor}")
        ef = int(math.ceil(ef * inflation_factor))
    if node_size >= ef or not change_with_node_size:
        return ef * math.log2(ef)
    return node_size * math.log2(node_size)


def get_copy_benefit_complete_with_changing_constant(lattice, query_plan, eating_node, eaten_node,
                                                     eaten_data, key_area_dict, is_exclusive_copy,
                                                     is_post=False,
                                                     divided_by_storage=False, idx_info=None):
    if not is_exclusive_copy:
        raise ValueError(f"Unsupported configurations: is_exclusive_copy = {is_exclusive_copy}")
    # save eaten data as we might only copy exclusive values
    query_cost_delta = 0
    new_key_area_dict = copy.deepcopy(key_area_dict)
    new_key_area_dict[eaten_node].append((eating_node, len(lattice[eating_node])))
    for role in query_plan:
        # here we do a simplification for post-processing: if the role is in the policy, we say copying benefits.
        if eaten_node in query_plan[role] and eating_node in query_plan[role] and (not is_post):
            query_cost_delta = query_cost_delta + math.log2(len(lattice[eating_node]) + 1) \
                               + get_const(len(lattice[eating_node]), change_with_node_size=True,
                                           inflation_with_impure=False)
            query_cost_delta = query_cost_delta + math.log2(len(eaten_data) + 1) \
                               + get_const(len(eaten_data), change_with_node_size=True, inflation_with_impure=False)
            query_cost_delta = query_cost_delta - math.log2(len(eaten_data | lattice[eating_node]) + 1) \
                               - get_const(len(eaten_data | lattice[eating_node]), change_with_node_size=True,
                                           inflation_with_impure=False)
        elif eating_node in query_plan[role] or role in eaten_node:
            # considering pre-copy and post-processing at the same time.
            old_plan_for_role = query_plan[role]
            # new_plan_for_role = get_coverage_for_a_single_policy(role, new_key_area_dict, is_ilp=True)
            new_plan_for_role = get_coverage_for_a_single_policy(role, new_key_area_dict, is_ilp=False)
            # print(f"new_plan_for_role2 == new_plan_for_role?: {new_plan_for_role2 == new_plan_for_role}")
            query_cost_delta = compute_delta_cost_with_updated_plan_with_constant(lattice, new_plan_for_role,
                                                                                  old_plan_for_role, query_cost_delta,
                                                                                  eating_node, eaten_data,
                                                                                  is_changing_constant=True)
    if divided_by_storage:
        storage_delta = len(lattice[eating_node] | eaten_data) - len(lattice[eating_node]) + 1
    else:
        storage_delta = 1
    return query_cost_delta / storage_delta


def get_copy_benefit_hnsw_only_with_constant_with_scale(lattice, query_plan, eating_node, eaten_node,
                                                        eaten_data, key_area_dict, is_exclusive_copy,
                                                        is_post=False, divided_by_storage=False, idx_info=None):
    if not is_exclusive_copy:
        raise ValueError(f"Unsupported configurations: is_exclusive_copy = {is_exclusive_copy}")
    # if not is_post:
    #     raise ValueError(f"Unsupported configurations: is_post = {is_post}; only handle pre-copy")
    # save eaten data as we might only copy exclusive values
    query_cost_delta = 0
    new_key_area_dict = copy.deepcopy(key_area_dict)
    new_key_area_dict[eaten_node].append((eating_node, len(lattice[eating_node])))
    new_idx_info = copy.deepcopy(idx_info)
    add_area_info_to_idx_dict(new_idx_info, big_area_name=eating_node, sub_area_name=eaten_node,
                              sub_abs_area_size=len(eaten_data))
    for role in query_plan:
        if eating_node in query_plan[role] or role in eaten_node:
            old_plan_for_role = query_plan[role]
            # new_plan_for_role = get_coverage_for_a_single_policy(role, new_key_area_dict, is_ilp=True)
            new_plan_for_role = get_coverage_for_a_single_policy(role, new_key_area_dict, is_ilp=False)
            # print(f"new_plan_for_role2 == new_plan_for_role?: {new_plan_for_role2 == new_plan_for_role}")
            query_cost_delta = get_delta_cost_with_plan_with_constant_with_scale(lattice, new_plan_for_role,
                                                                                 old_plan_for_role,
                                                                                 query_cost_delta, eating_node,
                                                                                 eaten_data, role, idx_info,
                                                                                 new_idx_info, is_changing_const=False)
    if divided_by_storage:
        storage_delta = len(lattice[eating_node] | eaten_data) - len(lattice[eating_node]) + 1
    else:
        storage_delta = 1
    return query_cost_delta / storage_delta


def get_copy_benefit_complete_with_changing_constant_with_scale(lattice, query_plan, eating_node,
                                                                eaten_node, eaten_data,
                                                                key_area_dict, is_exclusive_copy,
                                                                is_post=False,
                                                                divided_by_storage=False,
                                                                idx_info=None):
    if not is_exclusive_copy:
        raise ValueError(f"Unsupported configurations: is_exclusive_copy = {is_exclusive_copy}")
    # if not is_post:
    #     raise ValueError(f"Unsupported configurations: is_post = {is_post}; only handle pre-copy")
    # save eaten data as we might only copy exclusive values
    query_cost_delta = 0
    new_key_area_dict = copy.deepcopy(key_area_dict)
    new_key_area_dict[eaten_node].append((eating_node, len(lattice[eating_node])))
    new_idx_info = copy.deepcopy(idx_info)
    add_area_info_to_idx_dict(new_idx_info, big_area_name=eating_node, sub_area_name=eaten_node,
                              sub_abs_area_size=len(eaten_data))
    for role in query_plan:
        if eating_node in query_plan[role] or role in eaten_node:
            old_plan_for_role = query_plan[role]
            # new_plan_for_role = get_coverage_for_a_single_policy(role, new_key_area_dict, is_ilp=True)
            new_plan_for_role = get_coverage_for_a_single_policy(role, new_key_area_dict, is_ilp=False)
            # print(f"new_plan_for_role2 == new_plan_for_role?: {new_plan_for_role2 == new_plan_for_role}")
            query_cost_delta = get_delta_cost_with_plan_with_constant_with_scale(lattice, new_plan_for_role,
                                                                                 old_plan_for_role,
                                                                                 query_cost_delta, eating_node,
                                                                                 eaten_data, role, idx_info,
                                                                                 new_idx_info, is_changing_const=True)
    if divided_by_storage:
        storage_delta = len(lattice[eating_node] | eaten_data) - len(lattice[eating_node]) + 1
    else:
        storage_delta = 1
    return query_cost_delta / storage_delta


def compute_delta_cost_with_updated_plan_hnsw_only(lattice, new_plan_for_role, old_plan_for_role, query_cost_delta,
                                                   eating_node, eaten_data):
    unique_selection_before = [x for x in old_plan_for_role if x not in new_plan_for_role]
    unique_selection_after = [x for x in new_plan_for_role if x not in old_plan_for_role]
    if eating_node in old_plan_for_role and eating_node in new_plan_for_role:
        unique_selection_before.append(eating_node)
        unique_selection_after.append(eating_node)
    for node in unique_selection_before:
        query_cost_delta += math.log2(len(lattice[node]) + 1)
        # print(f"        + {math.log2(len(lattice[node]) + 1):.3f}")
    for node in unique_selection_after:
        if node == eating_node:
            query_cost_delta = query_cost_delta - math.log2(len(eaten_data | lattice[eating_node]) + 1)
            # print(f"        - {math.log2(len(eaten_data | lattice[eating_node]) + 1):.3f}")
        else:  # this case includes eaten node; after copy operation, eaten node is still there
            query_cost_delta -= math.log2(len(lattice[node]) + 1)
            # print(f"        - {math.log2(len(lattice[node]) + 1):.3f}")
    return query_cost_delta


def compute_delta_cost_with_updated_plan(alpha, dominant_size, lattice, new_plan_for_role, old_plan_for_role,
                                         query_cost_delta, eating_node, eaten_data, is_hnsw_only):
    unique_selection_before = [x for x in old_plan_for_role if x not in new_plan_for_role]
    unique_selection_after = [x for x in new_plan_for_role if x not in old_plan_for_role]
    if eating_node in old_plan_for_role and eating_node in new_plan_for_role:
        unique_selection_before.append(eating_node)
        unique_selection_after.append(eating_node)
    if is_hnsw_only:
        for node in unique_selection_before:
            query_cost_delta += math.log2(len(lattice[node]) + 1)
            # print(f"        + {math.log2(len(lattice[node]) + 1):.3f}")
        for node in unique_selection_after:
            if node == eating_node:
                query_cost_delta = query_cost_delta - math.log2(len(eaten_data | lattice[eating_node]) + 1)
                # print(f"        - {math.log2(len(eaten_data | lattice[eating_node]) + 1):.3f}")
            else:  # this case includes eaten node; after copy operation, eaten node is still there
                query_cost_delta -= math.log2(len(lattice[node]) + 1)
                # print(f"        - {math.log2(len(lattice[node]) + 1):.3f}")
    else:
        if len(eaten_data | lattice[eating_node]) < dominant_size:
            return query_cost_delta
        for node in unique_selection_before:
            if len(lattice[node]) >= dominant_size:
                query_cost_delta += math.log2(len(lattice[node]) + 1)
            else:
                query_cost_delta += alpha * len(lattice[node])
        for node in unique_selection_after:
            if node == eating_node:
                query_cost_delta = query_cost_delta - math.log2(len(eaten_data | lattice[eating_node]) + 1)
            else:  # this case includes eaten node; after copy operation, eaten node is still there
                if len(lattice[node]) >= dominant_size:
                    query_cost_delta -= math.log2(len(lattice[node]) + 1)
                else:
                    query_cost_delta -= alpha * len(lattice[node])
    return query_cost_delta


def compute_delta_cost_with_updated_plan_with_constant(lattice, new_plan_for_role, old_plan_for_role, query_cost_delta,
                                                       eating_node, eaten_data, is_changing_constant=False):
    unique_selection_before = [x for x in old_plan_for_role if x not in new_plan_for_role]
    unique_selection_after = [x for x in new_plan_for_role if x not in old_plan_for_role]
    if eating_node in old_plan_for_role and eating_node in new_plan_for_role:
        unique_selection_before.append(eating_node)
        unique_selection_after.append(eating_node)
    for node in unique_selection_before:
        query_cost_delta = query_cost_delta + math.log2(len(lattice[node]) + 1) \
                           + get_const(len(lattice[node]), change_with_node_size=is_changing_constant,
                                       inflation_with_impure=False)
        # print(f"        + {math.log2(len(lattice[node]) + 1):.3f}")
        # print(f"        + {CONSTANT_IN_COST_FUNCTION}")
    for node in unique_selection_after:
        if node == eating_node:
            query_cost_delta = query_cost_delta - math.log2(len(eaten_data | lattice[eating_node]) + 1) \
                               - get_const(len(eaten_data | lattice[eating_node]),
                                           change_with_node_size=is_changing_constant, inflation_with_impure=False)
            # print(f"        - {math.log2(len(eaten_data | lattice[eating_node]) + 1):.3f}")
            # print(f"        - {CONSTANT_IN_COST_FUNCTION}")
        else:  # this case includes eaten node; after copy operation, eaten node is still there
            query_cost_delta = query_cost_delta - math.log2(len(lattice[node]) + 1) \
                               - get_const(len(lattice[node]), change_with_node_size=is_changing_constant,
                                           inflation_with_impure=False)
            # print(f"        - {math.log2(len(lattice[node]) + 1):.3f}")
            # print(f"        + {CONSTANT_IN_COST_FUNCTION}")
    return query_cost_delta


def get_delta_cost_with_plan_with_constant_with_scale(lattice, new_plan_for_role, old_plan_for_role,
                                                      query_cost_delta, eating_node, eaten_data, role, idx_info,
                                                      new_idx_info, is_changing_const=False):
    unique_selection_before = [x for x in old_plan_for_role if x not in new_plan_for_role]
    unique_selection_after = [x for x in new_plan_for_role if x not in old_plan_for_role]
    if eating_node in old_plan_for_role and eating_node in new_plan_for_role:
        unique_selection_before.append(eating_node)
        unique_selection_after.append(eating_node)
    for node in unique_selection_before:
        pure_num = get_pure_num_and_whole_num(node, role, idx_info=idx_info)
        query_cost_delta = query_cost_delta + math.log2(len(lattice[node]) + 1) \
                           + get_const(len(lattice[node]),
                                       change_with_node_size=is_changing_const, inflation_with_impure=True,
                                       inflation_factor=len(lattice[node]) / pure_num)

        # print(f"        + {math.log2(len(lattice[node]) + 1):.3f}")
        # print(f"        + {CONSTANT_IN_COST_FUNCTION * len(lattice[node])/pure_num}")
    for node in unique_selection_after:
        pure_num = get_pure_num_and_whole_num(node, role, idx_info=new_idx_info)
        if node == eating_node:
            query_cost_delta = query_cost_delta - math.log2(len(eaten_data | lattice[eating_node]) + 1) \
                               - get_const(len(eaten_data | lattice[eating_node]),
                                           change_with_node_size=is_changing_const, inflation_with_impure=True,
                                           inflation_factor=len(eaten_data | lattice[eating_node]) / pure_num)
            # print(f"        - {math.log2(len(eaten_data | lattice[eating_node]) + 1):.3f}")
            # print(f"        - {CONSTANT_IN_COST_FUNCTION * len(eaten_data | lattice[eating_node])/pure_num}")
        else:  # this case includes eaten node; after copy operation, eaten node is still there
            query_cost_delta = query_cost_delta - math.log2(len(lattice[node]) + 1) \
                               - get_const(len(lattice[node]),
                                           change_with_node_size=is_changing_const, inflation_with_impure=True,
                                           inflation_factor=len(lattice[node]) / pure_num)
            # print(f"        - {math.log2(len(lattice[node]) + 1):.3f}")
            # print(f"        - {CONSTANT_IN_COST_FUNCTION * len(lattice[node])/pure_num}")
    return query_cost_delta


# original_pure_num_eaten = get_pure_num_and_whole_num(eaten_node, role, idx_info=idx_info)


def get_copy_benefit(lattice, query_plan, eating_node, eaten_node, eaten_data, dominant_size, alpha,
                     idx_info=None, is_post=False):
    # save eaten data as we might only copy exclusive values
    if len(eaten_data | lattice[eating_node]) < dominant_size:
        return 0  # no index selection change
    query_cost_delta = 0
    for role in query_plan:
        # here we do a simplification for post-processing: if the role is in the policy, we say copying benefits.
        if eaten_node in query_plan[role] and eating_node in query_plan[role] and (not is_post or role in eaten_node):
            if len(lattice[eating_node]) >= dominant_size:
                query_cost_delta += math.log2(len(lattice[eating_node]) + 1)
            else:
                query_cost_delta = query_cost_delta + alpha * len(lattice[eating_node])
            if len(lattice[eaten_node]) >= dominant_size:
                query_cost_delta += math.log2(len(lattice[eaten_node]) + 1)
            else:
                query_cost_delta = query_cost_delta + alpha * len(lattice[eaten_node])
            query_cost_delta -= math.log2(len(eaten_data | lattice[eating_node]) + 1)
        elif eating_node in query_plan[role]:
            if len(lattice[eating_node]) >= dominant_size:
                query_cost_delta = query_cost_delta + math.log2(len(lattice[eating_node]) + 1)
            else:
                query_cost_delta = query_cost_delta + alpha * len(lattice[eating_node])
            query_cost_delta = query_cost_delta - math.log2(len(eaten_data | lattice[eating_node]) + 1)
    return query_cost_delta


def get_copy_benefit_hnsw_only(lattice, query_plan, eating_node, eaten_node, eaten_data, dominant_size, alpha,
                               idx_info=None, is_post=False):
    # save eaten data as we might only copy exclusive values
    query_cost_delta = 0
    for role in query_plan:
        # here we do a simplification for post-processing: if the role is in the policy, we say copying benefits.
        if eaten_node in query_plan[role] and eating_node in query_plan[role] and (not is_post or role in eaten_node):
            query_cost_delta += math.log2(len(lattice[eating_node]) + 1)
            query_cost_delta += math.log2(len(lattice[eaten_node]) + 1)
            query_cost_delta -= math.log2(len(eaten_data | lattice[eating_node]) + 1)
        elif eating_node in query_plan[role]:
            query_cost_delta = query_cost_delta - math.log2(len(eaten_data | lattice[eating_node]) + 1)
            query_cost_delta = query_cost_delta + math.log2(len(lattice[eating_node]) + 1)
    return query_cost_delta


def find_ancestors(children_to_parents_keys, lattice=None, dominant_size=-1):
    # dominant size > 0: only get dominant ancestors
    ancestors = dict()
    for i in range(len(children_to_parents_keys)):
        ancestors[children_to_parents_keys[i]] = []
        for j in range(i + 1, len(children_to_parents_keys)):
            if all(r in children_to_parents_keys[i] for r in children_to_parents_keys[j]):
                if not lattice or children_to_parents_keys[j] in lattice:
                    if dominant_size == -1 or len(lattice[children_to_parents_keys[j]]) >= dominant_size:
                        ancestors[children_to_parents_keys[i]].append(children_to_parents_keys[j])
    return ancestors


def find_overlapping_siblings(parent_to_child_keys):
    overlapping_siblings = {}
    for key in parent_to_child_keys:
        siblings_for_an_ac = find_siblings(key=key, parent_to_child_keys=parent_to_child_keys, start_idx=0)
        overlapping_siblings[key] = [s for s in siblings_for_an_ac if any(role in key for role in s)]
    return overlapping_siblings


def pre_padding_with_benefit_ratio(lattice, idx_info, buffer_size):
    children_to_parents_keys = sorted(list(lattice.keys()), key=lambda x: len(x), reverse=True)  # descending order
    ancestors = dict()
    for i in range(len(children_to_parents_keys)):
        ancestors[children_to_parents_keys[i]] = []
        for j in range(i + 1, len(children_to_parents_keys)):
            if all(r in children_to_parents_keys[i] for r in children_to_parents_keys[j]):
                ancestors[children_to_parents_keys[i]].append(children_to_parents_keys[j])
    query_plan = get_single_key_query_plans(idx_info)
    parent_role_set = dict()
    for node in children_to_parents_keys:
        parent_role_set[node] = set()
    while True:
        copy_pair_dictionary = {}
        counter = 0
        for child in ancestors:
            for ancestor in ancestors[child]:
                if child in lattice and ancestor in lattice:
                    copy_pair_dictionary[(child, ancestor)] = get_benefit_ratio_for_copying(lattice, query_plan,
                                                                                            eating_node=ancestor,
                                                                                            eaten_node=child,
                                                                                            eaten_data=lattice[child])
        sorted_nodes = sorted(list(copy_pair_dictionary.keys()), key=lambda x: copy_pair_dictionary[x], reverse=True)
        for (child, ancestor) in sorted_nodes:
            if copy_pair_dictionary[(child, ancestor)] <= 0:
                break
            storage_delta = get_delta_size(lattice[ancestor], lattice[child])
            if storage_delta <= buffer_size:
                buffer_size -= storage_delta
                lattice[ancestor] = lattice[ancestor] | lattice[child]
                add_area_info_to_idx_dict(idx_info, ancestor, child, len(lattice[child]))
                parent_role_set[child].update(ancestor)
                counter += 1
                query_plan = update_query_plan(query_plan, eating_node=ancestor, eaten_node=child,
                                               operation_type="copy", new_node_size=len(lattice[ancestor]))
                break  # todo: original: no break
        if counter == 0:
            break
        for node in children_to_parents_keys:
            if node in lattice and len(idx_info[node]) == 1 and all(role in parent_role_set[node] for role in node):
                buffer_size += len(lattice[node])
                del lattice[node]
                del idx_info[node]
    return lattice, idx_info


def pre_padding_with_ilp(lattice, idx_info, buffer_size):
    children_to_parents_keys = sorted(list(lattice.keys()), key=lambda x: len(x), reverse=True)  # descending order
    ancestors = dict()
    for i in range(len(children_to_parents_keys)):
        ancestors[children_to_parents_keys[i]] = []
        for j in range(i + 1, len(children_to_parents_keys)):
            if all(r in children_to_parents_keys[i] for r in children_to_parents_keys[j]):
                ancestors[children_to_parents_keys[i]].append(children_to_parents_keys[j])
    query_plan = get_single_key_query_plans(idx_info)
    # query_plan = dict()
    parent_role_set = dict()
    for key in children_to_parents_keys:
        parent_role_set[key] = set()
        # for role in key:
        #     if role not in query_plan:
        #         query_plan[role] = dict()
        #     query_plan[role][key] = len(lattice[key])

    while True:
        prob = pulp.LpProblem("Lattice_Copy_Optimization", pulp.LpMaximize)
        copy_pairs = [(child, ancestor) for child in ancestors for ancestor in ancestors[child] if
                      child in lattice and ancestor in lattice]
        x = pulp.LpVariable.dicts("copy", copy_pairs, cat='Binary')

        # Objective: Maximize total query cost reduction: query cost reduction / storage overhead
        benefit_ratios = [
            pulp.LpAffineExpression(constant=get_benefit_ratio_for_copying(lattice, query_plan, ancestor, child,
                                                                           eaten_data=lattice[child]))
            for (child, ancestor) in copy_pairs]

        # Constraint: x[child, ancestor] = 0 if benefit_ratio ≤ 0
        for i, (child, ancestor) in enumerate(copy_pairs):
            if benefit_ratios[i].constant <= 0:
                prob += x[child, ancestor] == 0  # Force not selecting this pair
        prob += pulp.lpSum(benefit_ratios[i] * x[child, ancestor]  # Only count if x=1
                           for i, (child, ancestor) in enumerate(copy_pairs))
        storage_deltas = [pulp.LpAffineExpression(constant=get_delta_size(lattice[ancestor], lattice[child]))
                          for (child, ancestor) in copy_pairs]
        prob += pulp.lpSum(storage_deltas[i] * x[child, ancestor]  # Only count if x=1
                           for i, (child, ancestor) in enumerate(copy_pairs)) <= buffer_size
        status = prob.solve()

        if status != pulp.LpStatusOptimal:
            break  # No feasible solution
        selected = [pair for pair in copy_pairs if x[pair].value() == 1]  # Apply selected copies

        if not selected:
            break
        print(f"buffer size = {buffer_size}")
        # Update lattice and track storage
        for (child, parent) in selected:
            buffer_size -= get_delta_size(eating_area=lattice[parent], eaten_area=lattice[child])
            # print(f"    In loop: buffer size = {buffer_size}")
            lattice[parent] = lattice[parent] | lattice[child]
            add_area_info_to_idx_dict(idx_info, parent, child, len(lattice[child]))
            parent_role_set[child].update(parent)
            query_plan = update_query_plan(query_plan, eating_node=parent, eaten_node=child, operation_type="copy",
                                           new_node_size=len(lattice[parent]))
        nodes = list(lattice.keys())
        for node in nodes:
            if all(role in parent_role_set[node] for role in node) and len(idx_info[node]) == 1:
                buffer_size += len(lattice[node])
                # print(f"    In deletion: buffer size = {buffer_size}")
                del lattice[node]
                del idx_info[node]
        print(f"buffer size: {buffer_size}; selected copying: {selected}")
    return lattice, idx_info


def get_key_areas_dict_without_sizes(idx_area_info):
    exclusive_nodes_to_their_places = dict()  # go to which node to find the key
    for abs_area_name in idx_area_info.keys():  # (area_name, [(key, size)])
        # abs_area_name = abs_area_name if isinstance(abs_area_name, tuple) else (abs_area_name,)
        for (sub_key, size_of_subkey) in idx_area_info[abs_area_name]:
            # if sub_key != abs_area_name:  # not in idx_area_info:
            sub_key = sub_key if isinstance(sub_key, tuple) else (sub_key,)
            if sub_key not in exclusive_nodes_to_their_places:  # only store merged keys or duplicated keys
                exclusive_nodes_to_their_places[sub_key] = []
            exclusive_nodes_to_their_places[sub_key].append(abs_area_name)
    return exclusive_nodes_to_their_places


# area name: a tuple of strings
# abs areas: {key: val}, key is a tuple of strings, val is a set of numbers;
# by default, get largest parent
def get_parents_with_bfs(area_name, abs_areas, prefer_non_dom=False, dominant_size=-1,
                         existing_p_role_set=None, idx_info=None):
    if existing_p_role_set is None:
        existing_p_role_set = set()
    parents = []
    num_of_parents = len(area_name)
    if num_of_parents == 1:
        return parents, existing_p_role_set
    if len(existing_p_role_set) == len(area_name):
        return parents, existing_p_role_set
    cache = dict()
    non_existing_parents = []
    for i in range(num_of_parents):
        new_tuple = tuple(value for index, value in enumerate(area_name) if index != i)
        if new_tuple in abs_areas:
            if idx_info:  # for post-padding
                existing_policies_in_new_tuple = [t[0] for t in idx_info[new_tuple]]
                if new_tuple in existing_policies_in_new_tuple:
                    existing_p_role_set.update(new_tuple)  # already in the node; thus only need to upd role set
                else:
                    parents.append(new_tuple)
            else:
                parents.append(new_tuple)
        else:
            non_existing_parents.append(new_tuple)
    for new_tuple in non_existing_parents:
        if new_tuple not in cache:
            parents_in_upper_layer, existing_p_role_set = get_parents_with_bfs(new_tuple, abs_areas,
                                                                               dominant_size=dominant_size,
                                                                               prefer_non_dom=prefer_non_dom,
                                                                               existing_p_role_set=existing_p_role_set,
                                                                               idx_info=idx_info)
            if len(parents_in_upper_layer) > 0:
                parents_in_upper_layer = sorted(parents_in_upper_layer, key=lambda x: len(abs_areas[x]), reverse=True)
                selected_idx = 0
                # by default: select largest; if prefer non dominant, select largest non-dominant
                if prefer_non_dom and dominant_size > 0 and len(parents_in_upper_layer) > 1:
                    selected_idx = len(parents_in_upper_layer) - 1
                    for j in range(len(parents_in_upper_layer)):
                        if len(abs_areas[parents_in_upper_layer[j]]) < dominant_size:
                            selected_idx = j
                            break
                cache[new_tuple] = parents_in_upper_layer[selected_idx]
            else:
                cache[new_tuple] = None
        if cache[new_tuple] and cache[new_tuple] not in parents:
            parents.append(cache[new_tuple])
    return parents, existing_p_role_set


def get_delta_size(eating_area, eaten_area):
    original_size = len(eating_area)
    return len(eating_area | eaten_area) - original_size


def get_benefit_for_non_overlap_copy(eat, eaten, lattice, with_efsearch=False, change_ef_with_node_size=False):
    if not with_efsearch:
        return len(eat) * (math.log2((len(lattice[eaten]) + 1) * (len(lattice[eat]) + 1))
                           - math.log2(len(lattice[eaten] | lattice[eat]) + 1))
    elif not change_ef_with_node_size:
        return len(eat) * (math.log2(len(lattice[eaten]) + 1) + math.log2(len(lattice[eat]) + 1)
                           - math.log2(len(lattice[eaten] | lattice[eat]) + 1) + CONSTANT_IN_COST_FUNCTION)
    else: # no inflation as all nodes are pure
        return len(eat) * (
                    math.log2(len(lattice[eaten]) + 1) + get_const(len(lattice[eaten]), change_with_node_size=True,
                                                                   inflation_with_impure=False)
                    + math.log2(len(lattice[eat]) + 1) + get_const(len(lattice[eat]), change_with_node_size=True,
                                                                   inflation_with_impure=False)
                    - math.log2(len(lattice[eaten] | lattice[eat]) + 1)
                    - get_const(len(lattice[eaten] | lattice[eat]), change_with_node_size=True,
                                inflation_with_impure=False))


def get_new_buffer_size(p, buffer_size, p_role_set, ordered_parents, area_name, safe_to_delete, temp_set, abs_areas):
    delta_size = get_delta_size(abs_areas[p], temp_set)
    if 0 <= delta_size <= buffer_size:
        buffer_size -= delta_size
        p_role_set.update(p)
        ordered_parents.append(p)
        non_matching = tuple(sorted([s for s in area_name if s not in p_role_set]))
        if non_matching in abs_areas:
            if safe_to_delete:
                buffer_size = buffer_size + len(temp_set) + len(abs_areas[non_matching])
                buffer_size = buffer_size - len(abs_areas[non_matching] | temp_set)
                ordered_parents.append(non_matching)
                p_role_set.update(non_matching)
            else:
                delta_size = get_delta_size(abs_areas[non_matching], temp_set)
                if 0 <= delta_size <= buffer_size:
                    buffer_size -= delta_size
                    ordered_parents.append(non_matching)
                    p_role_set.update(non_matching)
    return buffer_size


def copy_area_to_some_parents_original(abs_areas, area_name, parents, idx_info, buffer_size, abs_area_axiv,
                                       is_pre_padding, p_role_set=None):
    if p_role_set is None:
        p_role_set = set()
    if is_pre_padding:
        # before the function, sort the parents as we prefer non-dominant parents
        temp_set = abs_areas[area_name]
    else:  # post padding
        temp_set = abs_area_axiv[area_name]
        # before the function, find if area_name exist in the selected parents and if area_name has been fully covered
    for p in parents:
        original_size = len(abs_areas[p])
        # check if any role in non-matching
        if all(r not in p_role_set for r in p) and 0 <= len(abs_areas[p] | temp_set) - original_size <= buffer_size:
            abs_areas[p] = abs_areas[p] | temp_set
            buffer_size -= (len(abs_areas[p]) - original_size)
            add_area_info_to_idx_dict(idx_info, p, area_name, len(temp_set))
            p_role_set.update(p)
            if len(p_role_set) == len(area_name):  # all roles have been covered in the parents
                break
    if area_name not in idx_info:
        return buffer_size
    if is_pre_padding or len(idx_info[area_name]) == 1:  # pure node, okay to delete
        if len(p_role_set) == len(area_name):  # all roles have been covered in the parents
            buffer_size += len(temp_set)
            del abs_areas[area_name]
            del idx_info[area_name]
        elif 0 < len(p_role_set) < len(area_name):
            non_matching = tuple(sorted([s for s in area_name if s not in p_role_set]))
            if non_matching in abs_areas:
                buffer_size += (len(abs_areas[area_name]) + len(abs_areas[non_matching]))
                absorb(eating_area_name=non_matching, eaten_area_name=area_name, lattice=abs_areas, idx_info=idx_info)
                buffer_size -= len(abs_areas[non_matching])
    return buffer_size


def copy_area_to_some_parents(abs_areas, area_name, parents, idx_info, buffer_size, abs_area_axiv,
                              is_pre_padding, p_role_set=None, tiny_node_size=5):
    if p_role_set is None:
        p_role_set = set()
    if is_pre_padding:  # before the function, sort the parents as we prefer non-dominant parents
        temp_set = abs_areas[area_name]
    else:  # post padding
        temp_set = abs_area_axiv[area_name]
        # before the function, find if area_name exist in the selected parents and if area_name has been fully covered
    safe_to_delete = True
    if not is_pre_padding and (area_name not in idx_info or len(idx_info[area_name]) > 1):
        # the node is complicated; do nothing
        safe_to_delete = False

    original_buffer_size = buffer_size
    ordered_parents = []
    if len(temp_set) <= tiny_node_size:  # copy as you want; ok to have leftovers; any role not in role set: allow copy
        for p in parents:
            if any(r not in p_role_set for r in p):
                buffer_size = get_new_buffer_size(p, buffer_size, p_role_set, ordered_parents, area_name,
                                                  safe_to_delete, temp_set, abs_areas)
                if len(p_role_set) == len(area_name):
                    break
    else:
        distinct_roles = set()
        for p in parents:
            distinct_roles.update(p)
        if len(distinct_roles | p_role_set) < len(area_name):
            return original_buffer_size
        parents = sorted(parents, key=lambda x: len(x), reverse=True)
        for p in parents:
            if all(r not in p_role_set for r in p):
                buffer_size = get_new_buffer_size(p, buffer_size, p_role_set, ordered_parents, area_name,
                                                  safe_to_delete, temp_set, abs_areas)
                if len(p_role_set) == len(area_name):
                    break
    if len(temp_set) > tiny_node_size and len(p_role_set) < len(area_name):
        return original_buffer_size  # do nothing
    for p in ordered_parents:
        abs_areas[p] = abs_areas[p] | temp_set
        print(f"copy: {area_name} to {p}")
        if is_pre_padding:
            add_area_info_to_idx_dict(idx_info, p, area_name, len(temp_set))
        elif (area_name, len(temp_set)) not in idx_info[p]:
            idx_info[p].append((area_name, len(temp_set)))
    if safe_to_delete and len(p_role_set) == len(area_name):  # all roles have been covered in the parents
        print(f"delete: {area_name}")
        del abs_areas[area_name]
        del idx_info[area_name]
    return buffer_size


def find_parents_all_desired_roles_covered_allow_overlapping(abs_areas, area_name, buffer_size, p_role_set, parents,
                                                             temp_set):
    ordered_parents = []
    selected_parent_idxs = []
    while len(selected_parent_idxs) < len(parents):
        max_new_role_num = 0
        temp_idx = -1
        for i in range(len(parents)):
            if i not in selected_parent_idxs:
                new_role_num = len([role for role in area_name if role not in p_role_set])
                if new_role_num > max_new_role_num:
                    max_new_role_num = new_role_num
                    temp_idx = i
        if temp_idx == -1:
            break
        if temp_idx >= 0 and max_new_role_num > 0:
            original_size = len(abs_areas[parents[temp_idx]])
            new_size_if_merging = len(abs_areas[parents[temp_idx]] | temp_set)
            delta_size = new_size_if_merging - original_size
            if 0 <= delta_size <= buffer_size:
                buffer_size -= delta_size
                p_role_set.update(parents[temp_idx])
                ordered_parents.append(parents[temp_idx])
                selected_parent_idxs.append(temp_idx)
                # if len(p_role_set) == len(area_name):  # all roles have been covered in the parents
                #     break
                non_matching = tuple(sorted([s for s in area_name if s not in p_role_set]))
                if non_matching in abs_areas:
                    buffer_size += (len(abs_areas[area_name]) + len(abs_areas[non_matching]))
                    buffer_size -= len(abs_areas[non_matching] | temp_set)
                    ordered_parents.append(non_matching)
                    p_role_set.update(non_matching)
                    break
    return buffer_size, ordered_parents


def get_additional_data_num(desired_sa, merging_areas):
    new_data_size = sum([len(x) for x in merging_areas.values()])
    data_size = len(set().union(*merging_areas.values()))
    buffer_size = int(math.ceil(data_size * (desired_sa - 1.0)))
    additional_data_num = data_size + buffer_size - new_data_size
    print(new_data_size / data_size)
    return additional_data_num
