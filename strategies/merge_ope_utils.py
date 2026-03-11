import copy
import math

from strategies.strategy_utils import find_siblings, get_const, get_scale_of_ef_by_purity


def initiate_cache_for_merging(lattice):
    pure_node_sizes = {}
    pure_node_combinations = {}
    for node in lattice:
        pure_node_sizes[node] = len(lattice[node])
        pure_node_combinations[node] = [node]
    return pure_node_combinations, pure_node_sizes


def update_node_combinations(pure_node_combinations, eating, eaten):
    for node in pure_node_combinations[eaten]:
        if node not in pure_node_combinations[eating]:
            pure_node_combinations[eating].append(node)
    del pure_node_combinations[eaten]


def find_selected_node_with_merging(lattice, current_node, parent_to_child_nodes,
                                    pure_node_sizes, pure_node_combinations,
                                    with_siblings=True, with_efsearch=False,
                                    change_ef_with_node_size=False, change_ef_with_purity=False):
    siblings = []
    if with_siblings:
        siblings = find_siblings(key=current_node, parent_to_child_keys=parent_to_child_nodes, start_idx=0)
    flag_area_name, selected_node, flag_benefit = None, None, 0
    ancestors = [n for n in lattice if all(r in current_node for r in n) and len(n) < len(current_node)]
    offsprings = [n for n in lattice if all(r in n for r in current_node) and len(n) > len(current_node)]
    siblings = [s for s in siblings if s in lattice]
    candidates = ancestors + offsprings + siblings
    distinct_role_set_in_current_node = set([role for t in pure_node_combinations[current_node] for role in t])
    for candiate_node in candidates:
        if len(candiate_node) < len(current_node):
            eating_node, eaten_node = candiate_node, current_node
            distinct_roles_in_eaten = distinct_role_set_in_current_node
            distinct_roles_in_eating = set([role for t in pure_node_combinations[eating_node] for role in t])
        else:
            eating_node, eaten_node = current_node, candiate_node
            distinct_roles_in_eating = distinct_role_set_in_current_node
            distinct_roles_in_eaten = set([role for t in pure_node_combinations[eaten_node] for role in t])
        impacted_roles = distinct_roles_in_eating | distinct_roles_in_eaten
        benefit = get_merge_benefit(eating_node, eaten_node, lattice, distinct_roles_in_eating, distinct_roles_in_eaten,
                                    impacted_roles, pure_node_sizes, pure_node_combinations,
                                    with_efsearch=with_efsearch, change_ef_with_node_size=change_ef_with_node_size,
                                    inflate_ef_with_impurity=change_ef_with_purity)
        if flag_benefit <= benefit:
            flag_benefit = benefit
            selected_node = candiate_node
        # print(f"{current_node}, {selected_node}")
    return selected_node


def get_merge_benefit(eating_node, eaten_node, lattice, distinct_roles_in_eating, distinct_roles_in_eaten,
                      impacted_roles, pure_sizes, pure_node_combs,
                      with_efsearch=False, change_ef_with_node_size=False, inflate_ef_with_impurity=False):
    # ABC cannot be copied to AB before, otherwise, ABC should be deleted. ABC must be a eating node.
    benefit = len(distinct_roles_in_eating) * math.log2(len(lattice[eating_node]) + 1) \
              + len(distinct_roles_in_eaten) * math.log2(len(lattice[eaten_node]) + 1) \
              - len(impacted_roles) * math.log2(len(lattice[eating_node] | lattice[eaten_node]) + 1)
    if with_efsearch:
        for r in distinct_roles_in_eating:
            inflation_factor = get_scale_of_ef_by_purity(r, pure_sizes, pure_node_comb=pure_node_combs[eating_node],
                                                         change_ef_with_purity=inflate_ef_with_impurity,
                                                         node_size=len(lattice[eating_node]))
            benefit += get_const(len(lattice[eating_node]), change_with_node_size=change_ef_with_node_size,
                                 inflation_with_impure=inflate_ef_with_impurity, inflation_factor=inflation_factor)
        for r in distinct_roles_in_eaten:
            inflation_factor = get_scale_of_ef_by_purity(r, pure_sizes, pure_node_comb=pure_node_combs[eaten_node],
                                                         change_ef_with_purity=inflate_ef_with_impurity,
                                                         node_size=len(lattice[eaten_node]))
            benefit += get_const(len(lattice[eaten_node]), change_with_node_size=change_ef_with_node_size,
                                 inflation_with_impure=inflate_ef_with_impurity, inflation_factor=inflation_factor)
        for r in impacted_roles:
            pure_node_comb = copy.deepcopy(pure_node_combs[eating_node])
            for node in pure_node_combs[eaten_node]:
                if node not in pure_node_comb:
                    pure_node_comb.append(node)
            inflation_factor = get_scale_of_ef_by_purity(r, pure_sizes, pure_node_comb=pure_node_comb,
                                                         change_ef_with_purity=inflate_ef_with_impurity,
                                                         node_size=len(lattice[eating_node] | lattice[eaten_node]))
            benefit -= get_const(len(lattice[eating_node] | lattice[eaten_node]),
                                 change_with_node_size=change_ef_with_node_size,
                                 inflation_with_impure=inflate_ef_with_impurity, inflation_factor=inflation_factor)
    return benefit
