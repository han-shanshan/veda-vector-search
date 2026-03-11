from strategies.base_strategy import BaseStrategy
from strategies.strategy_utils import get_single_key_query_plans, get_benefit_ratio_for_copying, update_query_plan, \
    add_area_info_to_idx_dict, get_delta_size, get_additional_data_num, get_parents_with_bfs, copy_area_to_some_parents, \
    copy_area_to_some_parents_original, get_copy_benefit, find_ancestors, get_copy_benefit_with_renewed_plan, \
    get_copy_benefit_complete_hnsw_only, get_copy_benefit_hnsw_only, get_benefit_for_non_overlap_copy, \
    get_key_areas_dict, get_copy_benefit_complete_hnsw_only_with_constant, \
    get_copy_benefit_hnsw_only_with_constant_with_scale, \
    get_copy_benefit_complete_with_changing_constant, \
    get_copy_benefit_complete_with_changing_constant_with_scale
from itertools import combinations
from tools.query_plan_util import update_single_role_query_plans_after_copy


class BaseAdaptiveStrategy(BaseStrategy):
    # @abstractmethod
    def __init__(self, dominant_size, desired_sa):
        super().__init__(dominant_size)
        self.desired_sa = desired_sa
        self.alpha = None
        self.cached_pairs = []
        self.is_first_round_copy = True

    def set_alpha(self, alpha):
        self.alpha = alpha

    def run(self, abs_area):
        pass

    def pre_padding_greedy(self, lattice, idx_info, buffer_size, ex_lattice):
        sorted_keys_by_sizes = sorted(list(ex_lattice.keys()), key=lambda x: len(ex_lattice[x]), reverse=True)
        for area_name in sorted_keys_by_sizes:
            if area_name in lattice and len(lattice[area_name]) < self.dominant_size \
                    and buffer_size >= len(lattice[area_name]):
                parents, _ = get_parents_with_bfs(area_name, lattice,
                                                  prefer_non_dom=True, dominant_size=self.dominant_size)
                if len(parents) > 0:
                    # we prefer non-dominant parents
                    if len(parents) > 1:
                        parents = sorted(parents, key=lambda x: len(lattice[x]), reverse=True)
                        for i in range(len(parents)):
                            if len(lattice[parents[i]]) < self.dominant_size:
                                parents = parents[i:] + parents[:i]
                                break
                    buffer_size = copy_area_to_some_parents(lattice, area_name, parents, idx_info, buffer_size,
                                                            ex_lattice, is_pre_padding=True)
        return lattice, idx_info

    @staticmethod
    def get_eaten_data(lattice, ex_lattice, eaten_node_name, is_ex_node_only):
        if is_ex_node_only:
            return ex_lattice[eaten_node_name]
        return lattice[eaten_node_name]

    def copy_with_total_benefit_with_deletion(self, lattice, idx_info, buffer_size, ex_lattice,
                                              is_complete_version=False, is_hnsw_only=False,
                                              is_ex_node_only=False, divided_by_storage=False):
        children_to_parents_keys = sorted(list(lattice.keys()), key=lambda x: len(x), reverse=True)  # descending order
        ancestors = find_ancestors(children_to_parents_keys)
        parent_role_set = dict()
        for node in children_to_parents_keys:
            parent_role_set[node] = set()
        copy_counter = 0
        key_area_dict = get_key_areas_dict(idx_info)
        delete_counter = 0
        while True:
            while True:
                pairs = {}
                is_copied_pair_found = False
                query_plan = get_single_key_query_plans(idx_info)
                for child in ancestors:
                    for ancestor in ancestors[child]:
                        if child in lattice and ancestor in lattice and (child, ancestor) not in self.cached_pairs:
                            pairs[(child, ancestor)] = get_copy_benefit_complete_hnsw_only(lattice, query_plan,
                                                                                           eating_node=ancestor,
                                                                                           eaten_node=child,
                                                                                           eaten_data=ex_lattice[child],
                                                                                           is_post=False,
                                                                                           is_exclusive_copy=True,
                                                                                           divided_by_storage=divided_by_storage,
                                                                                           key_area_dict=key_area_dict)
                sorted_nodes = sorted(list(pairs.keys()), key=lambda x: pairs[x], reverse=True)
                for (child, ancestor) in sorted_nodes:
                    if pairs[(child, ancestor)] < 0:
                        break
                    eaten_data = self.get_eaten_data(lattice=lattice, ex_lattice=ex_lattice, eaten_node_name=child,
                                                     is_ex_node_only=is_ex_node_only)
                    storage_delta = get_delta_size(lattice[ancestor], eaten_data)
                    if 0 <= storage_delta <= buffer_size:
                        self.cached_pairs.append((child, ancestor))
                        buffer_size -= storage_delta
                        lattice[ancestor] = lattice[ancestor] | eaten_data
                        # print(f"    copy {child} to {ancestor}")
                        parent_role_set[child].update(ancestor)
                        add_area_info_to_idx_dict(idx_info, ancestor, child, len(eaten_data),
                                                  is_ex_node_only=is_ex_node_only)
                        is_copied_pair_found = True
                        copy_counter += 1
                        break
                if not is_copied_pair_found:
                    break
            if not is_copied_pair_found:
                break
            counter = 0
            for node in children_to_parents_keys:  # delete because too many redundant
                if node in lattice:
                    is_to_delete = True
                    for (sub_data_name, size) in idx_info[node]:
                        if not all(role in parent_role_set[sub_data_name] for role in sub_data_name):
                            is_to_delete = False
                            break
                    if is_to_delete:
                        buffer_size += len(lattice[node])
                        # print(f"    delete  {node}")
                        del lattice[node]
                        del idx_info[node]
                        counter += 1
            if counter == 0:
                break
            delete_counter += counter
        print(f" copied counter: {copy_counter}, delete counter = {delete_counter}")
        return lattice, idx_info

    def copy_with_benefit_ratio_no_deletion(self, lattice, idx_info, buffer_size, ex_lattice,
                                            exausted_explore_ancestor, is_post=False, log_d_only=True, is_ef_scale=False,
                                            small_ef_for_tiny_nodes=False):
        if exausted_explore_ancestor:
            children_to_parents_keys = sorted(list(ex_lattice.keys()), key=lambda x: len(x), reverse=True)  # descending
        else:
            children_to_parents_keys = sorted(list(lattice.keys()), key=lambda x: len(x), reverse=True)  # descending
        if log_d_only:
            copy_benefit_function = get_copy_benefit_complete_hnsw_only
        else:
            # if with_changing_const and ((self.is_first_round_copy and with_scale) or (not with_scale)):
            if small_ef_for_tiny_nodes and ((not is_ef_scale) or self.is_first_round_copy):
                copy_benefit_function = get_copy_benefit_complete_with_changing_constant
            elif small_ef_for_tiny_nodes and is_ef_scale:
                copy_benefit_function = get_copy_benefit_complete_with_changing_constant_with_scale
            elif is_ef_scale and not self.is_first_round_copy:
                copy_benefit_function = get_copy_benefit_hnsw_only_with_constant_with_scale
            else:
                copy_benefit_function = get_copy_benefit_complete_hnsw_only_with_constant
        if not is_post:
            ancestors = find_ancestors(children_to_parents_keys, lattice)
        else:
            ancestors = find_ancestors(children_to_parents_keys, lattice, dominant_size=self.dominant_size)
        if self.is_first_round_copy:
            self.is_first_round_copy = False
        copy_counter = 0
        query_plan = get_single_key_query_plans(idx_info)
        key_area_dict = get_key_areas_dict(idx_info)
        candidate_pairs = {}
        last_round_a = None
        for child in ancestors:
            for ancestor in ancestors[child]:
                candidate_pairs[(child, ancestor)] = -1
        while True:
            is_copied_pair_found = False
            for (child, ancestor) in candidate_pairs.keys():
                if last_round_a is None or last_round_a == ancestor:
                    v = copy_benefit_function(lattice, query_plan, eating_node=ancestor, eaten_node=child,
                                              eaten_data=ex_lattice[child],  is_exclusive_copy=True, is_post=is_post,
                                              key_area_dict=key_area_dict, divided_by_storage=True, idx_info=idx_info)
                    candidate_pairs[(child, ancestor)] = v
            sorted_nodes = sorted(list(candidate_pairs.keys()), key=lambda x: candidate_pairs[x], reverse=True)
            for (child, ancestor) in sorted_nodes:
                if candidate_pairs[(child, ancestor)] < 0:
                    break
                storage_delta = get_delta_size(lattice[ancestor], ex_lattice[child])
                if 0 < storage_delta <= buffer_size:
                    del candidate_pairs[(child, ancestor)]
                    buffer_size -= storage_delta
                    lattice[ancestor] = lattice[ancestor] | ex_lattice[child]
                    # print(f"    copy {child} to {ancestor}")
                    add_area_info_to_idx_dict(idx_info, ancestor, child, len(ex_lattice[child]), is_ex_node_only=True)
                    is_copied_pair_found = True
                    last_round_a = ancestor
                    key_area_dict[child].append((ancestor, len(lattice[ancestor])))
                    # print(key_area_dict)
                    query_plan = get_single_key_query_plans(idx_info, is_ilp=False)
                    # query_plan = update_single_role_query_plans_after_copy(child, ancestor, query_plan, key_area_dict)
                    copy_counter += 1
                    break
            if not is_copied_pair_found:
                break
        print(f" copied counter: {copy_counter}")
        return lattice, idx_info

    def pre_padding_with_child_first(self, lattice, idx_info, buffer_size):
        children_to_parents_nodes = sorted(lattice.keys(), key=lambda x: len(x), reverse=True)
        ancestors = find_ancestors(children_to_parents_nodes)
        for child in children_to_parents_nodes:
            # Get ancestors (nodes that are subsets of child)
            anc_list = [a for a in ancestors.get(child, []) if a != child]
            if len(anc_list) < 2:  # Need at least 2 ancestors for coverage
                continue
            # Check partition sizes from 2 to max_ancestors
            for x in range(2, len(anc_list) + 1):
                best_benefit, best_partition = self.find_best_partition_of_x(anc_list, child, x, lattice)
                # Apply best partition if within buffer limits
                if best_partition:
                    if len(lattice[child]) * (len(best_partition) - 1) <= buffer_size:
                        buffer_size = buffer_size - len(lattice[child]) * (len(best_partition) - 1)
                        for ancestor in best_partition:
                            lattice[ancestor] |= lattice[child]  # Copy child data to ancestor
                            add_area_info_to_idx_dict(idx_info, ancestor, child, len(lattice[child]))
                        print(f"Pre-copy {child} to {', '.join(map(str, best_partition))}")
                        del lattice[child]
                        del idx_info[child]
                        break
        return lattice, idx_info

    @staticmethod
    def get_range_for_min_partition(anc_list):
        return range(2, len(anc_list) + 1)

    @staticmethod
    def get_range_for_max_partition(anc_list):
        return range(len(anc_list), 1, -1)

    def pre_padding_with_child_first_by_layers(self, lattice, idx_info, buffer_size, divided_by_storage=False,
                                               max_partition=False, with_ef=False, change_ef_with_node_size=False):
        children_to_parents_nodes = sorted(lattice.keys(), key=lambda x: len(x), reverse=True)
        ancestors = find_ancestors(children_to_parents_nodes)
        current_layer = len(children_to_parents_nodes[0])
        best_partitions = {}
        if max_partition:
            range_function = self.get_range_for_max_partition
        else:
            range_function = self.get_range_for_min_partition
        for child in children_to_parents_nodes:
            if len(child) < current_layer:
                sorted_nodes = sorted(list(best_partitions.keys()), key=lambda x: best_partitions[x][1], reverse=True)
                for eaten in sorted_nodes:
                    best_partition = best_partitions[eaten][0]
                    if len(lattice[eaten]) * (len(best_partition) - 1) <= buffer_size:
                        buffer_size = buffer_size - len(lattice[eaten]) * (len(best_partition) - 1)
                        for ancestor in best_partition:
                            lattice[ancestor] |= lattice[eaten]
                            add_area_info_to_idx_dict(idx_info, ancestor, eaten, len(lattice[eaten]))
                        # print(f"Pre-copy {eaten} to {', '.join(map(str, best_partition))}")
                        del lattice[eaten]
                        del idx_info[eaten]
                best_partitions = {}
                current_layer = len(child)
            # Get ancestors (nodes that are subsets of child)
            anc_list = [a for a in ancestors.get(child, []) if a != child]
            if len(anc_list) < 2:  # Need at least 2 ancestors for coverage
                continue
            # for x in range(2, len(anc_list) + 1):  # Check partition sizes from 2 to len(anc_list)
            for x in range_function(anc_list):  # Check partition sizes from 2 to len(anc_list)
                best_benefit, best_partition = self.find_best_partition_of_x(anc_list, child, x, lattice,
                                                                             with_efsearch=with_ef,
                                                                             change_ef_with_node_size=change_ef_with_node_size)
                if best_partition:  # min storage then check highest gain
                    if len(lattice[child]) * (len(best_partition) - 1) <= buffer_size:
                        if divided_by_storage:
                            best_benefit = best_benefit / (len(lattice[child]) * (len(best_partition) - 1))
                        best_partitions[child] = (best_partition, best_benefit)
                    break
        return lattice, idx_info

    @staticmethod
    def find_best_partition_of_x(anc_list, child, x, lattice, with_efsearch=False, change_ef_with_node_size=False):
        best_benefit = 0
        best_partition = None
        for partition in combinations(anc_list, x):
            # Check if ancestors are pairwise disjoint and cover child
            union_set = set()
            disjoint = True
            for i, a in enumerate(partition):
                a_set = set(a)
                # Check pairwise disjointness
                for b in partition[i + 1:]:
                    if a_set & set(b):
                        disjoint = False
                        break
                if not disjoint:
                    break
                union_set |= a_set
            if disjoint and union_set == set(child):  # Verify complete coverage of child's tags
                benefit = sum(get_benefit_for_non_overlap_copy(a, child, lattice, with_efsearch=with_efsearch,
                                                               change_ef_with_node_size=change_ef_with_node_size)
                              for a in partition)
                if benefit > best_benefit:
                    # no need to check storage; will check later when copying; as we vary k from small to large,
                    # the prior selected ones must have smaller storage overhead
                    best_benefit = benefit
                    best_partition = partition
        return best_benefit, best_partition

    @staticmethod
    def get_copy_benefit_function(is_complete_version, is_hnsw_only):
        if is_complete_version and not is_hnsw_only:
            copy_benefit_function = get_copy_benefit_with_renewed_plan
        elif is_complete_version and is_hnsw_only:
            copy_benefit_function = get_copy_benefit_complete_hnsw_only
        elif not is_complete_version and not is_hnsw_only:
            copy_benefit_function = get_copy_benefit
        elif not is_complete_version and is_hnsw_only:
            copy_benefit_function = get_copy_benefit_hnsw_only
        else:
            raise ValueError(f"Unsupported case: is_complete_version = {is_complete_version} "
                             f"and is_hnsw_only = {is_hnsw_only}")
        return copy_benefit_function

    def post_processing(self, lattice, idx_info, ex_lattice):
        lattice, idx_info = self.split_small_areas_into_leftovers(lattice, ex_lattice, idx_info)
        # print("==============after splitting===============")
        # StatisticTool().plot_abs_areas(abs_areas=merging_areas)
        print(f"after splitting small areas, datasize = {sum([len(x) for x in lattice.values()])}, "
              f"{sum([len(x) for x in lattice.values()]) / 171205}")
        buffer_size = get_additional_data_num(self.desired_sa, lattice)
        if buffer_size <= 0:
            return lattice, idx_info
        query_plan = get_single_key_query_plans(idx_info)

        children_to_parents_keys = sorted(list(ex_lattice.keys()), key=lambda x: len(x), reverse=True)  # descending
        ancestors = find_ancestors(children_to_parents_keys)
        copy_pair_dictionary = {}
        for child in ancestors:
            for ancestor in ancestors[child]:
                if child in lattice and ancestor in lattice and len(
                        lattice[ancestor]) >= self.dominant_size:
                    copy_pair_dictionary[(child, ancestor)] = get_benefit_ratio_for_copying(lattice, query_plan,
                                                                                            eating_node=ancestor,
                                                                                            eaten_node=child,
                                                                                            eaten_data=ex_lattice[
                                                                                                child])
        sorted_nodes = sorted(list(copy_pair_dictionary.keys()), key=lambda x: copy_pair_dictionary[x], reverse=True)
        for (child, ancestor) in sorted_nodes:
            if copy_pair_dictionary[(child, ancestor)] <= 0:
                break
            storage_delta = get_delta_size(lattice[ancestor], ex_lattice[child])
            if storage_delta <= buffer_size:
                buffer_size -= storage_delta
                # print(f"copy: {child} to {ancestor}")
                lattice[ancestor] = lattice[ancestor] | ex_lattice[child]
                add_area_info_to_idx_dict(idx_info, ancestor, child, len(ex_lattice[child]), is_ex_node_only=True)
                # query_plan = update_query_plan(query_plan, eating_node=ancestor, eaten_node=child,
                #                                operation_type="copy",
                #                                new_node_size=len(lattice[ancestor]), idx_info=idx_info)
        return lattice, idx_info

    def post_processing_based_on_overlapping(self, merging_areas, idx_info, ex_lattice):
        merging_areas, idx_info = self.split_small_areas_into_leftovers(merging_areas, ex_lattice, idx_info)
        # print("==============after splitting===============")
        # StatisticTool().plot_abs_areas(abs_areas=merging_areas)
        print(f"after splitting small areas, datasize = {sum([len(x) for x in merging_areas.values()])}, "
              f"{sum([len(x) for x in merging_areas.values()]) / 171205}")
        buffer_size = get_additional_data_num(self.desired_sa, merging_areas)
        if buffer_size <= 0:
            return merging_areas, idx_info
        sorted_keys_by_sizes = sorted(list(ex_lattice.keys()), key=lambda x: len(ex_lattice[x]), reverse=True)
        for area_name in sorted_keys_by_sizes:
            if len(ex_lattice[area_name]) < self.dominant_size and buffer_size >= len(ex_lattice[area_name]):
                existing_p_role_set = set()
                parents, existing_p_role_set = get_parents_with_bfs(area_name, abs_areas=merging_areas,
                                                                    prefer_non_dom=False, idx_info=idx_info,
                                                                    existing_p_role_set=existing_p_role_set)
                # find if area_name exist in the selected parents and if area_name has been fully covered
                parents = [p for p in parents if len(merging_areas[p]) >= self.dominant_size
                           and any(r not in existing_p_role_set for r in p)]
                if len(parents) > 0:
                    buffer_size = copy_area_to_some_parents(merging_areas, area_name, parents, idx_info, buffer_size,
                                                            ex_lattice, is_pre_padding=False,
                                                            p_role_set=existing_p_role_set)
        return merging_areas, idx_info

    def post_processing_based_on_overlapping_original(self, lattice, idx_info, ex_lattice):
        lattice, idx_info = self.split_small_areas_into_leftovers(lattice, ex_lattice, idx_info)
        # print("==============after splitting===============")
        # StatisticTool().plot_abs_areas(abs_areas=merging_areas)
        print(f"after splitting small areas, datasize = {sum([len(x) for x in lattice.values()])}, "
              f"{sum([len(x) for x in lattice.values()]) / 171205}")
        buffer_size = get_additional_data_num(self.desired_sa, lattice)
        if buffer_size <= 0:
            return lattice, idx_info
        sorted_keys_by_sizes = sorted(list(ex_lattice.keys()), key=lambda x: len(ex_lattice[x]), reverse=True)
        for area_name in sorted_keys_by_sizes:
            if len(ex_lattice[area_name]) < self.dominant_size and buffer_size >= len(ex_lattice[area_name]):
                existing_p_role_set = set()
                parents, existing_p_role_set = get_parents_with_bfs(area_name, abs_areas=lattice,
                                                                    prefer_non_dom=False, idx_info=idx_info,
                                                                    existing_p_role_set=existing_p_role_set)
                # find if area_name exist in the selected parents and if area_name has been fully covered
                parents = [p for p in parents if len(lattice[p]) >= self.dominant_size
                           and any(r not in existing_p_role_set for r in p)]
                if len(parents) > 0:
                    buffer_size = copy_area_to_some_parents_original(lattice, area_name, parents, idx_info,
                                                                     buffer_size, ex_lattice, is_pre_padding=False,
                                                                     p_role_set=existing_p_role_set)
        return lattice, idx_info

    def post_processing_based_on_overall_benefits(self, lattice, idx_info, ex_lattice, is_complete_version=False,
                                                  is_hnsw_only=False, divided_by_storage=False):
        lattice, idx_info = self.split_small_areas_into_leftovers(lattice, ex_lattice, idx_info)
        # print("==============after splitting===============")
        # StatisticTool().plot_abs_areas(abs_areas=merging_areas)
        print(f"after splitting small areas, datasize = {sum([len(x) for x in lattice.values()])}, "
              f"{sum([len(x) for x in lattice.values()]) / 171205}")
        buffer_size = get_additional_data_num(self.desired_sa, lattice)
        if buffer_size <= 0:
            return lattice, idx_info
        children_to_parents_keys = sorted(list(ex_lattice.keys()), key=lambda x: len(x), reverse=True)  # descending
        ancestors = find_ancestors(children_to_parents_keys)
        copy_benefit_function = self.get_copy_benefit_function(is_complete_version, is_hnsw_only)
        while True:
            query_plan = get_single_key_query_plans(idx_info)
            copy_pairs = {}
            for child in ancestors:
                for ancestor in ancestors[child]:
                    if child in lattice and ancestor in lattice and len(lattice[ancestor]) >= self.dominant_size:
                        copy_pairs[(child, ancestor)] = copy_benefit_function(lattice, query_plan, eating_node=ancestor,
                                                                              eaten_node=child,
                                                                              eaten_data=ex_lattice[child],
                                                                              dominant_size=self.dominant_size,
                                                                              alpha=self.alpha, idx_info=idx_info,
                                                                              is_post=True,
                                                                              divided_by_storage=divided_by_storage)
            sorted_nodes = sorted(list(copy_pairs.keys()), key=lambda x: copy_pairs[x], reverse=True)
            counter = 0
            for (child, ancestor) in sorted_nodes:
                if copy_pairs[(child, ancestor)] <= 0:
                    break
                storage_delta = get_delta_size(lattice[ancestor], ex_lattice[child])
                new_benefit = get_copy_benefit(lattice, query_plan, eating_node=ancestor, eaten_node=child,
                                               eaten_data=ex_lattice[child],
                                               dominant_size=self.dominant_size, alpha=self.alpha)
                if storage_delta <= buffer_size and new_benefit > 0:
                    counter += 1
                    buffer_size -= storage_delta
                    # print(f"copy: {child} to {ancestor}")
                    lattice[ancestor] = lattice[ancestor] | ex_lattice[child]
                    add_area_info_to_idx_dict(idx_info, ancestor, child, len(ex_lattice[child]),
                                              is_ex_node_only=True)
                    print(f"    copy exclusive {child} to {ancestor}")
                    query_plan = update_query_plan(query_plan, eating_node=ancestor, eaten_node=child,
                                                   operation_type="copy",
                                                   new_node_size=len(lattice[ancestor]), idx_info=idx_info)
            if counter == 0:
                break
        return lattice, idx_info

    def post_processing_based_on_overall_benefits_with_greedy_size(self, lattice, idx_info, ex_lattice, is_hnsw_only):
        lattice, idx_info = self.split_small_areas_into_leftovers(lattice, ex_lattice, idx_info)
        # print("==============after splitting===============")
        # StatisticTool().plot_abs_areas(abs_areas=merging_areas)
        print(f"after splitting small areas, datasize = {sum([len(x) for x in lattice.values()])}, "
              f"{sum([len(x) for x in lattice.values()]) / 171205}")
        buffer_size = get_additional_data_num(self.desired_sa, lattice)
        if buffer_size <= 0:
            return lattice, idx_info
        query_plan = get_single_key_query_plans(idx_info)

        children_to_parents_keys = sorted(list(ex_lattice.keys()), key=lambda x: len(x), reverse=True)  # descending
        ancestors = dict()
        for i in range(len(children_to_parents_keys)):
            ancestors[children_to_parents_keys[i]] = []
            for j in range(i + 1, len(children_to_parents_keys)):
                if all(r in children_to_parents_keys[i] for r in children_to_parents_keys[j]):
                    ancestors[children_to_parents_keys[i]].append(children_to_parents_keys[j])
        copy_pairs = {}
        copy_benefit_function = self.get_copy_benefit_function(is_complete_version=False, is_hnsw_only=is_hnsw_only)
        for child in ancestors:
            for ancestor in ancestors[child]:
                if child in lattice and ancestor in lattice and len(
                        lattice[ancestor]) >= self.dominant_size:
                    copy_pairs[(child, ancestor)] = copy_benefit_function(lattice, query_plan, eating_node=ancestor,
                                                                          eaten_node=child,
                                                                          eaten_data=ex_lattice[child],
                                                                          dominant_size=self.dominant_size,
                                                                          alpha=self.alpha)
        sorted_nodes = sorted(list(copy_pairs.keys()), key=lambda x: copy_pairs[x], reverse=True)
        for (child, ancestor) in sorted_nodes:
            if copy_pairs[(child, ancestor)] <= 0:
                break
            storage_delta = get_delta_size(lattice[ancestor], ex_lattice[child])
            new_benefit = copy_benefit_function(lattice, query_plan, eating_node=ancestor, eaten_node=child,
                                                eaten_data=ex_lattice[child], dominant_size=self.dominant_size,
                                                alpha=self.alpha)
            if storage_delta <= buffer_size and new_benefit > 0:
                buffer_size -= storage_delta
                print(f"copy: {child} to {ancestor}")
                lattice[ancestor] = lattice[ancestor] | ex_lattice[child]
                add_area_info_to_idx_dict(idx_info, ancestor, child, len(ex_lattice[child]), is_ex_node_only=True)
                query_plan = update_query_plan(query_plan, eating_node=ancestor, eaten_node=child,
                                               operation_type="copy",
                                               new_node_size=len(lattice[ancestor]), idx_info=idx_info)
        return lattice, idx_info
