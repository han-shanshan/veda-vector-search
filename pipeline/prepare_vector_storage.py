import copy
import math
from collections import Counter
from constants import LATTICE_CREATION_ORIGINAL
from data_operators.baseline_data_processor import BaselineDataProcessor
from data_operators.data_processor import ACDataProcessor
from strategies.s0_exclusive_lattice import S0ExclusiveLattice
from strategies.s10_best_importance_first_merging_all_children_and_parents import \
    S10BestimportanceFirstMergingAllChildren
from strategies.s13_greedy_check_parents_children_and_siblings import S13GreedyStrategyCheckParentsChildrenAndRelatives
from strategies.s21_greedy_with_utility_fixed_SA import S21GreedyWithUtilityFixedSA
from strategies.s23_greedy_padding_benefit_ratio_merging_original_pre_padding import \
    S23GreedyPaddingBenefitRatioMergingOriginal
from strategies.s24_dynamic_greedy_padding_cost_merging_original_pre_padding import \
    S24DynamicGreedyPaddingCostMergingOriginal
from strategies.s25_dynamic_greedy_padding_cost_merging_overlapping_postprocessing import \
    S25DynamicGreedyPaddingCostMergingOverlappingPostprocessing
from strategies.s26_dynamic_greedy_padding_cost_merging import S26DynamicGreedyPaddingCostMerging
from strategies.s27_dynamic_greedy_padding_benefit_ratio_merging import S27DynamicGreedyPaddingCostMerging
from strategies.s28_benefit_ratio_greedy_copying_cost_merging import S28BenefitRatioGreedyPaddingCostMerging
from strategies.s30_dynamic_ILP_with_cost_function_for_merging import S30DynamicILPWithCostForMerging
from strategies.s31_dynamic_ILP_with_benefit_ratio_for_merging import S31ILPWithBenefitRatioForMerging
from strategies.s32_dynamic_greedy_padding_benefit_ratio_merging_overlapping_postpadding import \
    S32DynamicGreedyPaddingCostMerging
from strategies.s33_benefit_ratio_greedy_copying_cost_merging_overlapping_post_padding import \
    S33BenefitRatioGreedyPaddingCostMerging
from strategies.s35_all_in_ILP import S35AllInILP
from strategies.s50_dynamic_greedy_padding_total_query_cost_merging import S50DynamicGreedyPaddingTotalBenefitMerging
from strategies.s51_greedy_padding_total_query_cost_merging_no_siblings import \
    S51GreedyPaddingTotalBenefitMergingNoSiblings
from strategies.s52_greedy_padding_total_query_cost_merging_no_siblings_hnsw_only import \
    S52GreedyPaddingTotalBenefitMergingNoSiblingsHNSWOnly
from strategies.s53_greedy_padding_total_query_cost_merging_hnsw_only import S53GreedyPaddingTotalBenefitMergingHNSWOnly
from strategies.s55_query_cost_padding_query_cost_greedy_merging import S55GreedyPaddingTotalQueryCostMerging
from strategies.s56_query_cost_padding_query_cost_merging import S56TotalQueryCostPaddingTotalQueryCostMerging
from strategies.s57_query_cost_padding_query_cost_merging_complete_version import \
    S57TotalQueryCostPaddingTotalQueryCostMergingCompleteVersion
from strategies.s58_query_cost_padding_query_cost_merging_complete_version_hnsw_only import \
    S58TotalQueryCostPaddingTotalQueryCostMergingCompleteVersionHNSWOnly
from strategies.s59_query_cost_padding_query_cost_merge_with_siblings_complete_version import \
    S59TotalQueryCostPaddingTotalQueryCostMergeWithSiblingsCompleteVersion
from strategies.s60_query_cost_padding_ex_only_query_cost_merging_hnsw_only import \
    S60TotalQueryCostPaddingExclusiveOnlyTotalQueryCostMergingHNSWOnly
from strategies.s61_query_benefit_ratio_padding_ex_only_query_cost_merging_hnsw_only import \
    S61TotalQueryBenefitRatioPaddingExclusiveOnlyTotalQueryCostMergingHNSWOnly
from strategies.s62_child_first_copy_total_query_cost_merging_hnsw_only import \
    S62ChildFirstCopyGreedyMerge
from strategies.s63_child_first_copy_only import \
    S63ChildFirstCopyOnly
from strategies.s64_child_first_benefit_ratio_copy_greedy_merge_hnsw_only import \
    S64ChildFirstCopyBenefitRatioGreedyMerge
from strategies.s65_from_s62_max_partition_copy import S65UpdFromS62MaxPartitionCopy
from strategies.s66_from_s64_max_partition_copy import S66UpdFromS64MaxPartitionCopy
from strategies.s67_S61_without_deletion import S67TotalQueryBenefitRatioPaddingExclusiveOnlyS61WithoutDeletion
from strategies.s68_iterative_processing_with_deletion import \
    S68IterativeTotalQueryBenefitRatioPaddingExclusiveOnlyS61WithDeletion
from strategies.s69_modified_S67_exausted_explore_ans import \
    S69ModifiedTotalQueryBenefitRatioPaddingExclusiveOnlyS61WithoutDeletion
from strategies.s70_modified_S67_with_post_processing import \
    S70ModifiedTotalQueryBenefitRatioPaddingExclusiveOnlyS61WithoutDeletionWithPostprocessing
from strategies.s74_with_efsearch_with_changing_const_exausted_exploration import \
    S74WithEfSearchAndScaleInCostFunctionWithChangingConstant
from strategies.s75_with_efsearch_with_scale_with_changing_const_exausted_exploration import \
    S75WithEfSearchAndScaleInCostFunctionWithChangingConstantWithScale
from strategies.s80_greedy_child_first_with_changing_efsearch import \
    S80GreedyChildFirstWithChangingEf
from strategies.s81_greedy_child_first_with_changing_efsearch_with_post_padding import \
    S81GreedyChildFirstWithChangingEfWithPostCopy
from strategies.s82_greedy_child_first_with_changing_efsearch_with_scale import \
    S82GreedyChildFirstWithChangingEfWithScalingEf
from strategies.s83_greedy_child_first_with_changing_efsearch_with_scale_with_post_padding import \
    S83GreedyChildFirstWithChangingEfWithScalingEfWithPostCopy
from strategies.to_delete_s71_with_effsearch_in_cost_function import S71WithEfSearchInCostFunction
from strategies.s72_with_effsearch_in_cost_function_with_scale import S72WithEfSearchAndScaleInCostFunction
from strategies.to_delete_s73_with_effsearch_in_cost_function_with_scale_exausted_explore_ans import \
    S73ModifiedExaustedExplorationWithEfSearchAndImpureScale
from strategies.s9_greedy_best_importance_first import S9GreedyBestImportanceFirst
from strategies.strategy_utils import CONSTANT_IN_COST_FUNCTION, get_const
from strategies.to_delete_bad_performance_s8_with_importance_merge_all_children_sibling_and_parents import \
    S8WithImportanceMergingAllChildrenParentsAndSiblings
from strategies.to_delete_s15_greedy_merging_multiple_parents_and_children import \
    S15GreedyStrategyMergingMultipleParentsAndChildren
from strategies.to_delete_bad_performance_s14_greedy_merging_mulitple_parents_children_and_siblings import \
    S14GreedyStrategyMergingMulitpleParentsChildrenAndRelatives
from strategies.to_delete_s1_parent_first_merge_to_largest_child import S1ParentFirstStrategy
from strategies.s2_child_first_copy_to_parents import S2ChildFirstStrategy
from strategies.to_delete_s3_child_first_hybrid import S3ChildFirstHybridStrategy
from strategies.to_delete_bad_performance_s4_parent_first_optimized1 import S4ParentFirstStrategyS1Opt1
from strategies.to_delete_perform_bad_s5_parent_first_hybrid import S5ParentFirstStrategyS1Hybrid
from strategies.s6_parent_first_hybrid_optimized1 import S6ParentFirstStrategyS1HybridOptimized
from strategies.s7_worst_importance_first_merging_all_children import S7WorstImportanceFirstMergingAllChildren
from strategies.s11_greedy import S11GreedyStrategy
from strategies.to_delete_s12_greedy_check_all_parents_and_children import S12GreedyStrategyCheckParentsAndChildren
from tools.meta_storage_util import MetaUtils
from tools.query_plan_util import create_query_plan
from tools.statistic_tool import StatisticTool
from vector_operators.vector_data_operator import VectorDataOperator
import random
import time

random.seed(0)


def create_vector_storage(data_type: str, dataset_name: str, strategy_type: int, idx_type: str, engine_type: str,
                          dominant_size: int = -1, lattice_strategy=LATTICE_CREATION_ORIGINAL, supplementary_info=-1,
                          desired_sa=1.0, alpha=0.0, gpu_id=0):
    data_operator = VectorDataOperator(dataset_name=dataset_name, idx_type=idx_type,
                                       engine_type=engine_type, gpu_id=gpu_id)
    if strategy_type < 100:
        start = time.time()
        lattice = run_strategy(dataset_name, dominant_size, strategy_type, lattice_strategy=lattice_strategy,
                               supplementary_info=supplementary_info, desired_sa=desired_sa, alpha=alpha)
        print(f"running strategy time: {time.time() - start:.3f}s")
        # print(f"final merging areas: {[f'{k}: {len(merging_areas[k])}' for k in merging_areas.keys()]}")
        dominant_areas, leftovers = ACDataProcessor(data_type=data_type).prepare_knowledge(lattice,
                                                                                           dominant_size=dominant_size)
        print("done with <prepare_knowledge_storage>")
        start = time.time()
        data_operator.store_dominant_area_knowledge(dominant_areas, strategy_type=strategy_type,
                                                    dominant_size=dominant_size, lattice_strategy=lattice_strategy,
                                                    supplementary_info=supplementary_info, desired_sa=desired_sa,
                                                    alpha=alpha)
        print(f"indexing dominant area time: {time.time() - start:.3f}s")
        print("done with <store dominant areas>")
        start = time.time()
        data_operator.store_leftover_area_knowledge(leftovers, strategy_type=strategy_type, dominant_size=dominant_size,
                                                    lattice_strategy=lattice_strategy,
                                                    supplementary_info=supplementary_info,
                                                    desired_sa=desired_sa, alpha=alpha)
        print(f"indexing leftover time: {time.time() - start:.3f}s")
        print("done with <store leftover areas>")
    if strategy_type in [111, 222, 333]:
        lattice = run_baseline_strategies(data_type=data_type, dataset_name=dataset_name, strategy_type=strategy_type)

        print("done with <prepare_knowledge_storage>")
        print(f"area: {lattice.keys()}")
        data_operator.store_dominant_area_knowledge(lattice, strategy_type=strategy_type, dominant_size=-1)


def run_baseline_strategies(data_type: str, dataset_name: str, strategy_type: int):
    id_to_roles_dict = MetaUtils.read_id_to_ac_policies_dict(dataset_name)
    individual_ac_area_data = MetaUtils.read_individual_ac_area_data(dataset_name)
    # print(f"individual_ac_area_data = {individual_ac_area_data}")
    # print(f"keys = {individual_ac_area_data.keys()}")
    processor = BaselineDataProcessor(data_type=data_type)
    return processor.prepare_knowledge_storage_for_baselines(individual_ac_area_data, strategy_type,
                                                             id_to_ac_policies_dict=id_to_roles_dict)


def run_strategy(dataset_name, dominant_size, strategy_type, lattice_strategy=LATTICE_CREATION_ORIGINAL,
                 supplementary_info=-1, desired_sa=1.0, alpha=0.0):
    abs_area = MetaUtils.read_abs_area_data(dataset_name=dataset_name, lattice_creation_strategy=lattice_strategy,
                                            supplementary_info=supplementary_info)
    # print("==============original abs areas===============")
    # StatisticTool().plot_abs_areas(abs_areas=abs_area)
    data_size = len(set().union(*abs_area.values()))
    print(f"very beginning, datasize (without duplicates) = {data_size}, "
          f"{sum([len(x) for x in abs_area.values()])}")
    ex_lattice = copy.deepcopy(abs_area)
    strategy_factory = {0: S0ExclusiveLattice, 1: S1ParentFirstStrategy, 2: S2ChildFirstStrategy,
                        3: S3ChildFirstHybridStrategy, 4: S4ParentFirstStrategyS1Opt1, 5: S5ParentFirstStrategyS1Hybrid,
                        6: S6ParentFirstStrategyS1HybridOptimized, 7: S7WorstImportanceFirstMergingAllChildren,
                        8: S8WithImportanceMergingAllChildrenParentsAndSiblings, 9: S9GreedyBestImportanceFirst,
                        10: S10BestimportanceFirstMergingAllChildren, 11: S11GreedyStrategy,
                        12: S12GreedyStrategyCheckParentsAndChildren,
                        13: S13GreedyStrategyCheckParentsChildrenAndRelatives,
                        14: S14GreedyStrategyMergingMulitpleParentsChildrenAndRelatives,
                        15: S15GreedyStrategyMergingMultipleParentsAndChildren}
    strategy_factory_with_desired_sa = {21: S21GreedyWithUtilityFixedSA,
                                        23: S23GreedyPaddingBenefitRatioMergingOriginal,
                                        24: S24DynamicGreedyPaddingCostMergingOriginal,
                                        25: S25DynamicGreedyPaddingCostMergingOverlappingPostprocessing,
                                        26: S26DynamicGreedyPaddingCostMerging, 27: S27DynamicGreedyPaddingCostMerging,
                                        28: S28BenefitRatioGreedyPaddingCostMerging,
                                        30: S30DynamicILPWithCostForMerging, 31: S31ILPWithBenefitRatioForMerging,
                                        32: S32DynamicGreedyPaddingCostMerging,
                                        33: S33BenefitRatioGreedyPaddingCostMerging,
                                        35: S35AllInILP,
                                        60: S60TotalQueryCostPaddingExclusiveOnlyTotalQueryCostMergingHNSWOnly,
                                        61: S61TotalQueryBenefitRatioPaddingExclusiveOnlyTotalQueryCostMergingHNSWOnly,
                                        63: S63ChildFirstCopyOnly,
                                        62: S62ChildFirstCopyGreedyMerge, 64: S64ChildFirstCopyBenefitRatioGreedyMerge,
                                        65: S65UpdFromS62MaxPartitionCopy, 66: S66UpdFromS64MaxPartitionCopy,
                                        67: S67TotalQueryBenefitRatioPaddingExclusiveOnlyS61WithoutDeletion,
                                        68: S68IterativeTotalQueryBenefitRatioPaddingExclusiveOnlyS61WithDeletion,
                                        69: S69ModifiedTotalQueryBenefitRatioPaddingExclusiveOnlyS61WithoutDeletion,
                                        70: S70ModifiedTotalQueryBenefitRatioPaddingExclusiveOnlyS61WithoutDeletionWithPostprocessing,
                                        71: S71WithEfSearchInCostFunction, 72: S72WithEfSearchAndScaleInCostFunction,
                                        73: S73ModifiedExaustedExplorationWithEfSearchAndImpureScale,
                                        74: S74WithEfSearchAndScaleInCostFunctionWithChangingConstant,
                                        75: S75WithEfSearchAndScaleInCostFunctionWithChangingConstantWithScale,
                                        80: S80GreedyChildFirstWithChangingEf,
                                        81: S81GreedyChildFirstWithChangingEfWithPostCopy,
                                        82: S82GreedyChildFirstWithChangingEfWithScalingEf,
                                        83: S83GreedyChildFirstWithChangingEfWithScalingEfWithPostCopy}
    strategy_factory_with_alpha = {50: S50DynamicGreedyPaddingTotalBenefitMerging,
                                   51: S51GreedyPaddingTotalBenefitMergingNoSiblings,
                                   55: S55GreedyPaddingTotalQueryCostMerging,
                                   56: S56TotalQueryCostPaddingTotalQueryCostMerging,
                                   57: S57TotalQueryCostPaddingTotalQueryCostMergingCompleteVersion,
                                   52: S52GreedyPaddingTotalBenefitMergingNoSiblingsHNSWOnly,
                                   53: S53GreedyPaddingTotalBenefitMergingHNSWOnly,
                                   58: S58TotalQueryCostPaddingTotalQueryCostMergingCompleteVersionHNSWOnly,
                                   59: S59TotalQueryCostPaddingTotalQueryCostMergeWithSiblingsCompleteVersion, }
    run_strategy_start_time = time.time()
    if strategy_type in strategy_factory.keys():
        strategy = strategy_factory[strategy_type](dominant_size=dominant_size)
        lattice, idx_info = strategy.run(abs_area)
        lattice, idx_info = strategy.split_small_areas_into_leftovers(lattice, ex_lattice, idx_info)
        print(f"after splitting small areas, SA = {sum([len(x) for x in lattice.values()])}")
    elif strategy_type in strategy_factory_with_desired_sa.keys():
        strategy = strategy_factory_with_desired_sa[strategy_type](dominant_size=dominant_size, desired_sa=desired_sa)
        lattice, idx_info = strategy.run(abs_area)
        print(f"after running strategy, SA = {sum([len(x) for x in lattice.values()]) / data_size}")
        lattice, idx_info = strategy.post_processing(lattice=lattice, idx_info=idx_info, ex_lattice=ex_lattice)
        print(f"after add_duplicates_in_post_processing, datasize = {sum([len(x) for x in lattice.values()])}, "
              f"SA = {sum([len(x) for x in lattice.values()]) / data_size}")
    elif strategy_type in strategy_factory_with_alpha.keys():
        strategy = strategy_factory_with_alpha[strategy_type](dominant_size=dominant_size,
                                                              desired_sa=desired_sa, alpha=alpha)
        lattice, idx_info = strategy.run(abs_area)
        print(f"after running strategy, datasize = {sum([len(x) for x in lattice.values()]) / data_size}")

        # print("==============after running strategy===============")
        # StatisticTool().plot_abs_areas(abs_areas=merging_areas)
        lattice, idx_info = strategy.post_processing(lattice=lattice, idx_info=idx_info, ex_lattice=ex_lattice)
        print(f"after add_duplicates_in_post_processing, datasize = {sum([len(x) for x in lattice.values()])}, "
              f"size = {sum([len(x) for x in lattice.values()]) / data_size}")

    else:
        raise ValueError(f"does not support strategy {strategy_type}")
    print(f"    time for building lattice: {(time.time() - run_strategy_start_time):.3f}s")
    start_time = time.time()
    query_plan = create_query_plan(idx_info, is_ilp=True)
    end_time = time.time()
    print(f"    time for create_query_plan: {(end_time - start_time):.3f}s")
    # print(f"i=====================final lattice=============")
    # StatisticTool().plot_abs_areas(abs_areas=lattice)
    # print(f"i=====================final lattice=============")
    # print(f"i=====================idx info=============")
    # StatisticTool().print_idx_info(idx_info)
    # print(f"i=====================idx info=============")
    # print(f"i=====================query plan=============")
    # StatisticTool().print_query_plan(query_plan)
    # print(f"i=====================query plan=============")
    compute_estimated_query_cost(idx_info, lattice, query_plan)
    ########  remove_redundant_nodes
    useful_nodes = []
    for ac in query_plan:
        for node in query_plan[ac]:
            if node not in useful_nodes:
                useful_nodes.append(node)
    lattice_nodes = list(lattice.keys())
    for node in lattice_nodes:
        if node not in useful_nodes:
            del lattice[node]
            del idx_info[node]
    print(f"after removing redundant nodes, datasize = {sum([len(x) for x in lattice.values()]) / data_size}")

    area_size_dict = dict()
    for node in idx_info.keys():  # (area_name, [(key, size)])
        if node not in area_size_dict:
            area_size_dict[node] = len(abs_area[node])

    MetaUtils.save_idx_area_size_info(dataset_name, strategy_type, dominant_size, idx_info,
                                      lattice_strategy=lattice_strategy, supplementary_info=supplementary_info,
                                      desired_sa=desired_sa, alpha=alpha)
    MetaUtils.save_area_size_dict(dataset_name, strategy_type, dominant_size, area_size_dict,
                                  lattice_strategy=lattice_strategy, supplementary_info=supplementary_info,
                                  desired_sa=desired_sa, alpha=alpha)
    MetaUtils.save_policy_to_searching_areas_meta(dataset_name, strategy_type, dominant_size,
                                                  query_plan,
                                                  lattice_creation_strategy=lattice_strategy,
                                                  supplementary_info=supplementary_info, desired_sa=desired_sa,
                                                  alpha=alpha)
    # print("==============final areas===============")
    # StatisticTool().plot_abs_areas(abs_areas=merging_areas)
    return lattice


def compute_estimated_query_cost(idx_info, lattice, query_plan):
    total_cost_with_const_with_impure = 0
    total_cost_with_constants = 0

    total_cost_with_changing_constant = 0
    total_cost = 0
    single_role_num = 0
    for ac in query_plan:
        if len(ac) == 1:
            single_role_num += 1
            query_cost_with_constant_with_impure = 0
            query_cost_with_changing_constant_with_impure = 0
            query_cost_with_constant = 0
            query_cost = 0
            # print("============================================================================")
            s = ""
            pure_size = 0
            whole_size = 0
            for node in query_plan[ac]:
                # print(query_plan[ac])
                for (sub_ac, size) in idx_info[node]:
                    if ac[0] in sub_ac:  # to check if is tuple
                        pure_size += size
                    whole_size += size
                query_cost = query_cost + math.log2(len(lattice[node]) + 1)
                query_cost_with_constant_with_impure += (math.log2(len(lattice[node]) + 1)
                                                         + CONSTANT_IN_COST_FUNCTION * (whole_size / pure_size))
                query_cost_with_changing_constant_with_impure += (math.log2(len(lattice[node]) + 1)
                                                                  + get_const(len(lattice[node]),
                                                                              change_with_node_size=True,
                                                                              inflation_with_impure=True,
                                                                              inflation_factor=(whole_size / pure_size)))
                query_cost_with_constant += (math.log2(len(lattice[node]) + 1) + CONSTANT_IN_COST_FUNCTION)
                s = f"{s}|{node}={str(query_cost)}"
                # print(f"{ac}: node = {node} - {idx_info[node]}")
                # print(f"            + {math.log2(len(lattice[node]) + 1)}")
            # print(f"    ac = {ac}; cost: {query_cost}")
            # print("============================================================================")
            total_cost_with_const_with_impure += query_cost_with_constant_with_impure
            total_cost_with_changing_constant += query_cost_with_changing_constant_with_impure
            total_cost_with_constants += query_cost_with_constant
            total_cost += query_cost
            print(f"    {ac}: {query_cost}, s = {s}")
    print(f"Estimated avg query cost estimated: {total_cost / single_role_num}")
    print(f"Estimated avg query cost estimated with constants with impure: "
          f"{total_cost_with_const_with_impure / single_role_num}")
    print(f"Estimated avg query cost estimated with changing constants with impure: "
          f"{total_cost_with_changing_constant / single_role_num}")
    print(f"Estimated avg query cost estimated with constants: {total_cost_with_constants / single_role_num}")


def find_common_area_for_auxiliary(lists, size_dict):  # [potential_area_list_1, potential_area_list_2, ...]
    result = []
    i = 0
    while i < len(lists):
        if len(lists[i]) == 1:
            result.append(lists[i][0])
            del lists[i]
        elif len(lists[i]) == 0:
            del lists[i]
        else:
            i += 1
    while i < len(lists):
        deleted = False
        for item in lists[i]:
            if item in result:
                del lists[i]
                deleted = True
            if deleted:
                break
        if not deleted:
            i += 1
    while lists:  # Continue until the list of lists is empty
        # Flatten the list of lists to count frequencies
        flattened = [item for sublist in lists for item in sublist]
        if not flattened:  # If no items left, break
            break
        # most_common = Counter(flattened).most_common(1)[0][0]  # Find the most frequent item
        # result.append(most_common)
        frequency = Counter(flattened)  # Count frequencies of each item
        max_freq = max(frequency.values())  # Find the maximum frequency
        candidates = [item for item, freq in frequency.items() if freq == max_freq]

        # If there are multiple candidates, choose the one with the smallest size from size_dict
        if len(candidates) > 1:
            most_common = min(candidates, key=lambda x: size_dict.get(x, float('inf')))
        else:
            most_common = candidates[0]
        result.append(most_common)
        lists = [sublist for sublist in lists if most_common not in sublist]
    return result
