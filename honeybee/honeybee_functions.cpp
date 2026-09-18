// =============================================================================
// REFERENCE ONLY — NOT WIRED INTO THIS REPO
// Included so reviewers can inspect the HoneyBee comparison baseline.
// This code has not yet been plugged into the repository's imports, build,
// or benchmark entry points, so it is not runnable here.
// =============================================================================

#include "honeybee_internal.h"

#include <numeric>

using namespace honeybee;

// ============================================================================
// compute_sel_whole_cpp
//
// Standalone Python-facing selectivity function. Sorts keys during conversion
// to handle both tuple and frozenset Python keys uniformly.
// ============================================================================

double compute_sel_whole_cpp(
    py::dict comb_trackers_py,
    py::dict loads_py,
    py::dict role_to_documents_py,
    py::object comb_to_update_py,
    py::object role_weights_py,
    py::object partition_assignment_py)
{
    // --- Phase 1: convert Python structures to C++ native types ---

    RoleDocMap role_docs_map;
    for (auto item : role_to_documents_py)
        role_docs_map[item.first.cast<int>()] = to_docvec(item.second);

    LoadMap loads;
    for (auto item : loads_py)
        loads[item.first.cast<int>()] = item.second.cast<int>();

    bool has_pa = !partition_assignment_py.is_none();
    PartMap partition_docs_map;
    if (has_pa) {
        py::dict pa = partition_assignment_py.cast<py::dict>();
        for (auto item : pa)
            partition_docs_map[item.first.cast<int>()] = to_docvec(item.second);
    }

    // Keys may be tuples OR frozensets — sort to normalize
    std::unordered_map<CombKey, std::vector<int>, VecHash> comb_tracked_pids;
    for (auto item : comb_trackers_py) {
        CombKey key;
        for (auto r : item.first) key.push_back(r.cast<int>());
        std::sort(key.begin(), key.end());

        py::dict partition_roles = item.second.cast<py::dict>();
        std::vector<int> pids;
        for (auto pr : partition_roles) pids.push_back(pr.first.cast<int>());
        comb_tracked_pids[key] = std::move(pids);
    }

    bool has_weights = !role_weights_py.is_none() &&
                       py::len(role_weights_py) > 0;
    WeightMap role_weights;
    if (has_weights) {
        py::dict rw = role_weights_py.cast<py::dict>();
        for (auto item : rw) {
            CombKey key;
            for (auto r : item.first) key.push_back(r.cast<int>());
            std::sort(key.begin(), key.end());
            role_weights[key] = item.second.cast<double>();
        }
    }

    std::vector<CombKey> combs;
    for (auto item : comb_to_update_py) {
        CombKey key;
        for (auto r : item) key.push_back(r.cast<int>());
        std::sort(key.begin(), key.end());
        combs.push_back(std::move(key));
    }
    std::sort(combs.begin(), combs.end());

    // --- Phase 2: pure C++ computation ---

    double total_weight = 0.0;
    std::vector<double> ws_terms;

    for (const auto& comb : combs) {
        DocVec role_docs;
        for (int role : comb) {
            auto rd_it = role_docs_map.find(role);
            if (rd_it != role_docs_map.end())
                sv_union_inplace(role_docs, rd_it->second);
        }

        std::vector<double> part_sels;
        auto ct_it = comb_tracked_pids.find(comb);
        if (ct_it != comb_tracked_pids.end()) {
            auto tracked_pids = ct_it->second;
            std::sort(tracked_pids.begin(), tracked_pids.end());
            for (int pid : tracked_pids) {
                auto ld_it = loads.find(pid);
                int partition_doc_count = (ld_it != loads.end()) ? ld_it->second : 0;
                if (partition_doc_count > 0 && has_pa) {
                    auto pa_it = partition_docs_map.find(pid);
                    if (pa_it != partition_docs_map.end()) {
                        size_t isz = sv_intersection_size(role_docs, pa_it->second);
                        part_sels.push_back(
                            static_cast<double>(isz) / partition_doc_count);
                    }
                }
            }
        }
        std::sort(part_sels.begin(), part_sels.end());
        double sel_sum = 0.0;
        for (double s : part_sels) sel_sum += s;
        int sel_count = (int)part_sels.size();
        double avg_sel = (sel_count > 0) ? sel_sum / sel_count : 0.0;

        double weight = get_weight(comb, has_weights, role_weights);

        ws_terms.push_back(avg_sel * weight);
        total_weight += weight;
    }

    std::sort(ws_terms.begin(), ws_terms.end());
    double total_weighted_sel = 0.0;
    for (double t : ws_terms) total_weighted_sel += t;

    return (total_weight > 0.0) ? total_weighted_sel / total_weight : 0.0;
}


// ============================================================================
// evaluate_splits_cpp
//
// Evaluates all candidate splits and returns priority queue entries.
// Converts Python objects once, then delegates to evaluate_splits_internal.
// ============================================================================

py::list evaluate_splits_cpp(
    py::object max_partition_combinations_py,
    bool       combination_mode_local,
    py::dict   partition_assignment_py,
    py::dict   partition_loads_py,
    py::dict   comb_role_trackers_py,
    py::dict   combination_roles_to_documents_py,
    py::dict   role_to_documents_index_py,
    py::object involved_combinations_py,
    py::object involved_roles_py,
    py::dict   comb_role_weights_py,
    py::dict   single_role_weights_py,
    int        max_partition_id,
    int        target_partition_id,
    int        documents_number,
    int        vector_dimension,
    int        M_param,
    double     topk,
    double     k_param,
    double     beta,
    double     a_param,
    double     b_param,
    double     qt_comb_before,
    double     qt_role_before,
    py::object recall_py,
    bool       use_raw_sa)
{
    // ---- Python -> C++ conversion ----

    std::vector<CombKey> max_combs;
    for (auto item : max_partition_combinations_py)
        max_combs.push_back(to_combkey(item));
    std::sort(max_combs.begin(), max_combs.end());

    PartMap pa;
    for (auto item : partition_assignment_py)
        pa[item.first.cast<int>()] = to_docvec(item.second);

    LoadMap loads;
    for (auto item : partition_loads_py)
        loads[item.first.cast<int>()] = item.second.cast<int>();

    TrackerMap trackers;
    for (auto item : comb_role_trackers_py) {
        CombKey key = to_combkey(item.first);
        std::unordered_map<int, RoleSet> inner;
        py::dict inner_py = item.second.cast<py::dict>();
        for (auto ii : inner_py) {
            RoleSet roles;
            for (auto r : ii.second) roles.insert(r.cast<int>());
            inner[ii.first.cast<int>()] = std::move(roles);
        }
        trackers[key] = std::move(inner);
    }

    CombDocMap comb_docs;
    for (auto item : combination_roles_to_documents_py)
        comb_docs[to_combkey(item.first)] = to_docvec(item.second);

    RoleDocMap rdm;
    for (auto item : role_to_documents_index_py)
        rdm[item.first.cast<int>()] = to_docvec(item.second);

    std::vector<CombKey> inv_combs;
    for (auto item : involved_combinations_py)
        inv_combs.push_back(to_combkey(item));
    std::sort(inv_combs.begin(), inv_combs.end());

    std::vector<CombKey> inv_roles;
    for (auto item : involved_roles_py)
        inv_roles.push_back(to_combkey(item));
    std::sort(inv_roles.begin(), inv_roles.end());

    WeightMap comb_weights, single_weights;
    bool has_cw = py::len(comb_role_weights_py) > 0;
    bool has_sw = py::len(single_role_weights_py) > 0;
    for (auto item : comb_role_weights_py)
        comb_weights[to_combkey(item.first)] = item.second.cast<double>();
    for (auto item : single_role_weights_py)
        single_weights[to_combkey(item.first)] = item.second.cast<double>();

    double recall = recall_py.is_none()
        ? std::numeric_limits<double>::quiet_NaN()
        : recall_py.cast<double>();

    // ---- evaluate using shared internal function ----

    auto results = evaluate_splits_internal(
        max_combs, combination_mode_local,
        pa, loads, trackers, comb_docs, rdm,
        inv_combs, inv_roles,
        has_cw, comb_weights,
        has_sw, single_weights,
        max_partition_id, target_partition_id,
        documents_number, vector_dimension, M_param,
        topk, k_param, beta, a_param, b_param,
        qt_comb_before, qt_role_before, recall,
        use_raw_sa);

    // ---- convert results back to Python ----

    py::list py_results;
    for (const auto& r : results) {
        py_results.append(py::make_tuple(
            r.combined_delta, r.role_delta, r.comb_delta,
            combkey_to_py(r.comb), r.target_pid));
    }
    return py_results;
}


// ============================================================================
// split_comb_roles_logical_cpp
//
// Full HoneyBee partitioning algorithm. Converts Python inputs once, runs
// the entire outer+inner splitting loop in C++, converts results back.
// ============================================================================

namespace {

inline std::string combkey_str(const CombKey& k) {
    std::string s = "(";
    for (size_t i = 0; i < k.size(); i++) {
        if (i > 0) s += ", ";
        s += std::to_string(k[i]);
    }
    if (k.size() == 1) s += ",";
    s += ")";
    return s;
}

} // anonymous namespace

py::tuple split_comb_roles_logical_cpp(
    py::dict   role_to_documents_index_py,
    double     alpha,
    double     topk,
    double     k_param,
    double     beta,
    double     a_param,
    double     b_param,
    py::dict   combination_roles_to_documents_py,
    py::dict   comb_role_weights_py,
    py::dict   single_role_weights_py,
    int        vector_dimension,
    bool       combination_mode,
    py::object recall_py,
    int        M_param,
    bool       use_raw_sa)
{
    // ======== Phase 1: Python -> C++ conversion (done once) ========

    RoleDocMap rdm;
    for (auto item : role_to_documents_index_py)
        rdm[item.first.cast<int>()] = to_docvec(item.second);

    CombDocMap comb_docs_map;
    for (auto item : combination_roles_to_documents_py)
        comb_docs_map[to_combkey(item.first)] = to_docvec(item.second);

    WeightMap comb_weights, single_weights;
    bool has_cw = py::len(comb_role_weights_py) > 0;
    bool has_sw = py::len(single_role_weights_py) > 0;
    for (auto item : comb_role_weights_py)
        comb_weights[to_combkey(item.first)] = item.second.cast<double>();
    for (auto item : single_role_weights_py)
        single_weights[to_combkey(item.first)] = item.second.cast<double>();

    double recall = recall_py.is_none()
        ? std::numeric_limits<double>::quiet_NaN()
        : recall_py.cast<double>();

    // ======== Phase 2: Initialize algorithm state ========

    DocVec all_docs;
    for (const auto& [_, docs] : rdm)
        sv_union_inplace(all_docs, docs);

    PartMap pa;
    pa[0] = all_docs;
    LoadMap loads;
    loads[0] = (int)all_docs.size();
    int n_docs = (int)all_docs.size();

    TrackerMap trackers;
    for (const auto& [comb, _] : comb_docs_map) {
        RoleSet rs(comb.begin(), comb.end());
        trackers[comb][0] = rs;
    }

    TrackerMap role_trackers;
    bool combination_mode_local = combination_mode;

    // ======== Phase 3: Main splitting loop ========

    while (compute_sa(pa, n_docs, vector_dimension, M_param, use_raw_sa) <= alpha) {

        std::vector<int> sorted_pids;
        for (const auto& [pid, _] : pa)
            sorted_pids.push_back(pid);
        // Match Python: sort by descending size, then ascending pid (stable tie-break)
        std::sort(sorted_pids.begin(), sorted_pids.end(),
                  [&pa](int x, int y) {
                      size_t sx = pa.at(x).size(), sy = pa.at(y).size();
                      if (sx != sy) return sx > sy;
                      return x < y;
                  });

        int max_pid = -1;
        std::vector<CombKey> max_combs;

        for (int pid : sorted_pids) {
            max_pid = pid;
            max_combs.clear();
            for (const auto& [comb, pm] : trackers) {
                auto it = pm.find(pid);
                if (it != pm.end()) {
                    RoleSet comb_set(comb.begin(), comb.end());
                    if (it->second == comb_set)
                        max_combs.push_back(comb);
                }
            }
            if (max_combs.size() > 1)
                break;
        }

        // Deterministic order for tie-breaking when choosing best split (match Python heap)
        std::sort(max_combs.begin(), max_combs.end());

        if (max_pid < 0 || max_combs.size() <= 1) {
            py::print("Partition limit reached. No further split possible.");
            break;
        }

        double qt_comb_before = 0;
        double qt_role_before = 0;

        int max_pa_key = 0;
        for (const auto& [pid, _] : pa)
            if (pid > max_pa_key) max_pa_key = pid;
        int target_pid_base = max_pa_key + 1;

        std::vector<CombKey> inv_combs;
        for (const auto& [comb, pm] : trackers)
            if (pm.count(max_pid))
                inv_combs.push_back(comb);
        std::sort(inv_combs.begin(), inv_combs.end());

        int split_flag_count = 0;

        for (const auto& [comb, pm] : trackers) {
            if (comb.size() == 1) {
                CombKey rk = {comb[0]};
                for (const auto& [pid, roles] : pm)
                    role_trackers[rk][pid] = roles;
            }
        }

        std::vector<CombKey> inv_roles;
        for (const auto& [rk, pm] : role_trackers)
            if (pm.count(max_pid))
                inv_roles.push_back(rk);
        std::sort(inv_roles.begin(), inv_roles.end());

        // ---- Inner splitting loop ----

        while (compute_sa(pa, n_docs, vector_dimension, M_param, use_raw_sa) <= alpha) {

            sorted_pids.clear();
            for (const auto& [pid, _] : pa)
                sorted_pids.push_back(pid);
            // Match Python: sort by descending size, then ascending pid
            std::sort(sorted_pids.begin(), sorted_pids.end(),
                      [&pa](int x, int y) {
                          size_t sx = pa.at(x).size(), sy = pa.at(y).size();
                          if (sx != sy) return sx > sy;
                          return x < y;
                      });

            int cur_max_pid = -1;
            for (int pid : sorted_pids) {
                cur_max_pid = pid;
                int count = 0;
                for (const auto& [comb, pm] : trackers) {
                    auto it = pm.find(pid);
                    if (it != pm.end()) {
                        RoleSet comb_set(comb.begin(), comb.end());
                        if (it->second == comb_set) count++;
                    }
                }
                if (count > 1) break;
            }

            std::vector<CombKey> inner_max_combs;

            if (cur_max_pid != max_pid) {
                size_t cur_sz = pa.count(cur_max_pid)
                    ? pa.at(cur_max_pid).size() : 0;
                size_t max_sz = pa.count(max_pid)
                    ? pa.at(max_pid).size() : 0;
                if (cur_sz != max_sz)
                    break;
            }

            // Match Python: candidate set comes from current_max_partition_id
            // (cur_max_pid), not max_pid. Python's inner loop computes
            // max_partition_combinations for current_max_partition_id.
            inner_max_combs.clear();
            for (const auto& [comb, pm] : trackers) {
                auto it = pm.find(cur_max_pid);
                if (it != pm.end()) {
                    RoleSet comb_set(comb.begin(), comb.end());
                    if (it->second == comb_set)
                        inner_max_combs.push_back(comb);
                }
            }

            std::sort(inner_max_combs.begin(), inner_max_combs.end());

            if (qt_comb_before == 0) {
                auto inv_comb_docs = precompute_comb_docs(inv_combs, rdm);

                double sw_comb = sel_whole_internal(
                    trackers, loads, inv_comb_docs,
                    inv_combs, has_cw, comb_weights, pa);
                qt_comb_before = query_time_internal(
                    trackers, loads, sw_comb,
                    topk, k_param, beta, a_param, b_param,
                    inv_combs, has_cw, comb_weights, recall);

                auto inv_role_docs = precompute_comb_docs(inv_roles, rdm);

                double sw_role = sel_whole_internal(
                    role_trackers, loads, inv_role_docs,
                    inv_roles, has_sw, single_weights, pa);
                // Pass has_w=false to match Python's compute_query_time
                // behavior where frozenset/tuple key mismatch causes
                // the weight lookup to fall back to 1.0 for single roles.
                qt_role_before = query_time_internal(
                    role_trackers, loads, sw_role,
                    topk, k_param, beta, a_param, b_param,
                    inv_roles, false, single_weights, recall);
            }

            int target_pid = target_pid_base;

            auto results = evaluate_splits_internal(
                inner_max_combs, combination_mode_local,
                pa, loads, trackers, comb_docs_map, rdm,
                inv_combs, inv_roles,
                has_cw, comb_weights,
                has_sw, single_weights,
                max_pid, target_pid,
                n_docs, vector_dimension, M_param,
                topk, k_param, beta, a_param, b_param,
                qt_comb_before, qt_role_before, recall,
                use_raw_sa);

            if (results.empty() && split_flag_count == 0) {
                combination_mode_local = true;
                py::print("Switching to combination mode");
                continue;
            } else if (results.empty()) {
                break;
            }

            auto best_it = std::min_element(results.begin(), results.end(),
                [](const SplitResult& a, const SplitResult& b) {
                    auto near_eq = [](double x, double y) {
                        double scale = std::max({1.0, std::abs(x), std::abs(y)});
                        return std::abs(x - y) <= 1e-9 * scale;
                    };
                    if (!near_eq(a.combined_delta, b.combined_delta))
                        return a.combined_delta < b.combined_delta;
                    if (!near_eq(a.role_delta, b.role_delta))
                        return a.role_delta < b.role_delta;
                    if (!near_eq(a.comb_delta, b.comb_delta))
                        return a.comb_delta < b.comb_delta;
                    if (a.comb != b.comb)
                        return a.comb < b.comb;
                    return a.target_pid < b.target_pid;
                });
            SplitResult best = *best_it;

            char buf[256];
            snprintf(buf, sizeof(buf),
                     "Split: role_delta=%.6f, comb_delta=%.6f, comb=%s, "
                     "target_pid=%d",
                     best.role_delta, best.comb_delta,
                     combkey_str(best.comb).c_str(), best.target_pid);
            py::print(buf);

            target_pid = best.target_pid;

            if (!pa.count(target_pid)) {
                pa[target_pid] = DocVec{};
                loads[target_pid] = 0;
            }

            auto cdi = comb_docs_map.find(best.comb);
            if (cdi != comb_docs_map.end())
                sv_union_inplace(pa[target_pid], cdi->second);

            if (combination_mode_local)
                stage2_update(best.comb, target_pid, trackers, pa, rdm,
                              topk, k_param, beta, a_param, b_param);
            else
                stage1_update(best.comb, target_pid, trackers, max_pid);

            std::set<int> remaining_roles;
            for (const auto& [_, pm] : trackers) {
                auto it = pm.find(max_pid);
                if (it != pm.end())
                    remaining_roles.insert(it->second.begin(),
                                           it->second.end());
            }
            DocVec all_remaining;
            for (int role : remaining_roles) {
                auto it = rdm.find(role);
                if (it != rdm.end())
                    sv_union_inplace(all_remaining, it->second);
            }
            pa[max_pid] = sv_intersection(pa[max_pid], all_remaining);
            loads[max_pid]    = (int)pa[max_pid].size();
            loads[target_pid] = (int)pa[target_pid].size();

            qt_comb_before += best.comb_delta * qt_comb_before;
            qt_role_before += best.role_delta * qt_role_before;
            split_flag_count++;
        }
    }

    // ======== Phase 4: Convert results back to Python ========

    py::dict pa_py;
    for (const auto& [pid, docs] : pa) {
        py::set doc_set;
        for (int d : docs) doc_set.add(py::int_(d));
        pa_py[py::int_(pid)] = doc_set;
    }

    py::dict trackers_py;
    for (const auto& [comb, pm] : trackers) {
        py::dict inner;
        for (const auto& [pid, roles] : pm) {
            py::set role_set;
            for (int r : roles) role_set.add(py::int_(r));
            inner[py::int_(pid)] = role_set;
        }
        trackers_py[combkey_to_py(comb)] = inner;
    }

    return py::make_tuple(pa_py, trackers_py);
}
