#ifndef HONEYBEE_INTERNAL_H
#define HONEYBEE_INTERNAL_H

// =============================================================================
// REFERENCE ONLY — NOT WIRED INTO THIS REPO
// Included so reviewers can inspect the HoneyBee comparison baseline.
// This code has not yet been plugged into the repository's imports, build,
// or benchmark entry points, so it is not runnable here.
// =============================================================================


#include "cpp_functions.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

namespace honeybee {

using CombKey = std::vector<int>;
using DocVec  = std::vector<int>;
using RoleSet = std::set<int>;

using TrackerMap = std::unordered_map<
    CombKey, std::unordered_map<int, RoleSet>, VecHash>;
using PartMap    = std::unordered_map<int, DocVec>;
using LoadMap    = std::unordered_map<int, int>;
using RoleDocMap = std::unordered_map<int, DocVec>;
using WeightMap  = std::unordered_map<CombKey, double, VecHash>;
using CombDocMap = std::unordered_map<CombKey, DocVec, VecHash>;

// ---- sorted-vector set operations ----

inline void sv_union_inplace(DocVec& dst, const DocVec& src) {
    if (dst.empty()) { dst = src; return; }
    if (src.empty()) return;
    DocVec out;
    out.reserve(dst.size() + src.size());
    std::set_union(dst.begin(), dst.end(),
                   src.begin(), src.end(),
                   std::back_inserter(out));
    dst = std::move(out);
}

inline DocVec sv_intersection(const DocVec& a, const DocVec& b) {
    DocVec out;
    out.reserve(std::min(a.size(), b.size()));
    std::set_intersection(a.begin(), a.end(),
                          b.begin(), b.end(),
                          std::back_inserter(out));
    return out;
}

inline size_t sv_intersection_size(const DocVec& a, const DocVec& b) {
    size_t c = 0, i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if      (a[i] < b[j]) ++i;
        else if (a[i] > b[j]) ++j;
        else { ++c; ++i; ++j; }
    }
    return c;
}

inline bool sv_is_subset(const DocVec& small, const DocVec& large) {
    size_t i = 0, j = 0;
    while (i < small.size() && j < large.size()) {
        if      (small[i] == large[j]) { ++i; ++j; }
        else if (small[i] >  large[j]) { ++j; }
        else return false;
    }
    return i == small.size();
}

// ---- conversion helpers ----

inline CombKey to_combkey(const py::handle& h) {
    CombKey k;
    for (auto r : h) k.push_back(r.cast<int>());
    return k;
}

inline DocVec to_docvec(const py::handle& h) {
    DocVec v;
    for (auto d : h) v.push_back(d.cast<int>());
    std::sort(v.begin(), v.end());
    return v;
}

inline py::tuple combkey_to_py(const CombKey& k) {
    py::tuple t(k.size());
    for (size_t i = 0; i < k.size(); i++) t[i] = py::int_(k[i]);
    return t;
}

// ---- internal computation helpers ----

inline double logical_storage(const PartMap& pa,
                              int n_docs, int vec_dim, int M) {
    double shared = (double)n_docs * vec_dim * 4;
    int bpn = M * 3 * 4;
    double graph = 0;
    for (const auto& [_, docs] : pa)
        graph += (double)docs.size() * bpn;
    double baseline = shared + (double)n_docs * bpn;
    return (baseline == 0) ? 1.0 : (shared + graph) / baseline;
}

inline double raw_duplication(const PartMap& pa, int n_docs) {
    double total = 0;
    for (const auto& [_, docs] : pa)
        total += docs.size();
    return (n_docs > 0) ? total / n_docs : 1.0;
}

inline double compute_sa(const PartMap& pa, int n_docs, int vec_dim, int M,
                          bool use_raw_sa) {
    return use_raw_sa ? raw_duplication(pa, n_docs)
                      : logical_storage(pa, n_docs, vec_dim, M);
}

inline double get_weight(const CombKey& comb, bool has_w, const WeightMap& w) {
    if (!has_w) return 1.0;
    auto it = w.find(comb);
    if (it != w.end() && it->second != 0.0) return it->second;
    if (!comb.empty()) {
        CombKey sk = {comb[0]};
        auto si = w.find(sk);
        return (si != w.end()) ? si->second : 1.0;
    }
    return 0.0;
}

inline double sel_whole_internal(
    const TrackerMap& trackers,
    const LoadMap& loads,
    const std::unordered_map<CombKey, DocVec, VecHash>& precomp_docs,
    const std::vector<CombKey>& combs,
    bool has_w, const WeightMap& weights,
    const PartMap& pa)
{
    double tw = 0;
    std::vector<double> ws_terms;
    static const DocVec empty_dv;
    for (const auto& c : combs) {
        auto ti = trackers.find(c);
        std::vector<double> part_sels;
        if (ti != trackers.end()) {
            auto rdi = precomp_docs.find(c);
            const DocVec& rd = (rdi != precomp_docs.end()) ? rdi->second : empty_dv;
            for (const auto& [pid, _] : ti->second) {
                auto li = loads.find(pid);
                int ld = (li != loads.end()) ? li->second : 0;
                if (ld > 0) {
                    auto pi = pa.find(pid);
                    if (pi != pa.end())
                        part_sels.push_back(
                            (double)sv_intersection_size(rd, pi->second) / ld);
                }
            }
        }
        std::sort(part_sels.begin(), part_sels.end());
        double ss = 0;
        for (double s : part_sels) ss += s;
        int sc = (int)part_sels.size();

        double w = get_weight(c, has_w, weights);
        ws_terms.push_back(((sc > 0) ? ss / sc : 0.0) * w);
        tw += w;
    }
    std::sort(ws_terms.begin(), ws_terms.end());
    double ws = 0;
    for (double t : ws_terms) ws += t;
    return (tw > 0) ? ws / tw : 0.0;
}

inline double query_time_internal(
    const TrackerMap& trackers,
    const LoadMap& loads,
    double sw, double topk, double k, double beta,
    double a, double b,
    const std::vector<CombKey>& combs,
    bool has_w, const WeightMap& weights,
    double recall)
{
    double dv;
    if (std::isnan(recall)) {
        int x = 3;
        while ((1.0 + x / 10.0) - k >= 1.0) x--;
        dv = 1.0 + x / 10.0;
    } else {
        dv = recall + 0.5;
    }
    double safe_sel  = std::max(sw, 1e-6);
    double delta     = std::max(dv - k, 1e-6);
    double inner     = 1.0 / delta - 1.0;
    if (inner <= 0) inner = 1e-6;
    double sb = (std::abs(beta) > 1e-6) ? beta : 1e-6;
    double ef = std::log(inner) / (-4.0 * sb * safe_sel) * topk
              + k * topk / safe_sel;

    std::vector<double> terms;
    for (const auto& c : combs) {
        double w = get_weight(c, has_w, weights);
        auto ti = trackers.find(c);
        if (ti == trackers.end()) continue;
        for (const auto& [pid, _] : ti->second) {
            auto li = loads.find(pid);
            if (li != loads.end() && li->second > 0)
                terms.push_back(w * std::log((double)li->second) * (a * ef + b));
        }
    }
    std::sort(terms.begin(), terms.end());
    double tqt = 0;
    for (double t : terms) tqt += t;
    return tqt;
}

// ---- tracker update stage 1 (non-combination mode) ----

inline void stage1_update(const CombKey& comb, int target_pid,
                          TrackerMap& trackers, int max_pid) {
    std::set<int> comb_set(comb.begin(), comb.end());
    std::vector<CombKey> affected;
    for (const auto& [ac, _] : trackers)
        for (int r : ac)
            if (comb_set.count(r)) { affected.push_back(ac); break; }

    for (const auto& ac : affected) {
        auto& pm = trackers[ac];
        std::unordered_map<int, RoleSet> nm;
        RoleSet moved;
        for (auto& [pid, roles] : pm) {
            if (pid != max_pid) { nm[pid] = roles; continue; }
            RoleSet to_move;
            for (int r : roles)
                if (comb_set.count(r)) to_move.insert(r);
            if (!to_move.empty()) {
                moved.insert(to_move.begin(), to_move.end());
                RoleSet rem;
                std::set_difference(roles.begin(), roles.end(),
                                    to_move.begin(), to_move.end(),
                                    std::inserter(rem, rem.end()));
                if (!rem.empty()) nm[pid] = rem;
            } else {
                nm[pid] = roles;
            }
        }
        if (!moved.empty()) nm[target_pid] = moved;
        pm = std::move(nm);
    }
}

// ---- tracker update stage 2 (combination mode) ----

inline void stage2_update(const CombKey& comb, int target_pid,
                          TrackerMap& trackers, const PartMap& pa,
                          const RoleDocMap& rdm,
                          double topk, double k, double beta,
                          double a, double b) {
    int x = 3;
    while ((1.0 + x / 10.0) - k >= 1.0) x--;
    double dv = 1.0 + x / 10.0;

    std::set<int> comb_set(comb.begin(), comb.end());
    std::vector<CombKey> affected;
    for (const auto& [ac, _] : trackers)
        for (int r : ac)
            if (comb_set.count(r)) { affected.push_back(ac); break; }
    {
        bool found = false;
        for (const auto& ac : affected)
            if (ac == comb) { found = true; break; }
        if (!found && trackers.count(comb)) affected.push_back(comb);
    }

    for (const auto& ac : affected) {
        DocVec ac_docs;
        for (int r : ac) {
            auto it = rdm.find(r);
            if (it != rdm.end()) sv_union_inplace(ac_docs, it->second);
        }
        auto& pm = trackers[ac];
        std::set<int> orig_pids;
        for (const auto& [pid, _] : pm) orig_pids.insert(pid);
        if (orig_pids.size() == 1 && orig_pids.count(target_pid)) continue;

        std::vector<int> cands(orig_pids.begin(), orig_pids.end());
        if (!orig_pids.count(target_pid)) cands.push_back(target_pid);
        std::sort(cands.begin(), cands.end());  // match Python: deterministic order for tie-break

        int n = (int)cands.size();
        std::vector<int> best_sub;
        double best_qt = std::numeric_limits<double>::infinity();

        // Iterate subsets in Python order: for r in range(1, n+1): combinations(cands, r)
        for (int r = 1; r <= n; r++) {
            std::vector<int> inds(r);
            for (int i = 0; i < r; i++) inds[i] = i;
            while (true) {
                std::vector<int> sub;
                for (int i : inds) sub.push_back(cands[i]);

                DocVec covered;
                for (int pid : sub) {
                    auto pi = pa.find(pid);
                    if (pi != pa.end()) sv_union_inplace(covered, pi->second);
                }
                if (!sv_is_subset(ac_docs, covered)) {
                    // next combination
                    int j = r - 1;
                    while (j >= 0 && inds[j] == n - (r - 1 - j) - 1) j--;
                    if (j < 0) break;
                    inds[j]++;
                    for (int k = j + 1; k < r; k++) inds[k] = inds[k - 1] + 1;
                    continue;
                }

                double rp = 1.0, ts = 0.0;
                for (int pid : sub) {
                    auto pi = pa.find(pid);
                    int pd = (pi != pa.end()) ? (int)pi->second.size() : 0;
                    if (pd > 0 && pi != pa.end())
                        ts += (double)sv_intersection_size(ac_docs, pi->second) / pd;
                    rp *= std::max(pd, 1);
                }
                double as = sub.size() > 0 ? ts / (double)sub.size() : 0.0;

                double ss = std::max(as, 1e-6);
                double sd = std::max(dv - k, 1e-6);
                double iv = 1.0 / sd - 1.0;
                if (iv <= 0) iv = 1e-6;
                double sbv = (std::abs(beta) > 1e-6) ? beta : 1e-6;
                double ef  = std::log(iv) / (-4.0 * sbv * ss) * topk
                           + k * topk / ss;
                double qt  = std::log(std::max(rp, 1.0)) * (a * ef + b);

                if (qt < best_qt) { best_qt = qt; best_sub = sub; }

                // next combination (lexicographic)
                int j = r - 1;
                while (j >= 0 && inds[j] == n - (r - 1 - j) - 1) j--;
                if (j < 0) break;
                inds[j]++;
                for (int k = j + 1; k < r; k++) inds[k] = inds[k - 1] + 1;
            }
        }

        if (!best_sub.empty()) {
            std::unordered_map<int, RoleSet> nm;
            for (int pid : best_sub) nm[pid] = {};
            for (int role : ac) {
                auto rdi = rdm.find(role);
                DocVec rd = (rdi != rdm.end()) ? rdi->second : DocVec{};
                std::vector<int> cpids;
                for (int pid : best_sub) {
                    auto pi = pa.find(pid);
                    if (pi != pa.end() && sv_is_subset(rd, pi->second))
                        cpids.push_back(pid);
                }
                if (!cpids.empty()) {
                    int bp = cpids[0]; size_t bs = SIZE_MAX;
                    for (int pid : cpids) {
                        auto pi = pa.find(pid);
                        size_t sz = (pi != pa.end()) ? pi->second.size() : 0;
                        if (sz < bs) { bs = sz; bp = pid; }
                    }
                    nm[bp].insert(role);
                } else {
                    for (int pid : best_sub) nm[pid].insert(role);
                }
            }
            pm = std::move(nm);
        }
    }
}

// ---- precompute role-doc unions for a set of combs ----

inline std::unordered_map<CombKey, DocVec, VecHash> precompute_comb_docs(
    const std::vector<CombKey>& combs,
    const RoleDocMap& rdm)
{
    std::unordered_map<CombKey, DocVec, VecHash> result;
    for (const auto& c : combs) {
        DocVec docs;
        for (int r : c) {
            auto it = rdm.find(r);
            if (it != rdm.end()) sv_union_inplace(docs, it->second);
        }
        result[c] = std::move(docs);
    }
    return result;
}

// ---- candidate split result ----

struct SplitResult {
    double combined_delta;
    double role_delta;
    double comb_delta;
    CombKey comb;
    int target_pid;
};

// ---- evaluate all candidate splits (C++-native, no Python conversion) ----

inline std::vector<SplitResult> evaluate_splits_internal(
    const std::vector<CombKey>& max_combs,
    bool combination_mode,
    const PartMap& pa,
    const LoadMap& loads,
    const TrackerMap& trackers,
    const CombDocMap& comb_docs_map,
    const RoleDocMap& rdm,
    const std::vector<CombKey>& inv_combs,
    const std::vector<CombKey>& inv_roles,
    bool has_cw, const WeightMap& comb_weights,
    bool has_sw, const WeightMap& single_weights,
    int max_pid, int target_pid,
    int n_docs, int vec_dim, int M,
    double topk, double k, double beta, double a_param, double b_param,
    double qt_comb_before, double qt_role_before,
    double recall,
    bool use_raw_sa = false)
{
    auto inv_comb_docs = precompute_comb_docs(inv_combs, rdm);
    auto inv_role_docs = precompute_comb_docs(inv_roles, rdm);

    double prev_storage = compute_sa(pa, n_docs, vec_dim, M, use_raw_sa);
    std::vector<SplitResult> results;

    for (const auto& comb : max_combs) {
        if (!combination_mode && (int)comb.size() > 1)
            continue;

        PartMap    temp_pa      = pa;
        LoadMap    temp_loads   = loads;
        TrackerMap temp_trackers = trackers;

        auto cdi = comb_docs_map.find(comb);
        if (cdi != comb_docs_map.end())
            sv_union_inplace(temp_pa[target_pid], cdi->second);

        if (combination_mode)
            stage2_update(comb, target_pid, temp_trackers,
                          temp_pa, rdm, topk, k, beta, a_param, b_param);
        else
            stage1_update(comb, target_pid, temp_trackers, max_pid);

        TrackerMap temp_role_trackers;
        for (const auto& [ck, pm] : temp_trackers) {
            if (ck.size() == 1) {
                CombKey rk = {ck[0]};
                for (const auto& [pid, roles] : pm)
                    temp_role_trackers[rk][pid] = roles;
            }
        }

        std::set<int> remaining_roles;
        for (const auto& [_, pm] : temp_trackers) {
            auto it = pm.find(max_pid);
            if (it != pm.end())
                remaining_roles.insert(it->second.begin(), it->second.end());
        }
        DocVec all_remaining;
        for (int role : remaining_roles) {
            auto it = rdm.find(role);
            if (it != rdm.end())
                sv_union_inplace(all_remaining, it->second);
        }
        temp_pa[max_pid] =
            sv_intersection(temp_pa[max_pid], all_remaining);
        temp_loads[max_pid]    = (int)temp_pa[max_pid].size();
        temp_loads[target_pid] = (int)temp_pa[target_pid].size();

        double new_storage = compute_sa(temp_pa, n_docs, vec_dim, M, use_raw_sa);
        double storage_growth = (prev_storage > 0)
            ? (new_storage - prev_storage) / prev_storage : 0.0;

        double sw_comb = sel_whole_internal(
            temp_trackers, temp_loads, inv_comb_docs,
            inv_combs, has_cw, comb_weights, temp_pa);
        double qt_comb = query_time_internal(
            temp_trackers, temp_loads, sw_comb,
            topk, k, beta, a_param, b_param,
            inv_combs, has_cw, comb_weights, recall);

        double sw_role = sel_whole_internal(
            temp_role_trackers, temp_loads, inv_role_docs,
            inv_roles, has_sw, single_weights, temp_pa);
        double qt_role = query_time_internal(
            temp_role_trackers, temp_loads, sw_role,
            topk, k, beta, a_param, b_param,
            inv_roles, false, single_weights, recall);

        double q_comb_delta = (qt_comb_before != 0)
            ? (qt_comb - qt_comb_before) / qt_comb_before : 0.0;
        double q_role_delta = (qt_role_before != 0)
            ? (qt_role - qt_role_before) / qt_role_before : 0.0;

        constexpr double epsilon = 1e-10;
        constexpr double delta_tol = -1e-9;
        int storage_flag = (storage_growth < 0) ? -100 : 1;

        if (combination_mode) {
            double cd = storage_flag * q_comb_delta
                      / (storage_growth + epsilon);
            if (q_comb_delta < delta_tol)
                results.push_back({cd, q_role_delta, q_comb_delta,
                                   comb, target_pid});
        } else {
            double cd = storage_flag
                      * (q_role_delta + q_comb_delta)
                      / (storage_growth + epsilon);
            if (q_role_delta < delta_tol && q_comb_delta < 10)
                results.push_back({cd, q_role_delta, q_comb_delta,
                                   comb, target_pid});
        }
    }
    return results;
}

} // namespace honeybee

#endif // HONEYBEE_INTERNAL_H
