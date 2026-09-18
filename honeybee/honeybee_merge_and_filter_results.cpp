// =============================================================================
// REFERENCE ONLY — NOT WIRED INTO THIS REPO
// Included so reviewers can inspect the HoneyBee comparison baseline.
// This code has not yet been plugged into the repository's imports, build,
// or benchmark entry points, so it is not runnable here.
// =============================================================================

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <cstdint>

#include "cpp_functions.h"

namespace py = pybind11;

py::tuple honeybee_merge_and_filter_results_cpp(
    py::list distances_list_py,
    py::list item_ids_list_py,
    py::object valid_ids_py,
    int total_index_count,
    int k)
{
    const size_t n_areas = py::len(distances_list_py);
    if (n_areas == 0) {
        auto empty_dist = py::array_t<float>(0);
        auto empty_ids  = py::array_t<int64_t>(0);
        return py::make_tuple(empty_dist, empty_ids);
    }

    // Collect all (distance, item_id) pairs
    size_t total_len = 0;
    for (size_t i = 0; i < n_areas; ++i) {
        auto d = py::cast<py::array_t<float>>(distances_list_py[i]);
        total_len += static_cast<size_t>(d.size());
    }

    std::vector<float>   all_dist;
    std::vector<int64_t> all_ids;
    all_dist.reserve(total_len);
    all_ids.reserve(total_len);

    for (size_t i = 0; i < n_areas; ++i) {
        auto d_arr  = py::cast<py::array_t<float>>(distances_list_py[i]);
        auto id_arr = py::cast<py::array_t<int64_t>>(item_ids_list_py[i]);
        auto d_buf  = d_arr.unchecked<1>();
        auto id_buf = id_arr.unchecked<1>();
        for (ssize_t j = 0; j < d_buf.shape(0); ++j) {
            all_dist.push_back(d_buf(j));
            all_ids.push_back(id_buf(j));
        }
    }

    // Deduplicate by item_id (keep first occurrence)
    std::unordered_map<int64_t, size_t> seen;
    seen.reserve(all_dist.size());
    std::vector<float>   dedup_dist;
    std::vector<int64_t> dedup_ids;
    dedup_dist.reserve(all_dist.size());
    dedup_ids.reserve(all_dist.size());

    for (size_t i = 0; i < all_dist.size(); ++i) {
        auto [it, inserted] = seen.emplace(all_ids[i], dedup_dist.size());
        if (inserted) {
            dedup_dist.push_back(all_dist[i]);
            dedup_ids.push_back(all_ids[i]);
        }
    }

    // Build valid_ids set
    std::unordered_set<int64_t> valid_set;
    for (auto item : valid_ids_py)
        valid_set.insert(item.cast<int64_t>());

    bool skip_filtering = (static_cast<int>(valid_set.size()) == total_index_count);

    // Apply valid_ids filter
    std::vector<float>   filt_dist;
    std::vector<int64_t> filt_ids;

    if (skip_filtering) {
        filt_dist = std::move(dedup_dist);
        filt_ids  = std::move(dedup_ids);
    } else {
        filt_dist.reserve(dedup_dist.size());
        filt_ids.reserve(dedup_ids.size());
        for (size_t i = 0; i < dedup_dist.size(); ++i) {
            if (valid_set.count(dedup_ids[i])) {
                filt_dist.push_back(dedup_dist[i]);
                filt_ids.push_back(dedup_ids[i]);
            }
        }
    }

    if (filt_dist.empty()) {
        auto empty_dist = py::array_t<float>(0);
        auto empty_ids  = py::array_t<int64_t>(0);
        return py::make_tuple(empty_dist, empty_ids);
    }

    // Partial sort to find top-k smallest distances
    size_t result_k = std::min(static_cast<size_t>(k), filt_dist.size());
    std::vector<size_t> indices(filt_dist.size());
    std::iota(indices.begin(), indices.end(), 0);

    if (result_k < filt_dist.size()) {
        std::partial_sort(indices.begin(),
                          indices.begin() + static_cast<ptrdiff_t>(result_k),
                          indices.end(),
                          [&](size_t a, size_t b) {
                              return filt_dist[a] < filt_dist[b];
                          });
    } else {
        std::sort(indices.begin(), indices.end(),
                  [&](size_t a, size_t b) {
                      return filt_dist[a] < filt_dist[b];
                  });
    }

    auto out_dist = py::array_t<float>(static_cast<ssize_t>(result_k));
    auto out_ids  = py::array_t<int64_t>(static_cast<ssize_t>(result_k));
    auto od = out_dist.mutable_unchecked<1>();
    auto oi = out_ids.mutable_unchecked<1>();

    for (size_t i = 0; i < result_k; ++i) {
        od(static_cast<ssize_t>(i)) = filt_dist[indices[i]];
        oi(static_cast<ssize_t>(i)) = filt_ids[indices[i]];
    }

    return py::make_tuple(out_dist, out_ids);
}
