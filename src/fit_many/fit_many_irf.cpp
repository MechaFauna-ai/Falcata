/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <Falcata/fit_many.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "fit_many_math.hpp"

namespace Falcata {

namespace {

inline int32_t ResolveIRFThreads(int32_t num_threads) {
  if (num_threads > 0) return num_threads;
  const int32_t t = OMP_NUM_THREADS();
  return t > 0 ? t : 1;
}

inline uint64_t SplitMix64Next(uint64_t* state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

inline int32_t SampleWeightedIndex(const std::vector<double>& cdf, uint64_t* rng_state) {
  const double u = (static_cast<double>(SplitMix64Next(rng_state) >> 11) * (1.0 / 9007199254740992.0)) * cdf.back();
  auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
  if (it == cdf.end()) return static_cast<int32_t>(cdf.size()) - 1;
  return static_cast<int32_t>(it - cdf.begin());
}

inline void IntersectSorted(const std::vector<int32_t>& a,
                            const std::vector<int32_t>& b,
                            std::vector<int32_t>* out) {
  out->clear();
  size_t i = 0;
  size_t j = 0;
  const size_t na = a.size();
  const size_t nb = b.size();
  while (i < na && j < nb) {
    if (a[i] < b[j]) {
      ++i;
    } else if (b[j] < a[i]) {
      ++j;
    } else {
      out->push_back(a[i]);
      ++i;
      ++j;
    }
  }
}

inline bool IsSubsetSorted(const std::vector<int32_t>& sub, const std::vector<int32_t>& sup) {
  if (sub.size() > sup.size()) return false;
  size_t i = 0;
  size_t j = 0;
  while (i < sub.size() && j < sup.size()) {
    if (sub[i] == sup[j]) {
      ++i;
      ++j;
    } else if (sup[j] < sub[i]) {
      ++j;
    } else {
      return false;
    }
  }
  return i == sub.size();
}

}  // namespace

void ExportFitManyPaths(const FitManyModelSet& model_set, FitManyExportedPaths* out) {
  if (out == nullptr) {
    Log::Fatal("ExportFitManyPaths: out cannot be null.");
  }
  out->n_paths = 0;
  out->model_idx.clear();
  out->tree_idx.clear();
  out->leaf_value.clear();
  out->leaf_weight.clear();
  out->indptr.clear();
  out->features.clear();
  out->signs.clear();
  out->indptr.push_back(0);

  std::vector<std::pair<int32_t, int8_t>> cur_path;
  std::vector<std::pair<int32_t, int8_t>> sorted_path;

  for (int32_t m = 0; m < model_set.n_models; ++m) {
    const int32_t t_start = model_set.tree_offsets[static_cast<size_t>(m)];
    const int32_t t_end = model_set.tree_offsets[static_cast<size_t>(m) + 1];
    for (int32_t t_abs = t_start; t_abs < t_end; ++t_abs) {
      const FitManyTree& tree = model_set.trees[static_cast<size_t>(t_abs)];
      const int32_t heap_size = static_cast<int32_t>(tree.feature.size());
      if (heap_size <= 0) continue;

      // Iterative DFS stack: (node_id, path_depth_on_entry, pushed_feat, pushed_sign)
      struct Frame {
        int32_t nid;
        int32_t depth;
        int32_t feat;
        int8_t sign;
      };
      std::vector<Frame> stack;
      stack.reserve(32);
      stack.push_back(Frame{0, 0, -1, 0});

      while (!stack.empty()) {
        const Frame fr = stack.back();
        stack.pop_back();
        cur_path.resize(static_cast<size_t>(fr.depth));
        if (fr.feat >= 0) {
          cur_path.emplace_back(fr.feat, fr.sign);
        }

        const int32_t f_split = tree.feature[static_cast<size_t>(fr.nid)];
        const int32_t left_id = 2 * fr.nid + 1;
        const int32_t right_id = 2 * fr.nid + 2;
        if (f_split < 0 || right_id >= heap_size) {
          const int32_t lw = (!tree.leaf_count.empty() && static_cast<size_t>(fr.nid) < tree.leaf_count.size())
                                 ? tree.leaf_count[static_cast<size_t>(fr.nid)]
                                 : 1;
          if (lw <= 0) continue;
          // Emit deduplicated sorted (feature, sign) entries for this root-to-leaf decision path.
          sorted_path = cur_path;
          std::sort(sorted_path.begin(), sorted_path.end());
          sorted_path.erase(std::unique(sorted_path.begin(), sorted_path.end()), sorted_path.end());

          out->model_idx.push_back(m);
          out->tree_idx.push_back(t_abs - t_start);
          out->leaf_value.push_back(tree.value[static_cast<size_t>(fr.nid)]);
          out->leaf_weight.push_back(lw);
          for (const auto& fs : sorted_path) {
            out->features.push_back(fs.first);
            out->signs.push_back(fs.second);
          }
          out->indptr.push_back(static_cast<int32_t>(out->features.size()));
          ++out->n_paths;
        } else {
          const int32_t real_f = (f_split >= model_set.n_features) ? (f_split - model_set.n_features) : f_split;
          const int32_t next_depth = static_cast<int32_t>(cur_path.size());
          stack.push_back(Frame{right_id, next_depth, real_f, static_cast<int8_t>(1)});
          stack.push_back(Frame{left_id, next_depth, real_f, static_cast<int8_t>(-1)});
        }
      }
    }
  }
}

void RunGeneralizedRIT(int32_t n_models,
                       int32_t n_paths,
                       const int32_t* path_model_idx,
                       const int32_t* path_leaf_weight,
                       const double* path_leaf_value,
                       const int32_t* path_indptr,
                       const int32_t* path_features,
                       const int8_t* path_signs,
                       double target_threshold,
                       int32_t signed_interactions,
                       int32_t n_rit_trees,
                       int32_t rit_depth,
                       int32_t n_child,
                       int32_t min_inter_size,
                       int32_t max_inter_size,
                       int32_t max_interactions,
                       uint32_t seed,
                       int32_t num_threads,
                       std::vector<GeneralizedRITInteraction>* out_interactions) {
  if (out_interactions == nullptr) {
    Log::Fatal("RunGeneralizedRIT: out_interactions cannot be null.");
  }
  out_interactions->clear();
  if (n_models <= 0 || n_paths <= 0 || path_model_idx == nullptr || path_leaf_weight == nullptr ||
      path_leaf_value == nullptr || path_indptr == nullptr || path_features == nullptr) {
    return;
  }

  const int32_t n_thr = ResolveIRFThreads(num_threads);
  const int32_t min_sz = std::max<int32_t>(1, min_inter_size);
  const int32_t max_sz = std::max<int32_t>(min_sz, max_inter_size);
  const int32_t n_trees = std::max<int32_t>(1, n_rit_trees);
  const int32_t depth = std::max<int32_t>(1, rit_depth);
  const int32_t branch = std::max<int32_t>(1, n_child);
  const bool use_thresh = std::isfinite(target_threshold);

  // Build per-path sorted unique item lists (either feature index or signed 2*f + (sign>0)).
  std::vector<std::vector<int32_t>> path_items(static_cast<size_t>(n_paths));
  std::vector<std::vector<int32_t>> rep_target_paths(static_cast<size_t>(n_models));
  std::vector<double> rep_target_weight(static_cast<size_t>(n_models), 0.0);

  for (int32_t p = 0; p < n_paths; ++p) {
    const int32_t m = path_model_idx[p];
    if (m < 0 || m >= n_models) continue;
    const int32_t lw = path_leaf_weight[p];
    if (lw <= 0) continue;

    const int32_t s_idx = path_indptr[p];
    const int32_t e_idx = path_indptr[p + 1];
    auto& items = path_items[static_cast<size_t>(p)];
    items.reserve(static_cast<size_t>(std::max(0, e_idx - s_idx)));
    for (int32_t i = s_idx; i < e_idx; ++i) {
      const int32_t f = path_features[i];
      if (signed_interactions != 0 && path_signs != nullptr) {
        const int32_t code = (f << 1) | (path_signs[i] > 0 ? 1 : 0);
        items.push_back(code);
      } else {
        items.push_back(f);
      }
    }
    std::sort(items.begin(), items.end());
    items.erase(std::unique(items.begin(), items.end()), items.end());

    const bool is_target = !use_thresh || (path_leaf_value[p] >= target_threshold);
    if (is_target && static_cast<int32_t>(items.size()) >= min_sz) {
      rep_target_paths[static_cast<size_t>(m)].push_back(p);
      rep_target_weight[static_cast<size_t>(m)] += static_cast<double>(lw);
    }
  }

  // Run Generalized RIT independently per bootstrap replicate in parallel!
  std::vector<std::set<std::vector<int32_t>>> rep_found(static_cast<size_t>(n_models));

  #pragma omp parallel for num_threads(n_thr) schedule(dynamic, 1)
  for (int32_t m = 0; m < n_models; ++m) {
    const auto& tpaths = rep_target_paths[static_cast<size_t>(m)];
    if (tpaths.empty()) continue;

    std::vector<double> cdf(tpaths.size(), 0.0);
    double acc = 0.0;
    for (size_t i = 0; i < tpaths.size(); ++i) {
      acc += static_cast<double>(path_leaf_weight[tpaths[i]]);
      cdf[i] = acc;
    }
    if (!(acc > 0.0)) continue;

    uint64_t rng = (static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL) ^
                   (static_cast<uint64_t>(m + 1) * 0xBF58476D1CE4E5B9ULL) ^ 0x1AF6717ULL;

    std::vector<std::vector<int32_t>> cur_nodes;
    std::vector<std::vector<int32_t>> next_nodes;
    std::vector<int32_t> tmp_inter;
    auto& found = rep_found[static_cast<size_t>(m)];

    for (int32_t tr = 0; tr < n_trees; ++tr) {
      const int32_t root_p = tpaths[static_cast<size_t>(SampleWeightedIndex(cdf, &rng))];
      cur_nodes.clear();
      cur_nodes.push_back(path_items[static_cast<size_t>(root_p)]);

      for (int32_t d = 0; d < depth && !cur_nodes.empty(); ++d) {
        next_nodes.clear();
        for (const auto& node_set : cur_nodes) {
          for (int32_t c = 0; c < branch; ++c) {
            const int32_t child_p = tpaths[static_cast<size_t>(SampleWeightedIndex(cdf, &rng))];
            IntersectSorted(node_set, path_items[static_cast<size_t>(child_p)], &tmp_inter);
            if (static_cast<int32_t>(tmp_inter.size()) >= min_sz) {
              next_nodes.push_back(tmp_inter);
            }
          }
        }
        cur_nodes.swap(next_nodes);
      }

      for (const auto& leaf_set : cur_nodes) {
        const int32_t sz = static_cast<int32_t>(leaf_set.size());
        if (sz >= min_sz && sz <= max_sz) {
          found.insert(leaf_set);
        }
      }
    }
  }

  // Aggregate candidate interactions across all B bootstrap replicates.
  std::map<std::vector<int32_t>, int32_t> rep_counts;
  int32_t active_reps = 0;
  for (int32_t m = 0; m < n_models; ++m) {
    if (!rep_target_paths[static_cast<size_t>(m)].empty()) {
      ++active_reps;
    }
    for (const auto& inter : rep_found[static_cast<size_t>(m)]) {
      ++rep_counts[inter];
    }
  }
  if (rep_counts.empty() || active_reps <= 0) return;

  // Compute exact weighted prevalence (within target paths) and precision (over all paths).
  std::vector<std::pair<std::vector<int32_t>, int32_t>> cand_list(rep_counts.begin(), rep_counts.end());
  double total_target_w = 0.0;
  for (int32_t m = 0; m < n_models; ++m) total_target_w += rep_target_weight[static_cast<size_t>(m)];

  const int32_t n_cands = static_cast<int32_t>(cand_list.size());
  std::vector<GeneralizedRITInteraction> scored(static_cast<size_t>(n_cands));

  #pragma omp parallel for num_threads(n_thr) schedule(dynamic, 4)
  for (int32_t ci = 0; ci < n_cands; ++ci) {
    const auto& items = cand_list[static_cast<size_t>(ci)].first;
    double target_hit_w = 0.0;
    double all_hit_w = 0.0;
    double all_hit_val_w = 0.0;
    for (int32_t p = 0; p < n_paths; ++p) {
      const int32_t lw = path_leaf_weight[p];
      if (lw <= 0) continue;
      if (IsSubsetSorted(items, path_items[static_cast<size_t>(p)])) {
        const double w = static_cast<double>(lw);
        all_hit_w += w;
        all_hit_val_w += w * path_leaf_value[p];
        if (!use_thresh || path_leaf_value[p] >= target_threshold) {
          target_hit_w += w;
        }
      }
    }
    GeneralizedRITInteraction res;
    res.items = items;
    res.stability = static_cast<double>(cand_list[static_cast<size_t>(ci)].second) / static_cast<double>(active_reps);
    res.prevalence = (total_target_w > 0.0) ? (target_hit_w / total_target_w) : 0.0;
    res.precision = (all_hit_w > 0.0) ? (all_hit_val_w / all_hit_w) : 0.0;
    scored[static_cast<size_t>(ci)] = std::move(res);
  }

  std::sort(scored.begin(), scored.end(), [](const GeneralizedRITInteraction& a, const GeneralizedRITInteraction& b) {
    if (std::fabs(a.stability - b.stability) > 1e-12) return a.stability > b.stability;
    if (std::fabs(a.prevalence - b.prevalence) > 1e-12) return a.prevalence > b.prevalence;
    if (a.items.size() != b.items.size()) return a.items.size() > b.items.size();
    return a.items < b.items;
  });

  if (max_interactions > 0 && static_cast<int32_t>(scored.size()) > max_interactions) {
    scored.resize(static_cast<size_t>(max_interactions));
  }
  *out_interactions = std::move(scored);
}

}  // namespace Falcata
