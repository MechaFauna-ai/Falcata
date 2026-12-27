/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "inspect.hpp"

#include <Falcata/objective_function.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "tree_access.hpp"

namespace Falcata {
namespace Compressor {

namespace {

inline uint64_t PackFeatureThresholdKey(int feature, double threshold) {
  const float fval = static_cast<float>(threshold);
  uint32_t fbits = 0;
  std::memcpy(&fbits, &fval, sizeof(fbits));
  // Normalize -0.0f to +0.0f so equivalent float32 thresholds hash identically.
  if (fbits == 0x80000000u) {
    fbits = 0u;
  }
  return (static_cast<uint64_t>(static_cast<uint32_t>(feature)) << 32) |
         static_cast<uint64_t>(fbits);
}

inline bool IsBinaryObjective(const ObjectiveFunction* obj) {
  if (obj == nullptr) {
    return false;
  }
  const std::string name = obj->ToString();
  return name.rfind("binary", 0) == 0 ||
         name.rfind("fairgbm", 0) == 0 ||
         name.rfind("cross_entropy", 0) == 0 ||
         name.rfind("xentropy", 0) == 0;
}

}  // namespace

void InspectBoosterStructure(const GBDT& gbdt,
                             int64_t* out_summary,
                             int32_t* out_per_tree_leaves,
                             int32_t max_trees) {
  CHECK_NOTNULL(out_summary);
  for (int i = 0; i < kInspectSummaryLen; ++i) {
    out_summary[i] = 0;
  }

  const auto& models = GBDTAccess::Models(gbdt);
  const int64_t num_trees = static_cast<int64_t>(models.size());
  int64_t total_nodes = 0;
  int64_t total_leaves = 0;
  int64_t min_leaves = num_trees > 0 ? std::numeric_limits<int64_t>::max() : 0;
  int64_t max_leaves = 0;
  int64_t max_depth = 0;
  int64_t has_cat = (gbdt.GetCatCTRPool() != nullptr) ? 1 : 0;
  int64_t has_oblique = (gbdt.GetObliquePool() != nullptr) ? 1 : 0;
  int64_t is_linear = GBDTAccess::IsLinear(gbdt) ? 1 : 0;
  int64_t le_32 = 0;
  int64_t mid_33_64 = 0;
  int64_t gt_64 = 0;
  int64_t total_splits = 0;

  std::unordered_set<uint64_t> uniq_thresh;
  uniq_thresh.reserve(static_cast<size_t>(std::min<int64_t>(num_trees * 32, 1 << 20)));

  for (int64_t t = 0; t < num_trees; ++t) {
    const Tree& tree = *models[static_cast<size_t>(t)];
    const int leaves = TreeAccess::NumLeaves(tree);
    const int internal = std::max(0, leaves - 1);
    const int depth = TreeAccess::ComputeTreeDepth(tree);

    total_leaves += leaves;
    total_nodes += internal;
    if (leaves < min_leaves) {
      min_leaves = leaves;
    }
    if (leaves > max_leaves) {
      max_leaves = leaves;
    }
    if (depth > max_depth) {
      max_depth = depth;
    }
    if (TreeAccess::NumCat(tree) > 0) {
      has_cat = 1;
    }
    if (TreeAccess::NumOblique(tree) > 0) {
      has_oblique = 1;
    }
    if (TreeAccess::IsLinear(tree)) {
      is_linear = 1;
    }
    if (leaves <= 32) {
      ++le_32;
    } else if (leaves <= 64) {
      ++mid_33_64;
    } else {
      ++gt_64;
    }

    if (out_per_tree_leaves != nullptr && t < max_trees) {
      out_per_tree_leaves[t] = leaves;
    }

    if (internal > 0 && TreeAccess::NumCat(tree) == 0 && TreeAccess::NumOblique(tree) == 0) {
      const auto& sf = TreeAccess::SplitFeature(tree);
      const auto& th = TreeAccess::Threshold(tree);
      total_splits += internal;
      for (int n = 0; n < internal; ++n) {
        uniq_thresh.insert(PackFeatureThresholdKey(sf[static_cast<size_t>(n)],
                                                   th[static_cast<size_t>(n)]));
      }
    }
  }

  out_summary[0] = num_trees;
  out_summary[1] = total_nodes;
  out_summary[2] = total_leaves;
  out_summary[3] = min_leaves;
  out_summary[4] = max_leaves;
  out_summary[5] = max_depth;
  out_summary[6] = static_cast<int64_t>(GBDTAccess::MaxFeatureIdx(gbdt) + 1);
  out_summary[7] = has_cat;
  out_summary[8] = has_oblique;
  out_summary[9] = is_linear;
  out_summary[10] = GBDTAccess::AverageOutput(gbdt) ? 1 : 0;
  out_summary[11] = static_cast<int64_t>(GBDTAccess::NumTreePerIteration(gbdt));
  out_summary[12] = static_cast<int64_t>(GBDTAccess::LeafValueDim(gbdt));
  out_summary[13] = IsBinaryObjective(GBDTAccess::Objective(gbdt)) ? 1 : 0;
  out_summary[14] = le_32;
  out_summary[15] = mid_33_64;
  out_summary[16] = gt_64;
  out_summary[17] = total_splits;
  out_summary[18] = static_cast<int64_t>(uniq_thresh.size());
  out_summary[19] = static_cast<int64_t>(GBDTAccess::NumClass(gbdt));
}

std::unique_ptr<GBDT> ExtractTreeSubset(const GBDT& gbdt,
                                        const int32_t* tree_indices,
                                        int32_t num_indices,
                                        bool average_output) {
  if (num_indices <= 0) {
    Log::Fatal("ExtractTreeSubset: num_indices must be positive, got %d", num_indices);
  }
  CHECK_NOTNULL(tree_indices);
  const auto& models = GBDTAccess::Models(gbdt);
  const int32_t total = static_cast<int32_t>(models.size());

  std::vector<std::unique_ptr<Tree>> subset;
  subset.reserve(static_cast<size_t>(num_indices));
  for (int32_t i = 0; i < num_indices; ++i) {
    const int32_t idx = tree_indices[i];
    if (idx < 0 || idx >= total) {
      Log::Fatal("ExtractTreeSubset: tree index %d out of range [0, %d)", idx, total);
    }
    subset.push_back(models[static_cast<size_t>(idx)]->Clone());
  }
  return GBDTAccess::BuildFromTrees(gbdt, std::move(subset), average_output);
}

void ConvertRawScores(const GBDT& gbdt,
                      const double* raw_scores,
                      int64_t nrow,
                      int64_t num_iteration,
                      int num_threads,
                      double* out_scores) {
  CHECK_NOTNULL(raw_scores);
  CHECK_NOTNULL(out_scores);
  if (GBDTAccess::NumClass(gbdt) != 1 || GBDTAccess::NumTreePerIteration(gbdt) != 1) {
    Log::Fatal(
        "ConvertRawScores only supports single-output models, got num_class=%d, "
        "num_tree_per_iteration=%d.",
        GBDTAccess::NumClass(gbdt), GBDTAccess::NumTreePerIteration(gbdt));
  }
  if (nrow <= 0) {
    return;
  }
  const int eff_threads = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
  const bool do_avg = GBDTAccess::AverageOutput(gbdt) && num_iteration > 0;
  const double inv_iter = do_avg ? (1.0 / static_cast<double>(num_iteration)) : 1.0;
  const ObjectiveFunction* obj = GBDTAccess::Objective(gbdt);

  if (obj != nullptr) {
    if (eff_threads <= 1 || nrow < 2048) {
      for (int64_t i = 0; i < nrow; ++i) {
        double v = raw_scores[i] * inv_iter;
        obj->ConvertOutput(&v, &out_scores[i]);
      }
    } else {
      #pragma omp parallel for num_threads(eff_threads) schedule(static)
      for (int64_t i = 0; i < nrow; ++i) {
        double v = raw_scores[i] * inv_iter;
        obj->ConvertOutput(&v, &out_scores[i]);
      }
    }
  } else {
    if (eff_threads <= 1 || nrow < 2048) {
      for (int64_t i = 0; i < nrow; ++i) {
        out_scores[i] = raw_scores[i] * inv_iter;
      }
    } else {
      #pragma omp parallel for num_threads(eff_threads) schedule(static)
      for (int64_t i = 0; i < nrow; ++i) {
        out_scores[i] = raw_scores[i] * inv_iter;
      }
    }
  }
}

}  // namespace Compressor
}  // namespace Falcata
