/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_SERIAL_VECTOR_LEAF_HPP_
#define FALCATA_SRC_TREELEARNER_SERIAL_VECTOR_LEAF_HPP_

#include <Falcata/bin.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/tree.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/label_mask.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "col_sampler.hpp"
#include "data_partition.hpp"
#include "vector_leaf_cat_sort.hpp"

namespace Falcata {

namespace vector_leaf_cpu {

enum class SketchMethod : int {
  kNone = 0,
  kTopK = 1,
  kRandomProj = 2,
  kRandomSample = 3,
};

struct VectorLeafPlan {
  int full_targets = 0;
  int sketch_targets = 0;
  SketchMethod sketch_method = SketchMethod::kNone;
  bool varying_hessian = false;
  /*! \brief With missing labels, the targets' Hessians differ by more than their curvature: a mean over the targets
   *  would let a split gain from separating labelled from unlabelled rows. Each target then gets the histogram plane of
   *  its own Hessian; targets with equal ids share one. -1: no say in the splits. Empty: the shared Hessian serves all. */
  std::vector<int> hessian_group;
  /*! \brief whether targets miss their labels in different rows, whatever the sketch makes of it */
  bool labels_differ = false;
  /*! \brief number of those planes, after the sketch_targets gradient planes */
  int hessian_planes = 0;
  int num_planes() const { return sketch_targets + hessian_planes; }
  bool needs_full_refit = false;
  // Floor of a target's Hessian sum + lambda_l2 in the refit (RefitMinSumHessian)
  double refit_min_sum_hessian = 0.0;
  // target_weights, or empty when every target counts the same. Split choice only: target t's gradient enters the
  // split search times sqrt(target_weights[t]), so its gain term G_t^2 / (H + lambda) counts target_weights[t] times;
  // the leaf values are refitted from the unweighted gradients.
  std::vector<double> target_weights;
  // target_weights for SampleSketchTargets: also 0 for the targets without gradients
  std::vector<double> sampling_weights;
};

/*! \brief target_weights if they weight the split search at all, else empty (unset, or all 1) */
inline std::vector<double> ActiveTargetWeights(const Config* config) {
  const std::vector<double>& weights = config->target_weights;
  const bool active = std::any_of(weights.begin(), weights.end(), [](double w) { return w != 1.0; });
  return active ? weights : std::vector<double>();
}

/*!
 * \brief Floor of a target's Hessian sum + lambda_l2 in the full refit. min_sum_hessian_in_leaf damps targets whose own
 *        Hessian (nearly) vanishes in a leaf, as rare classes do. The Hessians of multi_regression are the row weights,
 *        so with missing labels the floor would only shrink the values of targets with few labels in a leaf. The same
 *        goes for era_corr and era_sharpe, whose Hessians are row weights times a factor per era and target.
 */
inline double RefitMinSumHessian(const Config* config, bool masked_labels) {
  const std::string& obj = config->objective;
  const bool exact = (obj == std::string("multi_regression")) ? masked_labels
                                                              : (obj == std::string("era_corr") ||
                                                                 obj == std::string("era_sharpe"));
  return exact ? 0.0 : config->min_sum_hessian_in_leaf;
}

/*! \brief target_weights with 0 for the targets without gradients, for SampleSketchTargets (empty: all 1) */
inline std::vector<double> SamplingWeights(std::vector<double> target_weights,
                                           const std::vector<bool>& trainable_targets) {
  if (std::find(trainable_targets.begin(), trainable_targets.end(), false) != trainable_targets.end()) {
    target_weights.resize(trainable_targets.size(), 1.0);
    for (size_t t = 0; t < trainable_targets.size(); ++t) {
      if (!trainable_targets[t]) {
        target_weights[t] = 0.0;
      }
    }
  }
  return target_weights;
}

/*!
 * \brief VectorLeafPlan::hessian_group. Empty if every target misses the same rows: those rows then count for nothing, as
 *        if they were not in the data (LabelledRows), except that bagging and quantization still draw for them.
 *        Otherwise the targets of multi_regression, whose Hessians are the row weights, share a plane if they miss the
 *        same rows; those of multi_label differ per target. So do those of era_corr and era_sharpe, also without missing
 *        labels: they carry a factor per era and target, which is 0 in the eras that a target cannot use.
 */
inline std::vector<int> TargetHessianGroups(const Config* config, const Metadata& labels, int num_targets,
                                            const std::vector<double>& target_weights) {
  const bool is_regression = config->objective == std::string("multi_regression");
  const bool is_era = config->objective == std::string("era_corr") || config->objective == std::string("era_sharpe");
  if (num_targets <= 1 || (!is_regression && !is_era && config->objective != std::string("multi_label"))) {
    return {};
  }
  const std::vector<int> same_rows = labels.TargetsWithSameMissingRows(num_targets);
  if (same_rows.empty() && !is_era) {
    return {};
  }
  std::vector<int> group(static_cast<size_t>(num_targets), -1);
  std::vector<int> first_target;  // of each set of missing rows
  int num_scored = 0;
  for (int t = 0; t < num_targets; ++t) {
    if (!target_weights.empty() && !(target_weights[static_cast<size_t>(t)] > 0.0)) {
      continue;
    }
    const int first = is_era ? t : same_rows[static_cast<size_t>(t)];
    const auto found = std::find(first_target.begin(), first_target.end(), first);
    const size_t g = static_cast<size_t>(found - first_target.begin());
    if (g == first_target.size()) {
      first_target.push_back(first);
    }
    group[static_cast<size_t>(t)] = is_regression ? static_cast<int>(g) : num_scored;
    ++num_scored;
  }
  if (first_target.size() <= 1 && !is_era) {
    return {};
  }
  return group;
}

/*! \brief Hessian planes needed when any sketch_targets of the targets may be searched */
inline int NumHessianPlanes(const std::vector<int>& hessian_group, int sketch_targets) {
  return hessian_group.empty() ?
    0 : std::min(sketch_targets, *std::max_element(hessian_group.begin(), hessian_group.end()) + 1);
}

/*!
 * \brief The extra Hessian plane of each searched target, or -1, given the targets in the gradient planes.
 * \param sources one target per extra plane whose Hessians fill it; -1: the plane is unused
 */
inline std::vector<int> AssignHessianPlanes(const std::vector<int>& hessian_group, int hessian_planes,
                                            const std::vector<int>& selected, std::vector<int>* sources) {
  std::vector<int> plane_of_target(selected.size(), -1);
  std::vector<int> plane_of_group(hessian_group.size(), -1);
  sources->assign(static_cast<size_t>(hessian_planes), -1);
  int used = 0;
  for (size_t k = 0; k < selected.size(); ++k) {
    const int group = hessian_group[static_cast<size_t>(selected[k])];
    if (group < 0) {
      continue;
    }
    int& plane = plane_of_group[static_cast<size_t>(group)];
    if (plane < 0) {
      CHECK_LT(used, hessian_planes);
      plane = used++;
      (*sources)[static_cast<size_t>(plane)] = selected[k];
    }
    plane_of_target[k] = plane;
  }
  return plane_of_target;
}

/*! \brief The oblivious growers search with one Hessian per row, so they refuse targets that have their own. GBDT asks
 *  before it takes a config, an objective or labels; the learners ask again before each tree, not while they are reset. */
inline void CheckObliviousHessians(const Config* config, const Metadata& labels) {
  if (config->tree_growth != std::string("oblivious") || config->tree_mode != std::string("vector_leaf") ||
      config->num_class <= 1) {
    return;
  }
  if (labels.label_missing() != nullptr) {
    Log::Fatal("tree_growth=oblivious with tree_mode=vector_leaf does not support missing labels (NaN) yet.");
  }
  if (!TargetHessianGroups(config, labels, config->num_class, ActiveTargetWeights(config)).empty()) {
    Log::Fatal("tree_growth=oblivious with tree_mode=vector_leaf does not support objective=%s yet.",
               config->objective.c_str());
  }
}

/*! \brief labels: when some (row, target) labels are missing, the targets of a row no longer share one Hessian. */
inline VectorLeafPlan ResolvePlan(const Config* config, const Metadata& labels,
                                  const std::vector<bool>& trainable_targets) {
  const bool masked_labels = labels.label_missing() != nullptr;
  VectorLeafPlan plan;
  plan.full_targets = (config->tree_mode == std::string("vector_leaf") && config->num_class > 1)
                          ? config->num_class
                          : 0;
  if (plan.full_targets <= 1) {
    return plan;
  }
  const std::string& obj = config->objective;
  plan.varying_hessian = (obj == std::string("multiclass") ||
                          obj == std::string("multiclassova") ||
                          obj == std::string("multi_label") ||
                          obj == std::string("ordinal_cdf") ||
                          obj == std::string("distributional") ||
                          obj == std::string("era_corr") ||
                          obj == std::string("era_sharpe") ||
                          (masked_labels && obj == std::string("multi_regression")));
  plan.refit_min_sum_hessian = RefitMinSumHessian(config, masked_labels);
  plan.target_weights = ActiveTargetWeights(config);
  plan.hessian_group = TargetHessianGroups(config, labels, plan.full_targets, plan.target_weights);
  plan.labels_differ = !plan.hessian_group.empty();
  const std::string sm = config->ResolvedSketchMethod(plan.labels_differ);
  if (sm == std::string("none")) {
    plan.sketch_method = SketchMethod::kNone;
    plan.sketch_targets = plan.full_targets;
  } else if (sm == std::string("top_k")) {
    plan.sketch_method = SketchMethod::kTopK;
    plan.sketch_targets = (config->sketch_outputs > 0)
                              ? config->sketch_outputs
                              : std::min(plan.full_targets, 16);
  } else if (sm == std::string("random_proj")) {
    plan.sketch_method = SketchMethod::kRandomProj;
    plan.sketch_targets = (config->sketch_outputs > 0)
                              ? config->sketch_outputs
                              : std::min(plan.full_targets, 16);
  } else if (sm == std::string("random_sample")) {
    plan.sketch_method = SketchMethod::kRandomSample;
    plan.sketch_targets = (config->sketch_outputs > 0)
                              ? config->sketch_outputs
                              : std::min(plan.full_targets, 16);
  } else {
    Log::Fatal("Unknown sketch_method=%s.", sm.c_str());
  }
  if (plan.sketch_method == SketchMethod::kRandomProj) {
    plan.hessian_group.clear();
  }
  plan.hessian_planes = NumHessianPlanes(plan.hessian_group, plan.sketch_targets);
  plan.sampling_weights = SamplingWeights(plan.target_weights, trainable_targets);
  plan.needs_full_refit = (plan.sketch_method != SketchMethod::kNone) || plan.varying_hessian ||
                          !plan.target_weights.empty();
  return plan;
}

inline uint64_t SplitMix64(uint64_t* state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

/*! \brief K of the T targets for sketch_method=random_sample, ascending. Targets of weight 0 cannot choose a split, so
 *         they only fill up the planes when fewer than K targets have a weight. */
inline std::vector<int> SampleSketchTargets(int T, int K, const std::vector<double>& target_weights, uint64_t* rng) {
  std::vector<int> selected(static_cast<size_t>(T));
  std::iota(selected.begin(), selected.end(), 0);
  int num_eligible = T;
  if (!target_weights.empty()) {
    const auto end = std::stable_partition(selected.begin(), selected.end(), [&target_weights](int t) {
      return target_weights[static_cast<size_t>(t)] > 0.0;
    });
    num_eligible = static_cast<int>(end - selected.begin());
  }
  for (int i = 0; i < std::min(K, num_eligible); ++i) {
    const int j = i + static_cast<int>(SplitMix64(rng) % static_cast<uint64_t>(num_eligible - i));
    std::swap(selected[static_cast<size_t>(i)], selected[static_cast<size_t>(j)]);
  }
  selected.resize(static_cast<size_t>(K));
  std::sort(selected.begin(), selected.end());
  return selected;
}

/*!
 * \brief Rows of a leaf with a non-zero shared Hessian. With missing labels, these are the rows that the row counts
 *        estimated from Hessian sums (min_data_in_leaf, path_smooth) are about: a row without any label has none.
 *        Nor has a row of weight 0.
 */
inline data_size_t LabelledRows(const score_t* shared_hessian, const data_size_t* rows, data_size_t num_rows) {
  data_size_t labelled = 0;
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(+:labelled) if (num_rows >= 4096)
  for (data_size_t i = 0; i < num_rows; ++i) {
    labelled += shared_hessian[rows[i]] != 0.0f ? 1 : 0;
  }
  return labelled;
}

struct VectorSplitCandidate {
  int inner_feature = -1;
  int real_feature = -1;
  uint32_t threshold = 0;
  double gain = kMinScore;
  double left_sum_hessian = 0.0;
  double right_sum_hessian = 0.0;
  double left_sum_hessian_int = 0.0;
  double right_sum_hessian_int = 0.0;
  data_size_t left_count = 0;
  data_size_t right_count = 0;
  bool default_left = true;
  bool is_categorical = false;
  bool is_one_hot = false;
  std::vector<uint32_t> cat_threshold;
  std::vector<double> left_sum_grad;
  std::vector<double> right_sum_grad;

  bool IsBetterThan(const VectorSplitCandidate& other) const {
    if (gain != other.gain) {
      return gain > other.gain;
    }
    if (inner_feature != other.inner_feature) {
      return inner_feature < other.inner_feature;
    }
    return threshold < other.threshold;
  }
};

/*!
 * \brief Prepare shared Hessian plane and sketched K-plane gradients matching
 *        CUDASingleGPUTreeLearner::PrepareVectorSketchBeforeTrain.
 */
inline void PrepareSketch(
    const VectorLeafPlan& plan,
    const Config* config,
    const score_t* full_gradients,
    const score_t* full_hessians,
    const data_size_t* root_indices,
    data_size_t root_cnt,
    data_size_t num_data,
    uint64_t* sketch_iter,
    std::vector<score_t>* scratch_hess,
    std::vector<score_t>* scratch_grad,
    std::vector<double>* plane_scales,
    std::vector<int>* plane_hessian,
    const score_t** out_grad_ptr,
    const score_t** out_hess_ptr) {
  const int T = plan.full_targets;
  const int K = plan.sketch_targets;
  const size_t stride = static_cast<size_t>(num_data);
  const int num_threads = OMP_NUM_THREADS();

  const std::vector<double>& target_weights = plan.target_weights;
  // The factor target_weights put on each plane's gradients, for the terms of the split gain that are not quadratic in
  // them (VectorLeafReg::ForPlane).
  plane_scales->assign(static_cast<size_t>(K), 1.0);
  plane_hessian->clear();

  // 1. Shared Hessian plane: (target-weighted) mean across T planes for varying-Hessian objectives,
  //    or plane 0 zero-copy for shared-Hessian objectives (multi_regression, multi_quantile).
  if (plan.varying_hessian) {
    scratch_hess->resize(stride);
    score_t* h_dst = scratch_hess->data();
    double weight_sum = static_cast<double>(T);
    if (!target_weights.empty()) {
      weight_sum = 0.0;
      for (const double w : target_weights) {
        weight_sum += w;
      }
    }
    const double inv_t = 1.0 / weight_sum;
    const double eps = static_cast<double>(kEpsilon);
#pragma omp parallel for num_threads(num_threads) schedule(static, 512) if (num_data >= 2048)
    for (data_size_t i = 0; i < num_data; ++i) {
      double sum_h = 0.0;
      for (int t = 0; t < T; ++t) {
        const double h = static_cast<double>(full_hessians[static_cast<size_t>(t) * stride + static_cast<size_t>(i)]);
        sum_h += target_weights.empty() ? h : target_weights[static_cast<size_t>(t)] * h;
      }
      const double mean_h = sum_h * inv_t;
      h_dst[i] = (sum_h > 0.0) ? static_cast<score_t>(std::max(eps, mean_h)) : static_cast<score_t>(0.0f);
    }
    *out_hess_ptr = h_dst;
  } else {
    *out_hess_ptr = full_hessians;
  }

  // 2. Gradient sketching (T -> K <= 16), matching CUDA bit-for-bit.
  if (plan.sketch_method == SketchMethod::kNone && target_weights.empty() && plan.hessian_planes == 0) {
    *out_grad_ptr = full_gradients;
    return;
  }

  scratch_grad->resize(static_cast<size_t>(plan.num_planes()) * stride);
  score_t* g_dst = scratch_grad->data();
  // plane k of the split search = target t's gradients times sqrt(target_weights[t])
  const auto copy_target_plane = [&](int k, int t) {
    const int threads = num_threads;  // MSVC does not take a captured variable in an OpenMP clause
    const score_t* src = full_gradients + static_cast<size_t>(t) * stride;
    score_t* dst = g_dst + static_cast<size_t>(k) * stride;
    if (target_weights.empty()) {
      std::memcpy(dst, src, stride * sizeof(score_t));
      return;
    }
    const score_t scale = static_cast<score_t>(std::sqrt(target_weights[static_cast<size_t>(t)]));
    (*plane_scales)[static_cast<size_t>(k)] = scale;
#pragma omp parallel for num_threads(threads) schedule(static) if (num_data >= 2048)
    for (data_size_t i = 0; i < num_data; ++i) {
      dst[i] = src[i] * scale;
    }
  };
  const auto copy_selected = [&](const std::vector<int>& selected) {
    for (int k = 0; k < K; ++k) {
      copy_target_plane(k, selected[static_cast<size_t>(k)]);
    }
    if (plan.hessian_planes > 0) {
      std::vector<int> sources;
      *plane_hessian = AssignHessianPlanes(plan.hessian_group, plan.hessian_planes, selected, &sources);
      for (int d = 0; d < plan.hessian_planes; ++d) {
        score_t* dst = g_dst + static_cast<size_t>(K + d) * stride;
        const int t = sources[static_cast<size_t>(d)];
        if (t < 0) {
          std::fill_n(dst, stride, static_cast<score_t>(0.0f));
        } else {
          std::memcpy(dst, full_hessians + static_cast<size_t>(t) * stride, stride * sizeof(score_t));
        }
      }
    }
  };
  if (plan.sketch_method == SketchMethod::kNone) {
    std::vector<int> all_targets(static_cast<size_t>(T));
    std::iota(all_targets.begin(), all_targets.end(), 0);
    copy_selected(all_targets);
    *out_grad_ptr = g_dst;
    return;
  }

  uint64_t rng_state = (static_cast<uint64_t>(static_cast<uint32_t>(config->seed)) << 32) ^
                       ((*sketch_iter) * 0x9E3779B97F4A7C15ULL) ^ 0xD1B54A32D192ED03ULL;
  ++(*sketch_iter);

  if (plan.sketch_method == SketchMethod::kTopK) {
    std::vector<double> energies(static_cast<size_t>(T), 0.0);
#pragma omp parallel for num_threads(num_threads) schedule(static) if (T >= 4 && root_cnt >= 512)
    for (int t = 0; t < T; ++t) {
      const score_t* g_plane = full_gradients + static_cast<size_t>(t) * stride;
      double e = 0.0;
      for (data_size_t j = 0; j < root_cnt; ++j) {
        const double g = static_cast<double>(g_plane[root_indices[j]]);
        e += g * g;
      }
      energies[static_cast<size_t>(t)] = target_weights.empty() ? e : target_weights[static_cast<size_t>(t)] * e;
    }
    std::vector<int> selected(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
      selected[static_cast<size_t>(t)] = t;
    }
    std::partial_sort(selected.begin(), selected.begin() + K, selected.end(),
                      [&energies](int a, int b) {
                        const double ea = energies[static_cast<size_t>(a)];
                        const double eb = energies[static_cast<size_t>(b)];
                        return (ea != eb) ? (ea > eb) : (a < b);
                      });
    selected.resize(static_cast<size_t>(K));
    std::sort(selected.begin(), selected.end());
    copy_selected(selected);
  } else if (plan.sketch_method == SketchMethod::kRandomSample) {
    const std::vector<int> selected = SampleSketchTargets(T, K, plan.sampling_weights, &rng_state);
    copy_selected(selected);
  } else {
    // SketchBoost RandomProjection: Rademacher (+/- 1 / sqrt(K)) T x K matrix.
    const size_t proj_elems = static_cast<size_t>(T) * static_cast<size_t>(K);
    std::vector<float> proj(proj_elems);
    const float scale = 1.0f / std::sqrt(static_cast<float>(K));
    uint64_t bits = 0;
    int bits_left = 0;
    for (size_t idx = 0; idx < proj_elems; ++idx) {
      if (bits_left == 0) {
        bits = SplitMix64(&rng_state);
        bits_left = 64;
      }
      proj[idx] = (bits & 1ULL) ? scale : -scale;
      bits >>= 1;
      --bits_left;
    }
    if (T >= 2) {
      for (int k = 0; k < K; ++k) {
        const float first = proj[static_cast<size_t>(k)];
        bool all_same = true;
        for (int t = 1; t < T; ++t) {
          if (proj[static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(k)] != first) {
            all_same = false;
            break;
          }
        }
        if (all_same) {
          const int flip_t = static_cast<int>(SplitMix64(&rng_state) % static_cast<uint64_t>(T));
          proj[static_cast<size_t>(flip_t) * static_cast<size_t>(K) + static_cast<size_t>(k)] = -first;
        }
      }
    }
    if (!target_weights.empty()) {
      for (size_t idx = 0; idx < proj_elems; ++idx) {
        proj[idx] *= static_cast<float>(std::sqrt(target_weights[idx / static_cast<size_t>(K)]));
      }
    }
#pragma omp parallel for num_threads(num_threads) schedule(static, 256) if (num_data >= 1024)
    for (data_size_t row = 0; row < num_data; ++row) {
      double acc[16];
      for (int k = 0; k < K; ++k) {
        acc[k] = 0.0;
      }
      for (int t = 0; t < T; ++t) {
        const double g = static_cast<double>(
            full_gradients[static_cast<size_t>(t) * stride + static_cast<size_t>(row)]);
        const float* p_row = proj.data() + static_cast<size_t>(t) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
          acc[k] += g * static_cast<double>(p_row[k]);
        }
      }
      for (int k = 0; k < K; ++k) {
        g_dst[static_cast<size_t>(k) * stride + static_cast<size_t>(row)] = static_cast<score_t>(acc[k]);
      }
    }
  }
  *out_grad_ptr = g_dst;
}

/*!
 * \brief Find best vector-leaf split for one feature histogram [num_bin * (K + 1)],
 *        where entry b stores [hess, grad_0, ..., grad_{K-1}].
 */
inline void FindBestSplitForFeature(
    const Dataset* train_data,
    const Config* config,
    int inner_fidx,
    int K,
    const double* feat_hist,
    const double* parent_grad,
    double parent_hess_raw,
    data_size_t num_data,
    double min_gain_shift,
    VectorSplitCandidate* out,
    double extra_l2 = 0.0,
    double quant_hess_scale = 0.0) {
  out->gain = kMinScore;
  out->inner_feature = inner_fidx;
  out->real_feature = train_data->RealFeatureIndex(inner_fidx);

  const BinMapper* mapper = train_data->FeatureBinMapper(inner_fidx);
  const int num_bin = mapper->num_bin();
  if (num_bin <= 1) {
    return;
  }
  const int stride = K + 1;
  const bool quantized_int_hess = quant_hess_scale > 0.0;
  const double hess_scale = quantized_int_hess ? quant_hess_scale : 1.0;
  const double parent_hess_scaled = parent_hess_raw * hess_scale;
  const double sum_hessians = parent_hess_scaled + 2.0 * static_cast<double>(kEpsilon);
  const double cnt_factor_units = quantized_int_hess
      ? (parent_hess_raw > 0.0 ? static_cast<double>(num_data) / parent_hess_raw : 0.0)
      : (static_cast<double>(num_data) / sum_hessians);
  const auto bin_count = [cnt_factor_units](double h_units) -> data_size_t {
    return static_cast<data_size_t>(Common::RoundInt(h_units * cnt_factor_units));
  };
  const data_size_t min_data_in_leaf = config->min_data_in_leaf;
  const double min_sum_hessian_in_leaf = config->min_sum_hessian_in_leaf;
  const double lambda_l2 = config->lambda_l2 + extra_l2;
  const double eps = static_cast<double>(kEpsilon);
  const double feature_penalty =
      (!config->feature_contri.empty() &&
       static_cast<size_t>(out->real_feature) < config->feature_contri.size())
          ? config->feature_contri[static_cast<size_t>(out->real_feature)]
          : 1.0;

  if (mapper->bin_type() == BinType::CategoricalBin) {
    const bool is_one_hot = (num_bin <= config->max_cat_to_onehot);
    if (is_one_hot) {
      double best_gain = min_gain_shift;
      int best_bin = -1;
      for (int b = 1; b < num_bin; ++b) {
        const double* row = feat_hist + static_cast<size_t>(b) * static_cast<size_t>(stride);
        const double hess_units = row[0];
        const double hess = hess_units * hess_scale;
        const data_size_t cnt = bin_count(hess_units);
        if (cnt < min_data_in_leaf || hess < min_sum_hessian_in_leaf) {
          continue;
        }
        const data_size_t other_cnt = num_data - cnt;
        if (other_cnt < min_data_in_leaf) {
          continue;
        }
        const double sum_other_hess = sum_hessians - hess - eps;
        if (sum_other_hess < min_sum_hessian_in_leaf) {
          continue;
        }
        const double other_denom = sum_other_hess + lambda_l2;
        const double bin_denom = (hess + eps) + lambda_l2;
        const double inv_other = 1.0 / other_denom;
        const double inv_bin = 1.0 / bin_denom;
        double current_gain = 0.0;
        for (int k = 0; k < K; ++k) {
          const double g = row[1 + k];
          const double go = parent_grad[k] - g;
          current_gain += (go * go) * inv_other + (g * g) * inv_bin;
        }
        if (current_gain > best_gain) {
          best_gain = current_gain;
          best_bin = b;
        }
      }
      if (best_bin >= 0) {
        const double* row = feat_hist + static_cast<size_t>(best_bin) * static_cast<size_t>(stride);
        const double lh_units = row[0];
        const double lh = lh_units * hess_scale;
        const data_size_t lc = bin_count(lh_units);
        const double rh_units = std::max(0.0, parent_hess_raw - lh_units);
        const data_size_t rc = quantized_int_hess ? (num_data - lc) : bin_count(sum_hessians - lh);
        out->gain = (best_gain - min_gain_shift) * feature_penalty;
        out->is_categorical = true;
        out->is_one_hot = true;
        out->default_left = false;
        out->cat_threshold.assign(1, static_cast<uint32_t>(best_bin));
        out->left_sum_hessian = lh;
        out->right_sum_hessian = std::max(0.0, parent_hess_scaled - lh);
        out->left_sum_hessian_int = lh_units;
        out->right_sum_hessian_int = rh_units;
        out->left_count = lc;
        out->right_count = rc;
        out->left_sum_grad.resize(static_cast<size_t>(K));
        out->right_sum_grad.resize(static_cast<size_t>(K));
        for (int k = 0; k < K; ++k) {
          out->left_sum_grad[static_cast<size_t>(k)] = row[1 + k];
          out->right_sum_grad[static_cast<size_t>(k)] = parent_grad[k] - row[1 + k];
        }
      }
      return;
    }

    // Many-vs-many sorted by the first principal direction of per-category
    // regularized mean gradients v_c[k] = g_c[k] / (h_c + cat_smooth).
    const double cat_smooth = config->cat_smooth;
    const double l2 = lambda_l2 + config->cat_l2;
    const int max_cat_threshold = config->max_cat_threshold;
    const int min_data_per_group = config->min_data_per_group;

    std::vector<std::pair<double, int>> sorted_bins;
    sorted_bins.reserve(static_cast<size_t>(num_bin));
    std::vector<double> bin_vals;
    bin_vals.reserve(static_cast<size_t>(num_bin) * static_cast<size_t>(K));
    for (int b = 1; b < num_bin; ++b) {
      const double* row = feat_hist + static_cast<size_t>(b) * static_cast<size_t>(stride);
      const double hess_units = row[0];
      const double hess = hess_units * hess_scale;
      if (bin_count(hess_units) >= cat_smooth && (hess + cat_smooth) > 0.0) {
        const double denom = hess + cat_smooth;
        for (int k = 0; k < K; ++k) {
          bin_vals.push_back(row[1 + k] / denom);
        }
        sorted_bins.emplace_back(0.0, b);
      }
    }
    const int used_bin = static_cast<int>(sorted_bins.size());
    if (used_bin == 0) {
      return;
    }
    ComputeVectorCatSortKeysCPU(bin_vals.data(), used_bin, K, &sorted_bins);
    std::stable_sort(sorted_bins.begin(), sorted_bins.end(),
                     [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
                       const bool an = std::isnan(a.first);
                       const bool bn = std::isnan(b.first);
                       if (an != bn) {
                         return !an;
                       }
                       if (an && bn) {
                         return false;
                       }
                       return a.first < b.first;
                     });
    const int num_cat_thresholds = std::min(used_bin, std::min(max_cat_threshold, (used_bin + 1) / 2));

    double best_gain = min_gain_shift;
    int best_dir = 0;
    int best_idx = -1;
    double best_lh = 0.0;
    double best_lh_units = 0.0;
    data_size_t best_lc = 0;
    double left_g[16];
    double best_left_g[16];

    for (int dir = 0; dir < 2; ++dir) {
      double sum_lh = eps;
      double sum_lh_units = 0.0;
      data_size_t lc = 0;
      data_size_t last_accepted_lc = 0;
      for (int k = 0; k < K; ++k) {
        left_g[k] = 0.0;
      }
      for (int j = 0; j < num_cat_thresholds; ++j) {
        const int b = (dir == 0) ? sorted_bins[static_cast<size_t>(j)].second
                                 : sorted_bins[static_cast<size_t>(used_bin - 1 - j)].second;
        const double* row = feat_hist + static_cast<size_t>(b) * static_cast<size_t>(stride);
        const double h_units = row[0];
        sum_lh_units += h_units;
        sum_lh = quantized_int_hess ? (sum_lh_units * hess_scale + eps) : (sum_lh + h_units);
        lc += bin_count(h_units);
        for (int k = 0; k < K; ++k) {
          left_g[k] += row[1 + k];
        }
        if (lc < min_data_in_leaf || sum_lh < min_sum_hessian_in_leaf) {
          continue;
        }
        const data_size_t rc = num_data - lc;
        if (rc < min_data_in_leaf || rc < min_data_per_group) {
          break;
        }
        const double sum_rh = sum_hessians - sum_lh;
        if (sum_rh < min_sum_hessian_in_leaf) {
          break;
        }
        if (lc - last_accepted_lc < min_data_per_group) {
          continue;
        }
        last_accepted_lc = lc;
        const double inv_ld = 1.0 / (sum_lh + l2);
        const double inv_rd = 1.0 / (sum_rh + l2);
        double current_gain = 0.0;
        for (int k = 0; k < K; ++k) {
          const double gl = left_g[k];
          const double gr = parent_grad[k] - gl;
          current_gain += (gl * gl) * inv_ld + (gr * gr) * inv_rd;
        }
        if (current_gain > best_gain) {
          best_gain = current_gain;
          best_dir = dir;
          best_idx = j;
          best_lh = sum_lh;
          best_lh_units = sum_lh_units;
          best_lc = lc;
          for (int k = 0; k < K; ++k) {
            best_left_g[k] = left_g[k];
          }
        }
      }
    }
    if (best_idx >= 0) {
      out->gain = (best_gain - min_gain_shift) * feature_penalty;
      out->is_categorical = true;
      out->is_one_hot = false;
      out->default_left = false;
      out->cat_threshold.resize(static_cast<size_t>(best_idx + 1));
      for (int j = 0; j <= best_idx; ++j) {
        const int b = (best_dir == 0) ? sorted_bins[static_cast<size_t>(j)].second
                                      : sorted_bins[static_cast<size_t>(used_bin - 1 - j)].second;
        out->cat_threshold[static_cast<size_t>(j)] = static_cast<uint32_t>(b);
      }
      out->left_sum_hessian = std::max(0.0, best_lh - eps);
      out->right_sum_hessian = std::max(0.0, sum_hessians - best_lh - eps);
      out->left_sum_hessian_int = best_lh_units;
      out->right_sum_hessian_int = std::max(0.0, parent_hess_raw - best_lh_units);
      out->left_count = best_lc;
      out->right_count = num_data - best_lc;
      out->left_sum_grad.resize(static_cast<size_t>(K));
      out->right_sum_grad.resize(static_cast<size_t>(K));
      for (int k = 0; k < K; ++k) {
        out->left_sum_grad[static_cast<size_t>(k)] = best_left_g[k];
        out->right_sum_grad[static_cast<size_t>(k)] = parent_grad[k] - best_left_g[k];
      }
    }
    return;
  }

  // Numerical feature scan matching LightGBM / CUDABestSplitFinder exact missing-value directions.
  const MissingType missing_type = mapper->missing_type();
  const int default_bin = static_cast<int>(mapper->GetDefaultBin());

  double best_gain = min_gain_shift;
  int best_thr = -1;
  bool best_default_left = true;
  double best_lh = 0.0;
  double best_rh = 0.0;
  double best_lh_units = 0.0;
  double best_rh_units = 0.0;
  data_size_t best_lc = 0;
  data_size_t best_rc = 0;
  double best_lg[16];
  double best_rg[16];

  auto run_forward = [&](bool default_left, bool skip_default_bin) {
    double sum_lh = eps;
    double sum_lh_units = 0.0;
    data_size_t lc = 0;
    double lg[16];
    for (int k = 0; k < K; ++k) {
      lg[k] = 0.0;
    }
    for (int b = 0; b <= num_bin - 2; ++b) {
      if (skip_default_bin && b == default_bin) {
        continue;
      }
      const double* row = feat_hist + static_cast<size_t>(b) * static_cast<size_t>(stride);
      const double h_units = row[0];
      sum_lh_units += h_units;
      sum_lh = quantized_int_hess ? (sum_lh_units * hess_scale + eps) : (sum_lh + h_units);
      lc += bin_count(h_units);
      for (int k = 0; k < K; ++k) {
        lg[k] += row[1 + k];
      }
      if (lc < min_data_in_leaf || sum_lh < min_sum_hessian_in_leaf) {
        continue;
      }
      const data_size_t rc = num_data - lc;
      if (rc < min_data_in_leaf) {
        break;
      }
      const double sum_rh = sum_hessians - sum_lh;
      if (sum_rh < min_sum_hessian_in_leaf) {
        break;
      }
      const double inv_ld = 1.0 / (sum_lh + lambda_l2);
      const double inv_rd = 1.0 / (sum_rh + lambda_l2);
      double current_gain = 0.0;
      for (int k = 0; k < K; ++k) {
        const double gr = parent_grad[k] - lg[k];
        current_gain += (lg[k] * lg[k]) * inv_ld + (gr * gr) * inv_rd;
      }
      if (current_gain > best_gain) {
        best_gain = current_gain;
        best_thr = b;
        best_default_left = default_left;
        best_lh = std::max(0.0, sum_lh - eps);
        best_rh = std::max(0.0, sum_rh - eps);
        best_lh_units = sum_lh_units;
        best_rh_units = std::max(0.0, parent_hess_raw - sum_lh_units);
        best_lc = lc;
        best_rc = rc;
        for (int k = 0; k < K; ++k) {
          best_lg[k] = lg[k];
          best_rg[k] = parent_grad[k] - lg[k];
        }
      }
    }
  };

  auto run_reverse = [&](bool default_left, bool skip_default_bin, bool na_as_missing) {
    double sum_rh = eps;
    double sum_rh_units = 0.0;
    data_size_t rc = 0;
    double rg[16];
    for (int k = 0; k < K; ++k) {
      rg[k] = 0.0;
    }
    const int b_start = num_bin - 1 - (na_as_missing ? 1 : 0);
    for (int b = b_start; b >= 1; --b) {
      if (skip_default_bin && b == default_bin) {
        continue;
      }
      const double* row = feat_hist + static_cast<size_t>(b) * static_cast<size_t>(stride);
      const double h_units = row[0];
      sum_rh_units += h_units;
      sum_rh = quantized_int_hess ? (sum_rh_units * hess_scale + eps) : (sum_rh + h_units);
      rc += bin_count(h_units);
      for (int k = 0; k < K; ++k) {
        rg[k] += row[1 + k];
      }
      if (rc < min_data_in_leaf || sum_rh < min_sum_hessian_in_leaf) {
        continue;
      }
      const data_size_t lc = num_data - rc;
      if (lc < min_data_in_leaf) {
        break;
      }
      const double sum_lh = sum_hessians - sum_rh;
      if (sum_lh < min_sum_hessian_in_leaf) {
        break;
      }
      const double inv_ld = 1.0 / (sum_lh + lambda_l2);
      const double inv_rd = 1.0 / (sum_rh + lambda_l2);
      double current_gain = 0.0;
      for (int k = 0; k < K; ++k) {
        const double gl = parent_grad[k] - rg[k];
        current_gain += (gl * gl) * inv_ld + (rg[k] * rg[k]) * inv_rd;
      }
      if (current_gain > best_gain) {
        best_gain = current_gain;
        best_thr = b - 1;
        best_default_left = default_left;
        best_lh = std::max(0.0, sum_lh - eps);
        best_rh = std::max(0.0, sum_rh - eps);
        best_lh_units = std::max(0.0, parent_hess_raw - sum_rh_units);
        best_rh_units = sum_rh_units;
        best_lc = lc;
        best_rc = rc;
        for (int k = 0; k < K; ++k) {
          best_lg[k] = parent_grad[k] - rg[k];
          best_rg[k] = rg[k];
        }
      }
    }
  };

  if (missing_type == MissingType::None) {
    run_reverse(/*default_left=*/true, /*skip_default_bin=*/false, /*na_as_missing=*/false);
  } else if (missing_type == MissingType::Zero) {
    run_reverse(/*default_left=*/true, /*skip_default_bin=*/true, /*na_as_missing=*/false);
    run_forward(/*default_left=*/false, /*skip_default_bin=*/true);
  } else {
    // MissingType::NaN: NaN lives in bin num_bin - 1.
    run_reverse(/*default_left=*/true, /*skip_default_bin=*/false, /*na_as_missing=*/true);
    run_forward(/*default_left=*/false, /*skip_default_bin=*/false);
  }

  if (best_thr >= 0) {
    out->gain = (best_gain - min_gain_shift) * feature_penalty;
    out->is_categorical = false;
    out->threshold = static_cast<uint32_t>(best_thr);
    out->default_left = best_default_left;
    out->left_sum_hessian = best_lh;
    out->right_sum_hessian = best_rh;
    out->left_sum_hessian_int = best_lh_units;
    out->right_sum_hessian_int = best_rh_units;
    out->left_count = best_lc;
    out->right_count = best_rc;
    out->left_sum_grad.assign(best_lg, best_lg + K);
    out->right_sum_grad.assign(best_rg, best_rg + K);
  }
}

/*!
 * \brief Exact full-T Newton leaf refit on CPU matching VectorRefitFullLeafValuesKernel.
 */
inline void RefitFullVectorLeavesCPU(
    Tree* tree,
    const DataPartition* data_partition,
    const Config* config,
    const score_t* full_gradients,
    const score_t* full_hessians,
    data_size_t num_data,
    int full_targets,
    double min_sum_hessian) {
  const int num_leaves = tree->num_leaves();
  const size_t stride = static_cast<size_t>(num_data);
  const double l1 = config->lambda_l1;
  const double l2 = config->lambda_l2;
  const double max_delta = config->max_delta_step;
  const double min_denom = std::max(min_sum_hessian, static_cast<double>(kEpsilon));
  const int num_threads = OMP_NUM_THREADS();
  const size_t total_jobs = static_cast<size_t>(num_leaves) * static_cast<size_t>(full_targets);

  std::vector<double> out_vals(total_jobs, 0.0);
#pragma omp parallel for num_threads(num_threads) schedule(static) if (total_jobs >= 4 && num_data >= 256)
  for (int64_t job = 0; job < static_cast<int64_t>(total_jobs); ++job) {
    const int leaf = static_cast<int>(job / static_cast<int64_t>(full_targets));
    const int t = static_cast<int>(job % static_cast<int64_t>(full_targets));
    data_size_t cnt = 0;
    const data_size_t* idx = data_partition->GetIndexOnLeaf(leaf, &cnt);
    const score_t* g_plane = full_gradients + static_cast<size_t>(t) * stride;
    const score_t* h_plane = full_hessians + static_cast<size_t>(t) * stride;
    double sum_g = 0.0;
    double sum_h = 0.0;
    for (data_size_t j = 0; j < cnt; ++j) {
      const data_size_t row = idx[j];
      sum_g += static_cast<double>(g_plane[row]);
      sum_h += static_cast<double>(h_plane[row]);
    }
    double out = 0.0;
    if (cnt > 0 && sum_h > 0.0) {
      double reg_g = sum_g;
      if (l1 > 0.0) {
        if (reg_g > l1) {
          reg_g -= l1;
        } else if (reg_g < -l1) {
          reg_g += l1;
        } else {
          reg_g = 0.0;
        }
      }
      const double denom = std::max(sum_h + l2, min_denom);
      out = -reg_g / denom;
      if (max_delta > 0.0) {
        if (out > max_delta) {
          out = max_delta;
        } else if (out < -max_delta) {
          out = -max_delta;
        }
      }
    }
    out_vals[static_cast<size_t>(job)] = out;
  }

  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    for (int t = 0; t < full_targets; ++t) {
      tree->SetLeafOutput(leaf, t, out_vals[static_cast<size_t>(leaf) * static_cast<size_t>(full_targets) +
                                            static_cast<size_t>(t)]);
    }
  }
}

}  // namespace vector_leaf_cpu

}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_SERIAL_VECTOR_LEAF_HPP_
