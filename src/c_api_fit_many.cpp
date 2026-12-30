/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif  // USE_CUDA

#include <Falcata/c_api.h>
#include <Falcata/fit_many.h>
#include <Falcata/utils/log.h>
#ifdef USE_CUDA
#include <Falcata/cuda/cuda_driver_shim.hpp>
#endif  // USE_CUDA
#ifdef USE_METAL
#include "metal/metal_context.hpp"
#endif  // USE_METAL

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "c_api_internal.hpp"

using Falcata::BinMatrixFitMany;
using Falcata::ComputeFitManyModelSetSerializedBytes;
using Falcata::DeserializeFitManyModelSet;
using Falcata::ExportFitManyPaths;
using Falcata::FitManyBatchInput;
using Falcata::FitManyBinnedMatrix;
using Falcata::FitManyExportedPaths;
using Falcata::FitManyModelSet;
using Falcata::FitManyOutput;
using Falcata::FitManyParams;
using Falcata::FLC_APIHandleException;
using Falcata::GeneralizedRITInteraction;
using Falcata::Log;
using Falcata::PredictFitManyModelSet;
using Falcata::RunFitManyCPU;
using Falcata::RunGeneralizedRIT;
using Falcata::SerializeFitManyModelSet;
#ifdef USE_CUDA
using Falcata::RunFitManyCUDA;
#endif  // USE_CUDA
#ifdef USE_METAL
using Falcata::RunFitManyMetal;
#endif  // USE_METAL

namespace {

void DispatchFitManyBackend(const char* api_name,
                            const FitManyBinnedMatrix& binned,
                            const FitManyBatchInput& input,
                            const FitManyParams& params,
                            FitManyOutput* output) {
  if (params.learner_type != Falcata::kFitManyLearnerGBDT &&
      params.learner_type != Falcata::kFitManyLearnerRF &&
      params.learner_type != Falcata::kFitManyLearnerExtraTrees) {
    Log::Fatal("%s: invalid learner_type %d (expected 0=gbdt, 1=rf, 2=extra_trees).",
               api_name, params.learner_type);
  }
  if (input.task_types != nullptr) {
    for (int32_t t = 0; t < input.n_models; ++t) {
      const int32_t task = input.task_types[t];
      if (task != Falcata::kFitManyTaskRegression && task != Falcata::kFitManyTaskBinary) {
        Log::Fatal("%s: invalid task_type %d at model %d (expected 0=regression, 1=binary).",
                   api_name, task, t);
      }
      if (task != Falcata::kFitManyTaskBinary || input.y == nullptr) {
        continue;
      }
      const size_t n = static_cast<size_t>(binned.n_rows);
      const float* y = input.y + static_cast<size_t>(t) * n;
      const bool has_weights = input.row_weights_mode == 1 || input.row_weights_mode == 2;
      const float* weights = has_weights ? input.row_weights : nullptr;
      if (weights != nullptr && input.row_weights_mode == 2) {
        weights += static_cast<size_t>(t) * n;
      }
      for (size_t r = 0; r < n; ++r) {
        // training skips rows without a finite label or a positive weight
        if ((y[r] < 0.0f || y[r] > 1.0f) && std::isfinite(y[r]) && (weights == nullptr || weights[r] > 0.0f)) {
          Log::Fatal("Binary labels must be 0 or 1, but target %d has the label %g.", t, y[r]);
        }
      }
    }
  }
  const int32_t device_type = params.device_type;
  bool use_cuda = false;
  bool use_metal = false;
  if (device_type == 2) {
#ifdef USE_CUDA
    if (const char* missing = Falcata::CudaDriverShim::MissingDriverMessage()) {
      Log::Fatal("%s", missing);
    }
    use_cuda = true;
#else
    Log::Fatal("%s: device_type=cuda requested but Falcata was built without USE_CUDA.", api_name);
#endif  // USE_CUDA
  } else if (device_type == 3) {
#ifdef USE_METAL
    if (!Falcata::metal::HasMetalDevice()) {
      Log::Fatal("%s: device_type=metal requested but no Metal GPU device is available.", api_name);
    }
    use_metal = true;
#else
    Log::Fatal("%s: device_type=metal requested but Falcata was built without USE_METAL.", api_name);
#endif  // USE_METAL
  } else if (device_type == 0) {
#ifdef USE_CUDA
    int dev_cnt = 0;
    if (Falcata::CudaDriverShim::MissingDriverMessage() == nullptr &&
        cudaGetDeviceCount(&dev_cnt) == cudaSuccess && dev_cnt > 0) {
      use_cuda = true;
    }
#endif  // USE_CUDA
#ifdef USE_METAL
    if (!use_cuda && Falcata::metal::HasMetalDevice() && params.n_estimators > 0 && input.n_models >= 8) {
      const int64_t work = static_cast<int64_t>(input.n_models) *
                           static_cast<int64_t>(binned.n_rows) *
                           static_cast<int64_t>(params.n_estimators);
      const int32_t eff_depth = std::max<int32_t>(1, std::min<int32_t>(params.max_depth, 10));
      const int64_t max_lvl_nodes = int64_t{1} << (eff_depth - 1);
      const int64_t single_slot_lvl_work =
          static_cast<int64_t>(binned.n_rows) * static_cast<int64_t>(binned.n_features) * max_lvl_nodes;
      if (work >= 1000000LL && single_slot_lvl_work <= 500000000LL) {
        bool extreme_scale = false;
        if (input.y != nullptr) {
          const size_t total_y = static_cast<size_t>(input.n_models) * static_cast<size_t>(binned.n_rows);
          const size_t step = std::max<size_t>(1, total_y / 4096);
          for (size_t i = 0; i < total_y; i += step) {
            const float v = input.y[i];
            if (std::isfinite(v) && std::fabs(v) > 1e15f) {
              extreme_scale = true;
              break;
            }
          }
        }
        if (!extreme_scale && input.row_weights != nullptr && input.row_weights_mode != 0) {
          const size_t total_w = (input.row_weights_mode == 2)
                                     ? static_cast<size_t>(input.n_models) * static_cast<size_t>(binned.n_rows)
                                     : static_cast<size_t>(binned.n_rows);
          const size_t step = std::max<size_t>(1, total_w / 4096);
          for (size_t i = 0; i < total_w; i += step) {
            const float w = input.row_weights[i];
            if (std::isfinite(w) && std::fabs(w) > 1e12f) {
              extreme_scale = true;
              break;
            }
          }
        }
        if (!extreme_scale) {
          use_metal = true;
        }
      }
    }
#endif  // USE_METAL
  }

  if (use_cuda) {
#ifdef USE_CUDA
    RunFitManyCUDA(binned, input, params, output);
#endif  // USE_CUDA
  } else if (use_metal) {
#ifdef USE_METAL
    RunFitManyMetal(binned, input, params, output);
#endif  // USE_METAL
  } else {
    RunFitManyCPU(binned, input, params, output);
  }
}

}  // namespace

int FLC_FitManyBinnedCreate(const float* x_row_major,
                            int32_t n_rows,
                            int32_t n_features,
                            int32_t max_bin,
                            int32_t num_threads,
                            FitManyBinnedHandle* out_handle) {
  API_BEGIN();
  if (out_handle == nullptr) {
    Log::Fatal("FLC_FitManyBinnedCreate: out_handle cannot be null.");
  }
  auto binned = std::make_unique<FitManyBinnedMatrix>();
  BinMatrixFitMany(x_row_major, n_rows, n_features, max_bin, num_threads, binned.get());
  *out_handle = binned.release();
  API_END();
}

int FLC_FitManyBinnedFree(FitManyBinnedHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<FitManyBinnedMatrix*>(handle);
  API_END();
}

int FLC_FitManyRun(FitManyBinnedHandle binned_handle,
                   int32_t n_models,
                   const float* y_model_major,
                   const int32_t* task_types,
                   const uint32_t* seeds,
                   const int32_t* feature_mask_indptr,
                   const int32_t* feature_mask_indices,
                   const int32_t* exclude_feature,
                   int32_t n_features_out,
                   const uint32_t* perm_seeds,
                   int32_t row_weights_mode,
                   const float* row_weights,
                   int32_t n_test,
                   const float* x_test,
                   int32_t learner_type,
                   int32_t n_estimators,
                   int32_t max_depth,
                   int32_t min_child_samples,
                   double learning_rate,
                   double reg_lambda,
                   double min_split_gain,
                   double subsample,
                   int32_t bootstrap,
                   double max_features,
                   int32_t early_stopping_window,
                   int32_t device_type,
                   int32_t gpu_device_id,
                   int32_t num_threads,
                   int32_t keep_models,
                   int32_t max_active_slots,
                   double* out_importances_gain,
                   double* out_importances_gain_raw,
                   double* out_importances_split,
                   int32_t* out_n_iters,
                   double* out_oob_preds,
                   double* out_train_preds,
                   double* out_test_preds,
                   double* out_peak_gpu_mb,
                   FitManyModelHandle* out_model_handle) {
  API_BEGIN();
  if (binned_handle == nullptr) {
    Log::Fatal("FLC_FitManyRun: binned_handle cannot be null.");
  }
  const auto* binned = reinterpret_cast<const FitManyBinnedMatrix*>(binned_handle);

  FitManyBatchInput input;
  input.n_models = n_models;
  input.y = y_model_major;
  input.task_types = task_types;
  input.seeds = seeds;
  input.feature_mask_indptr = feature_mask_indptr;
  input.feature_mask_indices = feature_mask_indices;
  input.exclude_feature = exclude_feature;
  input.n_features_out = n_features_out;
  input.perm_seeds = perm_seeds;
  input.row_weights_mode = row_weights_mode;
  input.row_weights = row_weights;
  input.n_test = n_test;
  input.x_test = x_test;

  FitManyParams params;
  params.learner_type = learner_type;
  params.n_estimators = n_estimators;
  params.max_depth = max_depth;
  params.min_child_samples = min_child_samples;
  params.learning_rate = learning_rate;
  params.reg_lambda = reg_lambda;
  params.min_split_gain = min_split_gain;
  params.subsample = subsample;
  params.bootstrap = bootstrap;
  params.max_features = max_features;
  params.early_stopping_window = early_stopping_window;
  params.device_type = device_type;
  params.gpu_device_id = gpu_device_id;
  params.num_threads = num_threads;
  params.keep_models = keep_models;
  params.max_active_slots = max_active_slots;

  FitManyOutput output;
  output.importances_gain = out_importances_gain;
  output.importances_gain_raw = out_importances_gain_raw;
  output.importances_split = out_importances_split;
  output.n_iters = out_n_iters;
  output.out_oob_preds = out_oob_preds;
  output.out_train_preds = out_train_preds;
  output.out_test_preds = out_test_preds;
  output.out_peak_gpu_mb = out_peak_gpu_mb;

  DispatchFitManyBackend("FLC_FitManyRun", *binned, input, params, &output);

  if (out_model_handle != nullptr) {
    *out_model_handle = output.kept_models.release();
  }
  API_END();
}

int FLC_FitManyModelPredict(FitManyModelHandle model_handle,
                            const float* x_row_major,
                            int32_t n_rows,
                            int32_t raw_score,
                            int32_t num_threads,
                            double* out_preds) {
  API_BEGIN();
  if (model_handle == nullptr) {
    Log::Fatal("FLC_FitManyModelPredict: model_handle cannot be null.");
  }
  const auto* mset = reinterpret_cast<const FitManyModelSet*>(model_handle);
  PredictFitManyModelSet(*mset, x_row_major, n_rows, raw_score, num_threads, out_preds);
  API_END();
}

int FLC_FitManyModelSaveToBuffer(FitManyModelHandle model_handle,
                                 int64_t buffer_len,
                                 int64_t* out_len,
                                 char* out_buffer) {
  API_BEGIN();
  if (model_handle == nullptr || out_len == nullptr || buffer_len < 0) {
    Log::Fatal("FLC_FitManyModelSaveToBuffer: needs model_handle, out_len, and buffer_len >= 0.");
  }
  const auto* mset = reinterpret_cast<const FitManyModelSet*>(model_handle);
  const size_t req = ComputeFitManyModelSetSerializedBytes(*mset);
  *out_len = static_cast<int64_t>(req);
  if (buffer_len > 0) {
    if (out_buffer == nullptr || static_cast<uint64_t>(buffer_len) < req) {
      Log::Fatal("FLC_FitManyModelSaveToBuffer: out_buffer is NULL or smaller than out_len.");
    }
    std::string bytes;
    SerializeFitManyModelSet(*mset, &bytes);
    std::memcpy(out_buffer, bytes.data(), bytes.size());
  }
  API_END();
}

int FLC_FitManyModelLoadFromBuffer(const char* buffer,
                                   int64_t buffer_len,
                                   FitManyModelHandle* out_handle) {
  API_BEGIN();
  if (out_handle == nullptr || buffer_len < 0) {
    Log::Fatal("FLC_FitManyModelLoadFromBuffer: needs out_handle and buffer_len >= 0.");
  }
  std::unique_ptr<FitManyModelSet> mset;
  DeserializeFitManyModelSet(buffer, static_cast<size_t>(buffer_len), &mset);
  *out_handle = mset.release();
  API_END();
}

int FLC_FitManyModelGetInfo(FitManyModelHandle model_handle,
                            int32_t* out_n_models,
                            int32_t* out_n_features,
                            int32_t* out_learner_type,
                            int32_t* out_total_trees) {
  API_BEGIN();
  if (model_handle == nullptr) {
    Log::Fatal("FLC_FitManyModelGetInfo: model_handle cannot be null.");
  }
  const auto* mset = reinterpret_cast<const FitManyModelSet*>(model_handle);
  if (out_n_models != nullptr) {
    *out_n_models = mset->n_models;
  }
  if (out_n_features != nullptr) {
    *out_n_features = mset->n_features;
  }
  if (out_learner_type != nullptr) {
    *out_learner_type = mset->learner_type;
  }
  if (out_total_trees != nullptr) {
    *out_total_trees = static_cast<int32_t>(mset->trees.size());
  }
  API_END();
}

int FLC_FitManyModelFree(FitManyModelHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<FitManyModelSet*>(handle);
  API_END();
}

int FLC_FitManyRunWeighted(FitManyBinnedHandle binned_handle,
                           int32_t n_models,
                           const float* y_model_major,
                           const int32_t* task_types,
                           const uint32_t* seeds,
                           const int32_t* feature_mask_indptr,
                           const int32_t* feature_mask_indices,
                           const int32_t* exclude_feature,
                           int32_t n_features_out,
                           const uint32_t* perm_seeds,
                           int32_t row_weights_mode,
                           const float* row_weights,
                           int32_t n_test,
                           const float* x_test,
                           const double* feature_weights,
                           int32_t learner_type,
                           int32_t n_estimators,
                           int32_t max_depth,
                           int32_t min_child_samples,
                           double learning_rate,
                           double reg_lambda,
                           double min_split_gain,
                           double subsample,
                           int32_t bootstrap,
                           double max_features,
                           int32_t early_stopping_window,
                           int32_t device_type,
                           int32_t gpu_device_id,
                           int32_t num_threads,
                           int32_t keep_models,
                           int32_t max_active_slots,
                           double* out_importances_gain,
                           double* out_importances_gain_raw,
                           double* out_importances_split,
                           int32_t* out_n_iters,
                           double* out_oob_preds,
                           double* out_train_preds,
                           double* out_test_preds,
                           double* out_peak_gpu_mb,
                           FitManyModelHandle* out_model_handle) {
  API_BEGIN();
  if (binned_handle == nullptr) {
    Log::Fatal("FLC_FitManyRunWeighted: binned_handle cannot be null.");
  }
  const auto* binned = reinterpret_cast<const FitManyBinnedMatrix*>(binned_handle);

  FitManyBatchInput input;
  input.n_models = n_models;
  input.y = y_model_major;
  input.task_types = task_types;
  input.seeds = seeds;
  input.feature_mask_indptr = feature_mask_indptr;
  input.feature_mask_indices = feature_mask_indices;
  input.exclude_feature = exclude_feature;
  input.n_features_out = n_features_out;
  input.perm_seeds = perm_seeds;
  input.row_weights_mode = row_weights_mode;
  input.row_weights = row_weights;
  input.n_test = n_test;
  input.x_test = x_test;
  input.feature_weights = feature_weights;

  FitManyParams params;
  params.learner_type = learner_type;
  params.n_estimators = n_estimators;
  params.max_depth = max_depth;
  params.min_child_samples = min_child_samples;
  params.learning_rate = learning_rate;
  params.reg_lambda = reg_lambda;
  params.min_split_gain = min_split_gain;
  params.subsample = subsample;
  params.bootstrap = bootstrap;
  params.max_features = max_features;
  params.early_stopping_window = early_stopping_window;
  params.device_type = device_type;
  params.gpu_device_id = gpu_device_id;
  params.num_threads = num_threads;
  params.keep_models = keep_models;
  params.max_active_slots = max_active_slots;

  FitManyOutput output;
  output.importances_gain = out_importances_gain;
  output.importances_gain_raw = out_importances_gain_raw;
  output.importances_split = out_importances_split;
  output.n_iters = out_n_iters;
  output.out_oob_preds = out_oob_preds;
  output.out_train_preds = out_train_preds;
  output.out_test_preds = out_test_preds;
  output.out_peak_gpu_mb = out_peak_gpu_mb;

  DispatchFitManyBackend("FLC_FitManyRunWeighted", *binned, input, params, &output);

  if (out_model_handle != nullptr) {
    *out_model_handle = output.kept_models.release();
  }
  API_END();
}

int FLC_FitManyExportPaths(FitManyModelHandle model_handle,
                           int32_t* out_n_paths,
                           int32_t* out_total_entries,
                           int32_t* out_path_model_idx,
                           int32_t* out_path_tree_idx,
                           double* out_path_leaf_value,
                           int32_t* out_path_leaf_weight,
                           int32_t* out_path_indptr,
                           int32_t* out_path_features,
                           int8_t* out_path_signs) {
  API_BEGIN();
  if (model_handle == nullptr || out_n_paths == nullptr || out_total_entries == nullptr) {
    Log::Fatal("FLC_FitManyExportPaths: model_handle, out_n_paths, and out_total_entries cannot be null.");
  }
  const auto* mset = reinterpret_cast<const FitManyModelSet*>(model_handle);
  FitManyExportedPaths paths;
  ExportFitManyPaths(*mset, &paths);
  *out_n_paths = paths.n_paths;
  *out_total_entries = static_cast<int32_t>(paths.features.size());
  if (out_path_indptr != nullptr) {
    std::memcpy(out_path_indptr, paths.indptr.data(), paths.indptr.size() * sizeof(int32_t));
    if (paths.n_paths > 0) {
      if (out_path_model_idx != nullptr) {
        std::memcpy(out_path_model_idx, paths.model_idx.data(),
                    static_cast<size_t>(paths.n_paths) * sizeof(int32_t));
      }
      if (out_path_tree_idx != nullptr) {
        std::memcpy(out_path_tree_idx, paths.tree_idx.data(),
                    static_cast<size_t>(paths.n_paths) * sizeof(int32_t));
      }
      if (out_path_leaf_value != nullptr) {
        std::memcpy(out_path_leaf_value, paths.leaf_value.data(),
                    static_cast<size_t>(paths.n_paths) * sizeof(double));
      }
      if (out_path_leaf_weight != nullptr) {
        std::memcpy(out_path_leaf_weight, paths.leaf_weight.data(),
                    static_cast<size_t>(paths.n_paths) * sizeof(int32_t));
      }
    }
    if (!paths.features.empty()) {
      if (out_path_features != nullptr) {
        std::memcpy(out_path_features, paths.features.data(), paths.features.size() * sizeof(int32_t));
      }
      if (out_path_signs != nullptr) {
        std::memcpy(out_path_signs, paths.signs.data(), paths.signs.size() * sizeof(int8_t));
      }
    }
  }
  API_END();
}

int FLC_GeneralizedRIT(int32_t n_models,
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
                       int32_t* out_n_interactions,
                       int32_t* out_inter_indptr,
                       int32_t* out_inter_items,
                       double* out_stability,
                       double* out_prevalence,
                       double* out_precision) {
  API_BEGIN();
  if (out_n_interactions == nullptr || out_inter_indptr == nullptr || out_inter_items == nullptr ||
      out_stability == nullptr || out_prevalence == nullptr || out_precision == nullptr) {
    Log::Fatal("FLC_GeneralizedRIT: output buffers cannot be null.");
  }
  std::vector<GeneralizedRITInteraction> inters;
  RunGeneralizedRIT(n_models, n_paths, path_model_idx, path_leaf_weight, path_leaf_value,
                    path_indptr, path_features, path_signs, target_threshold, signed_interactions,
                    n_rit_trees, rit_depth, n_child, min_inter_size, max_inter_size, max_interactions,
                    seed, num_threads, &inters);
  const int32_t n_out = static_cast<int32_t>(inters.size());
  *out_n_interactions = n_out;
  int32_t cursor = 0;
  out_inter_indptr[0] = 0;
  for (int32_t i = 0; i < n_out; ++i) {
    const auto& it = inters[static_cast<size_t>(i)];
    out_stability[i] = it.stability;
    out_prevalence[i] = it.prevalence;
    out_precision[i] = it.precision;
    for (int32_t v : it.items) {
      out_inter_items[cursor++] = v;
    }
    out_inter_indptr[i + 1] = cursor;
  }
  API_END();
}
