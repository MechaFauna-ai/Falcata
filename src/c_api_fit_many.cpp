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

#include <cstdint>
#include <memory>

#include "c_api_internal.hpp"

using Falcata::BinMatrixFitMany;
using Falcata::FitManyBatchInput;
using Falcata::FitManyBinnedMatrix;
using Falcata::FitManyModelSet;
using Falcata::FitManyOutput;
using Falcata::FitManyParams;
using Falcata::FLC_APIHandleException;
using Falcata::Log;
using Falcata::PredictFitManyModelSet;
using Falcata::RunFitManyCPU;
#ifdef USE_CUDA
using Falcata::RunFitManyCUDA;
#endif  // USE_CUDA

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

  bool use_cuda = false;
  if (device_type == 2) {
#ifdef USE_CUDA
    if (const char* missing = Falcata::CudaDriverShim::MissingDriverMessage()) {
      Log::Fatal("%s", missing);
    }
    use_cuda = true;
#else
    Log::Fatal("FLC_FitManyRun: device_type=cuda requested but Falcata was built without USE_CUDA.");
#endif  // USE_CUDA
  } else if (device_type == 0) {
#ifdef USE_CUDA
    int dev_cnt = 0;
    if (Falcata::CudaDriverShim::MissingDriverMessage() == nullptr &&
        cudaGetDeviceCount(&dev_cnt) == cudaSuccess && dev_cnt > 0) {
      use_cuda = true;
    }
#endif  // USE_CUDA
  }

  if (use_cuda) {
#ifdef USE_CUDA
    RunFitManyCUDA(*binned, input, params, &output);
#endif  // USE_CUDA
  } else {
    RunFitManyCPU(*binned, input, params, &output);
  }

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

int FLC_FitManyModelFree(FitManyModelHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<FitManyModelSet*>(handle);
  API_END();
}
