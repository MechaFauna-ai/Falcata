/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <Falcata/utils/log.h>

#include <cstdint>
#include <memory>

#include "boosting/ibug.hpp"
#include "c_api_internal.hpp"

using Falcata::FLC_APIHandleException;
using Falcata::IBUGAffinityMode;
using Falcata::IBUGIndex;
using Falcata::IBUGIntervalMode;
using Falcata::Log;

namespace {

IBUGAffinityMode ParseIBUGAffinityMode(int32_t mode) {
  if (mode == 0) return IBUGAffinityMode::kCount;
  if (mode == 1) return IBUGAffinityMode::kNormalized;
  Log::Fatal("FLC_IBUG: invalid affinity_mode %d (expected 0=count or 1=normalized).", mode);
  return IBUGAffinityMode::kCount;
}

IBUGIntervalMode ParseIBUGIntervalMode(int32_t mode) {
  if (mode == 0) return IBUGIntervalMode::kGaussian;
  if (mode == 1) return IBUGIntervalMode::kEmpirical;
  Log::Fatal("FLC_IBUG: invalid interval_mode %d (expected 0=gaussian or 1=empirical).", mode);
  return IBUGIntervalMode::kGaussian;
}

}  // namespace

int FLC_IBUGCreate(const int32_t* train_leaves,
                   const double* train_labels,
                   int32_t num_train,
                   int32_t num_trees,
                   IBUGHandle* out_handle) {
  API_BEGIN();
  if (out_handle == nullptr) {
    Log::Fatal("FLC_IBUGCreate: out_handle must be non-null.");
  }
  std::unique_ptr<IBUGIndex> idx(new IBUGIndex(train_leaves, train_labels, num_train, num_trees));
  *out_handle = idx.release();
  API_END();
}

int FLC_IBUGFree(IBUGHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<IBUGIndex*>(handle);
  API_END();
}

int FLC_IBUGPredict(IBUGHandle handle,
                    const int32_t* test_leaves,
                    const double* point_preds,
                    int32_t num_test,
                    int32_t num_trees,
                    int32_t k,
                    int32_t affinity_mode,
                    int32_t weighted,
                    double gamma,
                    double delta,
                    double alpha,
                    int32_t interval_mode,
                    int32_t use_cuda,
                    int32_t gpu_device_id,
                    double* out_mean,
                    double* out_var,
                    double* out_knn_mean,
                    double* out_knn_var,
                    double* out_lower,
                    double* out_upper) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("FLC_IBUGPredict: handle must be non-null.");
  }
  const auto* idx = reinterpret_cast<const IBUGIndex*>(handle);
  idx->Predict(test_leaves, point_preds, num_test, num_trees, k,
               ParseIBUGAffinityMode(affinity_mode), weighted != 0,
               gamma, delta, alpha, ParseIBUGIntervalMode(interval_mode),
               use_cuda != 0 ? 1 : 0, gpu_device_id,
               out_mean, out_var, out_knn_mean, out_knn_var, out_lower, out_upper);
  API_END();
}

int FLC_IBUGPredictEx(IBUGHandle handle,
                      const int32_t* test_leaves,
                      const double* point_preds,
                      int32_t num_test,
                      int32_t num_trees,
                      int32_t k,
                      int32_t affinity_mode,
                      int32_t weighted,
                      double gamma,
                      double delta,
                      double alpha,
                      int32_t interval_mode,
                      int32_t device_mode,
                      int32_t gpu_device_id,
                      double* out_mean,
                      double* out_var,
                      double* out_knn_mean,
                      double* out_knn_var,
                      double* out_lower,
                      double* out_upper) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("FLC_IBUGPredictEx: handle must be non-null.");
  }
  const auto* idx = reinterpret_cast<const IBUGIndex*>(handle);
  idx->Predict(test_leaves, point_preds, num_test, num_trees, k,
               ParseIBUGAffinityMode(affinity_mode), weighted != 0,
               gamma, delta, alpha, ParseIBUGIntervalMode(interval_mode),
               device_mode, gpu_device_id,
               out_mean, out_var, out_knn_mean, out_knn_var, out_lower, out_upper);
  API_END();
}

int FLC_IBUGCalibrate(IBUGHandle handle,
                      const int32_t* val_leaves,
                      const double* val_labels,
                      const double* val_point_preds,
                      int32_t num_val,
                      int32_t num_trees,
                      const int32_t* k_grid,
                      int32_t num_k,
                      int32_t affinity_mode,
                      int32_t weighted,
                      int32_t use_point_preds,
                      int32_t use_cuda,
                      int32_t gpu_device_id,
                      int32_t* out_best_k,
                      double* out_best_gamma,
                      double* out_best_delta,
                      double* out_best_nll) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("FLC_IBUGCalibrate: handle must be non-null.");
  }
  const auto* idx = reinterpret_cast<const IBUGIndex*>(handle);
  idx->Calibrate(val_leaves, val_labels, val_point_preds, num_val, num_trees,
                 k_grid, num_k, ParseIBUGAffinityMode(affinity_mode),
                 weighted != 0, use_point_preds != 0,
                 use_cuda != 0 ? 1 : 0, gpu_device_id,
                 out_best_k, out_best_gamma, out_best_delta, out_best_nll);
  API_END();
}

int FLC_IBUGCalibrateEx(IBUGHandle handle,
                        const int32_t* val_leaves,
                        const double* val_labels,
                        const double* val_point_preds,
                        int32_t num_val,
                        int32_t num_trees,
                        const int32_t* k_grid,
                        int32_t num_k,
                        int32_t affinity_mode,
                        int32_t weighted,
                        int32_t use_point_preds,
                        int32_t device_mode,
                        int32_t gpu_device_id,
                        int32_t* out_best_k,
                        double* out_best_gamma,
                        double* out_best_delta,
                        double* out_best_nll) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("FLC_IBUGCalibrateEx: handle must be non-null.");
  }
  const auto* idx = reinterpret_cast<const IBUGIndex*>(handle);
  idx->Calibrate(val_leaves, val_labels, val_point_preds, num_val, num_trees,
                 k_grid, num_k, ParseIBUGAffinityMode(affinity_mode),
                 weighted != 0, use_point_preds != 0,
                 device_mode, gpu_device_id,
                 out_best_k, out_best_gamma, out_best_delta, out_best_nll);
  API_END();
}
