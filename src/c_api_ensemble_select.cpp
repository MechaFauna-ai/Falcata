/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>

#include <Falcata/boosting.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "boosting/composite_boosting.hpp"
#include "boosting/signed_magnitude.hpp"
#include "boosting/ensemble_aggregate.hpp"
#include "boosting/ensemble_group_blend.hpp"
#include "boosting/ensemble_imbalance.hpp"
#include "boosting/ensemble_l2_stacker.hpp"
#include "boosting/ensemble_selector.hpp"
#include "boosting/cuda/cuda_ensemble_selector.hpp"
#include "boosting/gbdt.h"
#include "c_api_booster_internal.hpp"
#include "c_api_internal.hpp"
#include "io/neural_tabular.hpp"
#include "io/rff_kernel.hpp"

using Falcata::Booster;
using Falcata::Config;
using Falcata::Dataset;
using Falcata::FLC_APIHandleException;
using Falcata::Log;

int FLC_FitNonNegativeRidge(
    const double* X,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int n_models,
    double alpha,
    int fit_intercept,
    int simplex,
    int max_iter,
    double tol,
    int num_threads,
    double* out_weights,
    double* out_intercept) {
  API_BEGIN();
  Falcata::FitNonNegativeRidge(
      X, y, sample_weight, n_rows, n_models, alpha,
      fit_intercept != 0, simplex != 0, max_iter, tol, num_threads,
      out_weights, out_intercept);
  API_END();
}

int FLC_FitNonNegativeLogistic(
    const double* X,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int n_models,
    double alpha,
    int fit_intercept,
    int simplex,
    int max_iter,
    double tol,
    int num_threads,
    double* out_weights,
    double* out_intercept) {
  API_BEGIN();
  Falcata::FitNonNegativeLogistic(
      X, y, sample_weight, n_rows, n_models, alpha,
      fit_intercept != 0, simplex != 0, max_iter, tol, num_threads,
      out_weights, out_intercept);
  API_END();
}

int FLC_FitCaruanaGreedy(
    const double* X,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int n_models,
    int metric_kind,
    int max_steps,
    int init_top_k,
    int num_threads,
    double* out_weights,
    double* out_best_loss) {
  API_BEGIN();
  Falcata::FitCaruanaGreedy(
      X, y, sample_weight, n_rows, n_models, metric_kind, max_steps, init_top_k,
      num_threads, out_weights, out_best_loss);
  API_END();
}

int FLC_SelectEnsembleWeightsCV(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    int solver_kind,
    int eval_space,
    const double* alphas,
    int num_alphas,
    int fit_intercept,
    int max_iter,
    double tol,
    int num_threads,
    double* out_weights,
    double* out_intercept,
    double* out_best_alpha,
    double* out_cv_loss) {
  API_BEGIN();
  Falcata::SelectEnsembleWeightsCV(
      X, y, sample_weight, fold_ids, n_rows, n_models, solver_kind, eval_space,
      alphas, num_alphas, fit_intercept != 0, max_iter, tol, num_threads,
      out_weights, out_intercept, out_best_alpha, out_cv_loss);
  API_END();
}

int FLC_SelectMulticlassEnsembleWeightsCV(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    int n_classes,
    int simplex,
    const double* alphas,
    int num_alphas,
    int fit_intercept,
    int max_iter,
    double tol,
    int num_threads,
    double* out_weights,
    double* out_class_intercepts,
    double* out_best_alpha,
    double* out_cv_loss) {
  API_BEGIN();
  Falcata::SelectMulticlassEnsembleWeightsCV(
      X, y, sample_weight, fold_ids, n_rows, n_models, n_classes, simplex != 0,
      alphas, num_alphas, fit_intercept != 0, max_iter, tol, num_threads,
      out_weights, out_class_intercepts, out_best_alpha, out_cv_loss);
  API_END();
}

int FLC_FitMulticlassTemperatureCV(
    const double* logits,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_classes,
    double min_temperature,
    double max_temperature,
    double min_rel_improve,
    int max_iter,
    double tol,
    int num_threads,
    double* out_temperature,
    double* out_raw_cv_loss,
    double* out_cal_cv_loss,
    int* out_applied) {
  API_BEGIN();
  Falcata::FitMulticlassTemperatureCV(
      logits, y, sample_weight, fold_ids, n_rows, n_classes,
      min_temperature, max_temperature, min_rel_improve, max_iter, tol, num_threads,
      out_temperature, out_raw_cv_loss, out_cal_cv_loss, out_applied);
  API_END();
}

int FLC_SelectMulticlassEnsembleWeightsCVCalibrated(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    int n_classes,
    int simplex,
    const double* alphas,
    int num_alphas,
    int fit_intercept,
    int calibrate_temperature,
    double min_temperature,
    double max_temperature,
    double min_rel_improve,
    int max_iter,
    double tol,
    int num_threads,
    double* out_weights,
    double* out_class_intercepts,
    double* out_best_alpha,
    double* out_cv_loss,
    double* out_temperature,
    int* out_temp_applied) {
  API_BEGIN();
  Falcata::SelectMulticlassEnsembleWeightsCVCalibrated(
      X, y, sample_weight, fold_ids, n_rows, n_models, n_classes, simplex != 0,
      alphas, num_alphas, fit_intercept != 0, calibrate_temperature != 0,
      min_temperature, max_temperature, min_rel_improve, max_iter, tol, num_threads,
      out_weights, out_class_intercepts, out_best_alpha, out_cv_loss,
      out_temperature, out_temp_applied);
  API_END();
}

int FLC_SelectMulticlassEnsembleWeightsCVCalibratedEx(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    int n_classes,
    int simplex,
    const double* alphas,
    int num_alphas,
    int fit_intercept,
    int calibrate_temperature,
    double min_temperature,
    double max_temperature,
    double min_rel_improve,
    int max_iter,
    double tol,
    int num_threads,
    int forest_shares,
    double min_rel_softmax_gain,
    double* out_weights,
    double* out_class_intercepts,
    double* out_best_alpha,
    double* out_cv_loss,
    double* out_temperature,
    int* out_temp_applied,
    int* out_class_shares) {
  API_BEGIN();
  if (forest_shares != 0) {
    if (out_class_shares == nullptr) {
      Log::Fatal("FLC_SelectMulticlassEnsembleWeightsCVCalibratedEx: out_class_shares must not be null with forest_shares.");
    }
    if (!std::isfinite(min_rel_softmax_gain) || !(min_rel_softmax_gain < 1.0)) {
      Log::Fatal("FLC_SelectMulticlassEnsembleWeightsCVCalibratedEx: min_rel_softmax_gain (%g) must be finite and below 1.",
                 min_rel_softmax_gain);
    }
    Falcata::SelectMulticlassForestWeightsCV(
        X, y, sample_weight, fold_ids, n_rows, n_models, n_classes, simplex != 0,
        alphas, num_alphas, fit_intercept != 0, calibrate_temperature != 0,
        min_temperature, max_temperature, min_rel_improve,
        (min_rel_softmax_gain < 0.0) ? 0.005 : min_rel_softmax_gain, max_iter, tol, num_threads,
        out_weights, out_class_intercepts, out_best_alpha, out_cv_loss,
        out_temperature, out_temp_applied, out_class_shares);
  } else {
    Falcata::SelectMulticlassEnsembleWeightsCVCalibrated(
        X, y, sample_weight, fold_ids, n_rows, n_models, n_classes, simplex != 0,
        alphas, num_alphas, fit_intercept != 0, calibrate_temperature != 0,
        min_temperature, max_temperature, min_rel_improve, max_iter, tol, num_threads,
        out_weights, out_class_intercepts, out_best_alpha, out_cv_loss,
        out_temperature, out_temp_applied);
    if (out_class_shares != nullptr) *out_class_shares = 0;
  }
  API_END();
}

int FLC_RFFKernelFitCV(
    const float* X,
    int64_t n_rows,
    int32_t n_cols,
    const double* y,
    const double* sample_weight,
    const int32_t* fold_ids,
    int32_t task,
    int32_t n_rff,
    uint64_t seed,
    int32_t n_lambdas,
    const double* lambdas,
    int32_t max_iter,
    int32_t num_threads,
    double* out_mu,
    double* out_inv_sd,
    double* out_W,
    double* out_b,
    double* out_weights,
    double* out_oof,
    double* out_best_lambda,
    double* out_cv_loss) {
  API_BEGIN();
  Falcata::RFFKernelFitCV(
      X, n_rows, n_cols, y, sample_weight, fold_ids, task, n_rff, seed,
      n_lambdas, lambdas, max_iter, num_threads,
      out_mu, out_inv_sd, out_W, out_b, out_weights, out_oof,
      out_best_lambda, out_cv_loss);
  API_END();
}

int FLC_RFFKernelPredict(
    const float* X,
    int64_t n_rows,
    int32_t n_cols,
    int32_t n_rff,
    const double* mu,
    const double* inv_sd,
    const double* W,
    const double* b,
    const double* weights,
    int32_t num_threads,
    double* out_preds) {
  API_BEGIN();
  Falcata::RFFKernelPredict(
      X, n_rows, n_cols, n_rff, mu, inv_sd, W, b, weights, num_threads, out_preds);
  API_END();
}

int FLC_RFFKernelFitCVMulticlass(
    const float* X,
    int64_t n_rows,
    int32_t n_cols,
    const double* y,
    const double* sample_weight,
    const int32_t* fold_ids,
    int32_t num_classes,
    int32_t n_rff,
    uint64_t seed,
    int32_t n_lambdas,
    const double* lambdas,
    int32_t max_iter,
    int32_t num_threads,
    double* out_mu,
    double* out_inv_sd,
    double* out_W,
    double* out_b,
    double* out_weights,
    double* out_oof,
    double* out_best_lambda,
    double* out_cv_loss) {
  API_BEGIN();
  Falcata::RFFKernelFitCVMulticlass(
      X, n_rows, n_cols, y, sample_weight, fold_ids, num_classes, n_rff, seed,
      n_lambdas, lambdas, max_iter, num_threads,
      out_mu, out_inv_sd, out_W, out_b, out_weights, out_oof,
      out_best_lambda, out_cv_loss);
  API_END();
}

int FLC_RFFKernelPredictMulticlass(
    const float* X,
    int64_t n_rows,
    int32_t n_cols,
    int32_t num_classes,
    int32_t n_rff,
    const double* mu,
    const double* inv_sd,
    const double* W,
    const double* b,
    const double* weights,
    int32_t num_threads,
    double* out_preds) {
  API_BEGIN();
  Falcata::RFFKernelPredictMulticlass(
      X, n_rows, n_cols, num_classes, n_rff, mu, inv_sd, W, b, weights, num_threads, out_preds);
  API_END();
}

int FLC_RFFKernelToBytes(
    int32_t task,
    int32_t num_classes,
    int32_t n_cols,
    int32_t n_rff,
    const double* mu,
    const double* inv_sd,
    const double* W,
    const double* b,
    const double* weights,
    const int32_t* col_indices,
    int32_t num_col_indices,
    double intercept,
    int64_t buffer_len,
    int64_t* out_len,
    uint8_t* out_buf) {
  API_BEGIN();
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(mu);
  CHECK_NOTNULL(inv_sd);
  CHECK_NOTNULL(W);
  CHECK_NOTNULL(b);
  CHECK_NOTNULL(weights);
  if (n_cols < 1 || n_rff < 1 || n_rff > Falcata::rff_detail::kMaxRff ||
      num_classes < 1 || num_classes > Falcata::RFFKernelModelData::kMaxClasses ||
      1 + static_cast<int64_t>(n_cols) + static_cast<int64_t>(n_rff) > Falcata::rff_detail::kMaxTotalFeatures) {
    Log::Fatal("FLC_RFFKernelToBytes: invalid dims n_cols=%d, n_rff=%d, num_classes=%d",
               n_cols, n_rff, num_classes);
  }
  if (num_col_indices < 0 || (num_col_indices != 0 && num_col_indices != n_cols)) {
    Log::Fatal("FLC_RFFKernelToBytes: num_col_indices (%d) must be 0 or n_cols (%d)", num_col_indices, n_cols);
  }
  if (num_col_indices > 0) CHECK_NOTNULL(col_indices);
  Falcata::RFFKernelModelData m;
  m.task = task;
  m.num_classes = num_classes;
  m.n_cols = n_cols;
  m.n_rff = n_rff;
  m.intercept = intercept;
  if (num_col_indices > 0) {
    m.col_indices.assign(col_indices, col_indices + num_col_indices);
  }
  const size_t Du = static_cast<size_t>(n_cols);
  const size_t Ku = static_cast<size_t>(n_rff);
  const size_t Pu = 1 + Du + Ku;
  const size_t Cu = static_cast<size_t>(num_classes);
  m.mu.assign(mu, mu + Du);
  m.inv_sd.assign(inv_sd, inv_sd + Du);
  m.W.assign(W, W + Ku * Du);
  m.b.assign(b, b + Ku);
  m.weights.assign(weights, weights + Cu * Pu);
  const std::vector<uint8_t> bytes = m.ToBytes();
  const int64_t req = static_cast<int64_t>(bytes.size());
  *out_len = req;
  if (out_buf != nullptr) {
    if (buffer_len < req) {
      Log::Fatal("FLC_RFFKernelToBytes: buffer_len (%" PRId64 ") is smaller than required size (%" PRId64 ")",
                 buffer_len, req);
    }
    if (req > 0) {
      std::memcpy(out_buf, bytes.data(), static_cast<size_t>(req));
    }
  }
  API_END();
}

int FLC_RFFKernelFromBytesInfo(
    const uint8_t* data,
    int64_t len,
    int32_t* out_task,
    int32_t* out_num_classes,
    int32_t* out_n_cols,
    int32_t* out_n_rff,
    int32_t* out_num_col_indices,
    double* out_intercept) {
  API_BEGIN();
  auto m = Falcata::RFFKernelModelData::FromBytes(data, len);
  if (out_task != nullptr) *out_task = m->task;
  if (out_num_classes != nullptr) *out_num_classes = m->num_classes;
  if (out_n_cols != nullptr) *out_n_cols = m->n_cols;
  if (out_n_rff != nullptr) *out_n_rff = m->n_rff;
  if (out_num_col_indices != nullptr) *out_num_col_indices = static_cast<int32_t>(m->col_indices.size());
  if (out_intercept != nullptr) *out_intercept = m->intercept;
  API_END();
}

int FLC_RFFKernelFromBytes(
    const uint8_t* data,
    int64_t len,
    double* out_mu,
    double* out_inv_sd,
    double* out_W,
    double* out_b,
    double* out_weights,
    int32_t* out_col_indices) {
  API_BEGIN();
  CHECK_NOTNULL(out_mu);
  CHECK_NOTNULL(out_inv_sd);
  CHECK_NOTNULL(out_W);
  CHECK_NOTNULL(out_b);
  CHECK_NOTNULL(out_weights);
  auto m = Falcata::RFFKernelModelData::FromBytes(data, len);
  std::memcpy(out_mu, m->mu.data(), m->mu.size() * sizeof(double));
  std::memcpy(out_inv_sd, m->inv_sd.data(), m->inv_sd.size() * sizeof(double));
  std::memcpy(out_W, m->W.data(), m->W.size() * sizeof(double));
  std::memcpy(out_b, m->b.data(), m->b.size() * sizeof(double));
  std::memcpy(out_weights, m->weights.data(), m->weights.size() * sizeof(double));
  if (!m->col_indices.empty()) {
    CHECK_NOTNULL(out_col_indices);
    std::memcpy(out_col_indices, m->col_indices.data(), m->col_indices.size() * sizeof(int32_t));
  }
  API_END();
}

int FLC_NeuralTabularFitCVEx(
    const float* X_num,
    int64_t n_rows,
    int32_t n_num,
    const int32_t* X_cat,
    int32_t n_cat,
    const double* y,
    const int32_t* fold_ids,
    int32_t task,
    int32_t num_classes,
    int32_t k_members,
    int32_t hidden_dim,
    int32_t max_epochs,
    int32_t patience,
    float learning_rate,
    float weight_decay,
    float dropout,
    uint64_t seed,
    int32_t use_cuda,
    int32_t num_threads,
    double time_limit_sec,
    double* out_oof,
    double* out_cv_loss,
    NeuralTabularHandle* out_handle,
    int* out_time_limit_reached) {
  API_BEGIN();
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;
  Falcata::NeuralTabularTrainConfig cfg;
  cfg.task = task;
  cfg.num_classes = num_classes;
  cfg.k_members = k_members;
  cfg.hidden_dim = hidden_dim;
  cfg.max_epochs = max_epochs;
  cfg.patience = patience;
  cfg.learning_rate = learning_rate;
  cfg.weight_decay = weight_decay;
  cfg.dropout = dropout;
  cfg.seed = seed;
  cfg.use_cuda = use_cuda;
  cfg.num_threads = num_threads;
  cfg.time_limit_sec = time_limit_sec;
  std::unique_ptr<Falcata::NeuralTabularModelData> model;
  bool tl_reached = false;
  Falcata::FitNeuralTabularCV(
      X_num, n_rows, n_num, X_cat, n_cat, y, fold_ids, cfg, out_oof, out_cv_loss, &model, &tl_reached);
  *out_handle = reinterpret_cast<NeuralTabularHandle>(model.release());
  if (out_time_limit_reached != nullptr) *out_time_limit_reached = tl_reached ? 1 : 0;
  API_END();
}

int FLC_NeuralTabularFitCVEx2(
    const float* X_num,
    int64_t n_rows,
    int32_t n_num,
    const int32_t* X_cat,
    int32_t n_cat,
    const double* y,
    const int32_t* fold_ids,
    int32_t task,
    int32_t num_classes,
    int32_t k_members,
    int32_t hidden_dim,
    int32_t max_epochs,
    int32_t patience,
    float learning_rate,
    float weight_decay,
    float dropout,
    uint64_t seed,
    int32_t device_mode,
    int32_t num_threads,
    double time_limit_sec,
    double* out_oof,
    double* out_cv_loss,
    NeuralTabularHandle* out_handle,
    int* out_time_limit_reached) {
  API_BEGIN();
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;
  Falcata::NeuralTabularTrainConfig cfg;
  cfg.task = task;
  cfg.num_classes = num_classes;
  cfg.k_members = k_members;
  cfg.hidden_dim = hidden_dim;
  cfg.max_epochs = max_epochs;
  cfg.patience = patience;
  cfg.learning_rate = learning_rate;
  cfg.weight_decay = weight_decay;
  cfg.dropout = dropout;
  cfg.seed = seed;
  cfg.use_cuda = (device_mode == 1) ? 1 : 0;
  cfg.device_mode = device_mode;
  cfg.num_threads = num_threads;
  cfg.time_limit_sec = time_limit_sec;
  std::unique_ptr<Falcata::NeuralTabularModelData> model;
  bool tl_reached = false;
  Falcata::FitNeuralTabularCV(
      X_num, n_rows, n_num, X_cat, n_cat, y, fold_ids, cfg, out_oof, out_cv_loss, &model, &tl_reached);
  *out_handle = reinterpret_cast<NeuralTabularHandle>(model.release());
  if (out_time_limit_reached != nullptr) *out_time_limit_reached = tl_reached ? 1 : 0;
  API_END();
}

int FLC_NeuralTabularFitCV(
    const float* X_num,
    int64_t n_rows,
    int32_t n_num,
    const int32_t* X_cat,
    int32_t n_cat,
    const double* y,
    const int32_t* fold_ids,
    int32_t task,
    int32_t num_classes,
    int32_t k_members,
    int32_t hidden_dim,
    int32_t max_epochs,
    int32_t patience,
    float learning_rate,
    float weight_decay,
    float dropout,
    uint64_t seed,
    int32_t use_cuda,
    int32_t num_threads,
    double* out_oof,
    double* out_cv_loss,
    NeuralTabularHandle* out_handle) {
  return FLC_NeuralTabularFitCVEx(
      X_num, n_rows, n_num, X_cat, n_cat, y, fold_ids, task, num_classes, k_members,
      hidden_dim, max_epochs, patience, learning_rate, weight_decay, dropout, seed,
      use_cuda, num_threads, 0.0, out_oof, out_cv_loss, out_handle, nullptr);
}

int FLC_NeuralTabularPredict(
    NeuralTabularHandle handle,
    const float* X_num,
    int64_t n_rows,
    int32_t n_num,
    const int32_t* X_cat,
    int32_t n_cat,
    int32_t use_cuda,
    int32_t num_threads,
    double* out_preds) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const auto* model = reinterpret_cast<const Falcata::NeuralTabularModelData*>(handle);
  Falcata::PredictNeuralTabular(*model, X_num, n_rows, n_num, X_cat, n_cat, use_cuda, num_threads, -1, out_preds);
  API_END();
}

int FLC_NeuralTabularPredictEx(
    NeuralTabularHandle handle,
    const float* X_num,
    int64_t n_rows,
    int32_t n_num,
    const int32_t* X_cat,
    int32_t n_cat,
    int32_t use_cuda,
    int32_t num_threads,
    int64_t out_preds_len,
    double* out_preds) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  if (out_preds_len < 0) {
    Falcata::Log::Fatal("FLC_NeuralTabularPredictEx: out_preds_len must be >= 0");
  }
  const auto* model = reinterpret_cast<const Falcata::NeuralTabularModelData*>(handle);
  Falcata::PredictNeuralTabular(
      *model, X_num, n_rows, n_num, X_cat, n_cat, use_cuda, num_threads, out_preds_len, out_preds);
  API_END();
}

int FLC_NeuralTabularPredictEx2(
    NeuralTabularHandle handle,
    const float* X_num,
    int64_t n_rows,
    int32_t n_num,
    const int32_t* X_cat,
    int32_t n_cat,
    int32_t device_mode,
    int32_t num_threads,
    int64_t out_preds_len,
    double* out_preds) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  if (out_preds_len < 0) {
    Falcata::Log::Fatal("FLC_NeuralTabularPredictEx2: out_preds_len must be >= 0");
  }
  const auto* model = reinterpret_cast<const Falcata::NeuralTabularModelData*>(handle);
  Falcata::PredictNeuralTabular(
      *model, X_num, n_rows, n_num, X_cat, n_cat, /*use_cuda=*/0, num_threads, out_preds_len, out_preds, device_mode);
  API_END();
}

int FLC_NeuralTabularGetInfo(
    NeuralTabularHandle handle,
    int32_t* out_task,
    int32_t* out_num_classes,
    int32_t* out_n_num,
    int32_t* out_n_cat,
    int32_t* out_k_members,
    int32_t* out_hidden_dim,
    int32_t* out_n_folds,
    double* out_cv_loss) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const auto* model = reinterpret_cast<const Falcata::NeuralTabularModelData*>(handle);
  model->Validate();
  if (out_task != nullptr) *out_task = model->task;
  if (out_num_classes != nullptr) *out_num_classes = model->num_classes;
  if (out_n_num != nullptr) *out_n_num = model->n_num;
  if (out_n_cat != nullptr) *out_n_cat = model->n_cat;
  if (out_k_members != nullptr) *out_k_members = model->k_members;
  if (out_hidden_dim != nullptr) *out_hidden_dim = model->hidden_dim;
  if (out_n_folds != nullptr) *out_n_folds = static_cast<int32_t>(model->folds.size());
  if (out_cv_loss != nullptr) *out_cv_loss = model->cv_loss;
  API_END();
}

int FLC_NeuralTabularToBytes(
    NeuralTabularHandle handle,
    int64_t buffer_len,
    int64_t* out_len,
    uint8_t* out_buf) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  const auto* model = reinterpret_cast<const Falcata::NeuralTabularModelData*>(handle);
  const std::vector<uint8_t> bytes = model->ToBytes();
  const int64_t req = static_cast<int64_t>(bytes.size());
  *out_len = req;
  if (out_buf != nullptr) {
    if (buffer_len < req) {
      Falcata::Log::Fatal("FLC_NeuralTabularToBytes: buffer_len (%" PRId64 ") is smaller than required size (%" PRId64 ")",
                          buffer_len, req);
    }
    if (req > 0) {
      std::memcpy(out_buf, bytes.data(), static_cast<size_t>(req));
    }
  }
  API_END();
}

int FLC_NeuralTabularFromBytes(
    const uint8_t* data,
    int64_t len,
    NeuralTabularHandle* out_handle) {
  API_BEGIN();
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;
  auto model = Falcata::NeuralTabularModelData::FromBytes(data, len);
  *out_handle = reinterpret_cast<NeuralTabularHandle>(model.release());
  API_END();
}

int FLC_NeuralTabularFree(NeuralTabularHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<Falcata::NeuralTabularModelData*>(handle);
  API_END();
}

int FLC_EnsembleSelectDiverseTopK(
    int n_families,
    const double* oof_losses,
    const int32_t* archetype_ids,
    int top_k,
    int min_per_archetype,
    int32_t* out_selected_indices,
    int* out_num_selected) {
  API_BEGIN();
  Falcata::SelectDiverseTopKFamilies(
      n_families, oof_losses, archetype_ids, top_k, min_per_archetype,
      out_selected_indices, out_num_selected);
  API_END();
}

int FLC_EnsembleFitGroupBalancedBlend(
    const double* oof_raw,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_candidates,
    const int* member_candidates,
    const int* member_groups,
    const double* member_weights,
    int num_members,
    const double* group_weights,
    int num_groups,
    int standardize_members,
    int standardize_groups,
    int num_threads,
    double* out_weights,
    double* out_intercept,
    double* out_oof_pred,
    double* out_oof_loss) {
  API_BEGIN();
  CHECK_NOTNULL(oof_raw);
  CHECK_NOTNULL(member_candidates);
  CHECK_NOTNULL(member_groups);
  CHECK_NOTNULL(out_weights);
  CHECK_NOTNULL(out_intercept);
  Falcata::FitGroupBalancedBlend(
      oof_raw, y, sample_weight, fold_ids, n_rows, n_candidates, member_candidates, member_groups, member_weights,
      num_members, group_weights, num_groups, standardize_members != 0, standardize_groups != 0, num_threads,
      out_weights, out_intercept, out_oof_pred, out_oof_loss);
  API_END();
}

int FLC_EnsembleFitGroupBalancedBlendCUDA(
    const double* oof_raw,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_candidates,
    const int* member_candidates,
    const int* member_groups,
    const double* member_weights,
    int num_members,
    const double* group_weights,
    int num_groups,
    int standardize_members,
    int standardize_groups,
    int device_id,
    double* out_weights,
    double* out_intercept,
    double* out_oof_pred,
    double* out_oof_loss) {
  API_BEGIN();
#ifdef USE_CUDA
  Falcata::FitGroupBalancedBlendCUDA(
      oof_raw, y, sample_weight, fold_ids, n_rows, n_candidates, member_candidates, member_groups, member_weights,
      num_members, group_weights, num_groups, standardize_members != 0, standardize_groups != 0, device_id,
      out_weights, out_intercept, out_oof_pred, out_oof_loss);
#else
  (void)oof_raw; (void)y; (void)sample_weight; (void)fold_ids; (void)n_rows; (void)n_candidates;
  (void)member_candidates; (void)member_groups; (void)member_weights; (void)num_members;
  (void)group_weights; (void)num_groups; (void)standardize_members; (void)standardize_groups;
  (void)device_id; (void)out_weights; (void)out_intercept; (void)out_oof_pred; (void)out_oof_loss;
  Log::Fatal("FLC_EnsembleFitGroupBalancedBlendCUDA: CUDA support is not enabled in this build.");
#endif
  API_END();
}

int FLC_FitNonNegativeRidgeCUDA(
    const double* X,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int n_models,
    double alpha,
    int fit_intercept,
    int simplex,
    int max_iter,
    double tol,
    int device_id,
    double* out_weights,
    double* out_intercept) {
  API_BEGIN();
#ifdef USE_CUDA
  Falcata::FitNonNegativeRidgeCUDA(
      X, y, sample_weight, n_rows, n_models, alpha, fit_intercept != 0, simplex != 0,
      max_iter, tol, device_id, out_weights, out_intercept);
#else
  (void)X; (void)y; (void)sample_weight; (void)n_rows; (void)n_models; (void)alpha;
  (void)fit_intercept; (void)simplex; (void)max_iter; (void)tol; (void)device_id;
  (void)out_weights; (void)out_intercept;
  Log::Fatal("FLC_FitNonNegativeRidgeCUDA: CUDA support is not enabled in this build.");
#endif
  API_END();
}

int FLC_FitNonNegativeLogisticCUDA(
    const double* X,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int n_models,
    double alpha,
    int fit_intercept,
    int simplex,
    int max_iter,
    double tol,
    int device_id,
    double* out_weights,
    double* out_intercept) {
  API_BEGIN();
#ifdef USE_CUDA
  Falcata::FitNonNegativeLogisticCUDA(
      X, y, sample_weight, n_rows, n_models, alpha, fit_intercept != 0, simplex != 0,
      max_iter, tol, device_id, out_weights, out_intercept);
#else
  (void)X; (void)y; (void)sample_weight; (void)n_rows; (void)n_models; (void)alpha;
  (void)fit_intercept; (void)simplex; (void)max_iter; (void)tol; (void)device_id;
  (void)out_weights; (void)out_intercept;
  Log::Fatal("FLC_FitNonNegativeLogisticCUDA: CUDA support is not enabled in this build.");
#endif
  API_END();
}

int FLC_FitCaruanaGreedyCUDA(
    const double* X,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int n_models,
    int metric_kind,
    int max_steps,
    int init_top_k,
    int device_id,
    double* out_weights,
    double* out_best_loss) {
  API_BEGIN();
#ifdef USE_CUDA
  Falcata::FitCaruanaGreedyCUDA(
      X, y, sample_weight, n_rows, n_models, metric_kind, max_steps, init_top_k,
      device_id, out_weights, out_best_loss);
#else
  (void)X; (void)y; (void)sample_weight; (void)n_rows; (void)n_models; (void)metric_kind;
  (void)max_steps; (void)init_top_k; (void)device_id; (void)out_weights; (void)out_best_loss;
  Log::Fatal("FLC_FitCaruanaGreedyCUDA: CUDA support is not enabled in this build.");
#endif
  API_END();
}

int FLC_SelectEnsembleWeightsCVCUDA(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    int solver_kind,
    int eval_space,
    const double* alphas,
    int num_alphas,
    int fit_intercept,
    int max_iter,
    double tol,
    int device_id,
    double* out_weights,
    double* out_intercept,
    double* out_best_alpha,
    double* out_cv_loss) {
  API_BEGIN();
#ifdef USE_CUDA
  Falcata::SelectEnsembleWeightsCVCUDA(
      X, y, sample_weight, fold_ids, n_rows, n_models, solver_kind, eval_space,
      alphas, num_alphas, fit_intercept != 0, max_iter, tol, device_id,
      out_weights, out_intercept, out_best_alpha, out_cv_loss);
#else
  (void)X; (void)y; (void)sample_weight; (void)fold_ids; (void)n_rows; (void)n_models;
  (void)solver_kind; (void)eval_space; (void)alphas; (void)num_alphas; (void)fit_intercept;
  (void)max_iter; (void)tol; (void)device_id; (void)out_weights; (void)out_intercept;
  (void)out_best_alpha; (void)out_cv_loss;
  Log::Fatal("FLC_SelectEnsembleWeightsCVCUDA: CUDA support is not enabled in this build.");
#endif
  API_END();
}

int FLC_FitMulticlassTemperatureCVCUDA(
    const double* logits,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_classes,
    double min_temperature,
    double max_temperature,
    double min_rel_improve,
    int max_iter,
    double tol,
    int device_id,
    double* out_temperature,
    double* out_raw_cv_loss,
    double* out_cal_cv_loss,
    int* out_applied) {
  API_BEGIN();
#ifdef USE_CUDA
  Falcata::FitMulticlassTemperatureCVCUDA(
      logits, y, sample_weight, fold_ids, n_rows, n_classes,
      min_temperature, max_temperature, min_rel_improve, max_iter, tol, device_id,
      out_temperature, out_raw_cv_loss, out_cal_cv_loss, out_applied);
#else
  (void)logits; (void)y; (void)sample_weight; (void)fold_ids; (void)n_rows; (void)n_classes;
  (void)min_temperature; (void)max_temperature; (void)min_rel_improve; (void)max_iter; (void)tol;
  (void)device_id; (void)out_temperature; (void)out_raw_cv_loss; (void)out_cal_cv_loss; (void)out_applied;
  Log::Fatal("FLC_FitMulticlassTemperatureCVCUDA: CUDA support is not enabled in this build.");
#endif
  API_END();
}

int FLC_SelectMulticlassEnsembleWeightsCVCalibratedExCUDA(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    int n_classes,
    int simplex,
    const double* alphas,
    int num_alphas,
    int fit_intercept,
    int calibrate_temperature,
    double min_temperature,
    double max_temperature,
    double min_rel_improve,
    int max_iter,
    double tol,
    int forest_shares,
    double min_rel_softmax_gain,
    int device_id,
    double* out_weights,
    double* out_class_intercepts,
    double* out_best_alpha,
    double* out_cv_loss,
    double* out_temperature,
    int* out_temp_applied,
    int* out_class_shares) {
  API_BEGIN();
#ifdef USE_CUDA
  Falcata::SelectMulticlassEnsembleWeightsCVCalibratedExCUDA(
      X, y, sample_weight, fold_ids, n_rows, n_models, n_classes, simplex != 0,
      alphas, num_alphas, fit_intercept != 0, calibrate_temperature != 0,
      min_temperature, max_temperature, min_rel_improve, max_iter, tol,
      forest_shares, min_rel_softmax_gain, device_id,
      out_weights, out_class_intercepts, out_best_alpha, out_cv_loss,
      out_temperature, out_temp_applied, out_class_shares);
#else
  (void)X; (void)y; (void)sample_weight; (void)fold_ids; (void)n_rows; (void)n_models; (void)n_classes;
  (void)simplex; (void)alphas; (void)num_alphas; (void)fit_intercept; (void)calibrate_temperature;
  (void)min_temperature; (void)max_temperature; (void)min_rel_improve; (void)max_iter; (void)tol;
  (void)forest_shares; (void)min_rel_softmax_gain; (void)device_id; (void)out_weights;
  (void)out_class_intercepts; (void)out_best_alpha; (void)out_cv_loss; (void)out_temperature;
  (void)out_temp_applied; (void)out_class_shares;
  Log::Fatal("FLC_SelectMulticlassEnsembleWeightsCVCalibratedExCUDA: CUDA support is not enabled in this build.");
#endif
  API_END();
}

int FLC_EnsembleScoreStage1OOF(
    const double* oof,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int n_models,
    int n_classes,
    int metric_kind,
    double sigmoid,
    int num_threads,
    double* out_losses) {
  API_BEGIN();
  Falcata::ScoreStage1OOF(
      oof, y, sample_weight, n_rows, n_models, n_classes,
      metric_kind, sigmoid, num_threads, out_losses);
  API_END();
}

int FLC_RankNormalizeCols(
    const double* X,
    int64_t n_rows,
    int n_cols,
    int num_threads,
    double* out) {
  API_BEGIN();
  Falcata::RankNormalizeCols(X, n_rows, n_cols, num_threads, out);
  API_END();
}

int FLC_EnsembleEvalOOFLoss(
    const double* preds,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int num_classes,
    int task_kind,
    int is_prob,
    int metric_kind,
    double* out_loss) {
  API_BEGIN();
  Falcata::EvalOOFLoss(
      preds, y, sample_weight, n_rows, num_classes, task_kind, is_prob, metric_kind, out_loss);
  API_END();
}

int FLC_EnsembleInterleaveByArchetype(
    const int32_t* archetype_ids,
    const uint8_t* is_deferred,
    int n_items,
    int32_t* out_order) {
  API_BEGIN();
  Falcata::InterleaveByArchetype(archetype_ids, is_deferred, n_items, out_order);
  API_END();
}

int FLC_OptimizeBinaryThreshold(
    const double* scores,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int metric_kind,
    double beta,
    double* out_threshold,
    double* out_best_score,
    double* out_precision,
    double* out_recall) {
  API_BEGIN();
  Falcata::OptimizeBinaryThreshold(
      scores, y, sample_weight, n_rows, metric_kind, beta,
      out_threshold, out_best_score, out_precision, out_recall);
  API_END();
}

int FLC_EnsembleSelectAndMergeEx2(
    const double* oof_raw,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_families,
    int is_binary,
    double sigmoid,
    int method_kind,
    const double* alphas,
    int num_alphas,
    int top_k,
    int caruana_steps,
    int fit_intercept,
    int threshold_metric,
    double threshold_beta,
    const BoosterHandle* member_handles,
    const int* member_family_ids,
    const int* member_num_iterations,
    int num_members,
    int num_threads,
    int soft_labels,
    int regression_guard,
    int allow_non_finite,
    double* out_weights,
    double* out_intercept,
    double* out_best_alpha,
    double* out_oof_loss,
    int* out_pred_space,
    double* out_threshold_stats,
    BoosterHandle* out_merged_booster) {
  API_BEGIN();
  CHECK_NOTNULL(oof_raw);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out_weights);
  if (n_rows <= 0 || n_families <= 0) {
    Log::Fatal("FLC_EnsembleSelectAndMerge: n_rows (%" PRId64 ") and n_families (%d) must be > 0",
               n_rows, n_families);
  }
  if (method_kind < 0 || method_kind > 16) {
    Log::Fatal("FLC_EnsembleSelectAndMerge: invalid method_kind %d (expected 0..16)", method_kind);
  }
  const bool bin = (is_binary != 0);
  const bool soft = (soft_labels != 0);
  if (soft) {
    if (!bin) {
      Log::Fatal("FLC_EnsembleSelectAndMergeEx: soft_labels needs is_binary != 0");
    }
    if (sigmoid != 1.0) {
      // a merged cross_entropy booster always applies the plain sigmoid
      Log::Fatal("FLC_EnsembleSelectAndMergeEx: soft_labels needs sigmoid=1, got %g", sigmoid);
    }
    // Class rankings, rank averages and Platt calibration need hard classes.
    if (method_kind == 5 || method_kind == 6 || method_kind >= 11) {
      Log::Fatal("FLC_EnsembleSelectAndMerge: method_kind %d needs hard labels, not soft labels",
                 method_kind);
    }
    if (threshold_metric >= 0) {
      Log::Fatal("FLC_EnsembleSelectAndMerge: threshold_metric needs hard labels, not soft labels");
    }
  }
  if (!bin && (method_kind == 2 || method_kind == 5 || method_kind == 6 || method_kind >= 9)) {
    Log::Fatal("FLC_EnsembleSelectAndMerge: method_kind %d requires is_binary != 0", method_kind);
  }
  const double sig_scale = (bin && std::isfinite(sigmoid) && sigmoid > 0.0) ? sigmoid : 1.0;
  const size_t M = static_cast<size_t>(n_families);
  const size_t N = static_cast<size_t>(n_rows);
  const int nthreads = Falcata::detail::EffectiveSelectorThreads(num_threads);
  // Validate finite OOF/labels and finite non-negative sample weights across ALL selector methods.
  // When allow_non_finite != 0, best/mean/prob_mean/top_k/rank_mean skip the OOF finiteness gate
  // and binary nn_ridge/nn_ridge_simplex map infinite margins to probabilities 0/1 before ridge
  // validates its probability matrix.
  const bool tolerant = (allow_non_finite != 0) &&
                        (method_kind <= 3 || method_kind == 7 || method_kind == 8 || method_kind == 16);
  if (tolerant) {
    Falcata::detail::ValidateSelectorInputs(nullptr, y, sample_weight, n_rows, 0, nthreads,
                                            "FLC_EnsembleSelectAndMerge");
  } else {
    Falcata::detail::ValidateSelectorInputs(oof_raw, y, sample_weight, n_rows, M, nthreads,
                                            "FLC_EnsembleSelectAndMerge");
  }
  if (soft) {
    for (int64_t i = 0; i < n_rows; ++i) {
      if (y[i] < 0.0 || y[i] > 1.0) {
        Log::Fatal("FLC_EnsembleSelectAndMerge: soft label y[%" PRId64 "]=%g must be in [0, 1]", i, y[i]);
      }
    }
  }

  // Scale raw OOF margins by sigmoid if sigmoid != 1.0 (zero-copy when sig_scale == 1.0 or rank_mean).
  // For regression with member_handles provided, convert any non-identity-link family's raw scores
  // (e.g. poisson/gamma/tweedie/negative_binomial/reg_sqrt) to response space natively in C++ so
  // selection, extrapolation guarding, and OOF loss all operate consistently on the target scale.
  std::vector<double> scaled_buf;
  const double* X_raw = oof_raw;
  std::vector<uint8_t> fam_has_link(M, 0u);
  bool any_link_family = false;
  if (!bin && num_members > 0 && member_handles != nullptr && member_family_ids != nullptr) {
    any_link_family = Falcata::ConvertLinkFamilies("FLC_EnsembleSelectAndMerge", oof_raw, n_rows, n_families,
                                                   member_handles, member_family_ids, num_members, &scaled_buf,
                                                   &fam_has_link, /*allow_non_finite=*/tolerant);
    if (any_link_family) {
      X_raw = scaled_buf.data();
    }
  } else if (bin && sig_scale != 1.0 && method_kind != 16) {
    scaled_buf.resize(N * M);
    const int sc_threads = (n_rows >= 4096) ? nthreads : 1;
    #pragma omp parallel for num_threads(sc_threads) schedule(static)
    for (int64_t idx = 0; idx < static_cast<int64_t>(N * M); ++idx) {
      scaled_buf[static_cast<size_t>(idx)] = oof_raw[idx] * sig_scale;
    }
    X_raw = scaled_buf.data();
  }

  std::vector<double> w(M, 0.0);
  double intercept = 0.0;
  double best_alpha = std::numeric_limits<double>::quiet_NaN();
  int pred_space = 0;  // 0 = raw, 1 = prob, 2 = rank

  // Native regression OOF extrapolation guard: for learned/ranked selectors (!bin && method_kind != 1 "mean"),
  // exclude any candidate family whose OOF predictions explode beyond [y_min - 1.5*span, y_max + 1.5*span]
  // (e.g. an unstable linear_tree or log1p family) whenever at least one well-behaved family remains.
  std::vector<size_t> active_cols;
  std::vector<double> X_active_buf;
  const double* X_sel = X_raw;
  int n_sel = n_families;
  if (regression_guard != 0 && !bin && M >= 2 && method_kind != 1) {
    bool has_pos_w = false;
    double y_min = 0.0, y_max = 0.0;
    for (int64_t i = 0; i < n_rows; ++i) {
      if (sample_weight != nullptr && sample_weight[i] <= 0.0) continue;
      if (!has_pos_w) {
        y_min = y_max = y[i];
        has_pos_w = true;
      } else {
        if (y[i] < y_min) y_min = y[i];
        if (y[i] > y_max) y_max = y[i];
      }
    }
    const double y_span = has_pos_w ? (y_max - y_min) : 0.0;
    if (y_span > 0.0) {
      const double safe_lo = y_min - 1.5 * y_span;
      const double safe_hi = y_max + 1.5 * y_span;
      std::vector<uint8_t> is_safe(M, 1);
      for (int64_t i = 0; i < n_rows; ++i) {
        if (sample_weight != nullptr && sample_weight[i] <= 0.0) continue;
        const double* row = X_raw + static_cast<size_t>(i) * M;
        for (size_t j = 0; j < M; ++j) {
          if (is_safe[j] && !(row[j] >= safe_lo && row[j] <= safe_hi)) {
            is_safe[j] = 0;
          }
        }
      }
      for (size_t j = 0; j < M; ++j) {
        if (is_safe[j]) active_cols.push_back(j);
      }
      if (!active_cols.empty() && active_cols.size() < M) {
        const size_t M_s = active_cols.size();
        X_active_buf.resize(N * M_s);
        const int cp_threads = (n_rows >= 4096) ? nthreads : 1;
        #pragma omp parallel for num_threads(cp_threads) schedule(static)
        for (int64_t i = 0; i < n_rows; ++i) {
          const double* src = X_raw + static_cast<size_t>(i) * M;
          double* dst = X_active_buf.data() + static_cast<size_t>(i) * M_s;
          for (size_t k = 0; k < M_s; ++k) {
            dst[k] = src[active_cols[k]];
          }
        }
        X_sel = X_active_buf.data();
        n_sel = static_cast<int>(M_s);
      } else {
        active_cols.clear();
      }
    }
  }
  const size_t Ms = static_cast<size_t>(n_sel);
  std::vector<double> w_sel(Ms, 0.0);

  const auto compute_single_losses = [&]() -> std::vector<double> {
    std::vector<double> losses(Ms, 0.0);
    const int c_threads = std::min<int>(nthreads, n_sel);
    #pragma omp parallel for num_threads(c_threads) schedule(static)
    for (int j = 0; j < n_sel; ++j) {
      double sum_l = 0.0, sum_w = 0.0;
      for (int64_t i = 0; i < n_rows; ++i) {
        const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
        const double s = X_sel[static_cast<size_t>(i) * Ms + static_cast<size_t>(j)];
        if (bin) {
          const double yi = Falcata::detail::BinaryLoglossTarget(y[i], soft);
          const double sp = (s > 0.0) ? (s + std::log1p(std::exp(-s))) : std::log1p(std::exp(s));
          sum_l += wi * (sp - yi * s);
        } else {
          const double diff = s - y[i];
          sum_l += wi * diff * diff;
        }
        sum_w += wi;
      }
      const double mean_l = (sum_w > 0.0) ? (sum_l / sum_w) : 0.0;
      // Not std::max(0.0, mean_l): that would turn a NaN loss into the best one.
      losses[static_cast<size_t>(j)] = bin ? mean_l : std::sqrt(mean_l);
    }
    return losses;
  };

  static const double kDefaultRidgeAlphas[] = {0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0};
  static const double kDefaultLogisticAlphas[] = {0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0};

  if (method_kind == 0) {
    // best
    const auto sl = compute_single_losses();
    // Reject NaN losses before std::min_element so ordinary < satisfies strict weak ordering.
    const bool any_nan = std::any_of(sl.begin(), sl.end(), [](double v) { return std::isnan(v); });
    if (any_nan) {
      Log::Fatal("FLC_EnsembleSelectAndMerge: cannot pick the best family, a loss is not finite");
    }
    const size_t best_j = static_cast<size_t>(std::min_element(sl.begin(), sl.end()) - sl.begin());
    if (!std::isfinite(sl[best_j])) {
      Log::Fatal("FLC_EnsembleSelectAndMerge: cannot pick the best family, a loss is not finite");
    }
    w_sel[best_j] = 1.0;
  } else if (method_kind == 1) {
    // mean
    std::fill(w_sel.begin(), w_sel.end(), 1.0 / static_cast<double>(Ms));
  } else if (method_kind == 2) {
    // prob_mean
    std::fill(w_sel.begin(), w_sel.end(), 1.0 / static_cast<double>(Ms));
    pred_space = 1;
  } else if (method_kind == 3) {
    // top_k
    const auto sl = compute_single_losses();
    const int k_use = std::max(1, std::min(top_k > 0 ? top_k : 5, n_sel));
    std::vector<size_t> order(Ms);
    std::iota(order.begin(), order.end(), 0);
    // NaN losses come last.
    std::stable_sort(order.begin(), order.end(), [&sl](size_t a, size_t b) {
      return std::isnan(sl[b]) ? !std::isnan(sl[a]) : sl[a] < sl[b];
    });
    for (int t = 0; t < k_use; ++t) {
      if (k_use < n_sel && !std::isfinite(sl[order[static_cast<size_t>(t)]])) {
        Log::Fatal("FLC_EnsembleSelectAndMerge: cannot pick the top %d families, too few have a finite loss", k_use);
      }
      w_sel[order[static_cast<size_t>(t)]] = 1.0 / static_cast<double>(k_use);
    }
  } else if (method_kind >= 4 && method_kind <= 6) {
    // caruana / caruana_auc / caruana_pr_auc
    int c_metric = 0;
    if (method_kind == 5) {
      c_metric = 2;
    } else if (method_kind == 6) {
      c_metric = 3;
    } else {
      c_metric = bin ? 1 : 0;
    }
    double best_c = 0.0;
    Falcata::FitCaruanaGreedy(X_sel, y, sample_weight, n_rows, n_sel, c_metric,
                              caruana_steps > 0 ? caruana_steps : 50, /*init_top_k=*/0,
                              num_threads, w_sel.data(), &best_c, /*allow_large_n_approx=*/false, soft);
  } else if (method_kind == 7 || method_kind == 8) {
    // nn_ridge / nn_ridge_simplex
    const bool simplex = (method_kind == 8);
    const double* a_ptr = (alphas != nullptr && num_alphas > 0) ? alphas : kDefaultRidgeAlphas;
    const int a_cnt = (alphas != nullptr && num_alphas > 0) ? num_alphas : 8;
    const bool use_intercept = (fit_intercept != 0) && !(bin && simplex);
    std::vector<double> X_prob, y_bin;
    const double* X_fit = X_sel;
    const double* y_fit = y;
    int eval_space = 0;
    if (bin) {
      pred_space = 1;
      eval_space = 1;
      X_prob.resize(N * Ms);
      y_bin.resize(N);
      const int p_threads = (n_rows >= 4096) ? nthreads : 1;
      #pragma omp parallel for num_threads(p_threads) schedule(static)
      for (int64_t i = 0; i < n_rows; ++i) {
        y_bin[static_cast<size_t>(i)] = Falcata::detail::BinaryLoglossTarget(y[i], soft);
        const double* src = X_sel + static_cast<size_t>(i) * Ms;
        double* dst = X_prob.data() + static_cast<size_t>(i) * Ms;
        for (size_t j = 0; j < Ms; ++j) {
          const double z = src[j];
          dst[j] = (z >= 0.0) ? (1.0 / (1.0 + std::exp(-z))) : (std::exp(z) / (1.0 + std::exp(z)));
        }
      }
      X_fit = X_prob.data();
      y_fit = y_bin.data();
    }
    double cv_loss = 0.0;
    Falcata::SelectEnsembleWeightsCV(
        X_fit, y_fit, sample_weight, fold_ids, n_rows, n_sel,
        simplex ? 1 : 0, eval_space, a_ptr, a_cnt, use_intercept,
        /*max_iter=*/2000, /*tol=*/1e-10, num_threads,
        w_sel.data(), &intercept, &best_alpha, &cv_loss, soft);
  } else if (method_kind == 9 || method_kind == 10) {
    // nn_logistic (9) / nn_logistic_simplex (10)
    const bool simplex = (method_kind == 10);
    const double* a_ptr = (alphas != nullptr && num_alphas > 0) ? alphas : kDefaultLogisticAlphas;
    const int a_cnt = (alphas != nullptr && num_alphas > 0) ? num_alphas : 7;
    double cv_loss = 0.0;
    Falcata::SelectEnsembleWeightsCV(
        X_sel, y, sample_weight, fold_ids, n_rows, n_sel,
        simplex ? 3 : 2, /*eval_space=*/2, a_ptr, a_cnt, fit_intercept != 0,
        /*max_iter=*/500, /*tol=*/1e-8, num_threads,
        w_sel.data(), &intercept, &best_alpha, &cv_loss, soft);
  } else if (method_kind == 11 || method_kind == 12) {
    // caruana_pr_auc_calibrated (11) / caruana_auc_calibrated (12):
    // Caruana greedy ranking optimization + monotonic 2-D Platt calibration folded directly into (w, intercept),
    // preserving exact PR-AUC / ROC-AUC of caruana_pr_auc / caruana_auc while calibrating LogLoss.
    const int c_metric = (method_kind == 11) ? 3 : 2;
    const bool align_bias = (fit_intercept != 0);
    double best_c = 0.0;
    Falcata::FitCaruanaGreedy(X_sel, y, sample_weight, n_rows, n_sel, c_metric,
                              caruana_steps > 0 ? caruana_steps : 50, /*init_top_k=*/0,
                              num_threads, w_sel.data(), &best_c);
    std::vector<double> z_raw(N, 0.0);
    const int p_threads = (n_rows >= 4096) ? nthreads : 1;
    #pragma omp parallel for num_threads(p_threads) schedule(static)
    for (int64_t i = 0; i < n_rows; ++i) {
      const double* row = X_sel + static_cast<size_t>(i) * Ms;
      double acc = 0.0;
      for (size_t j = 0; j < Ms; ++j) {
        if (w_sel[j] != 0.0) acc += row[j] * w_sel[j];
      }
      z_raw[static_cast<size_t>(i)] = acc;
    }
    double platt_scale = 1.0, platt_bias = 0.0;
    Falcata::detail::FitPlattCalibration(z_raw.data(), y, sample_weight, n_rows, num_threads,
                                         &platt_scale, &platt_bias, align_bias);
    for (size_t j = 0; j < Ms; ++j) {
      w_sel[j] *= platt_scale;
    }
    intercept = align_bias ? platt_bias : 0.0;
  } else if (method_kind == 16) {
    // rank_mean: uniform mean of exact tie-averaged normalized column ranks (binary ranking diagnostic).
    std::fill(w_sel.begin(), w_sel.end(), 1.0 / static_cast<double>(Ms));
    pred_space = 2;
  } else {
    // pr_auc_blend (13) / auc_blend (14) / roc_auc_optimal (15): leak-free nested-CV + fold-bagged
    // binary ranking blend compiled into one flat calibrated Booster.
    const int blend_mode = method_kind - 13;  // 0=pr_auc_blend, 1=auc_blend, 2=roc_auc_optimal
    const double* a_ptr = (alphas != nullptr && num_alphas > 0) ? alphas : kDefaultLogisticAlphas;
    const int a_cnt = (alphas != nullptr && num_alphas > 0) ? num_alphas : 7;
    Falcata::SelectBinaryRankBlendCV(
        X_sel, y, sample_weight, fold_ids, n_rows, n_sel, blend_mode,
        a_ptr, a_cnt, caruana_steps, fit_intercept != 0, num_threads,
        w_sel.data(), &intercept, &best_alpha);
  }

  // Scatter active-family weights back into full [0..M) vector (extrapolating families stay strictly 0.0).
  if (active_cols.empty()) {
    w = std::move(w_sel);
  } else {
    for (size_t k = 0; k < active_cols.size(); ++k) {
      w[active_cols[k]] = w_sel[k];
    }
  }

  // Compute combined OOF predictions ONCE in parallel for both OOF loss and optional threshold optimization.
  std::vector<double> oof_comb(N, 0.0);
  std::vector<double> oof_probs;
  const bool need_probs = bin && (pred_space != 2) && (threshold_metric >= 0 && out_threshold_stats != nullptr);
  if (need_probs) {
    oof_probs.resize(N, 0.0);
  }
  double oof_metric = 0.0;
  if (pred_space == 2) {
    Falcata::detail::ComputeUniformRankMeanScores(X_raw, n_rows, n_families, num_threads, oof_comb.data());
    std::vector<int64_t> order_buf;
    oof_metric = Falcata::detail::ComputeNegROCAUC(
        oof_comb.data(), y, sample_weight, n_rows, &order_buf);
    if (out_threshold_stats != nullptr) {
      const double qnan = std::numeric_limits<double>::quiet_NaN();
      for (int t = 0; t < 4; ++t) {
        out_threshold_stats[t] = qnan;
      }
    }
  } else {
    double sum_loss = 0.0;
    double sum_w_eval = 0.0;
    {
      const int e_threads = (n_rows >= 4096) ? nthreads : 1;
      std::vector<double> tl(static_cast<size_t>(e_threads), 0.0);
      std::vector<double> tw(static_cast<size_t>(e_threads), 0.0);
      #pragma omp parallel num_threads(e_threads)
      {
        const int tid = omp_get_thread_num();
        double ll = 0.0, lw = 0.0;
        #pragma omp for schedule(static)
        for (int64_t i = 0; i < n_rows; ++i) {
          const double* row = X_raw + static_cast<size_t>(i) * M;
          double acc = intercept;
          if (pred_space == 1) {
            for (size_t j = 0; j < M; ++j) {
              if (w[j] == 0.0) continue;
              const double z = row[j];
              const double pj = (z >= 0.0) ? (1.0 / (1.0 + std::exp(-z))) : (std::exp(z) / (1.0 + std::exp(z)));
              acc += pj * w[j];
            }
            // std::min and std::max would turn a NaN into a probability.
            const double p = std::isnan(acc) ? acc : std::min(1.0 - 1e-15, std::max(1e-15, acc));
            oof_comb[static_cast<size_t>(i)] = p;
            if (need_probs) oof_probs[static_cast<size_t>(i)] = p;
            const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
            const double yi = Falcata::detail::BinaryLoglossTarget(y[i], soft);
            ll += wi * (-(yi * std::log(p) + (1.0 - yi) * std::log(1.0 - p)));
            lw += wi;
          } else {
            for (size_t j = 0; j < M; ++j) {
              if (w[j] != 0.0) acc += row[j] * w[j];
            }
            oof_comb[static_cast<size_t>(i)] = acc;
            const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
            if (bin) {
              const double yi = Falcata::detail::BinaryLoglossTarget(y[i], soft);
              const double sp = (acc >= 0.0) ? (acc + std::log1p(std::exp(-acc))) : std::log1p(std::exp(acc));
              ll += wi * (sp - yi * acc);
              if (need_probs) {
                oof_probs[static_cast<size_t>(i)] =
                    (acc >= 0.0) ? (1.0 / (1.0 + std::exp(-acc))) : (std::exp(acc) / (1.0 + std::exp(acc)));
              }
            } else {
              const double diff = acc - y[i];
              ll += wi * diff * diff;
            }
            lw += wi;
          }
        }
        tl[static_cast<size_t>(tid)] = ll;
        tw[static_cast<size_t>(tid)] = lw;
      }
      for (int t = 0; t < e_threads; ++t) {
        sum_loss += tl[static_cast<size_t>(t)];
        sum_w_eval += tw[static_cast<size_t>(t)];
      }
    }
    const double mean_oof = (sum_w_eval > 0.0) ? (sum_loss / sum_w_eval) : 0.0;
    oof_metric = bin ? mean_oof : std::sqrt(mean_oof);
  }

  if (need_probs) {
    const bool probs_finite =
        !tolerant || std::all_of(oof_probs.begin(), oof_probs.end(), [](double v) { return std::isfinite(v); });
    if (probs_finite) {
      Falcata::OptimizeBinaryThreshold(
          oof_probs.data(), y, sample_weight, n_rows, threshold_metric, threshold_beta,
          out_threshold_stats + 0, out_threshold_stats + 1, out_threshold_stats + 2, out_threshold_stats + 3);
    } else {
      const double qnan = std::numeric_limits<double>::quiet_NaN();
      for (int t = 0; t < 4; ++t) {
        out_threshold_stats[t] = qnan;
      }
    }
  }

  // Optional single-launch pruned Booster compilation (raw additive space only).
  if (out_merged_booster != nullptr) {
    *out_merged_booster = nullptr;
    if (pred_space == 0 && num_members > 0) {
      if (member_handles == nullptr || member_family_ids == nullptr) {
        Log::Fatal("FLC_EnsembleSelectAndMerge: member_handles and member_family_ids must be non-NULL when "
                   "num_members (%d) > 0 and out_merged_booster is requested.", num_members);
      }
      std::vector<int> fam_counts(M, 0);
      for (int m = 0; m < num_members; ++m) {
        const int fid = member_family_ids[m];
        if (fid < 0 || fid >= n_families) {
          Log::Fatal("FLC_EnsembleSelectAndMerge: member_family_ids[%d]=%d out of range [0, %d)",
                     m, fid, n_families);
        }
        ++fam_counts[static_cast<size_t>(fid)];
      }
      std::vector<const Falcata::GBDT*> kept_gbdts;
      std::vector<double> kept_weights;
      std::vector<int> kept_niters;
      kept_gbdts.reserve(static_cast<size_t>(num_members));
      kept_weights.reserve(static_cast<size_t>(num_members));
      if (member_num_iterations != nullptr) {
        kept_niters.reserve(static_cast<size_t>(num_members));
      }
      for (int m = 0; m < num_members; ++m) {
        const int fid = member_family_ids[m];
        const double wf = w[static_cast<size_t>(fid)];
        if (wf == 0.0) continue;
        CHECK_NOTNULL(member_handles[m]);
        const Booster* b = reinterpret_cast<const Booster*>(member_handles[m]);
        const Falcata::GBDT* g = dynamic_cast<const Falcata::GBDT*>(b->GetBoosting());
        CHECK_NOTNULL(g);
        kept_gbdts.push_back(g);
        kept_weights.push_back(wf / static_cast<double>(fam_counts[static_cast<size_t>(fid)]));
        if (member_num_iterations != nullptr) {
          kept_niters.push_back(member_num_iterations[m]);
        }
      }
      const double folded_intercept = (bin && sig_scale != 1.0) ? (intercept / sig_scale) : intercept;
      bool can_merge_flat = true;
      if (!bin && any_link_family) {
        int n_surv_fams = 0;
        int n_surv_link = 0;
        size_t only_link_fid = 0;
        for (size_t j = 0; j < M; ++j) {
          if (w[j] != 0.0) {
            ++n_surv_fams;
            if (fam_has_link[j] != 0u) {
              ++n_surv_link;
              only_link_fid = j;
            }
          }
        }
        if (n_surv_link > 0) {
          // A flat GBDT can only represent a single unscaled, unshifted, non-linear link family
          // (e.g. selector='best'); response-space blends must be evaluated per family in response space.
          bool any_kept_linear = false;
          for (const Falcata::GBDT* g : kept_gbdts) {
            if (g->IsLinear()) {
              any_kept_linear = true;
              break;
            }
          }
          can_merge_flat =
              (n_surv_fams == 1 && n_surv_link == 1 && w[only_link_fid] == 1.0 &&
               folded_intercept == 0.0 && !any_kept_linear);
        }
      }
      if (can_merge_flat && kept_gbdts.empty()) {
        // Intercept-only constant Booster using first identity-link member as schema template.
        const Falcata::GBDT* g_tmpl = nullptr;
        for (int m = 0; m < num_members; ++m) {
          const int fid = member_family_ids[m];
          if (!bin && any_link_family && fam_has_link[static_cast<size_t>(fid)] != 0u) {
            continue;
          }
          CHECK_NOTNULL(member_handles[m]);
          const Booster* bm = reinterpret_cast<const Booster*>(member_handles[m]);
          g_tmpl = dynamic_cast<const Falcata::GBDT*>(bm->GetBoosting());
          if (g_tmpl != nullptr) break;
        }
        if (g_tmpl != nullptr) {
          kept_gbdts.push_back(g_tmpl);
          kept_weights.push_back(0.0);
          kept_niters.clear();
        } else {
          // Never fold a response-scale intercept into a non-identity link template Booster.
          can_merge_flat = false;
        }
      }
      if (can_merge_flat) {
        for (const Falcata::GBDT* g : kept_gbdts) {
          if (soft && g->ObjectiveString() != std::string("cross_entropy")) {
            Log::Fatal("FLC_EnsembleSelectAndMergeEx: soft_labels merges objective=cross_entropy boosters only, but a "
                       "member has '%s'", g->ObjectiveString().c_str());
          }
        }
        std::unique_ptr<Falcata::GBDT> merged =
            Falcata::GBDT::BuildMergedEnsemble(kept_gbdts, kept_weights, /*strided_members=*/false, kept_niters,
                                               folded_intercept);
        auto out = std::unique_ptr<Booster>(new Booster(std::move(merged)));
        *out_merged_booster = out.release();
      }
    }
  }

  for (size_t j = 0; j < M; ++j) {
    out_weights[j] = w[j];
  }
  if (out_intercept != nullptr) *out_intercept = intercept;
  if (out_best_alpha != nullptr) *out_best_alpha = best_alpha;
  if (out_oof_loss != nullptr) *out_oof_loss = oof_metric;
  if (out_pred_space != nullptr) *out_pred_space = pred_space;
  API_END();
}

int FLC_EnsembleSelectAndMergeEx(
    const double* oof_raw,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_families,
    int is_binary,
    double sigmoid,
    int method_kind,
    const double* alphas,
    int num_alphas,
    int top_k,
    int caruana_steps,
    int fit_intercept,
    int threshold_metric,
    double threshold_beta,
    const BoosterHandle* member_handles,
    const int* member_family_ids,
    const int* member_num_iterations,
    int num_members,
    int num_threads,
    int soft_labels,
    double* out_weights,
    double* out_intercept,
    double* out_best_alpha,
    double* out_oof_loss,
    int* out_pred_space,
    double* out_threshold_stats,
    BoosterHandle* out_merged_booster) {
  return FLC_EnsembleSelectAndMergeEx2(
      oof_raw, y, sample_weight, fold_ids, n_rows, n_families, is_binary, sigmoid, method_kind, alphas, num_alphas,
      top_k, caruana_steps, fit_intercept, threshold_metric, threshold_beta, member_handles, member_family_ids,
      member_num_iterations, num_members, num_threads, soft_labels, /*regression_guard=*/1,
      /*allow_non_finite=*/0, out_weights, out_intercept, out_best_alpha, out_oof_loss, out_pred_space,
      out_threshold_stats, out_merged_booster);
}

int FLC_EnsembleSelectAndMerge(
    const double* oof_raw,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_families,
    int is_binary,
    double sigmoid,
    int method_kind,
    const double* alphas,
    int num_alphas,
    int top_k,
    int caruana_steps,
    int fit_intercept,
    int threshold_metric,
    double threshold_beta,
    const BoosterHandle* member_handles,
    const int* member_family_ids,
    const int* member_num_iterations,
    int num_members,
    int num_threads,
    double* out_weights,
    double* out_intercept,
    double* out_best_alpha,
    double* out_oof_loss,
    int* out_pred_space,
    double* out_threshold_stats,
    BoosterHandle* out_merged_booster) {
  return FLC_EnsembleSelectAndMergeEx2(
      oof_raw, y, sample_weight, fold_ids, n_rows, n_families, is_binary, sigmoid, method_kind, alphas, num_alphas,
      top_k, caruana_steps, fit_intercept, threshold_metric, threshold_beta, member_handles, member_family_ids,
      member_num_iterations, num_members, num_threads, /*soft_labels=*/0, /*regression_guard=*/1,
      /*allow_non_finite=*/0, out_weights, out_intercept, out_best_alpha, out_oof_loss, out_pred_space,
      out_threshold_stats, out_merged_booster);
}

int FLC_EnsembleSelectAndMergeCUDA(
    const double* oof_raw,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_families,
    int is_binary,
    double sigmoid,
    int method_kind,
    const double* alphas,
    int num_alphas,
    int top_k,
    int caruana_steps,
    int fit_intercept,
    int threshold_metric,
    double threshold_beta,
    const BoosterHandle* member_handles,
    const int* member_family_ids,
    const int* member_num_iterations,
    int num_members,
    int soft_labels,
    int regression_guard,
    int allow_non_finite,
    int device_id,
    double* out_weights,
    double* out_intercept,
    double* out_best_alpha,
    double* out_oof_loss,
    int* out_pred_space,
    double* out_threshold_stats,
    BoosterHandle* out_merged_booster) {
  API_BEGIN();
#ifdef USE_CUDA
  CHECK_NOTNULL(oof_raw);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out_weights);
  if (n_rows <= 0 || n_families <= 0) {
    Log::Fatal("FLC_EnsembleSelectAndMergeCUDA: n_rows (%" PRId64 ") and n_families (%d) must be > 0",
               n_rows, n_families);
  }
  if (method_kind < 0 || method_kind > 16) {
    Log::Fatal("FLC_EnsembleSelectAndMergeCUDA: invalid method_kind %d (expected 0..16)", method_kind);
  }
  const bool bin = (is_binary != 0);
  const bool soft = (soft_labels != 0);
  if (soft) {
    if (!bin) Log::Fatal("FLC_EnsembleSelectAndMergeCUDA: soft_labels needs is_binary != 0");
    if (sigmoid != 1.0) Log::Fatal("FLC_EnsembleSelectAndMergeCUDA: soft_labels needs sigmoid=1, got %g", sigmoid);
    if (method_kind == 5 || method_kind == 6 || method_kind >= 11) {
      Log::Fatal("FLC_EnsembleSelectAndMergeCUDA: method_kind %d needs hard labels, not soft labels", method_kind);
    }
    if (threshold_metric >= 0) {
      Log::Fatal("FLC_EnsembleSelectAndMergeCUDA: threshold_metric needs hard labels, not soft labels");
    }
  }
  if (!bin && (method_kind == 2 || method_kind == 5 || method_kind == 6 || method_kind >= 9)) {
    Log::Fatal("FLC_EnsembleSelectAndMergeCUDA: method_kind %d requires is_binary != 0", method_kind);
  }
  const double sig_scale = (bin && std::isfinite(sigmoid) && sigmoid > 0.0) ? sigmoid : 1.0;
  const size_t M = static_cast<size_t>(n_families);
  const bool tolerant = (allow_non_finite != 0) &&
                        (method_kind <= 3 || method_kind == 7 || method_kind == 8 || method_kind == 16);

  // Convert any non-identity regression link families (converting ONLY those columns; zero host copy otherwise).
  std::vector<uint8_t> fam_has_link(M, 0u);
  const int eff_dev = Falcata::ResolveEnsembleCudaDevicePtrs(
      "FLC_EnsembleSelectAndMergeCUDA", device_id, oof_raw, y, sample_weight, fold_ids);
  bool any_link_family = false;
  double* d_link_converted = nullptr;
  struct LinkGuard {
    double** p;
    int dev;
    ~LinkGuard() noexcept {
      if (*p != nullptr) Falcata::FreeDeviceMatrix(*p, dev);
    }
  } link_guard{&d_link_converted, eff_dev};
  const double* oof_for_cuda = oof_raw;

  if (!bin && num_members > 0 && member_handles != nullptr && member_family_ids != nullptr) {
    std::vector<const Booster*> fam_rep(M, nullptr);
    for (int m = 0; m < num_members; ++m) {
      CHECK_NOTNULL(member_handles[m]);
      const auto* b = reinterpret_cast<const Booster*>(member_handles[m]);
      const auto* boosting = b->GetBoosting();
      if (boosting->NumberOfClasses() != 1 || boosting->NumModelPerIteration() != 1) {
        Log::Fatal("FLC_EnsembleSelectAndMergeCUDA: regression members must have one output per row");
      }
      const int fid = member_family_ids[m];
      if (fid < 0 || fid >= n_families) {
        Log::Fatal("FLC_EnsembleSelectAndMergeCUDA: member_family_ids[%d]=%d out of range [0, %d)",
                   m, fid, n_families);
      }
      if (fam_rep[static_cast<size_t>(fid)] == nullptr) {
        fam_rep[static_cast<size_t>(fid)] = b;
      }
    }
    std::vector<int> link_cols;
    std::vector<std::vector<double>> link_vals;
    const bool oof_is_dev = Falcata::IsCudaDevicePointer(oof_raw);
    for (size_t j = 0; j < M; ++j) {
      if (fam_rep[j] == nullptr || !fam_rep[j]->HasNonIdentityOutputTransform()) continue;
      any_link_family = true;
      fam_has_link[j] = 1u;
      std::vector<double> col_in(static_cast<size_t>(n_rows)), col_out(static_cast<size_t>(n_rows));
      if (oof_is_dev) {
        Falcata::CopyDeviceColumnToHost(oof_raw, n_rows, n_families, static_cast<int>(j), eff_dev, col_in.data());
      } else {
        for (int64_t i = 0; i < n_rows; ++i) col_in[static_cast<size_t>(i)] = oof_raw[static_cast<size_t>(i) * M + j];
      }
      fam_rep[j]->ConvertOutputScores(n_rows, col_in.data(), col_out.data());
      if (!tolerant) {
        for (int64_t i = 0; i < n_rows; ++i) {
          if (!std::isfinite(col_in[static_cast<size_t>(i)]) || !std::isfinite(col_out[static_cast<size_t>(i)])) {
            Log::Fatal("FLC_EnsembleSelectAndMergeCUDA: OOF at row %" PRId64 ", family %zu is non-finite", i, j);
          }
        }
      }
      link_cols.push_back(static_cast<int>(j));
      link_vals.push_back(std::move(col_out));
    }
    if (any_link_family) {
      Log::Warning("FLC_EnsembleSelectAndMergeCUDA: converting %zu non-identity regression link column(s) via host "
                   "ConvertOutputScores before GPU selection.", link_cols.size());
      Falcata::CopyDeviceMatrixWithUpdatedCols(oof_raw, n_rows, n_families, link_cols, link_vals, eff_dev,
                                               &d_link_converted);
      oof_for_cuda = d_link_converted;
    }
  }

  std::vector<double> w(M, 0.0);
  double intercept = 0.0;
  double best_alpha = std::numeric_limits<double>::quiet_NaN();
  double oof_metric = 0.0;
  int pred_space = 0;
  Falcata::EnsembleSelectCoreCUDA(
      oof_for_cuda, y, sample_weight, fold_ids, n_rows, n_families, bin, sig_scale, method_kind,
      alphas, num_alphas, top_k, caruana_steps, fit_intercept != 0, threshold_metric, threshold_beta,
      soft, regression_guard != 0, allow_non_finite != 0, eff_dev,
      w.data(), &intercept, &best_alpha, &oof_metric, &pred_space, out_threshold_stats);

  // Optional single-launch pruned Booster compilation (identical to CPU).
  if (out_merged_booster != nullptr) {
    *out_merged_booster = nullptr;
    if (pred_space == 0 && num_members > 0) {
      if (member_handles == nullptr || member_family_ids == nullptr) {
        Log::Fatal("FLC_EnsembleSelectAndMergeCUDA: member_handles and member_family_ids must be non-NULL when "
                   "num_members (%d) > 0 and out_merged_booster is requested.", num_members);
      }
      std::vector<int> fam_counts(M, 0);
      for (int m = 0; m < num_members; ++m) {
        const int fid = member_family_ids[m];
        if (fid < 0 || fid >= n_families) {
          Log::Fatal("FLC_EnsembleSelectAndMergeCUDA: member_family_ids[%d]=%d out of range [0, %d)",
                     m, fid, n_families);
        }
        ++fam_counts[static_cast<size_t>(fid)];
      }
      std::vector<const Falcata::GBDT*> kept_gbdts;
      std::vector<double> kept_weights;
      std::vector<int> kept_niters;
      kept_gbdts.reserve(static_cast<size_t>(num_members));
      kept_weights.reserve(static_cast<size_t>(num_members));
      if (member_num_iterations != nullptr) kept_niters.reserve(static_cast<size_t>(num_members));
      for (int m = 0; m < num_members; ++m) {
        const int fid = member_family_ids[m];
        const double wf = w[static_cast<size_t>(fid)];
        if (wf == 0.0) continue;
        CHECK_NOTNULL(member_handles[m]);
        const Booster* b = reinterpret_cast<const Booster*>(member_handles[m]);
        const Falcata::GBDT* g = dynamic_cast<const Falcata::GBDT*>(b->GetBoosting());
        CHECK_NOTNULL(g);
        kept_gbdts.push_back(g);
        kept_weights.push_back(wf / static_cast<double>(fam_counts[static_cast<size_t>(fid)]));
        if (member_num_iterations != nullptr) kept_niters.push_back(member_num_iterations[m]);
      }
      const double folded_intercept = (bin && sig_scale != 1.0) ? (intercept / sig_scale) : intercept;
      bool can_merge_flat = true;
      if (!bin && any_link_family) {
        int n_surv_fams = 0, n_surv_link = 0;
        size_t only_link_fid = 0;
        for (size_t j = 0; j < M; ++j) {
          if (w[j] != 0.0) {
            ++n_surv_fams;
            if (fam_has_link[j] != 0u) {
              ++n_surv_link;
              only_link_fid = j;
            }
          }
        }
        if (n_surv_link > 0) {
          bool any_kept_linear = false;
          for (const Falcata::GBDT* g : kept_gbdts) {
            if (g->IsLinear()) {
              any_kept_linear = true;
              break;
            }
          }
          can_merge_flat = (n_surv_fams == 1 && n_surv_link == 1 && w[only_link_fid] == 1.0 &&
                            folded_intercept == 0.0 && !any_kept_linear);
        }
      }
      if (can_merge_flat && kept_gbdts.empty()) {
        const Falcata::GBDT* g_tmpl = nullptr;
        for (int m = 0; m < num_members; ++m) {
          const int fid = member_family_ids[m];
          if (!bin && any_link_family && fam_has_link[static_cast<size_t>(fid)] != 0u) continue;
          CHECK_NOTNULL(member_handles[m]);
          g_tmpl = dynamic_cast<const Falcata::GBDT*>(reinterpret_cast<const Booster*>(member_handles[m])->GetBoosting());
          if (g_tmpl != nullptr) break;
        }
        if (g_tmpl != nullptr) {
          kept_gbdts.push_back(g_tmpl);
          kept_weights.push_back(0.0);
          kept_niters.clear();
        } else {
          can_merge_flat = false;
        }
      }
      if (can_merge_flat) {
        for (const Falcata::GBDT* g : kept_gbdts) {
          if (soft && g->ObjectiveString() != std::string("cross_entropy")) {
            Log::Fatal("FLC_EnsembleSelectAndMergeCUDA: soft_labels merges objective=cross_entropy boosters only");
          }
        }
        std::unique_ptr<Falcata::GBDT> merged = Falcata::GBDT::BuildMergedEnsemble(
            kept_gbdts, kept_weights, /*strided_members=*/false, kept_niters, folded_intercept);
        *out_merged_booster = (new Booster(std::move(merged)));
      }
    }
  }

  for (size_t j = 0; j < M; ++j) out_weights[j] = w[j];
  if (out_intercept != nullptr) *out_intercept = intercept;
  if (out_best_alpha != nullptr) *out_best_alpha = best_alpha;
  if (out_oof_loss != nullptr) *out_oof_loss = oof_metric;
  if (out_pred_space != nullptr) *out_pred_space = pred_space;
#else
  (void)oof_raw; (void)y; (void)sample_weight; (void)fold_ids; (void)n_rows; (void)n_families;
  (void)is_binary; (void)sigmoid; (void)method_kind; (void)alphas; (void)num_alphas; (void)top_k;
  (void)caruana_steps; (void)fit_intercept; (void)threshold_metric; (void)threshold_beta;
  (void)member_handles; (void)member_family_ids; (void)member_num_iterations; (void)num_members;
  (void)soft_labels; (void)regression_guard; (void)allow_non_finite; (void)device_id;
  (void)out_weights; (void)out_intercept; (void)out_best_alpha; (void)out_oof_loss;
  (void)out_pred_space; (void)out_threshold_stats; (void)out_merged_booster;
  Log::Fatal("FLC_EnsembleSelectAndMergeCUDA: CUDA support is not enabled in this build.");
#endif
  API_END();
}

int FLC_BoosterCreateCompositeAdditive(BoosterHandle primary_handle,
                                       BoosterHandle secondary_handle,
                                       int has_clip_bounds,
                                       double clip_lo,
                                       double clip_hi,
                                       double fallback_intercept,
                                       const char* objective_str,
                                       BoosterHandle* out_handle) {
  API_BEGIN();
  CHECK_NOTNULL(secondary_handle);
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;
  std::unique_ptr<Falcata::Booster> primary_snap;
  const Falcata::GBDT* primary_gbdt = nullptr;
  if (primary_handle != nullptr) {
    const auto* pb = reinterpret_cast<const Falcata::Booster*>(primary_handle);
    primary_snap = pb->Clone(0, -1);
    primary_gbdt = dynamic_cast<const Falcata::GBDT*>(primary_snap->GetBoosting());
    if (primary_gbdt == nullptr) {
      Log::Fatal("FLC_BoosterCreateCompositeAdditive: primary_handle must wrap a GBDT Booster");
    }
  }
  const auto* sb = reinterpret_cast<const Falcata::Booster*>(secondary_handle);
  std::unique_ptr<Falcata::Booster> secondary_snap = sb->Clone(0, -1);
  const Falcata::GBDT* secondary_gbdt = dynamic_cast<const Falcata::GBDT*>(secondary_snap->GetBoosting());
  if (secondary_gbdt == nullptr) {
    Log::Fatal("FLC_BoosterCreateCompositeAdditive: secondary_handle must wrap a GBDT Booster");
  }
  const std::string obj = (objective_str != nullptr) ? std::string(objective_str) : std::string();
  std::unique_ptr<Falcata::CompositeBoosting> comp = Falcata::CompositeBoosting::CreateAdditive(
      primary_gbdt, secondary_gbdt, has_clip_bounds != 0, clip_lo, clip_hi, fallback_intercept, obj);
  auto out = std::unique_ptr<Falcata::Booster>(new Falcata::Booster(std::move(comp)));
  *out_handle = out.release();
  API_END();
}

int FLC_BoosterCreateCompositeL2Stack(BoosterHandle l1_strided_handle,
                                      BoosterHandle l2_residual_handle,
                                      const double* weights,
                                      int num_weights,
                                      double intercept,
                                      double sig_scale,
                                      const int32_t* top_col_indices,
                                      int num_top_cols,
                                      const char* objective_str,
                                      BoosterHandle* out_handle) {
  API_BEGIN();
  CHECK_NOTNULL(l1_strided_handle);
  CHECK_NOTNULL(l2_residual_handle);
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;
  if (num_weights <= 0) {
    Log::Fatal("FLC_BoosterCreateCompositeL2Stack: num_weights (%d) must be > 0", num_weights);
  }
  CHECK_NOTNULL(weights);
  if (num_top_cols < 0) {
    Log::Fatal("FLC_BoosterCreateCompositeL2Stack: num_top_cols (%d) must be >= 0", num_top_cols);
  }
  if (num_top_cols > 0) CHECK_NOTNULL(top_col_indices);
  const auto* l1_b = reinterpret_cast<const Falcata::Booster*>(l1_strided_handle);
  const auto* l2_b = reinterpret_cast<const Falcata::Booster*>(l2_residual_handle);
  std::unique_ptr<Falcata::Booster> l1_snap = l1_b->Clone(0, -1);
  std::unique_ptr<Falcata::Booster> l2_snap = l2_b->Clone(0, -1);
  const Falcata::GBDT* l1_gbdt = dynamic_cast<const Falcata::GBDT*>(l1_snap->GetBoosting());
  const Falcata::GBDT* l2_gbdt = dynamic_cast<const Falcata::GBDT*>(l2_snap->GetBoosting());
  if (l1_gbdt == nullptr || l2_gbdt == nullptr) {
    Log::Fatal("FLC_BoosterCreateCompositeL2Stack: l1_strided_handle and l2_residual_handle must wrap GBDT Boosters");
  }
  std::vector<double> w_vec(weights, weights + num_weights);
  std::vector<int32_t> top_vec;
  if (num_top_cols > 0) {
    top_vec.assign(top_col_indices, top_col_indices + num_top_cols);
  }
  const std::string obj = (objective_str != nullptr) ? std::string(objective_str) : std::string();
  std::unique_ptr<Falcata::CompositeBoosting> comp = Falcata::CompositeBoosting::CreateL2Stack(
      l1_gbdt, l2_gbdt, w_vec, intercept, sig_scale, top_vec, obj);
  auto out = std::unique_ptr<Falcata::Booster>(new Falcata::Booster(std::move(comp)));
  *out_handle = out.release();
  API_END();
}

int FLC_BoosterCreateSignedMagnitude(BoosterHandle size_handle, BoosterHandle direction_handle, int size_num_iteration,
                                     int direction_num_iteration, double magnitude_cap, BoosterHandle* out_handle) {
  API_BEGIN();
  CHECK_NOTNULL(size_handle);
  CHECK_NOTNULL(direction_handle);
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;
  const auto size_snap = reinterpret_cast<const Falcata::Booster*>(size_handle)
                             ->Clone(0, size_num_iteration > 0 ? size_num_iteration : -1);
  const auto direction_snap = reinterpret_cast<const Falcata::Booster*>(direction_handle)
                                  ->Clone(0, direction_num_iteration > 0 ? direction_num_iteration : -1);
  Falcata::HybridSignedMagnitudeSpec spec;
  spec.size = dynamic_cast<const Falcata::GBDT*>(size_snap->GetBoosting());
  spec.direction = dynamic_cast<const Falcata::GBDT*>(direction_snap->GetBoosting());
  spec.magnitude_cap = magnitude_cap;
  if (spec.size == nullptr || spec.direction == nullptr) {
    Log::Fatal("FLC_BoosterCreateSignedMagnitude: both handles must wrap a GBDT Booster");
  }
  std::unique_ptr<Falcata::Booster> out(
      new Falcata::Booster(Falcata::CompositeBoosting::CreateWithSignedMagnitude(nullptr, {spec}, 0.0)));
  *out_handle = out.release();
  API_END();
}

int FLC_BoosterAddSignedMagnitudeTerms(BoosterHandle base_handle, const BoosterHandle* term_handles,
                                       const double* weights, int32_t num_terms, double intercept,
                                       BoosterHandle* out_handle) {
  API_BEGIN();
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;
  if (num_terms < 1) {
    Log::Fatal("FLC_BoosterAddSignedMagnitudeTerms: num_terms must be >= 1, got %d", num_terms);
  }
  CHECK_NOTNULL(term_handles);
  CHECK_NOTNULL(weights);
  std::vector<std::unique_ptr<Falcata::Booster>> snaps;
  std::vector<Falcata::HybridSignedMagnitudeSpec> specs;
  std::vector<std::unique_ptr<Falcata::GBDT>> constants;
  for (int32_t i = 0; i < num_terms; ++i) {
    CHECK_NOTNULL(term_handles[i]);
    snaps.push_back(reinterpret_cast<const Falcata::Booster*>(term_handles[i])->Clone(0, -1));
    const auto* term = dynamic_cast<const Falcata::CompositeBoosting*>(snaps.back()->GetBoosting());
    if (term == nullptr || term->hybrid_signed_terms().size() != 1 || term->primary_gbdt() != nullptr ||
        term->secondary_gbdt() != nullptr || !term->hybrid_log1p_terms().empty() ||
        term->hybrid_rff_term() != nullptr || !term->hybrid_neural_terms().empty() ||
        term->hybrid_scalar_intercept() != 0.0) {
      Log::Fatal("FLC_BoosterAddSignedMagnitudeTerms: term %d was not made by FLC_BoosterCreateSignedMagnitude", i);
    }
    const auto& st = term->hybrid_signed_terms()[0];
    Falcata::HybridSignedMagnitudeSpec spec;
    spec.size = st.size.get();
    spec.direction = st.direction.get();
    spec.weight = st.weight * weights[i];
    if (spec.weight == 0.0) {
      // such a term only passes on its feature schema, so its trees must not show up in the result
      for (const Falcata::GBDT** head : {&spec.size, &spec.direction}) {
        constants.push_back(Falcata::GBDT::BuildMergedEnsemble({*head}, {0.0}, /*strided_members=*/false, {},
                                                               /*intercept=*/0.0));
        *head = constants.back().get();
      }
    }
    spec.magnitude_cap = st.magnitude_cap;
    specs.push_back(spec);
  }
  std::unique_ptr<Falcata::Booster> base_snap;
  if (base_handle != nullptr) {
    base_snap = reinterpret_cast<const Falcata::Booster*>(base_handle)->Clone(0, -1);
  }
  std::unique_ptr<Falcata::Booster> out(new Falcata::Booster(Falcata::CompositeBoosting::CreateWithSignedMagnitude(
      base_snap == nullptr ? nullptr : base_snap->GetBoosting(), specs, intercept)));
  *out_handle = out.release();
  API_END();
}

int FLC_BoosterIsComposite(BoosterHandle handle, int* out_is_composite, int* out_kind) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const auto* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const auto* comp = dynamic_cast<const Falcata::CompositeBoosting*>(ref->GetBoosting());
  if (out_is_composite != nullptr) *out_is_composite = (comp != nullptr) ? 1 : 0;
  if (out_kind != nullptr) *out_kind = (comp != nullptr) ? static_cast<int>(comp->kind()) : -1;
  API_END();
}

int FLC_EnsembleBuildL2Matrix(const double* fam_margins,
                              int64_t n_rows,
                              int n_families,
                              const double* weights,
                              double intercept,
                              double sig_scale,
                              const double* z_l1_override,
                              const void* raw_cols,
                              int raw_dtype,
                              int n_raw_cols_total,
                              const int32_t* top_col_indices,
                              int n_top_cols,
                              int num_threads,
                              void* out_l2,
                              int out_dtype,
                              double* out_z_l1) {
  API_BEGIN();
  Falcata::EnsembleBuildL2Matrix(
      fam_margins, n_rows, n_families, weights, intercept, sig_scale, z_l1_override,
      raw_cols, raw_dtype, n_raw_cols_total, top_col_indices, n_top_cols,
      num_threads, out_l2, out_dtype, out_z_l1);
  API_END();
}

int FLC_EnsembleSelectTopRawColsByGain(const BoosterHandle* boosters,
                                       int num_boosters,
                                       int num_raw_features,
                                       const int32_t* exclude_cols,
                                       int num_exclude_cols,
                                       int max_cols,
                                       int32_t* out_cols,
                                       int32_t* out_num_cols) {
  API_BEGIN();
  if (num_boosters < 0) {
    Log::Fatal("FLC_EnsembleSelectTopRawColsByGain: num_boosters (%d) must be >= 0", num_boosters);
  }
  if (num_boosters > 0) {
    CHECK_NOTNULL(boosters);
  }
  std::vector<std::vector<double>> booster_gains;
  booster_gains.reserve(static_cast<size_t>(num_boosters));
  for (int i = 0; i < num_boosters; ++i) {
    if (boosters[i] == nullptr) {
      Log::Fatal("FLC_EnsembleSelectTopRawColsByGain: boosters[%d] must be non-NULL", i);
    }
    const auto* ref = reinterpret_cast<const Falcata::Booster*>(boosters[i]);
    // Use Booster::FeatureImportance so the booster's shared read lock is acquired safely.
    booster_gains.push_back(ref->FeatureImportance(/*num_iteration=*/-1, C_API_FEATURE_IMPORTANCE_GAIN));
  }
  Falcata::EnsembleSelectTopRawColsByGain(
      booster_gains, num_raw_features, exclude_cols, num_exclude_cols,
      max_cols, out_cols, out_num_cols);
  API_END();
}

int FLC_BuildNestedInnerFolds(const uint8_t* outer_fold_ids,
                              int64_t n_rows,
                              int outer_fold,
                              int inner_nfold,
                              const double* y,
                              const int64_t* group_ids,
                              int is_classification,
                              uint64_t seed,
                              uint8_t* out_inner_fids,
                              int* out_inner_nfold) {
  API_BEGIN();
  Falcata::BuildNestedInnerFolds(
      outer_fold_ids, n_rows, outer_fold, inner_nfold, y, group_ids,
      is_classification, seed, out_inner_fids, out_inner_nfold);
  API_END();
}

int FLC_BuildL2InnerEarlyStopSplit(int64_t n_train,
                                   const double* y_train,
                                   const int64_t* group_ids,
                                   int is_classification,
                                   double valid_frac,
                                   uint64_t seed,
                                   uint8_t* out_is_valid,
                                   int64_t* out_n_valid) {
  API_BEGIN();
  Falcata::BuildL2InnerEarlyStopSplit(
      n_train, y_train, group_ids, is_classification, valid_frac, seed,
      out_is_valid, out_n_valid);
  API_END();
}

int FLC_BoosterCreateCompositeHybrid(
    int32_t num_raw_features,
    BoosterHandle primary_handle,
    BoosterHandle linear_handle,
    double linear_weight,
    int has_linear_clip,
    double linear_clip_lo,
    double linear_clip_hi,
    const BoosterHandle* log1p_handles,
    const double* log1p_weights,
    const double* log1p_smearings,
    const double* log1p_z_lo,
    const double* log1p_z_hi,
    int32_t num_log1p,
    const uint8_t* rff_bytes,
    int64_t rff_bytes_len,
    double rff_weight,
    const int32_t* rff_col_indices,
    int32_t num_rff_cols,
    const NeuralTabularHandle* neural_handles,
    const double* neural_weights,
    const int32_t* neural_group_ids,
    const int32_t* neural_num_col_indices,
    const int32_t* neural_num_col_offsets,
    const int32_t* neural_cat_col_indices,
    const int32_t* neural_cat_col_offsets,
    int32_t num_neural,
    double scalar_intercept,
    const double* class_intercepts,
    int32_t num_class_intercepts,
    double temperature,
    int is_binary,
    int32_t num_classes,
    const char* objective_str,
    BoosterHandle* out_handle) {
  API_BEGIN();
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;

  if (num_log1p < 0 || static_cast<uint32_t>(num_log1p) > Falcata::CompositeBoosting::kMaxHybridTerms) {
    Log::Fatal("FLC_BoosterCreateCompositeHybrid: num_log1p (%d) out of range [0, %u]",
               num_log1p, Falcata::CompositeBoosting::kMaxHybridTerms);
  }
  if (num_neural < 0 || static_cast<uint32_t>(num_neural) > Falcata::CompositeBoosting::kMaxHybridTerms) {
    Log::Fatal("FLC_BoosterCreateCompositeHybrid: num_neural (%d) out of range [0, %u]",
               num_neural, Falcata::CompositeBoosting::kMaxHybridTerms);
  }
  if (rff_bytes_len < 0) {
    Log::Fatal("FLC_BoosterCreateCompositeHybrid: rff_bytes_len (%" PRId64 ") must be >= 0", rff_bytes_len);
  }
  if (num_rff_cols < 0) {
    Log::Fatal("FLC_BoosterCreateCompositeHybrid: num_rff_cols (%d) must be >= 0", num_rff_cols);
  }
  if (num_class_intercepts < 0) {
    Log::Fatal("FLC_BoosterCreateCompositeHybrid: num_class_intercepts (%d) must be >= 0", num_class_intercepts);
  }

  std::unique_ptr<Falcata::Booster> primary_snap;
  const Falcata::GBDT* primary_gbdt = nullptr;
  if (primary_handle != nullptr) {
    const auto* pb = reinterpret_cast<const Falcata::Booster*>(primary_handle);
    primary_snap = pb->Clone(0, -1);
    primary_gbdt = dynamic_cast<const Falcata::GBDT*>(primary_snap->GetBoosting());
    if (primary_gbdt == nullptr) {
      Log::Fatal("FLC_BoosterCreateCompositeHybrid: primary_handle must wrap a GBDT Booster");
    }
  }

  std::unique_ptr<Falcata::Booster> linear_snap;
  const Falcata::GBDT* linear_gbdt = nullptr;
  if (linear_handle != nullptr) {
    const auto* lb = reinterpret_cast<const Falcata::Booster*>(linear_handle);
    linear_snap = lb->Clone(0, -1);
    linear_gbdt = dynamic_cast<const Falcata::GBDT*>(linear_snap->GetBoosting());
    if (linear_gbdt == nullptr) {
      Log::Fatal("FLC_BoosterCreateCompositeHybrid: linear_handle must wrap a GBDT Booster");
    }
  }

  std::vector<std::unique_ptr<Falcata::Booster>> log1p_snaps;
  std::vector<Falcata::HybridLog1pSpec> log1p_specs;
  if (num_log1p > 0) {
    CHECK_NOTNULL(log1p_handles);
    CHECK_NOTNULL(log1p_weights);
    CHECK_NOTNULL(log1p_smearings);
    CHECK_NOTNULL(log1p_z_lo);
    CHECK_NOTNULL(log1p_z_hi);
    log1p_snaps.reserve(static_cast<size_t>(num_log1p));
    log1p_specs.reserve(static_cast<size_t>(num_log1p));
    for (int32_t i = 0; i < num_log1p; ++i) {
      CHECK_NOTNULL(log1p_handles[i]);
      const auto* b = reinterpret_cast<const Falcata::Booster*>(log1p_handles[i]);
      auto snap = b->Clone(0, -1);
      const auto* g = dynamic_cast<const Falcata::GBDT*>(snap->GetBoosting());
      if (g == nullptr) {
        Log::Fatal("FLC_BoosterCreateCompositeHybrid: log1p_handles[%d] must wrap a GBDT Booster", i);
      }
      Falcata::HybridLog1pSpec sp;
      sp.booster = g;
      sp.weight = log1p_weights[i];
      sp.smearing = log1p_smearings[i];
      sp.z_lo = log1p_z_lo[i];
      sp.z_hi = log1p_z_hi[i];
      log1p_snaps.push_back(std::move(snap));
      log1p_specs.push_back(sp);
    }
  }

  std::unique_ptr<Falcata::RFFKernelModelData> rff_model;
  Falcata::HybridRFFSpec rff_spec;
  const Falcata::HybridRFFSpec* rff_spec_ptr = nullptr;
  if (rff_bytes_len > 0) {
    CHECK_NOTNULL(rff_bytes);
    rff_model = Falcata::RFFKernelModelData::FromBytes(rff_bytes, rff_bytes_len);
    rff_spec.model = rff_model.get();
    rff_spec.weight = rff_weight;
    if (num_rff_cols > 0) {
      CHECK_NOTNULL(rff_col_indices);
      rff_spec.col_indices.assign(rff_col_indices, rff_col_indices + num_rff_cols);
    }
    rff_spec_ptr = &rff_spec;
  }

  std::vector<Falcata::HybridNeuralSpec> neural_specs;
  if (num_neural > 0) {
    CHECK_NOTNULL(neural_handles);
    CHECK_NOTNULL(neural_weights);
    if (neural_num_col_offsets != nullptr) {
      if (neural_num_col_offsets[0] != 0) {
        Log::Fatal("FLC_BoosterCreateCompositeHybrid: neural_num_col_offsets[0] must be 0");
      }
      for (int32_t i = 0; i < num_neural; ++i) {
        if (neural_num_col_offsets[i + 1] < neural_num_col_offsets[i]) {
          Log::Fatal("FLC_BoosterCreateCompositeHybrid: non-monotonic neural_num_col_offsets");
        }
      }
    }
    if (neural_cat_col_offsets != nullptr) {
      if (neural_cat_col_offsets[0] != 0) {
        Log::Fatal("FLC_BoosterCreateCompositeHybrid: neural_cat_col_offsets[0] must be 0");
      }
      for (int32_t i = 0; i < num_neural; ++i) {
        if (neural_cat_col_offsets[i + 1] < neural_cat_col_offsets[i]) {
          Log::Fatal("FLC_BoosterCreateCompositeHybrid: non-monotonic neural_cat_col_offsets");
        }
      }
    }
    neural_specs.reserve(static_cast<size_t>(num_neural));
    for (int32_t i = 0; i < num_neural; ++i) {
      CHECK_NOTNULL(neural_handles[i]);
      const auto* nm = reinterpret_cast<const Falcata::NeuralTabularModelData*>(neural_handles[i]);
      Falcata::HybridNeuralSpec sp;
      sp.model = nm;
      sp.weight = neural_weights[i];
      if (neural_group_ids != nullptr) {
        if (neural_group_ids[i] < 0) {
          Log::Fatal("FLC_BoosterCreateCompositeHybrid: neural_group_ids[%d]=%d must be >= 0",
                     i, neural_group_ids[i]);
        }
        sp.group_id = neural_group_ids[i];
      }
      if (neural_num_col_offsets != nullptr) {
        const int32_t lo = neural_num_col_offsets[i];
        const int32_t hi = neural_num_col_offsets[i + 1];
        if (hi > lo) {
          CHECK_NOTNULL(neural_num_col_indices);
          sp.num_col_indices.assign(neural_num_col_indices + lo, neural_num_col_indices + hi);
        }
      }
      if (neural_cat_col_offsets != nullptr) {
        const int32_t lo = neural_cat_col_offsets[i];
        const int32_t hi = neural_cat_col_offsets[i + 1];
        if (hi > lo) {
          CHECK_NOTNULL(neural_cat_col_indices);
          sp.cat_col_indices.assign(neural_cat_col_indices + lo, neural_cat_col_indices + hi);
        }
      }
      neural_specs.push_back(std::move(sp));
    }
  }

  std::vector<double> ci_vec;
  if (num_class_intercepts > 0) {
    CHECK_NOTNULL(class_intercepts);
    ci_vec.assign(class_intercepts, class_intercepts + num_class_intercepts);
  }

  const std::string obj = (objective_str != nullptr) ? std::string(objective_str) : std::string();
  std::unique_ptr<Falcata::CompositeBoosting> comp = Falcata::CompositeBoosting::CreateHybrid(
      num_raw_features, primary_gbdt, linear_gbdt, linear_weight,
      has_linear_clip != 0, linear_clip_lo, linear_clip_hi,
      log1p_specs, rff_spec_ptr, neural_specs,
      scalar_intercept, ci_vec, temperature,
      is_binary != 0, num_classes, obj);
  auto out = std::unique_ptr<Falcata::Booster>(new Falcata::Booster(std::move(comp)));
  *out_handle = out.release();
  API_END();
}
