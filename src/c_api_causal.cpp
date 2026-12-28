/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <Falcata/causal_forest.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "c_api_internal.hpp"
#include "causal/causal_split_math.hpp"
#include "metal/specialized_device.hpp"

using Falcata::FLC_APIHandleException;

namespace {

constexpr uint32_t kDomainNuisanceFold = 0x43464E46u;  // "CFNF"

struct ScopedDatasetHandle {
  DatasetHandle handle = nullptr;
  ~ScopedDatasetHandle() noexcept {
    if (handle != nullptr) {
      (void)FLC_DatasetFree(handle);
    }
  }
};

struct ScopedBoosterHandle {
  BoosterHandle handle = nullptr;
  ~ScopedBoosterHandle() noexcept {
    if (handle != nullptr) {
      (void)FLC_BoosterFree(handle);
    }
  }
};

// Extract num_boost_round=<N> from optional nuisance_params string and return remaining params.
int32_t ExtractNumBoostRound(const char* nuisance_params, std::string* cleaned_params) {
  int32_t num_rounds = 100;
  cleaned_params->clear();
  if (nuisance_params == nullptr || nuisance_params[0] == '\0') {
    return num_rounds;
  }
  std::istringstream iss(nuisance_params);
  std::string tok;
  while (iss >> tok) {
    const size_t eq = tok.find('=');
    if (eq != std::string::npos) {
      const std::string key = tok.substr(0, eq);
      const std::string val = tok.substr(eq + 1);
      if (key == "num_boost_round" || key == "num_iterations" || key == "n_estimators") {
        char* endp = nullptr;
        const int64_t parsed = static_cast<int64_t>(std::strtoll(val.c_str(), &endp, 10));
        if (endp == val.c_str() || *endp != '\0' || parsed < 1 || parsed > 100000) {
          Falcata::Log::Fatal("CausalForest: invalid nuisance %s='%s' (expected integer in [1, 100000]).",
                              key.c_str(), val.c_str());
        }
        num_rounds = static_cast<int32_t>(parsed);
        continue;
      }
    }
    if (!cleaned_params->empty()) cleaned_params->push_back(' ');
    cleaned_params->append(tok);
  }
  return num_rounds;
}

// Deterministic Fisher-Yates shuffle using Philox4x32-10.
void PhiloxShuffle(std::vector<int32_t>* vec, uint64_t seed, uint32_t stream_id) {
  const uint32_t key_lo = static_cast<uint32_t>(seed & 0xffffffffULL);
  const uint32_t key_hi = static_cast<uint32_t>(seed >> 32);
  uint32_t step = 0u;
  const size_t n = vec->size();
  for (size_t i = n; i > 1u; --i) {
    const uint32_t j = Falcata::CausalMath::CFPhiloxBounded(
        key_lo, key_hi, stream_id, &step, kDomainNuisanceFold, static_cast<uint32_t>(i));
    std::swap((*vec)[i - 1u], (*vec)[static_cast<size_t>(j)]);
  }
}

// Build ONE shared K-fold partition for both Y and W nuisance models.
// When binary_arm is non-null, stratify across treated and control arms so every fold
// preserves treatment balance.
std::vector<int32_t> BuildNuisanceFolds(int32_t nrow,
                                        int32_t k_folds,
                                        const uint8_t* binary_arm,
                                        uint64_t seed) {
  std::vector<int32_t> fold_ids(static_cast<size_t>(nrow), 0);
  if (binary_arm != nullptr) {
    std::vector<int32_t> idx_t, idx_c;
    idx_t.reserve(static_cast<size_t>(nrow));
    idx_c.reserve(static_cast<size_t>(nrow));
    for (int32_t i = 0; i < nrow; ++i) {
      if (binary_arm[i] == 1u) {
        idx_t.push_back(i);
      } else {
        idx_c.push_back(i);
      }
    }
    PhiloxShuffle(&idx_t, seed, 1u);
    PhiloxShuffle(&idx_c, seed, 2u);
    for (size_t i = 0; i < idx_t.size(); ++i) {
      fold_ids[static_cast<size_t>(idx_t[i])] = static_cast<int32_t>(i % static_cast<size_t>(k_folds));
    }
    for (size_t i = 0; i < idx_c.size(); ++i) {
      fold_ids[static_cast<size_t>(idx_c[i])] = static_cast<int32_t>(i % static_cast<size_t>(k_folds));
    }
  } else {
    std::vector<int32_t> idx(static_cast<size_t>(nrow));
    for (int32_t i = 0; i < nrow; ++i) idx[static_cast<size_t>(i)] = i;
    PhiloxShuffle(&idx, seed, 0u);
    for (int32_t i = 0; i < nrow; ++i) {
      fold_ids[static_cast<size_t>(idx[static_cast<size_t>(i)])] = i % k_folds;
    }
  }
  return fold_ids;
}

// Compute leak-free K-fold out-of-fold nuisance predictions natively via Falcata's GBDT core.
void FitOOFNuisanceNative(const float* X,
                          int32_t nrow,
                          int32_t ncol,
                          const double* target,
                          const double* sample_weight,
                          const std::vector<int32_t>& fold_ids,
                          int32_t k_folds,
                          bool is_binary,
                          int32_t use_cuda,
                          int32_t gpu_device_id,
                          uint64_t learner_seed,
                          int32_t num_threads,
                          const std::string& extra_params,
                          int32_t num_rounds,
                          const char* name,
                          std::vector<double>* out_oof) {
  out_oof->assign(static_cast<size_t>(nrow), 0.0);

  const int32_t min_leaf = std::max<int32_t>(2, std::min<int32_t>(20, nrow / (4 * k_folds)));
  const char* dev_str = "cpu";
  if (use_cuda == static_cast<int32_t>(Falcata::SpecializedDevice::kCUDA)) {
    dev_str = "cuda";
  } else if (use_cuda == static_cast<int32_t>(Falcata::SpecializedDevice::kMetal)) {
    dev_str = "metal";
  }
  std::ostringstream oss;
  oss << "device_type=" << dev_str
      << " gpu_device_id=" << gpu_device_id
      << " objective=" << (is_binary ? "binary" : "regression")
      << " learning_rate=0.05"
      << " num_leaves=15"
      << " min_data_in_leaf=" << min_leaf
      << " feature_pre_filter=false"
      << " feature_fraction=0.8"
      << " bagging_fraction=0.8"
      << " bagging_freq=1"
      << " verbosity=-1"
      << " seed=" << static_cast<int32_t>(learner_seed & 0x7fffffffULL);
  if (num_threads > 0) {
    oss << " num_threads=" << num_threads;
  }
  if (!extra_params.empty()) {
    oss << " " << extra_params;
  }
  const std::string params_str = oss.str();

  std::vector<float> X_tr, X_va;
  std::vector<float> y_tr_f32, w_tr_f32;
  std::vector<int32_t> va_indices;
  std::vector<double> va_preds;

  for (int32_t fi = 0; fi < k_folds; ++fi) {
    va_indices.clear();
    int32_t n_tr = 0;
    for (int32_t i = 0; i < nrow; ++i) {
      if (fold_ids[static_cast<size_t>(i)] == fi) {
        va_indices.push_back(i);
      } else {
        ++n_tr;
      }
    }
    const int32_t n_va = static_cast<int32_t>(va_indices.size());
    if (n_va == 0) continue;
    if (n_tr == 0) {
      Falcata::Log::Fatal("CausalForest: nuisance fold %d has empty training split.", fi);
    }

    X_tr.resize(static_cast<size_t>(n_tr) * static_cast<size_t>(ncol));
    X_va.resize(static_cast<size_t>(n_va) * static_cast<size_t>(ncol));
    y_tr_f32.resize(static_cast<size_t>(n_tr));
    if (sample_weight != nullptr) {
      w_tr_f32.resize(static_cast<size_t>(n_tr));
    }

    int32_t tr_pos = 0;
    double first_y = 0.0;
    bool all_const = true;
    double w_sum = 0.0;
    double wy_sum = 0.0;
    for (int32_t i = 0; i < nrow; ++i) {
      if (fold_ids[static_cast<size_t>(i)] == fi) continue;
      std::memcpy(X_tr.data() + static_cast<size_t>(tr_pos) * static_cast<size_t>(ncol),
                  X + static_cast<size_t>(i) * static_cast<size_t>(ncol),
                  static_cast<size_t>(ncol) * sizeof(float));
      const double yi = target[i];
      y_tr_f32[static_cast<size_t>(tr_pos)] = static_cast<float>(yi);
      const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
      if (sample_weight != nullptr) {
        w_tr_f32[static_cast<size_t>(tr_pos)] = static_cast<float>(wi);
      }
      if (tr_pos == 0) {
        first_y = yi;
      } else if (yi != first_y) {
        all_const = false;
      }
      w_sum += wi;
      wy_sum += wi * yi;
      ++tr_pos;
    }

    if (all_const || !(w_sum > 0.0)) {
      const double fill = (w_sum > 0.0) ? (wy_sum / w_sum) : first_y;
      for (int32_t idx : va_indices) {
        (*out_oof)[static_cast<size_t>(idx)] = fill;
      }
      continue;
    }

    for (int32_t j = 0; j < n_va; ++j) {
      const int32_t r = va_indices[static_cast<size_t>(j)];
      std::memcpy(X_va.data() + static_cast<size_t>(j) * static_cast<size_t>(ncol),
                  X + static_cast<size_t>(r) * static_cast<size_t>(ncol),
                  static_cast<size_t>(ncol) * sizeof(float));
    }

    ScopedDatasetHandle ds;
    if (FLC_DatasetCreateFromMat(X_tr.data(), C_API_DTYPE_FLOAT32, n_tr, ncol, 1,
                                 params_str.c_str(), nullptr, &ds.handle) != 0) {
      Falcata::Log::Fatal("CausalForest: nuisance %s dataset creation failed: %s", name, FLC_GetLastError());
    }
    if (FLC_DatasetSetField(ds.handle, "label", y_tr_f32.data(), n_tr, C_API_DTYPE_FLOAT32) != 0) {
      Falcata::Log::Fatal("CausalForest: nuisance %s set label failed: %s", name, FLC_GetLastError());
    }
    if (sample_weight != nullptr) {
      if (FLC_DatasetSetField(ds.handle, "weight", w_tr_f32.data(), n_tr, C_API_DTYPE_FLOAT32) != 0) {
        Falcata::Log::Fatal("CausalForest: nuisance %s set weight failed: %s", name, FLC_GetLastError());
      }
    }

    ScopedBoosterHandle booster;
    if (FLC_BoosterCreate(ds.handle, params_str.c_str(), &booster.handle) != 0) {
      Falcata::Log::Fatal("CausalForest: nuisance %s booster creation failed: %s", name, FLC_GetLastError());
    }
    for (int32_t iter = 0; iter < num_rounds; ++iter) {
      int is_finished = 0;
      if (FLC_BoosterUpdateOneIter(booster.handle, &is_finished) != 0) {
        Falcata::Log::Fatal("CausalForest: nuisance %s training failed: %s", name, FLC_GetLastError());
      }
      if (is_finished != 0) break;
    }

    va_preds.assign(static_cast<size_t>(n_va), 0.0);
    int64_t out_len = 0;
    int pred_rc = 0;
    if (use_cuda == static_cast<int32_t>(Falcata::SpecializedDevice::kCUDA)) {
      pred_rc = FLC_BoosterPredictForMatCUDA(
          booster.handle, X_va.data(), C_API_DTYPE_FLOAT32, n_va, ncol, ncol, 1, 0, nullptr,
          C_API_PREDICT_NORMAL, 0, -1, params_str.c_str(), 0, &out_len, va_preds.data(), nullptr);
    } else if (use_cuda == static_cast<int32_t>(Falcata::SpecializedDevice::kMetal)) {
      int has_metal_pred = 0;
      if (FLC_HasMetalPredictor(&has_metal_pred) == 0 && has_metal_pred != 0) {
        pred_rc = FLC_BoosterPredictForMatMetal(
            booster.handle, X_va.data(), C_API_DTYPE_FLOAT32, n_va, ncol, 1,
            C_API_PREDICT_NORMAL, 0, -1, params_str.c_str(), &out_len, va_preds.data());
      } else {
        pred_rc = FLC_BoosterPredictForMat(
            booster.handle, X_va.data(), C_API_DTYPE_FLOAT32, n_va, ncol, 1,
            C_API_PREDICT_NORMAL, 0, -1, params_str.c_str(), &out_len, va_preds.data());
      }
    } else {
      pred_rc = FLC_BoosterPredictForMat(
          booster.handle, X_va.data(), C_API_DTYPE_FLOAT32, n_va, ncol, 1,
          C_API_PREDICT_NORMAL, 0, -1, params_str.c_str(), &out_len, va_preds.data());
    }
    if (pred_rc != 0 || out_len != n_va) {
      Falcata::Log::Fatal("CausalForest: nuisance %s prediction failed: %s", name, FLC_GetLastError());
    }

    for (int32_t j = 0; j < n_va; ++j) {
      const double p = va_preds[static_cast<size_t>(j)];
      if (!std::isfinite(p)) {
        Falcata::Log::Fatal("CausalForest: nuisance %s model produced non-finite prediction at row %d.",
                            name, va_indices[static_cast<size_t>(j)]);
      }
      (*out_oof)[static_cast<size_t>(va_indices[static_cast<size_t>(j)])] = p;
    }
  }
}

}  // namespace

int FLC_CausalForestFit(const float* data_row_major,
                        int64_t nrow,
                        int32_t ncol,
                        const double* y,
                        const double* treatment,
                        const double* sample_weight,
                        const uint8_t* treatment_arm,
                        const double* y_hat,
                        const double* w_hat,
                        int32_t num_trees,
                        int32_t max_depth,
                        int32_t max_leaves,
                        int32_t max_bins,
                        int32_t min_samples_leaf,
                        int32_t min_treatment_leaf,
                        int32_t criterion,
                        int32_t honest,
                        double honest_fraction,
                        double subsample_fraction,
                        double colsample_fraction,
                        double alpha_imbalance,
                        int32_t stabilize_splits,
                        int32_t normalization_penalty,
                        int32_t ci_group_size,
                        int32_t default_aggregation,
                        int32_t orthogonalize,
                        int32_t nuisance_folds,
                        const char* nuisance_params,
                        int32_t use_cuda,
                        int32_t gpu_device_id,
                        uint64_t seed,
                        int32_t num_threads,
                        double* out_y_hat,
                        double* out_w_hat,
                        CausalForestHandle* out_handle) {
  API_BEGIN();
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;

  if (nrow < 2 || nrow > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    Falcata::Log::Fatal("CausalForest: nrow (%" PRId64 ") must be in [2, INT32_MAX].", nrow);
  }
  if (ncol < 1) {
    Falcata::Log::Fatal("CausalForest: ncol (%d) must be >= 1.", ncol);
  }
  if (gpu_device_id < 0) {
    Falcata::Log::Fatal("CausalForest: gpu_device_id (%d) must be >= 0.", gpu_device_id);
  }
  CHECK_NOTNULL(data_row_major);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(treatment);

  const Falcata::SpecializedDevice resolved_dev =
      Falcata::ResolveSpecializedDevice(use_cuda, "FLC_CausalForestFit");
  const int32_t resolved_mode = static_cast<int32_t>(resolved_dev);

  Falcata::CausalForestConfig cfg;
  cfg.num_trees = num_trees;
  cfg.max_depth = max_depth;
  cfg.max_leaves = max_leaves;
  cfg.max_bins = max_bins;
  cfg.min_samples_leaf = min_samples_leaf;
  cfg.min_treatment_leaf = min_treatment_leaf;
  cfg.criterion = criterion;
  cfg.honest = honest;
  cfg.honest_fraction = honest_fraction;
  cfg.subsample_fraction = subsample_fraction;
  cfg.colsample_fraction = colsample_fraction;
  cfg.alpha_imbalance = alpha_imbalance;
  cfg.stabilize_splits = stabilize_splits;
  cfg.normalization_penalty = normalization_penalty;
  cfg.ci_group_size = ci_group_size;
  cfg.default_aggregation = default_aggregation;
#ifdef USE_METAL
  cfg.use_cuda = use_cuda;
#else
  cfg.use_cuda = resolved_mode;
#endif  // USE_METAL
  cfg.gpu_device_id = gpu_device_id;
  cfg.seed = seed;
  cfg.num_threads = num_threads;

  const double* y_fit_ptr = y;
  const double* w_fit_ptr = treatment;
  const uint8_t* arm_ptr = treatment_arm;

  std::vector<double> y_resid, w_resid;
  std::vector<double> y_hat_buf, w_hat_buf;
  std::vector<uint8_t> derived_arm;

  if (orthogonalize != 0 && criterion == Falcata::kCausalCriterionGRF) {
    // Validate core inputs before spending time training nuisance models.
    if (y_hat == nullptr || w_hat == nullptr) {
      if (nuisance_folds < 2) {
        Falcata::Log::Fatal("CausalForest: nuisance_folds (%d) must be >= 2 when orthogonalize=1.", nuisance_folds);
      }
      if (nuisance_folds > static_cast<int32_t>(nrow)) {
        Falcata::Log::Fatal("CausalForest: nuisance_folds (%d) must be <= nrow (%" PRId64 ").", nuisance_folds, nrow);
      }
    }

    bool y_is_bin = true;
    bool w_is_bin = true;
    double w_t_wt = 0.0, w_c_wt = 0.0;
    double tot_wt = 0.0;
    for (int64_t i = 0; i < nrow; ++i) {
      if (!std::isfinite(y[i])) {
        Falcata::Log::Fatal("CausalForest: y[%" PRId64 "] is non-finite.", i);
      }
      if (!std::isfinite(treatment[i])) {
        Falcata::Log::Fatal("CausalForest: treatment[%" PRId64 "] is non-finite.", i);
      }
      double sw = 1.0;
      if (sample_weight != nullptr) {
        sw = sample_weight[i];
        if (!std::isfinite(sw) || sw < 0.0) {
          Falcata::Log::Fatal("CausalForest: sample_weight[%" PRId64 "] (%g) must be finite and >= 0.", i, sw);
        }
      }
      tot_wt += sw;
      if (y[i] != 0.0 && y[i] != 1.0) y_is_bin = false;
      if (treatment[i] == 1.0) {
        w_t_wt += sw;
      } else if (treatment[i] == 0.0) {
        w_c_wt += sw;
      } else {
        w_is_bin = false;
      }
    }
    if (!(tot_wt > 0.0)) {
      Falcata::Log::Fatal("CausalForest: total sample weight must be > 0.");
    }

    // Preserve original binary treatment arm so min_treatment_leaf remains enforced after residualization!
    if (arm_ptr == nullptr && w_is_bin && w_t_wt > 0.0 && w_c_wt > 0.0) {
      derived_arm.resize(static_cast<size_t>(nrow));
      for (int64_t i = 0; i < nrow; ++i) {
        derived_arm[static_cast<size_t>(i)] = (treatment[i] == 1.0) ? 1u : 0u;
      }
      arm_ptr = derived_arm.data();
    }

    const int32_t nrow32 = static_cast<int32_t>(nrow);
    std::string cleaned_params;
    const int32_t num_rounds = ExtractNumBoostRound(nuisance_params, &cleaned_params);

    // One shared stratified fold partition for both Y and W nuisance models.
    std::vector<int32_t> fold_ids;
    if (y_hat == nullptr || w_hat == nullptr) {
      fold_ids = BuildNuisanceFolds(nrow32, nuisance_folds, arm_ptr, seed ^ 0x55AA55AA55AA55AAULL);
    }

    if (y_hat != nullptr) {
      y_hat_buf.assign(y_hat, y_hat + nrow);
      for (int64_t i = 0; i < nrow; ++i) {
        if (!std::isfinite(y_hat_buf[static_cast<size_t>(i)])) {
          Falcata::Log::Fatal("CausalForest: supplied y_hat[%" PRId64 "] is non-finite.", i);
        }
      }
    } else {
      FitOOFNuisanceNative(data_row_major, nrow32, ncol, y, sample_weight, fold_ids, nuisance_folds,
                           y_is_bin, resolved_mode, gpu_device_id, seed ^ 0x13579BDFULL,
                           num_threads, cleaned_params, num_rounds, "outcome", &y_hat_buf);
    }

    if (w_hat != nullptr) {
      w_hat_buf.assign(w_hat, w_hat + nrow);
      for (int64_t i = 0; i < nrow; ++i) {
        if (!std::isfinite(w_hat_buf[static_cast<size_t>(i)])) {
          Falcata::Log::Fatal("CausalForest: supplied w_hat[%" PRId64 "] is non-finite.", i);
        }
      }
    } else {
      FitOOFNuisanceNative(data_row_major, nrow32, ncol, treatment, sample_weight, fold_ids, nuisance_folds,
                           (arm_ptr != nullptr), resolved_mode, gpu_device_id, seed ^ 0x2468ACE1ULL,
                           num_threads, cleaned_params, num_rounds, "propensity", &w_hat_buf);
    }

    y_resid.resize(static_cast<size_t>(nrow));
    w_resid.resize(static_cast<size_t>(nrow));
    for (int64_t i = 0; i < nrow; ++i) {
      y_resid[static_cast<size_t>(i)] = y[i] - y_hat_buf[static_cast<size_t>(i)];
      w_resid[static_cast<size_t>(i)] = treatment[i] - w_hat_buf[static_cast<size_t>(i)];
    }
    if (out_y_hat != nullptr) {
      std::memcpy(out_y_hat, y_hat_buf.data(), static_cast<size_t>(nrow) * sizeof(double));
    }
    if (out_w_hat != nullptr) {
      std::memcpy(out_w_hat, w_hat_buf.data(), static_cast<size_t>(nrow) * sizeof(double));
    }
    y_fit_ptr = y_resid.data();
    w_fit_ptr = w_resid.data();
  }

  std::unique_ptr<Falcata::CausalForestModel> model;
  Falcata::FitCausalForest(data_row_major, nrow, ncol, y_fit_ptr, w_fit_ptr, sample_weight, arm_ptr, cfg, &model);
  *out_handle = reinterpret_cast<CausalForestHandle>(model.release());
  API_END();
}

int FLC_CausalForestPredict(CausalForestHandle handle,
                            const float* data_row_major,
                            int64_t nrow,
                            int32_t ncol,
                            int32_t aggregation_mode,
                            int32_t use_cuda,
                            int32_t num_threads,
                            double* out_cate,
                            double* out_std) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const auto* model = reinterpret_cast<const Falcata::CausalForestModel*>(handle);
  Falcata::PredictCausalForest(*model, data_row_major, nrow, ncol, aggregation_mode,
                               use_cuda, num_threads, out_cate, out_std);
  API_END();
}

int FLC_CausalForestPredictInterval(CausalForestHandle handle,
                                    const float* data_row_major,
                                    int64_t nrow,
                                    int32_t ncol,
                                    int32_t aggregation_mode,
                                    double alpha,
                                    int32_t use_cuda,
                                    int32_t num_threads,
                                    double* out_cate,
                                    double* out_lower,
                                    double* out_upper) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const auto* model = reinterpret_cast<const Falcata::CausalForestModel*>(handle);
  Falcata::PredictCausalForestInterval(*model, data_row_major, nrow, ncol, aggregation_mode, alpha,
                                       use_cuda, num_threads, out_cate, out_lower, out_upper);
  API_END();
}

int FLC_CausalForestEstimateATE(CausalForestHandle handle,
                                const float* data_row_major,
                                int64_t nrow,
                                int32_t ncol,
                                int32_t aggregation_mode,
                                double alpha,
                                int32_t use_cuda,
                                int32_t num_threads,
                                double* out_ate,
                                double* out_se,
                                double* out_lower,
                                double* out_upper) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const auto* model = reinterpret_cast<const Falcata::CausalForestModel*>(handle);
  Falcata::EstimateCausalForestATE(*model, data_row_major, nrow, ncol, aggregation_mode, alpha,
                                   use_cuda, num_threads, out_ate, out_se, out_lower, out_upper);
  API_END();
}

int FLC_UpliftMetrics(const double* y_true,
                      const double* uplift_pred,
                      const double* treatment,
                      int64_t nrow,
                      double k_fraction,
                      int32_t normalize,
                      double* out_qini,
                      double* out_auuc,
                      double* out_uplift_k) {
  API_BEGIN();
  Falcata::ComputeUpliftMetrics(y_true, uplift_pred, treatment, nrow, k_fraction, normalize,
                                out_qini, out_auuc, out_uplift_k);
  API_END();
}

int FLC_CausalForestGetInfo(CausalForestHandle handle,
                            int32_t* out_num_trees,
                            int32_t* out_num_features,
                            int32_t* out_max_depth,
                            int32_t* out_max_leaves,
                            int32_t* out_max_bins,
                            int32_t* out_min_samples_leaf,
                            int32_t* out_min_treatment_leaf,
                            int32_t* out_criterion,
                            int32_t* out_honest,
                            int32_t* out_stabilize_splits,
                            int32_t* out_norm_penalty,
                            int32_t* out_ci_group_size,
                            int32_t* out_default_agg,
                            uint64_t* out_seed,
                            double* out_honest_fraction,
                            double* out_subsample_fraction,
                            double* out_colsample_fraction,
                            double* out_alpha_imbalance,
                            double* out_feature_importances) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const auto* model = reinterpret_cast<const Falcata::CausalForestModel*>(handle);
  if (out_num_trees != nullptr) *out_num_trees = model->num_trees;
  if (out_num_features != nullptr) *out_num_features = model->num_features;
  if (out_max_depth != nullptr) *out_max_depth = model->max_depth;
  if (out_max_leaves != nullptr) *out_max_leaves = model->max_leaves;
  if (out_max_bins != nullptr) *out_max_bins = model->max_bins;
  if (out_min_samples_leaf != nullptr) *out_min_samples_leaf = model->min_samples_leaf;
  if (out_min_treatment_leaf != nullptr) *out_min_treatment_leaf = model->min_treatment_leaf;
  if (out_criterion != nullptr) *out_criterion = model->criterion;
  if (out_honest != nullptr) *out_honest = model->honest;
  if (out_stabilize_splits != nullptr) *out_stabilize_splits = model->stabilize_splits;
  if (out_norm_penalty != nullptr) *out_norm_penalty = model->normalization_penalty;
  if (out_ci_group_size != nullptr) *out_ci_group_size = model->ci_group_size;
  if (out_default_agg != nullptr) *out_default_agg = model->default_aggregation;
  if (out_seed != nullptr) *out_seed = model->seed;
  if (out_honest_fraction != nullptr) *out_honest_fraction = model->honest_fraction;
  if (out_subsample_fraction != nullptr) *out_subsample_fraction = model->subsample_fraction;
  if (out_colsample_fraction != nullptr) *out_colsample_fraction = model->colsample_fraction;
  if (out_alpha_imbalance != nullptr) *out_alpha_imbalance = model->alpha_imbalance;
  if (out_feature_importances != nullptr && !model->feature_importances.empty()) {
    std::memcpy(out_feature_importances, model->feature_importances.data(),
                model->feature_importances.size() * sizeof(double));
  }
  API_END();
}

int FLC_CausalForestSaveToFile(CausalForestHandle handle, const char* filename) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(filename);
  const auto* model = reinterpret_cast<const Falcata::CausalForestModel*>(handle);
  Falcata::SaveCausalForestToFile(*model, filename);
  API_END();
}

int FLC_CausalForestSaveToBuffer(CausalForestHandle handle,
                                 int64_t buffer_len,
                                 int64_t* out_len,
                                 char* out_buffer) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  if (buffer_len < 0) {
    Falcata::Log::Fatal("FLC_CausalForestSaveToBuffer: buffer_len must be >= 0.");
  }
  const auto* model = reinterpret_cast<const Falcata::CausalForestModel*>(handle);
  const size_t req_bytes = Falcata::ComputeCausalForestSerializedBytes(*model);
  if (req_bytes > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
    Falcata::Log::Fatal("FLC_CausalForestSaveToBuffer: serialized size exceeds INT64_MAX.");
  }
  const int64_t req_len = static_cast<int64_t>(req_bytes);
  *out_len = req_len;
  if (buffer_len > 0) {
    CHECK_NOTNULL(out_buffer);
    if (buffer_len < req_len) {
      Falcata::Log::Fatal("FLC_CausalForestSaveToBuffer: buffer_len (%" PRId64 ") < required (%" PRId64 ").",
                          buffer_len, req_len);
    }
    std::string bytes;
    Falcata::SerializeCausalForest(*model, &bytes);
    if (static_cast<int64_t>(bytes.size()) != req_len) {
      Falcata::Log::Fatal("FLC_CausalForestSaveToBuffer: serialized byte count mismatch.");
    }
    if (!bytes.empty()) {
      std::memcpy(out_buffer, bytes.data(), bytes.size());
    }
  }
  API_END();
}

int FLC_CausalForestLoadFromFile(const char* filename,
                                 int32_t gpu_device_id,
                                 CausalForestHandle* out_handle) {
  API_BEGIN();
  CHECK_NOTNULL(filename);
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;
  std::unique_ptr<Falcata::CausalForestModel> model;
  Falcata::LoadCausalForestFromFile(filename, gpu_device_id, &model);
  *out_handle = reinterpret_cast<CausalForestHandle>(model.release());
  API_END();
}

int FLC_CausalForestLoadFromBuffer(const char* buffer,
                                   int64_t buffer_len,
                                   int32_t gpu_device_id,
                                   CausalForestHandle* out_handle) {
  API_BEGIN();
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;
  if (buffer_len < 0) {
    Falcata::Log::Fatal("FLC_CausalForestLoadFromBuffer: buffer_len must be >= 0.");
  }
  std::unique_ptr<Falcata::CausalForestModel> model;
  Falcata::DeserializeCausalForest(buffer, static_cast<size_t>(buffer_len), gpu_device_id, &model);
  *out_handle = reinterpret_cast<CausalForestHandle>(model.release());
  API_END();
}

int FLC_CausalForestFree(CausalForestHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<Falcata::CausalForestModel*>(handle);
  API_END();
}
