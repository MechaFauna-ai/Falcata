/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <Falcata/survival_forest.h>
#include <Falcata/utils/log.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "c_api_internal.hpp"

using Falcata::FLC_APIHandleException;
using Falcata::SurvivalForestConfig;
using Falcata::SurvivalForestModel;

namespace {

inline SurvivalForestModel* CheckSurvivalForestHandle(SurvivalForestHandle handle,
                                                      const char* fn_name) {
  if (handle == nullptr) {
    Falcata::Log::Fatal("%s: null SurvivalForestHandle.", fn_name);
  }
  return reinterpret_cast<SurvivalForestModel*>(handle);
}

}  // namespace

int FLC_SurvivalForestFit(const float* data_row_major,
                          int64_t nrow,
                          int32_t ncol,
                          const double* time,
                          const uint8_t* event,
                          const double* sample_weight,
                          int32_t num_trees,
                          int32_t max_depth,
                          int32_t max_leaves,
                          int32_t max_bins,
                          int32_t max_time_grid,
                          int32_t min_samples_leaf,
                          int32_t min_events_leaf,
                          int32_t criterion,
                          int32_t bootstrap,
                          double subsample_fraction,
                          double colsample_fraction,
                          int32_t honest,
                          double honest_fraction,
                          int32_t compute_oob,
                          int32_t use_cuda,
                          int32_t gpu_device_id,
                          uint64_t seed,
                          int32_t num_threads,
                          SurvivalForestHandle* out_handle) {
  API_BEGIN();
  if (out_handle == nullptr) {
    Falcata::Log::Fatal("FLC_SurvivalForestFit: out_handle is null.");
  }
  *out_handle = nullptr;

  SurvivalForestConfig cfg;
  cfg.num_trees = num_trees;
  cfg.max_depth = max_depth;
  cfg.max_leaves = max_leaves;
  cfg.max_bins = max_bins;
  cfg.max_time_grid = max_time_grid;
  cfg.min_samples_leaf = min_samples_leaf;
  cfg.min_events_leaf = min_events_leaf;
  cfg.criterion = criterion;
  cfg.bootstrap = bootstrap;
  cfg.subsample_fraction = subsample_fraction;
  cfg.colsample_fraction = colsample_fraction;
  cfg.honest = honest;
  cfg.honest_fraction = honest_fraction;
  cfg.compute_oob = compute_oob;
  cfg.use_cuda = use_cuda;
  cfg.gpu_device_id = gpu_device_id;
  cfg.seed = seed;
  cfg.num_threads = num_threads;

  std::unique_ptr<SurvivalForestModel> model;
  Falcata::FitSurvivalForest(data_row_major, nrow, ncol, time, event, sample_weight, cfg, &model);
  *out_handle = reinterpret_cast<SurvivalForestHandle>(model.release());
  API_END();
}

int FLC_SurvivalForestFitEx(const float* data_row_major,
                            int64_t nrow,
                            int32_t ncol,
                            const double* time,
                            const uint8_t* event,
                            const double* sample_weight,
                            int32_t num_trees,
                            int32_t max_depth,
                            int32_t max_leaves,
                            int32_t max_bins,
                            int32_t max_time_grid,
                            int32_t min_samples_leaf,
                            int32_t min_events_leaf,
                            int32_t criterion,
                            int32_t bootstrap,
                            double subsample_fraction,
                            double colsample_fraction,
                            int32_t honest,
                            double honest_fraction,
                            int32_t compute_oob,
                            int32_t use_cuda,
                            int32_t gpu_device_id,
                            uint64_t seed,
                            int32_t num_threads,
                            double maxstat_minprop,
                            double maxstat_alpha,
                            const int32_t* feature_blocks,
                            int32_t num_blocks,
                            const double* block_weights,
                            const int32_t* block_mtry,
                            SurvivalForestHandle* out_handle) {
  API_BEGIN();
  if (out_handle == nullptr) {
    Falcata::Log::Fatal("FLC_SurvivalForestFitEx: out_handle is null.");
  }
  *out_handle = nullptr;

  SurvivalForestConfig cfg;
  cfg.num_trees = num_trees;
  cfg.max_depth = max_depth;
  cfg.max_leaves = max_leaves;
  cfg.max_bins = max_bins;
  cfg.max_time_grid = max_time_grid;
  cfg.min_samples_leaf = min_samples_leaf;
  cfg.min_events_leaf = min_events_leaf;
  cfg.criterion = criterion;
  cfg.bootstrap = bootstrap;
  cfg.subsample_fraction = subsample_fraction;
  cfg.colsample_fraction = colsample_fraction;
  cfg.honest = honest;
  cfg.honest_fraction = honest_fraction;
  cfg.compute_oob = compute_oob;
  cfg.use_cuda = use_cuda;
  cfg.gpu_device_id = gpu_device_id;
  cfg.seed = seed;
  cfg.num_threads = num_threads;
  cfg.maxstat_minprop = maxstat_minprop;
  cfg.maxstat_alpha = maxstat_alpha;

  if (feature_blocks != nullptr) {
    if (ncol <= 0) {
      Falcata::Log::Fatal("FLC_SurvivalForestFitEx: ncol must be > 0.");
    }
    cfg.feature_blocks.assign(feature_blocks, feature_blocks + ncol);
    if (num_blocks < 0) {
      Falcata::Log::Fatal("FLC_SurvivalForestFitEx: num_blocks must be >= 0.");
    }
    if (block_weights != nullptr && num_blocks > 0) {
      cfg.block_weights.assign(block_weights, block_weights + num_blocks);
    }
    if (block_mtry != nullptr && num_blocks > 0) {
      cfg.block_mtry.assign(block_mtry, block_mtry + num_blocks);
    }
  }

  std::unique_ptr<SurvivalForestModel> model;
  Falcata::FitSurvivalForest(data_row_major, nrow, ncol, time, event, sample_weight, cfg, &model);
  *out_handle = reinterpret_cast<SurvivalForestHandle>(model.release());
  API_END();
}

int FLC_SurvivalForestFree(SurvivalForestHandle handle) {
  API_BEGIN();
  if (handle != nullptr) {
    delete reinterpret_cast<SurvivalForestModel*>(handle);
  }
  API_END();
}

int FLC_SurvivalForestPredictRisk(SurvivalForestHandle handle,
                                  const float* data_row_major,
                                  int64_t nrow,
                                  int32_t ncol,
                                  int32_t use_cuda,
                                  int32_t num_threads,
                                  double* out_risk) {
  API_BEGIN();
  const auto* model = CheckSurvivalForestHandle(handle, "FLC_SurvivalForestPredictRisk");
  Falcata::PredictSurvivalForestRisk(*model, data_row_major, nrow, ncol, use_cuda, num_threads,
                                     out_risk);
  API_END();
}

int FLC_SurvivalForestPredictCHF(SurvivalForestHandle handle,
                                 const float* data_row_major,
                                 int64_t nrow,
                                 int32_t ncol,
                                 int32_t use_cuda,
                                 int32_t num_threads,
                                 double* out_chf) {
  API_BEGIN();
  const auto* model = CheckSurvivalForestHandle(handle, "FLC_SurvivalForestPredictCHF");
  Falcata::PredictSurvivalForestCHF(*model, data_row_major, nrow, ncol, use_cuda, num_threads,
                                    out_chf);
  API_END();
}

int FLC_SurvivalForestPredictSurvival(SurvivalForestHandle handle,
                                      const float* data_row_major,
                                      int64_t nrow,
                                      int32_t ncol,
                                      int32_t use_cuda,
                                      int32_t num_threads,
                                      double* out_surv) {
  API_BEGIN();
  const auto* model = CheckSurvivalForestHandle(handle, "FLC_SurvivalForestPredictSurvival");
  Falcata::PredictSurvivalForestSurvival(*model, data_row_major, nrow, ncol, use_cuda, num_threads,
                                         out_surv);
  API_END();
}

int FLC_SurvivalForestGetInfo(SurvivalForestHandle handle,
                              int32_t* out_num_trees,
                              int32_t* out_num_features,
                              int32_t* out_num_times,
                              int32_t* out_num_leaves_total,
                              int32_t* out_has_oob,
                              int32_t* out_oob_len,
                              double* out_oob_c_index,
                              double* out_time_grid,
                              double* out_feature_importances,
                              double* out_oob_risk) {
  API_BEGIN();
  const auto* model = CheckSurvivalForestHandle(handle, "FLC_SurvivalForestGetInfo");
  if (out_num_trees != nullptr) *out_num_trees = model->num_trees;
  if (out_num_features != nullptr) *out_num_features = model->num_features;
  if (out_num_times != nullptr) *out_num_times = model->num_times;
  if (out_num_leaves_total != nullptr) *out_num_leaves_total = model->num_leaves_total;
  if (out_has_oob != nullptr) *out_has_oob = model->has_oob ? 1 : 0;
  if (out_oob_len != nullptr) {
    if (model->oob_risk.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      Falcata::Log::Fatal("FLC_SurvivalForestGetInfo: oob_risk length exceeds INT32_MAX.");
    }
    *out_oob_len = static_cast<int32_t>(model->oob_risk.size());
  }
  if (out_oob_c_index != nullptr) *out_oob_c_index = model->oob_c_index;
  if (out_time_grid != nullptr && !model->time_grid.empty()) {
    std::memcpy(out_time_grid, model->time_grid.data(),
                model->time_grid.size() * sizeof(double));
  }
  if (out_feature_importances != nullptr && !model->feature_importances.empty()) {
    std::memcpy(out_feature_importances, model->feature_importances.data(),
                model->feature_importances.size() * sizeof(double));
  }
  if (out_oob_risk != nullptr && !model->oob_risk.empty()) {
    std::memcpy(out_oob_risk, model->oob_risk.data(),
                model->oob_risk.size() * sizeof(double));
  }
  API_END();
}

int FLC_SurvivalForestGetConfig(SurvivalForestHandle handle,
                                int32_t* out_num_trees,
                                int32_t* out_max_depth,
                                int32_t* out_max_leaves,
                                int32_t* out_max_bins,
                                int32_t* out_max_time_grid,
                                int32_t* out_min_samples_leaf,
                                int32_t* out_min_events_leaf,
                                int32_t* out_criterion,
                                int32_t* out_bootstrap,
                                double* out_subsample_fraction,
                                double* out_colsample_fraction,
                                int32_t* out_honest,
                                double* out_honest_fraction,
                                int32_t* out_has_oob,
                                uint64_t* out_seed) {
  API_BEGIN();
  const auto* model = CheckSurvivalForestHandle(handle, "FLC_SurvivalForestGetConfig");
  if (out_num_trees != nullptr) *out_num_trees = model->num_trees;
  if (out_max_depth != nullptr) *out_max_depth = model->max_depth;
  if (out_max_leaves != nullptr) *out_max_leaves = model->max_leaves;
  if (out_max_bins != nullptr) *out_max_bins = model->max_bins;
  if (out_max_time_grid != nullptr) *out_max_time_grid = model->max_time_grid;
  if (out_min_samples_leaf != nullptr) *out_min_samples_leaf = model->min_samples_leaf;
  if (out_min_events_leaf != nullptr) *out_min_events_leaf = model->min_events_leaf;
  if (out_criterion != nullptr) *out_criterion = model->criterion;
  if (out_bootstrap != nullptr) *out_bootstrap = model->bootstrap;
  if (out_subsample_fraction != nullptr) *out_subsample_fraction = model->subsample_fraction;
  if (out_colsample_fraction != nullptr) *out_colsample_fraction = model->colsample_fraction;
  if (out_honest != nullptr) *out_honest = model->honest;
  if (out_honest_fraction != nullptr) *out_honest_fraction = model->honest_fraction;
  if (out_has_oob != nullptr) *out_has_oob = model->has_oob ? 1 : 0;
  if (out_seed != nullptr) *out_seed = model->seed;
  API_END();
}

int FLC_SurvivalForestSetFeatureNames(SurvivalForestHandle handle,
                                      const char* const* feature_names,
                                      int32_t num_feature_names) {
  API_BEGIN();
  auto* model = CheckSurvivalForestHandle(handle, "FLC_SurvivalForestSetFeatureNames");
  if (num_feature_names != 0 && num_feature_names != model->num_features) {
    Falcata::Log::Fatal("FLC_SurvivalForestSetFeatureNames: expected 0 or %d names, got %d.",
                        model->num_features, num_feature_names);
  }
  std::vector<std::string> names;
  if (num_feature_names > 0) {
    if (feature_names == nullptr) {
      Falcata::Log::Fatal("FLC_SurvivalForestSetFeatureNames: null feature_names pointer.");
    }
    names.reserve(static_cast<size_t>(num_feature_names));
    for (int32_t i = 0; i < num_feature_names; ++i) {
      if (feature_names[i] == nullptr) {
        Falcata::Log::Fatal("FLC_SurvivalForestSetFeatureNames: null entry at index %d.", i);
      }
      const size_t slen = std::strlen(feature_names[i]);
      if (slen > static_cast<size_t>(Falcata::kSurvivalMaxFeatureNameLen)) {
        Falcata::Log::Fatal("FLC_SurvivalForestSetFeatureNames: feature_names[%d] exceeds max length.", i);
      }
      names.emplace_back(feature_names[i], slen);
    }
  }
  std::lock_guard<std::mutex> lock(model->sync_mutex);
  model->feature_names = std::move(names);
  API_END();
}

int FLC_SurvivalForestGetFeatureNames(SurvivalForestHandle handle,
                                      int32_t* out_num_feature_names,
                                      int64_t buffer_len,
                                      int64_t* out_required_len,
                                      char* out_buffer) {
  API_BEGIN();
  const auto* model = CheckSurvivalForestHandle(handle, "FLC_SurvivalForestGetFeatureNames");
  std::lock_guard<std::mutex> lock(model->sync_mutex);
  if (out_num_feature_names != nullptr) {
    *out_num_feature_names = static_cast<int32_t>(model->feature_names.size());
  }
  int64_t req = 0;
  for (const auto& s : model->feature_names) {
    req += static_cast<int64_t>(s.size()) + 1;
  }
  if (out_required_len != nullptr) *out_required_len = req;
  if (buffer_len < 0) {
    Falcata::Log::Fatal("FLC_SurvivalForestGetFeatureNames: buffer_len must be >= 0.");
  }
  if (buffer_len > 0) {
    if (out_buffer == nullptr) {
      Falcata::Log::Fatal("FLC_SurvivalForestGetFeatureNames: null out_buffer.");
    }
    if (buffer_len < req) {
      Falcata::Log::Fatal("FLC_SurvivalForestGetFeatureNames: buffer too small (%lld < %lld).",
                          static_cast<long long>(buffer_len),  // NOLINT(runtime/int)
                          static_cast<long long>(req));        // NOLINT(runtime/int)
    }
    char* dst = out_buffer;
    for (const auto& s : model->feature_names) {
      if (!s.empty()) std::memcpy(dst, s.data(), s.size());
      dst[s.size()] = '\0';
      dst += s.size() + 1;
    }
  }
  API_END();
}

int FLC_SurvivalForestSaveToFile(SurvivalForestHandle handle, const char* filename) {
  API_BEGIN();
  const auto* model = CheckSurvivalForestHandle(handle, "FLC_SurvivalForestSaveToFile");
  Falcata::SaveSurvivalForestToFile(*model, filename);
  API_END();
}

int FLC_SurvivalForestSaveToBuffer(SurvivalForestHandle handle,
                                   int64_t buffer_len,
                                   int64_t* out_len,
                                   char* out_buffer) {
  API_BEGIN();
  const auto* model = CheckSurvivalForestHandle(handle, "FLC_SurvivalForestSaveToBuffer");
  if (out_len == nullptr) {
    Falcata::Log::Fatal("FLC_SurvivalForestSaveToBuffer: out_len is null.");
  }
  if (buffer_len < 0) {
    Falcata::Log::Fatal("FLC_SurvivalForestSaveToBuffer: buffer_len must be >= 0.");
  }
  if (buffer_len == 0) {
    *out_len = static_cast<int64_t>(Falcata::ComputeSurvivalForestSerializedBytes(*model));
    return 0;
  }
  if (out_buffer == nullptr) {
    Falcata::Log::Fatal("FLC_SurvivalForestSaveToBuffer: out_buffer is null.");
  }
  std::string bytes;
  Falcata::SerializeSurvivalForest(*model, &bytes);
  *out_len = static_cast<int64_t>(bytes.size());
  if (buffer_len < *out_len) {
    Falcata::Log::Fatal("FLC_SurvivalForestSaveToBuffer: buffer too small (%lld < %lld).",
                        static_cast<long long>(buffer_len),  // NOLINT(runtime/int)
                        static_cast<long long>(*out_len));   // NOLINT(runtime/int)
  }
  if (!bytes.empty()) {
    std::memcpy(out_buffer, bytes.data(), bytes.size());
  }
  API_END();
}

int FLC_SurvivalForestLoadFromFile(const char* filename,
                                   int32_t gpu_device_id,
                                   SurvivalForestHandle* out_handle) {
  API_BEGIN();
  if (out_handle == nullptr) {
    Falcata::Log::Fatal("FLC_SurvivalForestLoadFromFile: out_handle is null.");
  }
  *out_handle = nullptr;
  std::unique_ptr<SurvivalForestModel> model;
  Falcata::LoadSurvivalForestFromFile(filename, gpu_device_id, &model);
  *out_handle = reinterpret_cast<SurvivalForestHandle>(model.release());
  API_END();
}

int FLC_SurvivalForestLoadFromBuffer(const char* buffer,
                                     int64_t buffer_len,
                                     int32_t gpu_device_id,
                                     SurvivalForestHandle* out_handle) {
  API_BEGIN();
  if (out_handle == nullptr) {
    Falcata::Log::Fatal("FLC_SurvivalForestLoadFromBuffer: out_handle is null.");
  }
  if (buffer_len < 0) {
    Falcata::Log::Fatal("FLC_SurvivalForestLoadFromBuffer: buffer_len must be >= 0.");
  }
  *out_handle = nullptr;
  std::unique_ptr<SurvivalForestModel> model;
  Falcata::DeserializeSurvivalForest(buffer, static_cast<size_t>(buffer_len),
                                     gpu_device_id, &model);
  *out_handle = reinterpret_cast<SurvivalForestHandle>(model.release());
  API_END();
}

int FLC_SurvivalConcordanceIndex(const double* time,
                                 const uint8_t* event,
                                 const double* risk_score,
                                 const double* sample_weight,
                                 int64_t nrow,
                                 double* out_c_index) {
  API_BEGIN();
  if (out_c_index == nullptr) {
    Falcata::Log::Fatal("FLC_SurvivalConcordanceIndex: out_c_index is null.");
  }
  *out_c_index = Falcata::ComputeSurvivalConcordanceIndex(time, event, risk_score,
                                                          sample_weight, nrow);
  API_END();
}

int FLC_SurvivalIntegratedBrierScore(const double* train_time,
                                     const uint8_t* train_event,
                                     int64_t nrow_train,
                                     const double* test_time,
                                     const uint8_t* test_event,
                                     int64_t nrow_test,
                                     const double* surv_probs,
                                     const double* time_grid,
                                     int32_t num_times,
                                     double* out_ibs) {
  API_BEGIN();
  if (out_ibs == nullptr) {
    Falcata::Log::Fatal("FLC_SurvivalIntegratedBrierScore: out_ibs is null.");
  }
  *out_ibs = Falcata::ComputeSurvivalIntegratedBrierScore(
      train_time, train_event, nrow_train,
      test_time, test_event, nrow_test,
      surv_probs, time_grid, num_times);
  API_END();
}

int FLC_SurvivalUnoConcordanceIndex(const double* train_time,
                                    const uint8_t* train_event,
                                    int64_t nrow_train,
                                    const double* test_time,
                                    const uint8_t* test_event,
                                    const double* risk_score,
                                    int64_t nrow_test,
                                    double tau,
                                    double* out_c_index) {
  API_BEGIN();
  if (out_c_index == nullptr) {
    Falcata::Log::Fatal("FLC_SurvivalUnoConcordanceIndex: out_c_index is null.");
  }
  *out_c_index = Falcata::ComputeSurvivalUnoConcordanceIndex(
      train_time, train_event, nrow_train,
      test_time, test_event, risk_score, nrow_test, tau);
  API_END();
}

int FLC_SurvivalBreslowBaseline(const double* train_time,
                                const uint8_t* train_event,
                                const double* train_log_risk,
                                const double* sample_weight,
                                int64_t nrow_train,
                                int32_t max_time_grid,
                                int32_t buffer_len,
                                int32_t* out_num_times,
                                double* out_time_grid,
                                double* out_baseline_chf) {
  API_BEGIN();
  if (out_num_times == nullptr) {
    Falcata::Log::Fatal("FLC_SurvivalBreslowBaseline: out_num_times is null.");
  }
  std::vector<double> tgrid;
  std::vector<double> h0;
  Falcata::ComputeSurvivalBreslowBaseline(
      train_time, train_event, train_log_risk, sample_weight, nrow_train,
      max_time_grid, &tgrid, &h0);
  const int32_t m = static_cast<int32_t>(tgrid.size());
  *out_num_times = m;
  if (out_time_grid != nullptr || out_baseline_chf != nullptr) {
    if (buffer_len < m) {
      Falcata::Log::Fatal("FLC_SurvivalBreslowBaseline: buffer_len (%d) < num_times (%d).",
                          buffer_len, m);
    }
    if (out_time_grid != nullptr && m > 0) {
      std::memcpy(out_time_grid, tgrid.data(), static_cast<size_t>(m) * sizeof(double));
    }
    if (out_baseline_chf != nullptr && m > 0) {
      std::memcpy(out_baseline_chf, h0.data(), static_cast<size_t>(m) * sizeof(double));
    }
  }
  API_END();
}
