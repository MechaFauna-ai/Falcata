/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_COMPRESSOR_AUTO_COMPRESSOR_HPP_
#define FALCATA_SRC_COMPRESSOR_AUTO_COMPRESSOR_HPP_

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace Falcata {

class Booster;
class GBDT;

namespace Compressor {

class AddModel;
class FilGpuModel;
class QuickScorerModel;

enum class AutoMode : int {
  kOptimal = 0,
  kDynamic = 1,
  kHybrid = 2,
};

enum class AutoGoal : int {
  kSpeed = 0,
  kSize = 1,
  kInterpretability = 2,
};

enum class AutoDevicePolicy : int {
  kAuto = 0,
  kCpu = 1,
  kCuda = 2,
};

enum class AutoGpuBackend : int {
  kAuto = 0,
  kCompilerFil = 1,
  kNativeCuda = 2,
  kNone = 3,
};

enum class CpuBackendKind : int {
  kNativeCpu = 0,
  kVQuickScorer = 1,
  kRapidScorer = 2,
  kQuickScorer = 3,
  kHybrid = 4,
  kCompilerC = 5,
  kBornAgain = 6,
  kAdd = 7,
  kLosslessEncoding = 8,
  kComposite = 9,
};

enum class GpuBackendKind : int {
  kNone = 0,
  kCompilerFil = 1,
  kNativeCuda = 2,
};

struct AutoConfig {
  AutoMode mode = AutoMode::kOptimal;
  AutoGoal goal = AutoGoal::kSpeed;
  AutoDevicePolicy device_policy = AutoDevicePolicy::kAuto;
  bool sign_only = false;
  int target_threads = 0;         // 0 = host default
  int allow_aot = -1;             // -1 = auto, 0 = false, 1 = true
  int hybrid_leaf_cutoff = 64;
  AutoGpuBackend gpu_backend = AutoGpuBackend::kAuto;
  bool eager_gpu = false;
  double time_budget_s = 2.0;
  double parity_atol = 1e-4;
  const float* cal_data = nullptr;
  int64_t cal_rows = 0;
  int32_t cal_cols = 0;
};

struct DeviceCostModel {
  double splits_per_row = 0.0;
  int32_t num_features = 0;
  int32_t cal_threads = 1;
  double cpu_speedup_factor = 1.0;
  double gpu_call_s = 0.00035;
  double gpu_copy_bytes_per_s = 10e9;
  double gpu_splits_per_s = 1e11;
  double margin = 1.15;
  double max_buffer_bytes = static_cast<double>(256 << 20);
  bool calibrated = false;
  int32_t cpu_cal_n_small = 0;
  double cpu_cal_t_small = 0.0;
  int32_t cpu_cal_n_large = 0;
  double cpu_cal_t_large = 0.0;
  double gpu_s_per_row_compute = 0.0;

  double EstimateCpuSeconds(int64_t nrow, int32_t ncol, int num_threads) const;
  double EstimateGpuSeconds(int64_t nrow, int32_t ncol, int itemsize, bool* out_fits) const;
  bool ShouldUseCuda(int64_t nrow, int32_t ncol, int itemsize, int num_threads) const;
  int64_t ComputeCrossoverRows(int itemsize, int num_threads) const;
};

struct SmallBatchCpuTiming {
  double t_n1 = 0.0;
  double t_n8 = 0.0;
  double t_n16 = 0.0;
};

// Scores a parity-verified CPU candidate using only measured batch sizes strictly below
// crossover_rows (falling back to N=1 when crossover_rows <= 8 or cal_rows < 8).
double ScoreSmallBatchCpuCandidate(const SmallBatchCpuTiming& timing,
                                   int64_t crossover_rows,
                                   int64_t cal_rows);

struct AotCCompiledHandle;

/*!
 * \brief Unified C++ compressed forest runtime supporting optimal/dynamic selection,
 *        per-tree hybrid CPU partitioning, per-call CPU<->CUDA cost-model routing,
 *        and orthogonal Painsky & Rosset lossless disk persistence.
 */
class AutoCompressorModel {
 public:
  AutoCompressorModel();
  ~AutoCompressorModel();

  void PredictFloat32(const float* data,
                      int64_t num_rows,
                      int32_t num_cols,
                      bool raw_score,
                      int num_threads,
                      int device_override,
                      bool data_on_device,
                      int* out_used_device,
                      int64_t* out_len,
                      double* out) const;

  void PredictFloat64(const double* data,
                      int64_t num_rows,
                      int32_t num_cols,
                      bool raw_score,
                      int num_threads,
                      int device_override,
                      bool data_on_device,
                      int* out_used_device,
                      int64_t* out_len,
                      double* out) const;

  std::string GetPlanJson() const { return plan_json_; }
  std::unique_ptr<Booster> CloneBooster() const;

  std::string Serialize() const;
  static std::unique_ptr<AutoCompressorModel> Deserialize(const std::string& bytes,
                                                          bool eager_gpu = false);

 private:
  friend std::unique_ptr<AutoCompressorModel> CompressAuto(const Booster& ref_booster,
                                                           const AutoConfig& cfg,
                                                           double* out_compress_time_s);

  void BuildCpuBackendLocked();
  bool EnsureGpuBackend() const;

  void PredictCpuFloat32(const float* data,
                         int64_t num_rows,
                         int32_t num_cols,
                         bool raw_score,
                         int eff_threads,
                         int64_t* out_len,
                         double* out) const;

  void PredictCpuFloat64(const double* data,
                         int64_t num_rows,
                         int32_t num_cols,
                         bool raw_score,
                         int eff_threads,
                         int64_t* out_len,
                         double* out) const;

  void PredictGpuFloat32(const float* data,
                         int64_t num_rows,
                         int32_t num_cols,
                         bool raw_score,
                         bool data_on_device,
                         int64_t* out_len,
                         double* out) const;

  void PredictGpuFloat64(const double* data,
                         int64_t num_rows,
                         int32_t num_cols,
                         bool raw_score,
                         bool data_on_device,
                         int64_t* out_len,
                         double* out) const;

  AutoMode mode_ = AutoMode::kOptimal;
  AutoGoal goal_ = AutoGoal::kSpeed;
  AutoDevicePolicy device_policy_ = AutoDevicePolicy::kAuto;
  CpuBackendKind cpu_kind_ = CpuBackendKind::kNativeCpu;
  mutable GpuBackendKind gpu_kind_ = GpuBackendKind::kNone;
  bool sign_only_ = false;
  int hybrid_leaf_cutoff_ = 64;
  int hybrid_shallow_variant_ = 1;  // 0=qs, 1=v-qs, 2=rapidscorer
  int32_t num_features_ = 0;
  int32_t num_trees_ = 0;
  int32_t num_class_ = 1;
  int32_t num_output_per_row_ = 1;
  bool is_single_output_axis_aligned_ = false;
  bool is_lossless_encodable_ = false;
  int64_t original_size_bytes_ = 0;
  int64_t compressed_size_bytes_ = 0;
  double compress_time_s_ = 0.0;

  DeviceCostModel cost_model_;
  std::string plan_json_;

  std::unique_ptr<Booster> source_booster_;
  // CPU backend storage (at most one active according to cpu_kind_)
  std::unique_ptr<QuickScorerModel> qs_model_;
  std::unique_ptr<Booster> deep_booster_;
  std::unique_ptr<Booster> born_again_booster_;
  std::unique_ptr<AddModel> add_model_;
  std::unique_ptr<AotCCompiledHandle> aot_c_;
  std::string lossless_payload_;

  // CompositeBoosting sub-compressors (used when cpu_kind_ == kComposite)
  std::unique_ptr<AutoCompressorModel> comp_primary_;
  std::unique_ptr<AutoCompressorModel> comp_secondary_;
  std::vector<std::unique_ptr<AutoCompressorModel>> comp_log1p_;
  std::vector<std::unique_ptr<AutoCompressorModel>> comp_signed_;  // size and direction model of each term, in turn

  // Lazy GPU backend storage
  mutable std::mutex gpu_mu_;
  mutable bool gpu_init_attempted_ = false;
  mutable std::unique_ptr<FilGpuModel> fil_gpu_;
};

std::unique_ptr<AutoCompressorModel> CompressAuto(const Booster& ref_booster,
                                                  const AutoConfig& cfg,
                                                  double* out_compress_time_s = nullptr);

}  // namespace Compressor
}  // namespace Falcata

#endif  // FALCATA_SRC_COMPRESSOR_AUTO_COMPRESSOR_HPP_
