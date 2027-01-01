/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "auto_compressor.hpp"

#include <Falcata/c_api.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#if !defined(_WIN32) && !defined(LGB_R_BUILD)
#include <dlfcn.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../boosting/composite_boosting.hpp"
#include "../boosting/signed_magnitude.hpp"
#include "../boosting/gbdt.h"
#include "../boosting/predict_device_router.hpp"
#include "../c_api_booster_internal.hpp"
#include "add.hpp"
#include "born_again.hpp"
#include "compilers.hpp"
#include "inspect.hpp"
#include "lossless_encoding.hpp"
#include "quickscorer.hpp"
#include "tree_access.hpp"

namespace Falcata {
namespace Compressor {

namespace {

constexpr char kAutoFileMagic[8] = {'F', 'L', 'C', 'A', 'U', 'T', 'O', '1'};
constexpr uint8_t kStorageFalb = 0;
constexpr uint8_t kStorageLosslessEntropy = 1;
constexpr uint8_t kStorageCompositeBinary = 2;
constexpr double kDefaultGpuCallFilS = 0.00035;
constexpr double kDefaultGpuCallNativeS = 0.003;
constexpr double kDefaultGpuMargin = 1.15;

using PredictBatchF32Fn = void (*)(const float*, int64_t, int, int, int, double*);

struct StructureProfile {
  int64_t num_trees = 0;
  int64_t total_nodes = 0;
  int64_t total_leaves = 0;
  int64_t min_leaves = 0;
  int64_t max_leaves = 0;
  int64_t max_depth = 0;
  int64_t num_features = 0;
  int64_t active_features = 0;
  bool has_cat = false;
  bool has_oblique = false;
  bool is_linear = false;
  bool average_output = false;
  int64_t num_tree_per_iteration = 1;
  int64_t leaf_value_dim = 1;
  bool is_binary = false;
  int64_t num_trees_le_32 = 0;
  int64_t num_trees_33_64 = 0;
  int64_t num_trees_gt_64 = 0;
  int64_t total_splits = 0;
  int64_t unique_thresholds = 0;
  int64_t num_class = 1;
  std::vector<int32_t> per_tree_leaves;

  bool IsSingleOutputAxisAligned() const {
    return num_trees > 0 && num_tree_per_iteration == 1 && leaf_value_dim == 1 &&
           !has_cat && !has_oblique && !is_linear;
  }

  bool IsLosslessEncodable() const {
    return num_trees > 0 && leaf_value_dim == 1 && !has_cat && !has_oblique && !is_linear;
  }

  double ThresholdDedupRatio() const {
    return static_cast<double>(total_splits) /
           static_cast<double>(std::max<int64_t>(1, unique_thresholds));
  }

  bool IsHeterogeneousForHybrid() const {
    return num_trees_gt_64 > 0 && (num_trees_le_32 + num_trees_33_64) >= 8;
  }

  double EstimatedSplitsPerRow() const {
    double s = 0.0;
    for (int32_t lv : per_tree_leaves) {
      s += std::log2(static_cast<double>(std::max<int32_t>(2, lv)));
    }
    return s;
  }
};

StructureProfile InspectProfile(const GBDT& gbdt) {
  int64_t summary[kInspectSummaryLen];
  InspectBoosterStructure(gbdt, summary, nullptr, 0);
  StructureProfile p;
  p.num_trees = summary[0];
  p.per_tree_leaves.resize(static_cast<size_t>(std::max<int64_t>(0, p.num_trees)));
  InspectBoosterStructure(gbdt, summary,
                          p.per_tree_leaves.empty() ? nullptr : p.per_tree_leaves.data(),
                          static_cast<int32_t>(p.per_tree_leaves.size()));
  p.total_nodes = summary[1];
  p.total_leaves = summary[2];
  p.min_leaves = summary[3];
  p.max_leaves = summary[4];
  p.max_depth = summary[5];
  p.num_features = summary[6];
  p.has_cat = (summary[7] != 0);
  p.has_oblique = (summary[8] != 0);
  p.is_linear = (summary[9] != 0);
  p.average_output = (summary[10] != 0);
  p.num_tree_per_iteration = summary[11];
  p.leaf_value_dim = summary[12];
  p.is_binary = (summary[13] != 0);
  p.num_trees_le_32 = summary[14];
  p.num_trees_33_64 = summary[15];
  p.num_trees_gt_64 = summary[16];
  p.total_splits = summary[17];
  p.unique_thresholds = summary[18];
  p.num_class = std::max<int64_t>(1, summary[19]);
  if (p.num_features > 0) {
    const auto& models = GBDTAccess::Models(gbdt);
    std::vector<uint8_t> seen(static_cast<size_t>(p.num_features), 0);
    for (const auto& tp : models) {
      const Tree& tree = *tp;
      const int ni = std::max(0, TreeAccess::NumLeaves(tree) - 1);
      const auto& sf = TreeAccess::SplitFeature(tree);
      for (int i = 0; i < ni; ++i) {
        const int f = sf[static_cast<size_t>(i)];
        if (f >= 0 && f < p.num_features && seen[static_cast<size_t>(f)] == 0) {
          seen[static_cast<size_t>(f)] = 1;
          ++p.active_features;
        }
      }
    }
  }
  return p;
}

const char* ModeName(AutoMode m) {
  switch (m) {
    case AutoMode::kDynamic: return "dynamic";
    case AutoMode::kHybrid: return "hybrid";
    default: return "optimal";
  }
}

const char* GoalName(AutoGoal g) {
  switch (g) {
    case AutoGoal::kSize: return "size";
    case AutoGoal::kInterpretability: return "interpretability";
    default: return "speed";
  }
}

const char* DevicePolicyName(AutoDevicePolicy d) {
  switch (d) {
    case AutoDevicePolicy::kCpu: return "cpu";
    case AutoDevicePolicy::kCuda: return "cuda";
    default: return "auto";
  }
}

const char* CpuBackendName(CpuBackendKind k) {
  switch (k) {
    case CpuBackendKind::kVQuickScorer: return "v-quickscorer";
    case CpuBackendKind::kRapidScorer: return "rapidscorer";
    case CpuBackendKind::kQuickScorer: return "quickscorer";
    case CpuBackendKind::kHybrid: return "hybrid";
    case CpuBackendKind::kCompilerC: return "compiler-c";
    case CpuBackendKind::kBornAgain: return "born-again";
    case CpuBackendKind::kAdd: return "add";
    case CpuBackendKind::kLosslessEncoding: return "lossless-encoding";
    case CpuBackendKind::kComposite: return "composite";
    default: return "native-cpu";
  }
}

const char* GpuBackendName(GpuBackendKind k) {
  switch (k) {
    case GpuBackendKind::kCompilerFil: return "compiler-fil";
    case GpuBackendKind::kNativeCuda: return "native-cuda";
    default: return "none";
  }
}

const char* ShallowVariantName(int v) {
  if (v == 0) return "quickscorer";
  if (v == 2) return "rapidscorer";
  return "v-quickscorer";
}

double EstimatedCpuSpeedup(CpuBackendKind k) {
  switch (k) {
    case CpuBackendKind::kVQuickScorer: return 1.9;
    case CpuBackendKind::kRapidScorer: return 1.9;
    case CpuBackendKind::kHybrid: return 1.4;
    case CpuBackendKind::kCompilerC: return 2.2;
    case CpuBackendKind::kBornAgain: return 2.5;
    case CpuBackendKind::kAdd: return 1.2;
    default: return 1.0;
  }
}

bool HasCudaRuntime() {
  int has_cuda = 0;
  if (FLC_HasCUDAPredictor(&has_cuda) != 0) {
    return false;
  }
  return has_cuda != 0;
}

bool HasGccCompiler() {
#if defined(_WIN32) || defined(LGB_R_BUILD)
  return false;
#else
  const char* path_env = std::getenv("PATH");
  if (path_env == nullptr) {
    return false;
  }
  std::stringstream ss(path_env);
  std::string dir;
  while (std::getline(ss, dir, ':')) {
    if (dir.empty()) {
      continue;
    }
    std::string candidate = dir + "/gcc";
    if (access(candidate.c_str(), X_OK) == 0) {
      return true;
    }
  }
  return false;
#endif
}

std::string EscapeJson(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    if (c == '\\') {
      out.append("\\\\");
    } else if (c == '"') {
      out.append("\\\"");
    } else if (c == '\n') {
      out.append("\\n");
    } else {
      out.push_back(c);
    }
  }
  return out;
}

void PredictBoosterNativeCpu(const Booster& booster,
                             const void* data,
                             int data_type,
                             int64_t nrow,
                             int32_t ncol,
                             bool raw_score,
                             int num_threads,
                             int64_t* out_len,
                             double* out) {
  if (nrow > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    Log::Fatal("AutoCompressorModel native CPU predict: nrow (%" PRId64 ") exceeds INT32_MAX.", nrow);
  }
  char param[64];
  std::snprintf(param, sizeof(param), "num_threads=%d", num_threads);
  const int predict_type = raw_score ? C_API_PREDICT_RAW_SCORE : C_API_PREDICT_NORMAL;
  int64_t len = 0;
  const int ret = FLC_BoosterPredictForMat(
      const_cast<Booster*>(&booster),
      data,
      data_type,
      static_cast<int32_t>(nrow),
      ncol,
      1,
      predict_type,
      0,
      -1,
      param,
      &len,
      out);
  if (ret != 0) {
    Log::Fatal("AutoCompressorModel native CPU predict failed: %s", FLC_GetLastError());
  }
  if (out_len != nullptr) {
    *out_len = len;
  }
}

void PredictBoosterNativeCuda(const Booster& booster,
                              const void* data,
                              int data_type,
                              int64_t nrow,
                              int32_t ncol,
                              bool raw_score,
                              bool data_on_device,
                              int64_t* out_len,
                              double* out) {
  const int predict_type = raw_score ? C_API_PREDICT_RAW_SCORE : C_API_PREDICT_NORMAL;
  int64_t len = 0;
  const int ret = FLC_BoosterPredictForMatCUDA(
      const_cast<Booster*>(&booster),
      data,
      data_type,
      nrow,
      ncol,
      static_cast<int64_t>(ncol),
      1,
      data_on_device ? 1 : 0,
      nullptr,
      predict_type,
      0,
      -1,
      "",
      0,
      &len,
      out,
      nullptr);
  if (ret != 0) {
    Log::Fatal("AutoCompressorModel native CUDA predict failed: %s", FLC_GetLastError());
  }
  if (out_len != nullptr) {
    *out_len = len;
  }
}

template <typename Fn>
double RobustMinSeconds(Fn&& fn, int min_repeats, int max_repeats, double target_s) {
  fn();  // Warmup
  std::vector<double> times;
  times.reserve(static_cast<size_t>(max_repeats));
  const auto t_start = std::chrono::steady_clock::now();
  for (int i = 0; i < max_repeats; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    const auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double>(t1 - t0).count());
    const double elapsed = std::chrono::duration<double>(t1 - t_start).count();
    if (i + 1 >= min_repeats && elapsed >= target_s) {
      break;
    }
  }
  std::sort(times.begin(), times.end());
  // Use 25th percentile to reject OS preemption spikes while avoiding single-run outliers.
  return times[times.size() / 4];
}

bool PredictionsMatch(const std::vector<double>& pred,
                      const std::vector<double>& ref,
                      bool sign_only,
                      double atol) {
  if (pred.size() != ref.size()) {
    return false;
  }
  double max_ref = 1.0;
  double max_diff = 0.0;
  for (size_t i = 0; i < pred.size(); ++i) {
    if (!std::isfinite(pred[i])) {
      return false;
    }
    if (sign_only) {
      if ((pred[i] > 0.5) != (ref[i] > 0.5)) {
        return false;
      }
    } else {
      const double a = std::abs(ref[i]);
      if (a > max_ref) {
        max_ref = a;
      }
      const double d = std::abs(pred[i] - ref[i]);
      if (d > max_diff) {
        max_diff = d;
      }
    }
  }
  if (sign_only) {
    return true;
  }
  return max_diff <= atol * max_ref;
}

template <typename T>
void AppendPod(std::string* buf, const T& v) {
  buf->append(reinterpret_cast<const char*>(&v), sizeof(T));
}

template <typename T>
bool ReadPod(const std::string& buf, size_t* off, T* out) {
  if (*off + sizeof(T) > buf.size()) {
    return false;
  }
  std::memcpy(out, buf.data() + *off, sizeof(T));
  *off += sizeof(T);
  return true;
}

}  // namespace

struct AotCCompiledHandle {
#if !defined(_WIN32) && !defined(LGB_R_BUILD)
  void* dl_handle = nullptr;
  PredictBatchF32Fn fn = nullptr;
  std::string temp_dir;
  int64_t so_bytes = 0;

  ~AotCCompiledHandle() {
    if (dl_handle != nullptr) {
      dlclose(dl_handle);
      dl_handle = nullptr;
    }
    if (!temp_dir.empty()) {
      std::string c_path = temp_dir + "/model.c";
      std::string so_path = temp_dir + "/model.so";
      std::remove(c_path.c_str());
      std::remove(so_path.c_str());
      rmdir(temp_dir.c_str());
    }
  }

  static std::unique_ptr<AotCCompiledHandle> Compile(const GBDT& gbdt) {
    if (!HasGccCompiler()) {
      return nullptr;
    }
    std::string src = EmitTreeliteCSource(gbdt, nullptr);
    char tmpl[] = "/tmp/flc_auto_c_XXXXXX";
    char* dir_c = mkdtemp(tmpl);
    if (dir_c == nullptr) {
      return nullptr;
    }
    auto handle = std::unique_ptr<AotCCompiledHandle>(new AotCCompiledHandle());
    handle->temp_dir = dir_c;
    const std::string c_path = handle->temp_dir + "/model.c";
    const std::string so_path = handle->temp_dir + "/model.so";
    {
      std::ofstream ofs(c_path, std::ios::binary);
      if (!ofs) {
        return nullptr;
      }
      ofs.write(src.data(), static_cast<std::streamsize>(src.size()));
    }

    pid_t pid = fork();
    if (pid < 0) {
      return nullptr;
    }
    if (pid == 0) {
      // Child process: invoke gcc cleanly with no shell.
      char* argv[] = {
          const_cast<char*>("gcc"),
          const_cast<char*>("-O2"),
          const_cast<char*>("-march=native"),
          const_cast<char*>("-fopenmp"),
          const_cast<char*>("-shared"),
          const_cast<char*>("-fPIC"),
          const_cast<char*>(c_path.c_str()),
          const_cast<char*>("-o"),
          const_cast<char*>(so_path.c_str()),
          const_cast<char*>("-lm"),
          nullptr};
      execvp("gcc", argv);
      _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      return nullptr;
    }
    struct stat st;
    if (stat(so_path.c_str(), &st) == 0) {
      handle->so_bytes = static_cast<int64_t>(st.st_size);
    }
    handle->dl_handle = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle->dl_handle == nullptr) {
      return nullptr;
    }
    void* sym = dlsym(handle->dl_handle, "predict_batch_f32");
    if (sym == nullptr) {
      return nullptr;
    }
    handle->fn = reinterpret_cast<PredictBatchF32Fn>(sym);
    return handle;
  }
#else
  int64_t so_bytes = 0;
  static std::unique_ptr<AotCCompiledHandle> Compile(const GBDT&) { return nullptr; }
#endif
};

// ===== DeviceCostModel =====

double DeviceCostModel::EstimateCpuSeconds(int64_t nrow, int32_t ncol, int num_threads) const {
  const int threads = (num_threads > 0)
                          ? ResolveEffectiveCpuPredictThreads(num_threads)
                          : std::max(1, cal_threads);
  const int64_t eff_n = std::max<int64_t>(1, nrow);
  if (calibrated && cpu_cal_n_large > 0 && cpu_cal_t_large > 0.0) {
    const double eff_threads =
        static_cast<double>(std::max<int64_t>(1, std::min<int64_t>(threads, eff_n)));
    const double cal_t_small_1t =
        cpu_cal_t_small *
        static_cast<double>(std::max<int64_t>(1, std::min<int64_t>(cal_threads, cpu_cal_n_small)));
    const double cal_t_large_1t =
        cpu_cal_t_large *
        static_cast<double>(std::max<int64_t>(1, std::min<int64_t>(cal_threads, cpu_cal_n_large)));
    double work_1t = 0.0;
    if (nrow <= cpu_cal_n_small && cpu_cal_n_small > 0) {
      work_1t = cal_t_small_1t * (static_cast<double>(nrow) / static_cast<double>(cpu_cal_n_small));
    } else if (nrow <= cpu_cal_n_large) {
      const double span = static_cast<double>(std::max<int32_t>(1, cpu_cal_n_large - cpu_cal_n_small));
      const double frac = static_cast<double>(nrow - cpu_cal_n_small) / span;
      work_1t = cal_t_small_1t + frac * std::max(0.0, cal_t_large_1t - cal_t_small_1t);
    } else {
      const double rate = cal_t_large_1t / static_cast<double>(cpu_cal_n_large);
      work_1t = static_cast<double>(nrow) * rate;
    }
    return work_1t / eff_threads;
  }

  const AutoCudaCostParams defaults;
  const int eff_threads = std::max(1, static_cast<int>(std::min<int64_t>(threads, eff_n)));
  const double raw_cpu =
      (static_cast<double>(nrow) * splits_per_row * defaults.cpu_s_per_split +
       static_cast<double>(nrow) * static_cast<double>(ncol) * defaults.cpu_s_per_value) /
      static_cast<double>(eff_threads);
  return raw_cpu / std::max(0.25, cpu_speedup_factor);
}

double DeviceCostModel::EstimateGpuSeconds(int64_t nrow,
                                           int32_t ncol,
                                           int itemsize,
                                           bool* out_fits) const {
  const double buffer_bytes =
      static_cast<double>(nrow) * (static_cast<double>(ncol) * static_cast<double>(itemsize) + 8.0);
  if (out_fits != nullptr) {
    *out_fits = (buffer_bytes <= max_buffer_bytes);
  }
  const double copy_s = buffer_bytes / gpu_copy_bytes_per_s;
  const double compute_s = calibrated
                               ? (static_cast<double>(nrow) * gpu_s_per_row_compute)
                               : ((static_cast<double>(nrow) * splits_per_row) / gpu_splits_per_s);
  return gpu_call_s + copy_s + compute_s;
}

bool DeviceCostModel::ShouldUseCuda(int64_t nrow,
                                    int32_t ncol,
                                    int itemsize,
                                    int num_threads) const {
  if (nrow <= 0) {
    return false;
  }
  bool fits = false;
  const double est_gpu = EstimateGpuSeconds(nrow, ncol, itemsize, &fits);
  if (!fits) {
    return false;
  }
  const double est_cpu = EstimateCpuSeconds(nrow, ncol, num_threads);
  return (est_gpu * margin) < est_cpu;
}

int64_t DeviceCostModel::ComputeCrossoverRows(int itemsize, int num_threads) const {
  const int32_t ncol = std::max<int32_t>(1, num_features);
  const double bytes_per_row = static_cast<double>(ncol * itemsize + 8);
  const int64_t max_n = static_cast<int64_t>(max_buffer_bytes / std::max(1.0, bytes_per_row));
  if (max_n < 1 || !ShouldUseCuda(max_n, ncol, itemsize, num_threads)) {
    return -1;
  }
  int64_t lo = 1;
  int64_t hi = max_n;
  while (lo < hi) {
    const int64_t mid = lo + (hi - lo) / 2;
    if (ShouldUseCuda(mid, ncol, itemsize, num_threads)) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  return lo;
}

// ===== AutoCompressorModel =====

AutoCompressorModel::AutoCompressorModel() = default;
AutoCompressorModel::~AutoCompressorModel() = default;

void AutoCompressorModel::BuildCpuBackendLocked() {
  qs_model_.reset();
  deep_booster_.reset();
  born_again_booster_.reset();
  add_model_.reset();
  aot_c_.reset();
  lossless_payload_.clear();
  comp_primary_.reset();
  comp_secondary_.reset();
  comp_log1p_.clear();
  comp_signed_.clear();

  compressed_size_bytes_ = original_size_bytes_;

  if (cpu_kind_ == CpuBackendKind::kComposite) {
    const auto* comp = dynamic_cast<const CompositeBoosting*>(source_booster_->GetBoosting());
    CHECK_NOTNULL(comp);
    AutoConfig sub_cfg;
    sub_cfg.mode = mode_;
    sub_cfg.goal = goal_;
    sub_cfg.device_policy = AutoDevicePolicy::kCpu;
    sub_cfg.sign_only = false;
    sub_cfg.hybrid_leaf_cutoff = hybrid_leaf_cutoff_;
    sub_cfg.gpu_backend = AutoGpuBackend::kNone;
    int64_t comp_bytes = 0;
    if (comp->primary_gbdt() != nullptr) {
      Booster p_wrap(comp->primary_gbdt()->Clone(0, -1));
      comp_primary_ = CompressAuto(p_wrap, sub_cfg, nullptr);
      comp_bytes += comp_primary_->compressed_size_bytes_;
    }
    if (comp->secondary_gbdt() != nullptr) {
      Booster s_wrap(comp->secondary_gbdt()->Clone(0, -1));
      comp_secondary_ = CompressAuto(s_wrap, sub_cfg, nullptr);
      comp_bytes += comp_secondary_->compressed_size_bytes_;
    }
    if (comp->kind() == CompositeKind::kHybridAdditive) {
      const auto& log_terms = comp->hybrid_log1p_terms();
      comp_log1p_.reserve(log_terms.size());
      for (const auto& lt : log_terms) {
        Booster l_wrap(lt.booster->Clone(0, -1));
        auto cm = CompressAuto(l_wrap, sub_cfg, nullptr);
        comp_bytes += cm->compressed_size_bytes_;
        comp_log1p_.push_back(std::move(cm));
      }
      for (const auto& st : comp->hybrid_signed_terms()) {
        for (const GBDT* head : {st.size.get(), st.direction.get()}) {
          Booster h_wrap(head->Clone(0, -1));
          auto cm = CompressAuto(h_wrap, sub_cfg, nullptr);
          comp_bytes += cm->compressed_size_bytes_;
          comp_signed_.push_back(std::move(cm));
        }
      }
      if (const HybridRFFTerm* rff = comp->hybrid_rff_term()) {
        comp_bytes += static_cast<int64_t>(rff->model->ToBytes().size());
      }
      for (const auto& nt : comp->hybrid_neural_terms()) {
        comp_bytes += static_cast<int64_t>(nt.model->ToBytes().size());
      }
    }
    compressed_size_bytes_ = (comp_bytes > 0) ? comp_bytes : original_size_bytes_;
    return;
  }

  const GBDT* gbdt = dynamic_cast<const GBDT*>(source_booster_->GetBoosting());
  CHECK_NOTNULL(gbdt);

  if (cpu_kind_ == CpuBackendKind::kNativeCpu) {
    return;
  }
  if (cpu_kind_ == CpuBackendKind::kVQuickScorer ||
      cpu_kind_ == CpuBackendKind::kRapidScorer ||
      cpu_kind_ == CpuBackendKind::kQuickScorer) {
    QuickScorerConfig qcfg;
    if (cpu_kind_ == CpuBackendKind::kQuickScorer) {
      qcfg.variant = QuickScorerVariant::kQuickScorer;
    } else if (cpu_kind_ == CpuBackendKind::kRapidScorer) {
      qcfg.variant = QuickScorerVariant::kRapidScorer;
    } else {
      qcfg.variant = QuickScorerVariant::kVQuickScorer;
    }
    QuickScorerStats qst;
    qs_model_ = CompressQuickScorer(*gbdt, qcfg, &qst);
    compressed_size_bytes_ = qst.memory_bytes;
    return;
  }
  if (cpu_kind_ == CpuBackendKind::kHybrid) {
    StructureProfile prof = InspectProfile(*gbdt);
    const auto& models = GBDTAccess::Models(*gbdt);
    std::vector<int32_t> shallow_idx;
    std::vector<int32_t> deep_idx;
    shallow_idx.reserve(prof.per_tree_leaves.size());
    deep_idx.reserve(prof.per_tree_leaves.size());
    for (int32_t t = 0; t < static_cast<int32_t>(prof.per_tree_leaves.size()); ++t) {
      const bool tree_linear = TreeAccess::IsLinear(*models[static_cast<size_t>(t)]);
      if (!tree_linear && prof.per_tree_leaves[static_cast<size_t>(t)] <= hybrid_leaf_cutoff_) {
        shallow_idx.push_back(t);
      } else {
        deep_idx.push_back(t);
      }
    }
    if (shallow_idx.empty()) {
      cpu_kind_ = CpuBackendKind::kNativeCpu;
      return;
    }
    if (deep_idx.empty()) {
      cpu_kind_ = (hybrid_shallow_variant_ == 2) ? CpuBackendKind::kRapidScorer
                                                 : CpuBackendKind::kVQuickScorer;
      BuildCpuBackendLocked();
      return;
    }
    auto shallow_gbdt = ExtractTreeSubset(*gbdt, shallow_idx.data(),
                                          static_cast<int32_t>(shallow_idx.size()), false);
    auto deep_gbdt = ExtractTreeSubset(*gbdt, deep_idx.data(),
                                       static_cast<int32_t>(deep_idx.size()), false);
    QuickScorerConfig qcfg;
    if (hybrid_shallow_variant_ == 0) {
      qcfg.variant = QuickScorerVariant::kQuickScorer;
    } else if (hybrid_shallow_variant_ == 2) {
      qcfg.variant = QuickScorerVariant::kRapidScorer;
    } else {
      qcfg.variant = QuickScorerVariant::kVQuickScorer;
    }
    QuickScorerStats qst;
    qs_model_ = CompressQuickScorer(*shallow_gbdt, qcfg, &qst);
    deep_booster_.reset(new Booster(std::move(deep_gbdt)));
    const std::string deep_bin = deep_booster_->SaveModelToBinary(0, -1, 0, false, false, false, 6);
    compressed_size_bytes_ = qst.memory_bytes + static_cast<int64_t>(deep_bin.size());
    return;
  }
  if (cpu_kind_ == CpuBackendKind::kCompilerC) {
    aot_c_ = AotCCompiledHandle::Compile(*gbdt);
    if (aot_c_ == nullptr) {
      cpu_kind_ = CpuBackendKind::kNativeCpu;
      return;
    }
    compressed_size_bytes_ = aot_c_->so_bytes > 0 ? aot_c_->so_bytes : original_size_bytes_;
    return;
  }
  if (cpu_kind_ == CpuBackendKind::kBornAgain) {
    StructureProfile prof = InspectProfile(*gbdt);
    BornAgainConfig bcfg;
    bcfg.mode = sign_only_ ? BornAgainMode::kSign : BornAgainMode::kExact;
    bcfg.objective = (prof.num_trees <= 15 && prof.max_depth <= 4)
                         ? BornAgainObjective::kDepthLeaves
                         : BornAgainObjective::kHeuristic;
    bool hit_leaf_limit = false;
    try {
      BornAgainStats bst;
      auto born_again_gbdt = CompressBornAgain(*gbdt, bcfg, &bst);
      hit_leaf_limit = !bst.lossless;
      if (hit_leaf_limit) {
        throw std::runtime_error("Born-Again stopped at max_leaves");
      }
      born_again_booster_.reset(new Booster(std::move(born_again_gbdt)));
      compressed_size_bytes_ = static_cast<int64_t>(
          born_again_booster_->SaveModelToBinary(0, -1, 0, false, false, false, 6).size());
      return;
    } catch (...) {
      // Born-Again rejects models with zero_as_missing or incompatible NaN default_left splits, and its tree is wrong
      // once it reaches max_leaves.
      // Fall back cleanly to sign-mode ADD (when applicable) or native CPU. ADD does not apply embedded feature pools.
      born_again_booster_.reset();
      const bool has_pools = gbdt->GetCatCTRPool() != nullptr || gbdt->GetFeaturePool() != nullptr ||
                             gbdt->GetObliquePool() != nullptr;
      if (sign_only_ && prof.is_binary && !hit_leaf_limit && !has_pools) {
        try {
          AddConfig acfg;
          acfg.mode = AddMode::kSign;
          AddStats ast;
          add_model_ = CompressAdd(*gbdt, acfg, &ast);
          cpu_kind_ = CpuBackendKind::kAdd;
          compressed_size_bytes_ = ast.memory_bytes;
          return;
        } catch (...) {
          add_model_.reset();
        }
      }
      cpu_kind_ = CpuBackendKind::kNativeCpu;
      compressed_size_bytes_ = original_size_bytes_;
      return;
    }
  }
  if (cpu_kind_ == CpuBackendKind::kAdd) {
    AddConfig acfg;
    acfg.mode = sign_only_ ? AddMode::kSign : AddMode::kExact;
    AddStats ast;
    add_model_ = CompressAdd(*gbdt, acfg, &ast);
    compressed_size_bytes_ = ast.memory_bytes;
    return;
  }
  if (cpu_kind_ == CpuBackendKind::kLosslessEncoding) {
    LosslessEncodingConfig lcfg;
    LosslessEncodingStats lst;
    lossless_payload_ = CompressLosslessEncoding(*gbdt, lcfg, &lst);
    compressed_size_bytes_ = static_cast<int64_t>(lossless_payload_.size());
    return;
  }
}

bool AutoCompressorModel::EnsureGpuBackend() const {
  std::lock_guard<std::mutex> lock(gpu_mu_);
  if (gpu_kind_ == GpuBackendKind::kNone) {
    return false;
  }
  if (gpu_kind_ == GpuBackendKind::kNativeCuda) {
    return HasCudaRuntime();
  }
  if (fil_gpu_ != nullptr) {
    return true;
  }
  if (gpu_init_attempted_) {
    return false;
  }
  gpu_init_attempted_ = true;
  if (!HasCudaRuntime()) {
    gpu_kind_ = GpuBackendKind::kNone;
    return false;
  }
  try {
    const GBDT* gbdt = dynamic_cast<const GBDT*>(source_booster_->GetBoosting());
    CHECK_NOTNULL(gbdt);
    FilStats fst;
    fil_gpu_ = CompileFilGpu(*gbdt, &fst);
    if (fil_gpu_ != nullptr) {
      return true;
    }
    gpu_kind_ = GpuBackendKind::kNativeCuda;
    return true;
  } catch (...) {
    // Fall back gracefully to native CUDA predictor if FIL compilation fails.
    gpu_kind_ = GpuBackendKind::kNativeCuda;
    return true;
  }
}

namespace {

template <typename ScalarT, typename SubPredictFn>
void EvalHybridCompositeCompressed(const CompositeBoosting& comp,
                                   const AutoCompressorModel* comp_primary,
                                   const AutoCompressorModel* comp_secondary,
                                   const std::vector<std::unique_ptr<AutoCompressorModel>>& comp_log1p,
                                   const std::vector<std::unique_ptr<AutoCompressorModel>>& comp_signed,
                                   const ScalarT* data,
                                   int64_t num_rows,
                                   int32_t num_cols,
                                   int C,
                                   bool raw_score,
                                   int eff_threads,
                                   SubPredictFn&& predict_sub,
                                   double* out) {
  const size_t n_elems = static_cast<size_t>(num_rows) * static_cast<size_t>(C);
  bool has_acc = false;
  if (comp_primary != nullptr) {
    predict_sub(*comp_primary, data, num_rows, num_cols, eff_threads, out);
    has_acc = true;
  }
  std::vector<double> tmp_raw;
  if (comp_secondary != nullptr) {
    tmp_raw.resize(n_elems);
    predict_sub(*comp_secondary, data, num_rows, num_cols, eff_threads, tmp_raw.data());
    const bool clip = comp.has_clip_bounds();
    const double clo = comp.clip_lo();
    const double chi = comp.clip_hi();
    const double lw = comp.linear_weight();
    for (size_t i = 0; i < n_elems; ++i) {
      double v = tmp_raw[i];
      if (clip) {
        if (v < clo) v = clo;
        if (v > chi) v = chi;
      }
      const double term = (lw == 1.0) ? v : (lw * v);
      out[i] = has_acc ? (out[i] + term) : term;
    }
    has_acc = true;
  }
  const auto& log_terms = comp.hybrid_log1p_terms();
  for (size_t li = 0; li < log_terms.size(); ++li) {
    const auto& lt = log_terms[li];
    if (lt.weight == 0.0) continue;
    tmp_raw.resize(static_cast<size_t>(num_rows));
    predict_sub(*comp_log1p[li], data, num_rows, num_cols, eff_threads, tmp_raw.data());
    for (int64_t r = 0; r < num_rows; ++r) {
      double z = tmp_raw[static_cast<size_t>(r)];
      if (z < lt.z_lo) z = lt.z_lo;
      if (z > lt.z_hi) z = lt.z_hi;
      const double y_inv = lt.weight * (std::exp(z) * lt.smearing - 1.0);
      out[r] = has_acc ? (out[r] + y_inv) : y_inv;
    }
    has_acc = true;
  }
  const auto& signed_terms = comp.hybrid_signed_terms();
  for (size_t si = 0; si < signed_terms.size(); ++si) {
    const auto& st = signed_terms[si];
    if (st.weight == 0.0) continue;
    const int pairs = st.size->NumberOfClasses();
    // both heads have one output per pair, so work in chunks of about 16 MB each
    const int64_t chunk = std::min<int64_t>(num_rows, std::max<int64_t>(1024, (int64_t{1} << 21) / pairs));
    std::vector<double> size_out(static_cast<size_t>(chunk) * static_cast<size_t>(pairs));
    std::vector<double> direction_out(size_out.size());
    for (int64_t begin = 0; begin < num_rows; begin += chunk) {
      const int64_t nr = std::min(chunk, num_rows - begin);
      const ScalarT* rows = data + static_cast<size_t>(begin) * static_cast<size_t>(num_cols);
      predict_sub(*comp_signed[2 * si], rows, nr, num_cols, eff_threads, size_out.data());
      predict_sub(*comp_signed[2 * si + 1], rows, nr, num_cols, eff_threads, direction_out.data());
      AddSignedMagnitudeTerm(size_out.data(), direction_out.data(), nr, pairs, st.weight, st.magnitude_cap, has_acc,
                             out + begin);
    }
    has_acc = true;
  }
  if (const HybridRFFTerm* rff = comp.hybrid_rff_term()) {
    if (rff->weight != 0.0) {
      const int32_t d_rff = rff->model->n_cols;
      std::vector<float> rff_x(static_cast<size_t>(num_rows) * static_cast<size_t>(d_rff));
      for (int64_t r = 0; r < num_rows; ++r) {
        const ScalarT* src = data + static_cast<size_t>(r) * static_cast<size_t>(num_cols);
        float* dst = rff_x.data() + static_cast<size_t>(r) * static_cast<size_t>(d_rff);
        for (int32_t j = 0; j < d_rff; ++j) {
          dst[j] = static_cast<float>(src[rff->col_indices[static_cast<size_t>(j)]]);
        }
      }
      tmp_raw.resize(n_elems);
      rff->model->PredictRaw(rff_x.data(), num_rows, eff_threads, tmp_raw.data());
      for (size_t i = 0; i < n_elems; ++i) {
        const double term = rff->weight * tmp_raw[i];
        out[i] = has_acc ? (out[i] + term) : term;
      }
      has_acc = true;
    }
  }
  for (const auto& nt : comp.hybrid_neural_terms()) {
    if (nt.weight == 0.0) continue;
    const int32_t n_num = nt.model->n_num;
    const int32_t n_cat = nt.model->n_cat;
    std::vector<float> x_num;
    std::vector<int32_t> x_cat;
    if (n_num > 0) {
      x_num.resize(static_cast<size_t>(num_rows) * static_cast<size_t>(n_num));
      for (int64_t r = 0; r < num_rows; ++r) {
        const ScalarT* src = data + static_cast<size_t>(r) * static_cast<size_t>(num_cols);
        float* dst = x_num.data() + static_cast<size_t>(r) * static_cast<size_t>(n_num);
        for (int32_t j = 0; j < n_num; ++j) {
          dst[j] = static_cast<float>(src[nt.num_col_indices[static_cast<size_t>(j)]]);
        }
      }
    }
    if (n_cat > 0) {
      x_cat.resize(static_cast<size_t>(num_rows) * static_cast<size_t>(n_cat));
      for (int64_t r = 0; r < num_rows; ++r) {
        const ScalarT* src = data + static_cast<size_t>(r) * static_cast<size_t>(num_cols);
        int32_t* dst = x_cat.data() + static_cast<size_t>(r) * static_cast<size_t>(n_cat);
        for (int32_t j = 0; j < n_cat; ++j) {
          const double v = static_cast<double>(src[nt.cat_col_indices[static_cast<size_t>(j)]]);
          dst[j] = (std::isfinite(v) && v >= 0.0 && v <= 2147483647.0) ? static_cast<int32_t>(std::rint(v)) : -1;
        }
      }
    }
    tmp_raw.resize(n_elems);
    PredictNeuralTabular(*nt.model, n_num > 0 ? x_num.data() : nullptr, num_rows, n_num,
                         n_cat > 0 ? x_cat.data() : nullptr, n_cat, /*use_cuda=*/0, eff_threads,
                         static_cast<int64_t>(n_elems), tmp_raw.data());
    for (size_t i = 0; i < n_elems; ++i) {
      const double term = nt.weight * tmp_raw[i];
      out[i] = has_acc ? (out[i] + term) : term;
    }
    has_acc = true;
  }
  const auto& ci = comp.hybrid_class_intercepts();
  const double si = comp.hybrid_scalar_intercept();
  if (!has_acc) {
    if (!ci.empty()) {
      for (int64_t r = 0; r < num_rows; ++r) {
        std::memcpy(out + static_cast<size_t>(r) * static_cast<size_t>(C),
                    ci.data(), static_cast<size_t>(C) * sizeof(double));
      }
    } else {
      std::fill(out, out + n_elems, si);
    }
  } else {
    if (!ci.empty()) {
      for (int64_t r = 0; r < num_rows; ++r) {
        double* row_out = out + static_cast<size_t>(r) * static_cast<size_t>(C);
        for (int c = 0; c < C; ++c) row_out[c] += ci[static_cast<size_t>(c)];
      }
    } else if (si != 0.0) {
      for (size_t i = 0; i < n_elems; ++i) out[i] += si;
    }
  }
  if (!raw_score && comp.temperature() != 1.0) {
    const double temp = comp.temperature();
    for (size_t i = 0; i < n_elems; ++i) out[i] /= temp;
  }
}

}  // namespace

void AutoCompressorModel::PredictCpuFloat32(const float* data,
                                            int64_t num_rows,
                                            int32_t num_cols,
                                            bool raw_score,
                                            int eff_threads,
                                            int64_t* out_len,
                                            double* out) const {
  if (out_len != nullptr) {
    *out_len = num_rows * static_cast<int64_t>(num_output_per_row_);
  }
  if (num_rows <= 0) {
    return;
  }
  switch (cpu_kind_) {
    case CpuBackendKind::kVQuickScorer:
    case CpuBackendKind::kRapidScorer:
    case CpuBackendKind::kQuickScorer:
      qs_model_->PredictFloat32(data, num_rows, num_cols, raw_score, eff_threads, out);
      return;
    case CpuBackendKind::kHybrid: {
      qs_model_->PredictFloat32(data, num_rows, num_cols, true, eff_threads, out);
      std::vector<double> deep_raw(static_cast<size_t>(num_rows));
      PredictBoosterNativeCpu(*deep_booster_, data, C_API_DTYPE_FLOAT32, num_rows, num_cols,
                              true, eff_threads, nullptr, deep_raw.data());
      for (int64_t i = 0; i < num_rows; ++i) {
        out[i] += deep_raw[static_cast<size_t>(i)];
      }
      if (!raw_score) {
        const GBDT* gbdt = dynamic_cast<const GBDT*>(source_booster_->GetBoosting());
        ConvertRawScores(*gbdt, out, num_rows, num_trees_, eff_threads, out);
      }
      return;
    }
    case CpuBackendKind::kCompilerC:
      if (num_cols < num_features_) {
        Log::Fatal("AutoCompressorModel predict: input has %d columns, expected at least %d.",
                   num_cols, num_features_);
      }
#if !defined(_WIN32) && !defined(LGB_R_BUILD)
      if (aot_c_ != nullptr && aot_c_->fn != nullptr) {
        aot_c_->fn(data, num_rows, num_cols, raw_score ? 1 : 0, eff_threads, out);
        return;
      }
#endif
      PredictBoosterNativeCpu(*source_booster_, data, C_API_DTYPE_FLOAT32, num_rows, num_cols,
                              raw_score, eff_threads, out_len, out);
      return;
    case CpuBackendKind::kBornAgain:
      PredictBoosterNativeCpu(*born_again_booster_, data, C_API_DTYPE_FLOAT32, num_rows, num_cols,
                              raw_score, eff_threads, out_len, out);
      return;
    case CpuBackendKind::kAdd:
      add_model_->PredictFloat32(data, num_rows, num_cols, raw_score, eff_threads, out);
      return;
    case CpuBackendKind::kComposite: {
      if (num_cols < num_features_) {
        Log::Fatal("AutoCompressorModel predict: input has %d columns, expected at least %d.",
                   num_cols, num_features_);
      }
      const auto* comp = dynamic_cast<const CompositeBoosting*>(source_booster_->GetBoosting());
      CHECK_NOTNULL(comp);
      const int C = num_output_per_row_;
      if (comp->kind() == CompositeKind::kAdditiveResidual) {
        if (comp_primary_ != nullptr) {
          comp_primary_->PredictFloat32(data, num_rows, num_cols, true, eff_threads, 1, false, nullptr, nullptr, out);
        } else {
          std::fill(out, out + static_cast<size_t>(num_rows) * static_cast<size_t>(C), comp->fallback_intercept());
        }
        std::vector<double> sec_raw(static_cast<size_t>(num_rows) * static_cast<size_t>(C));
        comp_secondary_->PredictFloat32(data, num_rows, num_cols, true, eff_threads, 1, false, nullptr, nullptr,
                                        sec_raw.data());
        const size_t n_elems = static_cast<size_t>(num_rows) * static_cast<size_t>(C);
        const bool clip = comp->has_clip_bounds();
        const double clo = comp->clip_lo();
        const double chi = comp->clip_hi();
        for (size_t i = 0; i < n_elems; ++i) {
          double v = sec_raw[i];
          if (clip) {
            if (v < clo) v = clo;
            if (v > chi) v = chi;
          }
          out[i] += v;
        }
      } else if (comp->kind() == CompositeKind::kL2ResidualStack) {
        // kL2ResidualStack: multi-threaded compressed L1 -> parallel meta assembly -> compressed L2 residual -> combine.
        const int K = static_cast<int>(comp->l2_weights().size());
        const auto& top_cols = comp->l2_top_col_indices();
        const int n_top = static_cast<int>(top_cols.size());
        const int l2_width = 5 + K + n_top;
        const double sig_scale = comp->sig_scale();
        const double l2_int = comp->l2_intercept();
        const auto& w = comp->l2_weights();
        constexpr int64_t kChunk = 16384;
        const int64_t chunk_cap = std::min(num_rows, kChunk);
        std::vector<double> fam_buf(static_cast<size_t>(chunk_cap) * static_cast<size_t>(K));
        std::vector<double> z_l1_buf(static_cast<size_t>(chunk_cap));
        std::vector<float> meta_f32(static_cast<size_t>(chunk_cap) * static_cast<size_t>(l2_width));
        std::vector<double> delta_buf(static_cast<size_t>(chunk_cap));
        for (int64_t base = 0; base < num_rows; base += kChunk) {
          const int nr = static_cast<int>(std::min(kChunk, num_rows - base));
          const float* x_chunk = data + static_cast<size_t>(base) * static_cast<size_t>(num_cols);
          comp_primary_->PredictFloat32(x_chunk, nr, num_cols, true, eff_threads, 1, false, nullptr, nullptr,
                                        fam_buf.data());
          #pragma omp parallel for num_threads(eff_threads) schedule(static) if (nr >= 256)
          for (int r = 0; r < nr; ++r) {
            const double* fraw = fam_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
            float* mdst = meta_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(l2_width);
            const float* raw_row = x_chunk + static_cast<size_t>(r) * static_cast<size_t>(num_cols);
            z_l1_buf[static_cast<size_t>(r)] = CompositeBoosting::ComputeL2Row<float, float>(
                fraw, w.data(), K, l2_int, sig_scale, raw_row, top_cols, mdst);
          }
          comp_secondary_->PredictFloat32(meta_f32.data(), nr, l2_width, true, eff_threads, 1, false, nullptr, nullptr,
                                          delta_buf.data());
          for (int r = 0; r < nr; ++r) {
            const double z_l1 = z_l1_buf[static_cast<size_t>(r)];
            out[base + r] = ((sig_scale != 1.0) ? (z_l1 / sig_scale) : z_l1) + delta_buf[static_cast<size_t>(r)];
          }
        }
      } else if (comp->kind() == CompositeKind::kHybridAdditive) {
        EvalHybridCompositeCompressed(
            *comp, comp_primary_.get(), comp_secondary_.get(), comp_log1p_, comp_signed_,
            data, num_rows, num_cols, C, raw_score, eff_threads,
            [](const AutoCompressorModel& sub, const float* d, int64_t nr, int32_t nc, int nt, double* dst) {
              sub.PredictFloat32(d, nr, nc, true, nt, 1, false, nullptr, nullptr, dst);
            },
            out);
      }
      if (!raw_score && comp->objective_function() != nullptr) {
        const ObjectiveFunction* obj = comp->objective_function();
        for (int64_t r = 0; r < num_rows; ++r) {
          double* row_out = out + static_cast<size_t>(r) * static_cast<size_t>(C);
          obj->ConvertOutput(row_out, row_out);
        }
      }
      return;
    }
    case CpuBackendKind::kLosslessEncoding:
    case CpuBackendKind::kNativeCpu:
    default:
      PredictBoosterNativeCpu(*source_booster_, data, C_API_DTYPE_FLOAT32, num_rows, num_cols,
                              raw_score, eff_threads, out_len, out);
      return;
  }
}

void AutoCompressorModel::PredictCpuFloat64(const double* data,
                                            int64_t num_rows,
                                            int32_t num_cols,
                                            bool raw_score,
                                            int eff_threads,
                                            int64_t* out_len,
                                            double* out) const {
  if (out_len != nullptr) {
    *out_len = num_rows * static_cast<int64_t>(num_output_per_row_);
  }
  if (num_rows <= 0) {
    return;
  }
  switch (cpu_kind_) {
    case CpuBackendKind::kVQuickScorer:
    case CpuBackendKind::kRapidScorer:
    case CpuBackendKind::kQuickScorer:
      qs_model_->PredictFloat64(data, num_rows, num_cols, raw_score, eff_threads, out);
      return;
    case CpuBackendKind::kHybrid: {
      qs_model_->PredictFloat64(data, num_rows, num_cols, true, eff_threads, out);
      std::vector<double> deep_raw(static_cast<size_t>(num_rows));
      PredictBoosterNativeCpu(*deep_booster_, data, C_API_DTYPE_FLOAT64, num_rows, num_cols,
                              true, eff_threads, nullptr, deep_raw.data());
      for (int64_t i = 0; i < num_rows; ++i) {
        out[i] += deep_raw[static_cast<size_t>(i)];
      }
      if (!raw_score) {
        const GBDT* gbdt = dynamic_cast<const GBDT*>(source_booster_->GetBoosting());
        ConvertRawScores(*gbdt, out, num_rows, num_trees_, eff_threads, out);
      }
      return;
    }
    case CpuBackendKind::kCompilerC:
      // Compiled C codegen uses float32 thresholds; preserve exact float64 threshold semantics
      // by delegating float64 inputs to the native float64 booster predictor.
      PredictBoosterNativeCpu(*source_booster_, data, C_API_DTYPE_FLOAT64, num_rows, num_cols,
                              raw_score, eff_threads, out_len, out);
      return;
    case CpuBackendKind::kBornAgain:
      PredictBoosterNativeCpu(*born_again_booster_, data, C_API_DTYPE_FLOAT64, num_rows, num_cols,
                              raw_score, eff_threads, out_len, out);
      return;
    case CpuBackendKind::kAdd:
      add_model_->PredictFloat64(data, num_rows, num_cols, raw_score, eff_threads, out);
      return;
    case CpuBackendKind::kComposite: {
      if (num_cols < num_features_) {
        Log::Fatal("AutoCompressorModel predict: input has %d columns, expected at least %d.",
                   num_cols, num_features_);
      }
      const auto* comp = dynamic_cast<const CompositeBoosting*>(source_booster_->GetBoosting());
      CHECK_NOTNULL(comp);
      const int C = num_output_per_row_;
      if (comp->kind() == CompositeKind::kAdditiveResidual) {
        if (comp_primary_ != nullptr) {
          comp_primary_->PredictFloat64(data, num_rows, num_cols, true, eff_threads, 1, false, nullptr, nullptr, out);
        } else {
          std::fill(out, out + static_cast<size_t>(num_rows) * static_cast<size_t>(C), comp->fallback_intercept());
        }
        std::vector<double> sec_raw(static_cast<size_t>(num_rows) * static_cast<size_t>(C));
        comp_secondary_->PredictFloat64(data, num_rows, num_cols, true, eff_threads, 1, false, nullptr, nullptr,
                                        sec_raw.data());
        const size_t n_elems = static_cast<size_t>(num_rows) * static_cast<size_t>(C);
        const bool clip = comp->has_clip_bounds();
        const double clo = comp->clip_lo();
        const double chi = comp->clip_hi();
        for (size_t i = 0; i < n_elems; ++i) {
          double v = sec_raw[i];
          if (clip) {
            if (v < clo) v = clo;
            if (v > chi) v = chi;
          }
          out[i] += v;
        }
      } else if (comp->kind() == CompositeKind::kL2ResidualStack) {
        const int K = static_cast<int>(comp->l2_weights().size());
        const auto& top_cols = comp->l2_top_col_indices();
        const int n_top = static_cast<int>(top_cols.size());
        const int l2_width = 5 + K + n_top;
        const double sig_scale = comp->sig_scale();
        const double l2_int = comp->l2_intercept();
        const auto& w = comp->l2_weights();
        constexpr int64_t kChunk = 16384;
        const int64_t chunk_cap = std::min(num_rows, kChunk);
        std::vector<double> fam_buf(static_cast<size_t>(chunk_cap) * static_cast<size_t>(K));
        std::vector<double> z_l1_buf(static_cast<size_t>(chunk_cap));
        std::vector<double> meta_f64(static_cast<size_t>(chunk_cap) * static_cast<size_t>(l2_width));
        std::vector<double> delta_buf(static_cast<size_t>(chunk_cap));
        for (int64_t base = 0; base < num_rows; base += kChunk) {
          const int nr = static_cast<int>(std::min(kChunk, num_rows - base));
          const double* x_chunk = data + static_cast<size_t>(base) * static_cast<size_t>(num_cols);
          comp_primary_->PredictFloat64(x_chunk, nr, num_cols, true, eff_threads, 1, false, nullptr, nullptr,
                                        fam_buf.data());
          #pragma omp parallel for num_threads(eff_threads) schedule(static) if (nr >= 256)
          for (int r = 0; r < nr; ++r) {
            const double* fraw = fam_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
            double* mdst = meta_f64.data() + static_cast<size_t>(r) * static_cast<size_t>(l2_width);
            const double* raw_row = x_chunk + static_cast<size_t>(r) * static_cast<size_t>(num_cols);
            z_l1_buf[static_cast<size_t>(r)] = CompositeBoosting::ComputeL2Row<double, double>(
                fraw, w.data(), K, l2_int, sig_scale, raw_row, top_cols, mdst);
          }
          comp_secondary_->PredictFloat64(meta_f64.data(), nr, l2_width, true, eff_threads, 1, false, nullptr, nullptr,
                                          delta_buf.data());
          for (int r = 0; r < nr; ++r) {
            const double z_l1 = z_l1_buf[static_cast<size_t>(r)];
            out[base + r] = ((sig_scale != 1.0) ? (z_l1 / sig_scale) : z_l1) + delta_buf[static_cast<size_t>(r)];
          }
        }
      } else if (comp->kind() == CompositeKind::kHybridAdditive) {
        EvalHybridCompositeCompressed(
            *comp, comp_primary_.get(), comp_secondary_.get(), comp_log1p_, comp_signed_,
            data, num_rows, num_cols, C, raw_score, eff_threads,
            [](const AutoCompressorModel& sub, const double* d, int64_t nr, int32_t nc, int nt, double* dst) {
              sub.PredictFloat64(d, nr, nc, true, nt, 1, false, nullptr, nullptr, dst);
            },
            out);
      }
      if (!raw_score && comp->objective_function() != nullptr) {
        const ObjectiveFunction* obj = comp->objective_function();
        for (int64_t r = 0; r < num_rows; ++r) {
          double* row_out = out + static_cast<size_t>(r) * static_cast<size_t>(C);
          obj->ConvertOutput(row_out, row_out);
        }
      }
      return;
    }
    case CpuBackendKind::kLosslessEncoding:
    case CpuBackendKind::kNativeCpu:
    default:
      PredictBoosterNativeCpu(*source_booster_, data, C_API_DTYPE_FLOAT64, num_rows, num_cols,
                              raw_score, eff_threads, out_len, out);
      return;
  }
}

void AutoCompressorModel::PredictGpuFloat32(const float* data,
                                            int64_t num_rows,
                                            int32_t num_cols,
                                            bool raw_score,
                                            bool data_on_device,
                                            int64_t* out_len,
                                            double* out) const {
  if (out_len != nullptr) {
    *out_len = num_rows * static_cast<int64_t>(num_output_per_row_);
  }
  if (num_rows <= 0) {
    return;
  }
  const FilGpuModel* fil_ptr = nullptr;
  {
    std::lock_guard<std::mutex> lock(gpu_mu_);
    if (!data_on_device && gpu_kind_ == GpuBackendKind::kCompilerFil) {
      fil_ptr = fil_gpu_.get();
    }
  }
  if (fil_ptr != nullptr) {
    fil_ptr->PredictFloat32(data, num_rows, num_cols, raw_score, out);
    return;
  }
  PredictBoosterNativeCuda(*source_booster_, data, C_API_DTYPE_FLOAT32, num_rows, num_cols,
                           raw_score, data_on_device, out_len, out);
}

void AutoCompressorModel::PredictGpuFloat64(const double* data,
                                            int64_t num_rows,
                                            int32_t num_cols,
                                            bool raw_score,
                                            bool data_on_device,
                                            int64_t* out_len,
                                            double* out) const {
  if (out_len != nullptr) {
    *out_len = num_rows * static_cast<int64_t>(num_output_per_row_);
  }
  if (num_rows <= 0) {
    return;
  }
  // FIL GPU uses float32 thresholds; preserve exact float64 threshold semantics via native CUDA.
  PredictBoosterNativeCuda(*source_booster_, data, C_API_DTYPE_FLOAT64, num_rows, num_cols,
                           raw_score, data_on_device, out_len, out);
}

void AutoCompressorModel::PredictFloat32(const float* data,
                                         int64_t num_rows,
                                         int32_t num_cols,
                                         bool raw_score,
                                         int num_threads,
                                         int device_override,
                                         bool data_on_device,
                                         int* out_used_device,
                                         int64_t* out_len,
                                         double* out) const {
  const AutoDevicePolicy eff_policy =
      (device_override >= 0) ? static_cast<AutoDevicePolicy>(device_override) : device_policy_;
  const int eff_threads = ResolveEffectiveCpuPredictThreads(num_threads);

  bool use_cuda = false;
  if (data_on_device) {
    use_cuda = true;
  } else if (eff_policy == AutoDevicePolicy::kCpu) {
    use_cuda = false;
  } else if (eff_policy == AutoDevicePolicy::kCuda) {
    if (!EnsureGpuBackend()) {
      Log::Fatal("CUDA prediction requested, but no GPU backend is available.");
    }
    use_cuda = true;
  } else {
    // Auto per-call cost-model routing (< 5 ns in C++).
    bool has_gpu = false;
    {
      std::lock_guard<std::mutex> lock(gpu_mu_);
      has_gpu = (gpu_kind_ != GpuBackendKind::kNone);
    }
    if (has_gpu &&
        cost_model_.ShouldUseCuda(num_rows, num_cols, 4, eff_threads)) {
      use_cuda = EnsureGpuBackend();
    }
  }

  if (use_cuda) {
    if (out_used_device != nullptr) {
      *out_used_device = 1;
    }
    PredictGpuFloat32(data, num_rows, num_cols, raw_score, data_on_device, out_len, out);
  } else {
    if (out_used_device != nullptr) {
      *out_used_device = 0;
    }
    PredictCpuFloat32(data, num_rows, num_cols, raw_score, eff_threads, out_len, out);
  }
}

void AutoCompressorModel::PredictFloat64(const double* data,
                                         int64_t num_rows,
                                         int32_t num_cols,
                                         bool raw_score,
                                         int num_threads,
                                         int device_override,
                                         bool data_on_device,
                                         int* out_used_device,
                                         int64_t* out_len,
                                         double* out) const {
  const AutoDevicePolicy eff_policy =
      (device_override >= 0) ? static_cast<AutoDevicePolicy>(device_override) : device_policy_;
  const int eff_threads = ResolveEffectiveCpuPredictThreads(num_threads);

  bool use_cuda = false;
  if (data_on_device) {
    use_cuda = true;
  } else if (eff_policy == AutoDevicePolicy::kCpu) {
    use_cuda = false;
  } else if (eff_policy == AutoDevicePolicy::kCuda) {
    if (!EnsureGpuBackend()) {
      Log::Fatal("CUDA prediction requested, but no GPU backend is available.");
    }
    use_cuda = true;
  } else {
    bool has_gpu = false;
    {
      std::lock_guard<std::mutex> lock(gpu_mu_);
      has_gpu = (gpu_kind_ != GpuBackendKind::kNone);
    }
    if (has_gpu &&
        cost_model_.ShouldUseCuda(num_rows, num_cols, 8, eff_threads)) {
      use_cuda = EnsureGpuBackend();
    }
  }

  if (use_cuda) {
    if (out_used_device != nullptr) {
      *out_used_device = 1;
    }
    PredictGpuFloat64(data, num_rows, num_cols, raw_score, data_on_device, out_len, out);
  } else {
    if (out_used_device != nullptr) {
      *out_used_device = 0;
    }
    PredictCpuFloat64(data, num_rows, num_cols, raw_score, eff_threads, out_len, out);
  }
}

std::unique_ptr<Booster> AutoCompressorModel::CloneBooster() const {
  if (cpu_kind_ == CpuBackendKind::kBornAgain && born_again_booster_ != nullptr) {
    return born_again_booster_->Clone(0, -1);
  }
  return source_booster_->Clone(0, -1);
}

std::string AutoCompressorModel::Serialize() const {
  uint8_t storage_kind = kStorageFalb;
  std::string payload;
  if (source_booster_->GetBoosting()->IsComposite()) {
    payload = source_booster_->SaveModelToBinary(0, -1, 0, false, false, false, 6);
    storage_kind = kStorageCompositeBinary;
  } else {
    const GBDT* gbdt = dynamic_cast<const GBDT*>(source_booster_->GetBoosting());
    CHECK_NOTNULL(gbdt);
    if (is_lossless_encodable_) {
      LosslessEncodingConfig lcfg;
      payload = CompressLosslessEncoding(*gbdt, lcfg, nullptr);
      storage_kind = kStorageLosslessEntropy;
    } else {
      payload = source_booster_->SaveModelToBinary(0, -1, 0, false, false, false, 6);
      storage_kind = kStorageFalb;
    }
  }

  GpuBackendKind gpu_kind_snap = GpuBackendKind::kNone;
  {
    std::lock_guard<std::mutex> lock(gpu_mu_);
    gpu_kind_snap = gpu_kind_;
  }

  std::string out;
  out.reserve(256 + plan_json_.size() + payload.size());
  out.append(kAutoFileMagic, 8);
  AppendPod(&out, static_cast<int32_t>(mode_));
  AppendPod(&out, static_cast<int32_t>(goal_));
  AppendPod(&out, static_cast<int32_t>(device_policy_));
  AppendPod(&out, static_cast<int32_t>(cpu_kind_));
  AppendPod(&out, static_cast<int32_t>(gpu_kind_snap));
  AppendPod(&out, static_cast<uint8_t>(sign_only_ ? 1 : 0));
  AppendPod(&out, static_cast<int32_t>(hybrid_leaf_cutoff_));
  AppendPod(&out, static_cast<int32_t>(hybrid_shallow_variant_));
  AppendPod(&out, cost_model_.splits_per_row);
  AppendPod(&out, cost_model_.num_features);
  AppendPod(&out, cost_model_.cal_threads);
  AppendPod(&out, cost_model_.cpu_speedup_factor);
  AppendPod(&out, cost_model_.gpu_call_s);
  AppendPod(&out, cost_model_.gpu_copy_bytes_per_s);
  AppendPod(&out, cost_model_.gpu_splits_per_s);
  AppendPod(&out, cost_model_.margin);
  AppendPod(&out, cost_model_.max_buffer_bytes);
  AppendPod(&out, static_cast<uint8_t>(cost_model_.calibrated ? 1 : 0));
  AppendPod(&out, cost_model_.cpu_cal_n_small);
  AppendPod(&out, cost_model_.cpu_cal_t_small);
  AppendPod(&out, cost_model_.cpu_cal_n_large);
  AppendPod(&out, cost_model_.cpu_cal_t_large);
  AppendPod(&out, cost_model_.gpu_s_per_row_compute);
  AppendPod(&out, static_cast<uint32_t>(plan_json_.size()));
  AppendPod(&out, storage_kind);
  out.append(plan_json_);
  out.append(payload);
  return out;
}

std::unique_ptr<AutoCompressorModel> AutoCompressorModel::Deserialize(const std::string& bytes,
                                                                      bool eager_gpu) {
  const auto t0 = std::chrono::steady_clock::now();
  if (bytes.size() < 8 || std::memcmp(bytes.data(), kAutoFileMagic, 8) != 0) {
    Log::Fatal("Invalid AutoCompressorModel archive (bad magic header).");
  }
  size_t off = 8;
  int32_t mode_i = 0, goal_i = 0, dev_i = 0, cpu_i = 0, gpu_i = 0;
  uint8_t sign_u = 0, cal_u = 0, storage_kind = 0;
  int32_t leaf_cut = 64, shallow_v = 1;
  uint32_t json_len = 0;

  auto model = std::unique_ptr<AutoCompressorModel>(new AutoCompressorModel());
  DeviceCostModel& cm = model->cost_model_;

  bool ok = ReadPod(bytes, &off, &mode_i) &&
            ReadPod(bytes, &off, &goal_i) &&
            ReadPod(bytes, &off, &dev_i) &&
            ReadPod(bytes, &off, &cpu_i) &&
            ReadPod(bytes, &off, &gpu_i) &&
            ReadPod(bytes, &off, &sign_u) &&
            ReadPod(bytes, &off, &leaf_cut) &&
            ReadPod(bytes, &off, &shallow_v) &&
            ReadPod(bytes, &off, &cm.splits_per_row) &&
            ReadPod(bytes, &off, &cm.num_features) &&
            ReadPod(bytes, &off, &cm.cal_threads) &&
            ReadPod(bytes, &off, &cm.cpu_speedup_factor) &&
            ReadPod(bytes, &off, &cm.gpu_call_s) &&
            ReadPod(bytes, &off, &cm.gpu_copy_bytes_per_s) &&
            ReadPod(bytes, &off, &cm.gpu_splits_per_s) &&
            ReadPod(bytes, &off, &cm.margin) &&
            ReadPod(bytes, &off, &cm.max_buffer_bytes) &&
            ReadPod(bytes, &off, &cal_u) &&
            ReadPod(bytes, &off, &cm.cpu_cal_n_small) &&
            ReadPod(bytes, &off, &cm.cpu_cal_t_small) &&
            ReadPod(bytes, &off, &cm.cpu_cal_n_large) &&
            ReadPod(bytes, &off, &cm.cpu_cal_t_large) &&
            ReadPod(bytes, &off, &cm.gpu_s_per_row_compute) &&
            ReadPod(bytes, &off, &json_len) &&
            ReadPod(bytes, &off, &storage_kind);
  if (!ok || off + json_len > bytes.size()) {
    Log::Fatal("Truncated AutoCompressorModel archive header.");
  }
  model->mode_ = static_cast<AutoMode>(mode_i);
  model->goal_ = static_cast<AutoGoal>(goal_i);
  model->device_policy_ = static_cast<AutoDevicePolicy>(dev_i);
  model->cpu_kind_ = static_cast<CpuBackendKind>(cpu_i);
  model->gpu_kind_ = static_cast<GpuBackendKind>(gpu_i);
  model->sign_only_ = (sign_u != 0);
  model->hybrid_leaf_cutoff_ = leaf_cut;
  model->hybrid_shallow_variant_ = shallow_v;
  cm.calibrated = (cal_u != 0);
  model->plan_json_.assign(bytes.data() + off, json_len);
  off += json_len;

  const std::string payload(bytes.data() + off, bytes.size() - off);
  if (storage_kind == kStorageCompositeBinary) {
    model->source_booster_.reset(new Booster(static_cast<const char*>(nullptr)));
    model->source_booster_->LoadModelFromBinary(payload.data(), payload.size());
    const auto* comp = dynamic_cast<const CompositeBoosting*>(model->source_booster_->GetBoosting());
    if (comp == nullptr) {
      Log::Fatal("AutoCompressorModel archive header claims composite storage, but payload is not a CompositeBoosting.");
    }
    model->cpu_kind_ = CpuBackendKind::kComposite;
    model->device_policy_ = AutoDevicePolicy::kCpu;
    model->gpu_kind_ = GpuBackendKind::kNone;
    model->sign_only_ = false;
    model->num_features_ = comp->MaxFeatureIdx() + 1;
    model->num_trees_ = comp->NumberOfTotalModel();
    model->num_class_ = comp->NumberOfClasses();
    model->num_output_per_row_ = std::max<int32_t>(1, comp->NumberOfClasses());
    model->is_single_output_axis_aligned_ = false;
    model->is_lossless_encodable_ = false;
    model->original_size_bytes_ = static_cast<int64_t>(payload.size());
    model->BuildCpuBackendLocked();
    model->compress_time_s_ =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return model;
  } else if (storage_kind == kStorageLosslessEntropy) {
    auto gbdt = DecompressLosslessEncoding(payload, nullptr);
    model->source_booster_.reset(new Booster(std::move(gbdt)));
  } else if (storage_kind == kStorageFalb) {
    model->source_booster_.reset(new Booster(static_cast<const char*>(nullptr)));
    model->source_booster_->LoadModelFromBinary(payload.data(), payload.size());
  } else {
    Log::Fatal("Unknown AutoCompressorModel storage kind: %d", static_cast<int>(storage_kind));
  }

  const GBDT* gbdt = dynamic_cast<const GBDT*>(model->source_booster_->GetBoosting());
  if (gbdt == nullptr) {
    Log::Fatal("AutoCompressorModel archive header claims GBDT storage, but payload is not a GBDT.");
  }
  StructureProfile prof = InspectProfile(*gbdt);
  model->num_features_ = static_cast<int32_t>(prof.num_features);
  model->num_trees_ = static_cast<int32_t>(prof.num_trees);
  model->num_class_ = static_cast<int32_t>(prof.num_class);
  model->num_output_per_row_ = static_cast<int32_t>(prof.num_class > 1 ? prof.num_class : 1);
  model->is_single_output_axis_aligned_ = prof.IsSingleOutputAxisAligned();
  model->is_lossless_encodable_ = prof.IsLosslessEncodable();
  model->original_size_bytes_ = static_cast<int64_t>(
      model->source_booster_->SaveModelToBinary(0, -1, 0, false, false, false, 6).size());

  // Validate cpu_kind_ from the untrusted archive and never invoke an external C compiler
  // (gcc + dlopen) during deserialization of an untrusted .flca file.
  switch (model->cpu_kind_) {
    case CpuBackendKind::kNativeCpu:
    case CpuBackendKind::kQuickScorer:
    case CpuBackendKind::kVQuickScorer:
    case CpuBackendKind::kRapidScorer:
    case CpuBackendKind::kHybrid:
    case CpuBackendKind::kBornAgain:
    case CpuBackendKind::kAdd:
    case CpuBackendKind::kLosslessEncoding:
      break;
    case CpuBackendKind::kCompilerC:
      model->cpu_kind_ =
          prof.IsSingleOutputAxisAligned() ? CpuBackendKind::kVQuickScorer : CpuBackendKind::kNativeCpu;
      break;
    default:
      Log::Fatal("AutoCompressorModel archive has invalid cpu_kind=%d.", static_cast<int>(model->cpu_kind_));
  }

  model->BuildCpuBackendLocked();
  if (eager_gpu && model->gpu_kind_ != GpuBackendKind::kNone) {
    model->EnsureGpuBackend();
  }
  const auto t1 = std::chrono::steady_clock::now();
  model->compress_time_s_ = std::chrono::duration<double>(t1 - t0).count();
  return model;
}

namespace {

GpuBackendKind SelectGpuKind(const StructureProfile& prof,
                             AutoDevicePolicy policy,
                             AutoGpuBackend pref,
                             AutoGoal goal) {
  if (policy == AutoDevicePolicy::kCpu || pref == AutoGpuBackend::kNone ||
      goal == AutoGoal::kSize) {
    return GpuBackendKind::kNone;
  }
  if (!HasCudaRuntime()) {
    return GpuBackendKind::kNone;
  }
  if (pref == AutoGpuBackend::kCompilerFil) {
    return prof.IsSingleOutputAxisAligned() ? GpuBackendKind::kCompilerFil
                                            : GpuBackendKind::kNone;
  }
  if (pref == AutoGpuBackend::kNativeCuda) {
    return GpuBackendKind::kNativeCuda;
  }
  return prof.IsSingleOutputAxisAligned() ? GpuBackendKind::kCompilerFil
                                          : GpuBackendKind::kNativeCuda;
}

std::string BuildPlanJson(const AutoCompressorModel& m,
                          const StructureProfile& prof,
                          AutoMode effective_mode,
                          AutoGoal goal,
                          AutoDevicePolicy policy,
                          CpuBackendKind cpu_kind,
                          GpuBackendKind gpu_kind,
                          bool sign_only,
                          int leaf_cutoff,
                          int shallow_variant,
                          int64_t crossover_rows,
                          int64_t original_size_bytes,
                          int64_t compressed_size_bytes,
                          double compress_time_s,
                          double cpu_speedup_vs_native,
                          const std::string& reason,
                          const std::vector<std::pair<std::string, double>>& measured_cpu_ms,
                          const std::vector<std::pair<std::string, double>>& measured_gpu_ms) {
  (void)m;
  std::ostringstream os;
  os << "{";
  os << "\"mode\":\"" << ModeName(effective_mode) << "\"";
  os << ",\"goal\":\"" << GoalName(goal) << "\"";
  os << ",\"device_policy\":\"" << DevicePolicyName(policy) << "\"";
  os << ",\"cpu_method\":\"" << CpuBackendName(cpu_kind) << "\"";
  os << ",\"gpu_method\":\"" << GpuBackendName(gpu_kind) << "\"";
  os << ",\"sign_only\":" << (sign_only ? "true" : "false");
  os << ",\"hybrid_leaf_cutoff\":" << leaf_cutoff;
  os << ",\"hybrid_shallow_method\":\"" << ShallowVariantName(shallow_variant) << "\"";
  if (crossover_rows > 0) {
    os << ",\"crossover_rows\":" << crossover_rows;
  } else {
    os << ",\"crossover_rows\":null";
  }
  os << ",\"num_class\":" << prof.num_class;
  os << ",\"num_output_per_row\":" << (prof.num_class > 1 ? prof.num_class : 1);
  os << ",\"num_features\":" << prof.num_features;
  os << ",\"original_num_trees\":" << prof.num_trees;
  os << ",\"original_num_nodes\":" << prof.total_nodes;
  os << ",\"original_num_leaves\":" << prof.total_leaves;
  os << ",\"original_size_bytes\":" << original_size_bytes;
  os << ",\"compressed_size_bytes\":" << compressed_size_bytes;
  os << ",\"compress_time_s\":" << compress_time_s;
  os << ",\"cpu_speedup_vs_native\":" << cpu_speedup_vs_native;
  os << ",\"reason\":\"" << EscapeJson(reason) << "\"";
  if (!measured_cpu_ms.empty()) {
    os << ",\"measured_cpu_ms\":{";
    for (size_t i = 0; i < measured_cpu_ms.size(); ++i) {
      if (i > 0) os << ",";
      os << "\"" << EscapeJson(measured_cpu_ms[i].first) << "\":" << measured_cpu_ms[i].second;
    }
    os << "}";
  }
  if (!measured_gpu_ms.empty()) {
    os << ",\"measured_gpu_ms\":{";
    for (size_t i = 0; i < measured_gpu_ms.size(); ++i) {
      if (i > 0) os << ",";
      os << "\"" << EscapeJson(measured_gpu_ms[i].first) << "\":" << measured_gpu_ms[i].second;
    }
    os << "}";
  }
  os << ",\"profile\":{";
  os << "\"num_trees\":" << prof.num_trees;
  os << ",\"total_nodes\":" << prof.total_nodes;
  os << ",\"total_leaves\":" << prof.total_leaves;
  os << ",\"min_leaves\":" << prof.min_leaves;
  os << ",\"max_leaves\":" << prof.max_leaves;
  os << ",\"max_depth\":" << prof.max_depth;
  os << ",\"num_features\":" << prof.num_features;
  os << ",\"has_cat\":" << (prof.has_cat ? "true" : "false");
  os << ",\"has_oblique\":" << (prof.has_oblique ? "true" : "false");
  os << ",\"is_linear\":" << (prof.is_linear ? "true" : "false");
  os << ",\"average_output\":" << (prof.average_output ? "true" : "false");
  os << ",\"is_binary\":" << (prof.is_binary ? "true" : "false");
  os << ",\"num_trees_le_32\":" << prof.num_trees_le_32;
  os << ",\"num_trees_33_64\":" << prof.num_trees_33_64;
  os << ",\"num_trees_gt_64\":" << prof.num_trees_gt_64;
  os << ",\"threshold_dedup_ratio\":" << prof.ThresholdDedupRatio();
  os << "}}";
  return os.str();
}

}  // namespace

std::unique_ptr<AutoCompressorModel> CompressAuto(const Booster& ref_booster,
                                                  const AutoConfig& cfg,
                                                  double* out_compress_time_s) {
  const auto t0 = std::chrono::steady_clock::now();
  auto model = std::unique_ptr<AutoCompressorModel>(new AutoCompressorModel());
  model->source_booster_ = ref_booster.Clone(0, -1);

  if (const auto* comp = dynamic_cast<const CompositeBoosting*>(model->source_booster_->GetBoosting())) {
    if (cfg.device_policy == AutoDevicePolicy::kCuda) {
      Log::Fatal("AutoCompressor: device_policy='cuda' is not supported for CompositeBoosting; use 'auto' or 'cpu'.");
    }
    model->mode_ = (cfg.mode == AutoMode::kDynamic) ? AutoMode::kOptimal : cfg.mode;
    model->goal_ = cfg.goal;
    model->device_policy_ = AutoDevicePolicy::kCpu;
    model->sign_only_ = false;
    model->hybrid_leaf_cutoff_ = std::max(2, cfg.hybrid_leaf_cutoff);
    model->cpu_kind_ = CpuBackendKind::kComposite;
    model->gpu_kind_ = GpuBackendKind::kNone;
    model->num_features_ = comp->MaxFeatureIdx() + 1;
    model->num_trees_ = comp->NumberOfTotalModel();
    model->num_class_ = comp->NumberOfClasses();
    model->num_output_per_row_ = std::max<int32_t>(1, comp->NumberOfClasses());
    model->is_single_output_axis_aligned_ = false;
    model->is_lossless_encodable_ = false;
    model->original_size_bytes_ = static_cast<int64_t>(
        model->source_booster_->SaveModelToBinary(0, -1, 0, false, false, false, 6).size());
    int64_t total_nodes = 0;
    int64_t total_leaves = 0;
    if (comp->primary_gbdt() != nullptr) {
      const StructureProfile p_prof = InspectProfile(*comp->primary_gbdt());
      total_nodes += p_prof.total_nodes;
      total_leaves += p_prof.total_leaves;
    }
    if (comp->secondary_gbdt() != nullptr) {
      const StructureProfile s_prof = InspectProfile(*comp->secondary_gbdt());
      total_nodes += s_prof.total_nodes;
      total_leaves += s_prof.total_leaves;
    }
    for (const auto& lt : comp->hybrid_log1p_terms()) {
      if (lt.booster != nullptr) {
        const StructureProfile l_prof = InspectProfile(*lt.booster);
        total_nodes += l_prof.total_nodes;
        total_leaves += l_prof.total_leaves;
      }
    }
    for (const auto& st : comp->hybrid_signed_terms()) {
      for (const GBDT* head : {st.size.get(), st.direction.get()}) {
        const StructureProfile h_prof = InspectProfile(*head);
        total_nodes += h_prof.total_nodes;
        total_leaves += h_prof.total_leaves;
      }
    }
    model->BuildCpuBackendLocked();
    model->compress_time_s_ =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (out_compress_time_s != nullptr) {
      *out_compress_time_s = model->compress_time_s_;
    }
    const char* ckind_name = "additive_residual";
    if (comp->kind() == CompositeKind::kL2ResidualStack) {
      ckind_name = "l2_residual_stack";
    } else if (comp->kind() == CompositeKind::kHybridAdditive) {
      ckind_name = "hybrid_additive";
    }
    std::ostringstream plan;
    plan << "{\"mode\":\"" << ModeName(model->mode_) << "\",\"goal\":\"" << GoalName(model->goal_)
         << "\",\"device_policy\":\"cpu\",\"cpu_method\":\"composite\",\"gpu_method\":\"none\""
         << ",\"crossover_rows\":null"
         << ",\"composite_kind\":\"" << ckind_name
         << "\",\"num_features\":" << model->num_features_
         << ",\"num_trees\":" << model->num_trees_
         << ",\"num_class\":" << model->num_class_
         << ",\"num_output_per_row\":" << model->num_output_per_row_
         << ",\"original_num_trees\":" << model->num_trees_
         << ",\"original_num_nodes\":" << total_nodes
         << ",\"original_num_leaves\":" << total_leaves
         << ",\"original_size_bytes\":" << model->original_size_bytes_
         << ",\"compressed_size_bytes\":" << model->compressed_size_bytes_
         << ",\"compress_time_s\":" << model->compress_time_s_
         << ",\"reason\":\"Native C++ CompositeBoosting with per-submodel AutoCompressor compression.\"}";
    model->plan_json_ = plan.str();
    return model;
  }

  const GBDT* gbdt = dynamic_cast<const GBDT*>(model->source_booster_->GetBoosting());
  CHECK_NOTNULL(gbdt);
  StructureProfile prof = InspectProfile(*gbdt);
  const bool has_embedded_pools =
      (gbdt->GetCatCTRPool() != nullptr || gbdt->GetFeaturePool() != nullptr || gbdt->GetObliquePool() != nullptr);
  int64_t num_const_shallow_trees = 0;
  int64_t num_linear_trees = 0;
  if (prof.is_linear && !prof.has_cat && !prof.has_oblique && !has_embedded_pools &&
      prof.num_tree_per_iteration == 1 && prof.leaf_value_dim == 1) {
    const auto& models = GBDTAccess::Models(*gbdt);
    for (int64_t t = 0; t < prof.num_trees; ++t) {
      if (TreeAccess::IsLinear(*models[static_cast<size_t>(t)])) {
        ++num_linear_trees;
      } else if (prof.per_tree_leaves[static_cast<size_t>(t)] <= std::max(2, cfg.hybrid_leaf_cutoff)) {
        ++num_const_shallow_trees;
      }
    }
  }
  const bool is_mixed_linear_hybrid = (num_const_shallow_trees >= 8 && num_linear_trees >= 1);

  model->goal_ = cfg.goal;
  model->device_policy_ = cfg.device_policy;
  model->sign_only_ = cfg.sign_only;
  model->hybrid_leaf_cutoff_ = std::max(2, cfg.hybrid_leaf_cutoff);
  model->num_features_ = static_cast<int32_t>(prof.num_features);
  model->num_trees_ = static_cast<int32_t>(prof.num_trees);
  model->num_class_ = static_cast<int32_t>(prof.num_class);
  model->num_output_per_row_ = static_cast<int32_t>(prof.num_class > 1 ? prof.num_class : 1);
  model->is_single_output_axis_aligned_ = prof.IsSingleOutputAxisAligned();
  model->is_lossless_encodable_ = prof.IsLosslessEncodable();
  model->original_size_bytes_ = static_cast<int64_t>(
      model->source_booster_->SaveModelToBinary(0, -1, 0, false, false, false, 6).size());

  const int eff_threads = ResolveEffectiveCpuPredictThreads(cfg.target_threads);
  const bool run_dynamic = (cfg.mode == AutoMode::kDynamic) &&
                           (cfg.goal == AutoGoal::kSpeed) &&
                           (cfg.cal_data != nullptr && cfg.cal_rows > 0 && cfg.cal_cols > 0);
  const AutoMode effective_mode =
      (cfg.mode == AutoMode::kDynamic && !run_dynamic) ? AutoMode::kOptimal : cfg.mode;
  model->mode_ = effective_mode;

  std::string reason;
  std::vector<std::pair<std::string, double>> measured_cpu_ms;
  std::vector<std::pair<std::string, double>> measured_gpu_ms;
  double cpu_speedup_vs_native = 1.0;

  if (effective_mode == AutoMode::kHybrid) {
    model->cpu_kind_ = (prof.IsSingleOutputAxisAligned() || is_mixed_linear_hybrid)
                           ? CpuBackendKind::kHybrid
                           : CpuBackendKind::kNativeCpu;
    model->hybrid_shallow_variant_ = 1;
    model->gpu_kind_ = SelectGpuKind(prof, cfg.device_policy, cfg.gpu_backend, cfg.goal);
    model->BuildCpuBackendLocked();
    if (model->gpu_kind_ != GpuBackendKind::kNone &&
        (cfg.eager_gpu || cfg.device_policy == AutoDevicePolicy::kCuda)) {
      model->EnsureGpuBackend();
    }
    reason = "Explicit hybrid CPU partitioning (QuickScorer shallow + FlatForestF32 deep).";
  } else if (!run_dynamic) {
    // ===== Zero-cost static analytical selection (optimal) =====
    if (cfg.goal == AutoGoal::kSize) {
      if (prof.IsLosslessEncodable()) {
        model->cpu_kind_ = CpuBackendKind::kLosslessEncoding;
        reason = "goal='size': Painsky & Rosset lossless entropy coding.";
      } else {
        model->cpu_kind_ = CpuBackendKind::kNativeCpu;
        reason = "goal='size': categorical/oblique/linear model kept in native FALB.";
      }
    } else if (cfg.goal == AutoGoal::kInterpretability) {
      if (prof.IsSingleOutputAxisAligned() && prof.num_trees <= 30 && prof.max_depth <= 6) {
        model->cpu_kind_ = CpuBackendKind::kBornAgain;
        reason = "goal='interpretability': single-tree Born-Again compression.";
      } else if (prof.IsSingleOutputAxisAligned() && cfg.sign_only &&
                 prof.is_binary && prof.num_trees <= 50 && !has_embedded_pools) {  // ADD does not apply pools
        model->cpu_kind_ = CpuBackendKind::kAdd;
        reason = "goal='interpretability': binary sign ADD collapse.";
      } else {
        model->cpu_kind_ = CpuBackendKind::kNativeCpu;
        reason = "goal='interpretability': ensemble too large for single-tree Born-Again.";
      }
    } else {
      // goal == kSpeed
      if (is_mixed_linear_hybrid) {
        model->cpu_kind_ = CpuBackendKind::kHybrid;
        model->hybrid_shallow_variant_ = 1;
        reason = "Mixed piecewise-constant + linear_tree ensemble: Hybrid CPU partitioning (QuickScorer const + native linear).";
      } else if (!prof.IsSingleOutputAxisAligned()) {
        model->cpu_kind_ = CpuBackendKind::kNativeCpu;
        reason = "Unsupported feature type (categorical/oblique/linear/multiclass); native predictor.";
      } else if (cfg.sign_only && prof.is_binary && prof.num_trees <= 20 && prof.max_depth <= 4) {
        model->cpu_kind_ = CpuBackendKind::kBornAgain;
        reason = "sign_only compact binary forest: single-tree Born-Again.";
      } else if (prof.num_trees_gt_64 > 0) {
        if (prof.IsHeterogeneousForHybrid()) {
          model->cpu_kind_ = CpuBackendKind::kHybrid;
          model->hybrid_shallow_variant_ = 1;
          reason = "Heterogeneous forest (shallow <=64L + deep >64L): Hybrid CPU partitioning.";
        } else {
          model->cpu_kind_ = CpuBackendKind::kNativeCpu;
          reason = "Homogeneous deep forest (>64 leaves): native branchless FlatForestF32.";
        }
      } else if (cfg.allow_aot == 1 && prof.total_nodes <= 3000 &&
                 prof.num_trees <= 150 && HasGccCompiler()) {
        model->cpu_kind_ = CpuBackendKind::kCompilerC;
        reason = "Compact forest with allow_aot=true: Treelite C codegen.";
      } else if (prof.active_features >= 160 && prof.ThresholdDedupRatio() < 12.0) {
        model->cpu_kind_ = CpuBackendKind::kNativeCpu;
        reason = "Very wide forest (>=160 active features) with low threshold deduplication: native branchless FlatForestF32.";
      } else if (prof.active_features >= 64 && prof.ThresholdDedupRatio() < 12.0) {
        model->cpu_kind_ = CpuBackendKind::kVQuickScorer;
        reason = "Wide forest with low threshold deduplication: AVX2 v-QuickScorer.";
      } else {
        // RapidScorer is never picked without measuring: v-QuickScorer was faster on every model shape tried,
        // however many thresholds the trees share (#1149).
        model->cpu_kind_ = CpuBackendKind::kVQuickScorer;
        reason = "Shallow/medium forest: AVX2 v-QuickScorer.";
      }
    }

    const CpuBackendKind planned_kind = model->cpu_kind_;
    model->BuildCpuBackendLocked();
    if (planned_kind == CpuBackendKind::kBornAgain && model->cpu_kind_ != planned_kind) {
      reason = "Born-Again gives no exact single tree for this model; another method is used.";
    }
    model->gpu_kind_ = SelectGpuKind(prof, cfg.device_policy, cfg.gpu_backend, cfg.goal);
    if (model->gpu_kind_ != GpuBackendKind::kNone &&
        (cfg.eager_gpu || cfg.device_policy == AutoDevicePolicy::kCuda)) {
      model->EnsureGpuBackend();
    }

    model->cost_model_.splits_per_row = prof.EstimatedSplitsPerRow();
    model->cost_model_.num_features = static_cast<int32_t>(prof.num_features);
    model->cost_model_.cal_threads = eff_threads;
    model->cost_model_.cpu_speedup_factor = EstimatedCpuSpeedup(model->cpu_kind_);
    model->cost_model_.gpu_call_s = (model->gpu_kind_ == GpuBackendKind::kCompilerFil)
                                        ? kDefaultGpuCallFilS
                                        : kDefaultGpuCallNativeS;
    model->cost_model_.margin = kDefaultGpuMargin;
    model->cost_model_.calibrated = false;
  } else {
    // ===== Empirical C++ micro-tuning (dynamic) =====
    // If calibration matrix is tiny (e.g. breast_cancer 569 rows) and we're targeting
    // multi-threaded serving, tile rows to 4096 so steady-state CPU throughput is measured
    // cleanly rather than OpenMP barrier noise.
    const int64_t min_mt_cal_rows = (eff_threads > 1) ? 4096 : 1024;
    const int64_t n_cal_cpu = std::min<int64_t>(std::max<int64_t>(cfg.cal_rows, min_mt_cal_rows), 4096);
    const int64_t n_cal_gpu = std::min<int64_t>(cfg.cal_rows, 16384);
    const int64_t n_small = std::min<int64_t>(cfg.cal_rows, 64);

    std::vector<float> tiled_cpu;
    const float* x_cpu_ptr = cfg.cal_data;
    if (cfg.cal_rows < n_cal_cpu) {
      tiled_cpu.resize(static_cast<size_t>(n_cal_cpu) * static_cast<size_t>(cfg.cal_cols));
      for (int64_t r = 0; r < n_cal_cpu; ++r) {
        const int64_t src_r = r % cfg.cal_rows;
        std::memcpy(tiled_cpu.data() + static_cast<size_t>(r) * static_cast<size_t>(cfg.cal_cols),
                    cfg.cal_data + static_cast<size_t>(src_r) * static_cast<size_t>(cfg.cal_cols),
                    static_cast<size_t>(cfg.cal_cols) * sizeof(float));
      }
      x_cpu_ptr = tiled_cpu.data();
    }

    const GpuBackendKind pref_gpu =
        SelectGpuKind(prof, cfg.device_policy, cfg.gpu_backend, cfg.goal);
    const bool need_small_batch_cal = (pref_gpu != GpuBackendKind::kNone);

    const int64_t n_out_cpu = n_cal_cpu * static_cast<int64_t>(model->num_output_per_row_);
    const int64_t n_cal_1 = 1;
    const int64_t n_cal_8 = std::min<int64_t>(cfg.cal_rows, 8);
    const int64_t n_cal_16 = std::min<int64_t>(cfg.cal_rows, 16);
    std::vector<double> ref_preds(static_cast<size_t>(n_out_cpu));
    std::vector<double> tiny_out;
    if (need_small_batch_cal) {
      tiny_out.resize(static_cast<size_t>(std::max<int64_t>(n_small, n_cal_16)) *
                      static_cast<size_t>(model->num_output_per_row_));
    }
    const double native_t = RobustMinSeconds(
        [&]() {
          PredictBoosterNativeCpu(*model->source_booster_, x_cpu_ptr, C_API_DTYPE_FLOAT32,
                                  n_cal_cpu, cfg.cal_cols, false, eff_threads, nullptr,
                                  ref_preds.data());
        },
        5, 25, 0.02);
    SmallBatchCpuTiming native_small;
    if (need_small_batch_cal) {
      native_small.t_n1 = RobustMinSeconds(
          [&]() {
            PredictBoosterNativeCpu(*model->source_booster_, cfg.cal_data, C_API_DTYPE_FLOAT32,
                                    n_cal_1, cfg.cal_cols, false, eff_threads, nullptr,
                                    tiny_out.data());
          },
          5, 25, 0.005);
      native_small.t_n8 = (n_cal_8 >= 8)
                              ? RobustMinSeconds(
                                    [&]() {
                                      PredictBoosterNativeCpu(
                                          *model->source_booster_, cfg.cal_data,
                                          C_API_DTYPE_FLOAT32, n_cal_8, cfg.cal_cols, false,
                                          eff_threads, nullptr, tiny_out.data());
                                    },
                                    5, 25, 0.005)
                              : native_small.t_n1;
      native_small.t_n16 = (n_cal_16 >= 16)
                               ? RobustMinSeconds(
                                     [&]() {
                                       PredictBoosterNativeCpu(
                                           *model->source_booster_, cfg.cal_data,
                                           C_API_DTYPE_FLOAT32, n_cal_16, cfg.cal_cols, false,
                                           eff_threads, nullptr, tiny_out.data());
                                     },
                                     5, 25, 0.005)
                               : native_small.t_n8;
    }
    measured_cpu_ms.emplace_back("native-cpu", native_t * 1000.0);

    struct VerifiedCpuCand {
      CpuBackendKind kind;
      int shallow_variant;
      std::string label;
      double t_large;
      SmallBatchCpuTiming small;
    };
    std::vector<VerifiedCpuCand> verified_cpu;
    verified_cpu.push_back(
        {CpuBackendKind::kNativeCpu, 1, "native-cpu", native_t, native_small});

    CpuBackendKind best_cpu = CpuBackendKind::kNativeCpu;
    int best_shallow_variant = 1;
    double best_cpu_t = native_t;

    // Build smart shortlist
    struct Cand {
      CpuBackendKind kind;
      int shallow_variant;
      std::string label;
    };
    std::vector<Cand> cands;
    if (prof.IsSingleOutputAxisAligned()) {
      if (cfg.sign_only && prof.is_binary && prof.num_trees <= 20 && prof.max_depth <= 4) {
        cands.push_back({CpuBackendKind::kBornAgain, 1, "born-again"});
        if (!has_embedded_pools) {
          cands.push_back({CpuBackendKind::kAdd, 1, "add"});
        }
      }
      if (prof.num_trees_gt_64 == 0) {
        cands.push_back({CpuBackendKind::kVQuickScorer, 1, "v-quickscorer"});
        cands.push_back({CpuBackendKind::kRapidScorer, 2, "rapidscorer"});
      } else if (prof.IsHeterogeneousForHybrid()) {
        cands.push_back({CpuBackendKind::kHybrid, 1, "hybrid:v-quickscorer"});
        if (prof.ThresholdDedupRatio() >= 1.8) {
          cands.push_back({CpuBackendKind::kHybrid, 2, "hybrid:rapidscorer"});
        }
        if (prof.max_leaves <= 128) {
          cands.push_back({CpuBackendKind::kVQuickScorer, 1, "v-quickscorer"});
        }
      }
      const bool use_aot =
          (cfg.allow_aot == 1) ||
          (cfg.allow_aot < 0 && prof.total_nodes <= 2500 && prof.num_trees <= 150 && HasGccCompiler());
      if (use_aot && HasGccCompiler()) {
        cands.push_back({CpuBackendKind::kCompilerC, 1, "compiler-c"});
      }
    } else if (is_mixed_linear_hybrid) {
      cands.push_back({CpuBackendKind::kHybrid, 1, "hybrid:v-quickscorer"});
    }

    std::vector<double> cand_preds(static_cast<size_t>(n_out_cpu));
    // Hold best candidate's already-built state so we don't rebuild if it wins.
    for (const auto& c : cands) {
      const double elapsed_so_far =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (elapsed_so_far > cfg.time_budget_s) {
        break;
      }
      try {
        model->cpu_kind_ = c.kind;
        model->hybrid_shallow_variant_ = c.shallow_variant;
        model->BuildCpuBackendLocked();
        if (model->cpu_kind_ != c.kind) {
          continue;  // Fell back internally (e.g. compiler unavailable)
        }
        const double ct = RobustMinSeconds(
            [&]() {
              model->PredictCpuFloat32(x_cpu_ptr, n_cal_cpu, cfg.cal_cols, false, eff_threads,
                                       nullptr, cand_preds.data());
            },
            5, 25, 0.02);
        if (!PredictionsMatch(cand_preds, ref_preds, cfg.sign_only, cfg.parity_atol)) {
          measured_cpu_ms.emplace_back(c.label + "(rejected-parity)", ct * 1000.0);
          continue;
        }
        SmallBatchCpuTiming ct_small;
        if (need_small_batch_cal) {
          ct_small.t_n1 = RobustMinSeconds(
              [&]() {
                model->PredictCpuFloat32(cfg.cal_data, n_cal_1, cfg.cal_cols, false, eff_threads,
                                         nullptr, tiny_out.data());
              },
              5, 25, 0.005);
          ct_small.t_n8 = (n_cal_8 >= 8)
                              ? RobustMinSeconds(
                                    [&]() {
                                      model->PredictCpuFloat32(
                                          cfg.cal_data, n_cal_8, cfg.cal_cols, false,
                                          eff_threads, nullptr, tiny_out.data());
                                    },
                                    5, 25, 0.005)
                              : ct_small.t_n1;
          ct_small.t_n16 = (n_cal_16 >= 16)
                               ? RobustMinSeconds(
                                     [&]() {
                                       model->PredictCpuFloat32(
                                           cfg.cal_data, n_cal_16, cfg.cal_cols, false,
                                           eff_threads, nullptr, tiny_out.data());
                                     },
                                     5, 25, 0.005)
                               : ct_small.t_n8;
        }
        measured_cpu_ms.emplace_back(c.label, ct * 1000.0);
        verified_cpu.push_back({c.kind, c.shallow_variant, c.label, ct, ct_small});
        if (ct < best_cpu_t) {
          best_cpu_t = ct;
          best_cpu = c.kind;
          best_shallow_variant = c.shallow_variant;
        }
      } catch (...) {
        continue;
      }
    }

    // Materialize winning CPU backend (skip rebuild if last tried was the winner).
    if (model->cpu_kind_ != best_cpu || model->hybrid_shallow_variant_ != best_shallow_variant) {
      model->cpu_kind_ = best_cpu;
      model->hybrid_shallow_variant_ = best_shallow_variant;
      model->BuildCpuBackendLocked();
    }
    cpu_speedup_vs_native = native_t / std::max(best_cpu_t, 1e-9);

    // Measure small-batch CPU latency on winning backend.
    std::vector<double> small_out(
        static_cast<size_t>(n_small) * static_cast<size_t>(model->num_output_per_row_));
    const double cpu_t_small = RobustMinSeconds(
        [&]() {
          model->PredictCpuFloat32(cfg.cal_data, n_small, cfg.cal_cols, false, eff_threads,
                                   nullptr, small_out.data());
        },
        5, 25, 0.01);

    // Probe & calibrate GPU backend in C++.
    GpuBackendKind best_gpu = GpuBackendKind::kNone;
    double best_gpu_large_t = std::numeric_limits<double>::infinity();
    double best_gpu_small_t = kDefaultGpuCallFilS;
    std::unique_ptr<FilGpuModel> winning_fil;
    bool calibrated_gpu = false;

    if (pref_gpu != GpuBackendKind::kNone) {
      std::vector<GpuBackendKind> gcands;
      if (cfg.gpu_backend == AutoGpuBackend::kAuto && prof.IsSingleOutputAxisAligned()) {
        gcands.push_back(GpuBackendKind::kCompilerFil);
        gcands.push_back(GpuBackendKind::kNativeCuda);
      } else {
        gcands.push_back(pref_gpu);
      }

      const int64_t n_out_gpu = n_cal_gpu * static_cast<int64_t>(model->num_output_per_row_);
      std::vector<double> ref_gpu(static_cast<size_t>(n_out_gpu));
      if (n_cal_gpu <= n_cal_cpu && cfg.cal_rows >= n_cal_gpu) {
        std::memcpy(ref_gpu.data(), ref_preds.data(),
                    static_cast<size_t>(n_out_gpu) * sizeof(double));
      } else {
        PredictBoosterNativeCpu(*model->source_booster_, cfg.cal_data, C_API_DTYPE_FLOAT32,
                                n_cal_gpu, cfg.cal_cols, false, eff_threads, nullptr,
                                ref_gpu.data());
      }
      std::vector<double> gpreds(static_cast<size_t>(n_out_gpu));

      for (GpuBackendKind gk : gcands) {
        try {
          std::unique_ptr<FilGpuModel> tmp_fil;
          if (gk == GpuBackendKind::kCompilerFil) {
            tmp_fil = CompileFilGpu(*gbdt, nullptr);
            if (tmp_fil == nullptr) continue;
          }
          auto run_gpu = [&](int64_t nr, double* dst) {
            if (gk == GpuBackendKind::kCompilerFil) {
              tmp_fil->PredictFloat32(cfg.cal_data, nr, cfg.cal_cols, false, dst);
            } else {
              PredictBoosterNativeCuda(*model->source_booster_, cfg.cal_data, C_API_DTYPE_FLOAT32,
                                       nr, cfg.cal_cols, false, false, nullptr, dst);
            }
          };
          const double gt_large = RobustMinSeconds([&]() { run_gpu(n_cal_gpu, gpreds.data()); },
                                                   5, 20, 0.02);
          if (!PredictionsMatch(gpreds, ref_gpu, cfg.sign_only, cfg.parity_atol)) {
            measured_gpu_ms.emplace_back(std::string(GpuBackendName(gk)) + "(rejected-parity)",
                                         gt_large * 1000.0);
            continue;
          }
          const double gt_small = RobustMinSeconds([&]() { run_gpu(n_small, small_out.data()); },
                                                   5, 20, 0.01);
          measured_gpu_ms.emplace_back(GpuBackendName(gk), gt_large * 1000.0);
          if (gt_large < best_gpu_large_t) {
            best_gpu_large_t = gt_large;
            best_gpu_small_t = gt_small;
            best_gpu = gk;
            winning_fil = std::move(tmp_fil);
          }
        } catch (...) {
          continue;
        }
      }
    }

    model->gpu_kind_ = best_gpu;
    model->fil_gpu_ = std::move(winning_fil);
    model->gpu_init_attempted_ = true;

    DeviceCostModel& cm = model->cost_model_;
    cm.splits_per_row = prof.EstimatedSplitsPerRow();
    cm.num_features = static_cast<int32_t>(prof.num_features);
    cm.cal_threads = eff_threads;
    cm.cpu_speedup_factor = cpu_speedup_vs_native;
    cm.margin = kDefaultGpuMargin;
    cm.calibrated = true;
    cm.cpu_cal_n_small = static_cast<int32_t>(n_small);
    cm.cpu_cal_t_small = cpu_t_small;
    cm.cpu_cal_n_large = static_cast<int32_t>(n_cal_cpu);
    cm.cpu_cal_t_large = best_cpu_t;

    if (best_gpu != GpuBackendKind::kNone) {
      calibrated_gpu = true;
      const double bpr = static_cast<double>(std::max<int32_t>(1, cfg.cal_cols) * 4 + 8);
      const double small_copy = (static_cast<double>(n_small) * bpr) / cm.gpu_copy_bytes_per_s;
      cm.gpu_call_s = std::max(50e-6, best_gpu_small_t - small_copy);
      const double analytical_slope = cm.splits_per_row / cm.gpu_splits_per_s;
      if (n_cal_gpu > n_small) {
        const double dn = static_cast<double>(n_cal_gpu - n_small);
        const double dt = std::max(0.0, best_gpu_large_t - best_gpu_small_t);
        const double dcopy = (dn * bpr) / cm.gpu_copy_bytes_per_s;
        const double measured_slope = std::max(0.0, (dt - dcopy) / dn);
        cm.gpu_s_per_row_compute = std::max(measured_slope, 0.25 * analytical_slope);
      } else {
        cm.gpu_s_per_row_compute = analytical_slope;
      }

      // Issue #1029: When GPU handles medium/large batches (small crossover_rows <= 64),
      // the CPU backend is only invoked for N < crossover_rows. Re-select the fastest
      // parity-verified CPU backend using only measured batch sizes strictly below
      // init_crossover (collected during candidate verification with no extra rebuilds),
      // and update cpu_cal_t_small / cpu_cal_t_large in the cost model if the winner changes.
      const int64_t init_crossover = cm.ComputeCrossoverRows(4, eff_threads);
      if (init_crossover > 0 && init_crossover <= 64 && verified_cpu.size() > 1) {
        auto pick_small_winner = [&](int64_t xover) -> size_t {
          size_t best_idx = 0;
          double best_score = std::numeric_limits<double>::infinity();
          for (size_t idx = 0; idx < verified_cpu.size(); ++idx) {
            const double score =
                ScoreSmallBatchCpuCandidate(verified_cpu[idx].small, xover, cfg.cal_rows);
            if (score < best_score) {
              best_score = score;
              best_idx = idx;
            }
          }
          return best_idx;
        };

        auto apply_small_winner = [&](size_t winner_idx) -> bool {
          const auto& winner = verified_cpu[winner_idx];
          if (winner.kind == best_cpu && winner.shallow_variant == best_shallow_variant) {
            return false;
          }
          model->cpu_kind_ = winner.kind;
          model->hybrid_shallow_variant_ = winner.shallow_variant;
          model->BuildCpuBackendLocked();
          const double updated_cpu_t_small = RobustMinSeconds(
              [&]() {
                model->PredictCpuFloat32(cfg.cal_data, n_small, cfg.cal_cols, false, eff_threads,
                                         nullptr, small_out.data());
              },
              5, 25, 0.01);
          best_cpu = winner.kind;
          best_shallow_variant = winner.shallow_variant;
          best_cpu_t = winner.t_large;
          cpu_speedup_vs_native = native_t / std::max(best_cpu_t, 1e-9);
          cm.cpu_speedup_factor = cpu_speedup_vs_native;
          cm.cpu_cal_t_small = updated_cpu_t_small;
          cm.cpu_cal_t_large = best_cpu_t;
          return true;
        };

        if (apply_small_winner(pick_small_winner(init_crossover))) {
          // If updating the CPU cost model shifted crossover_rows into a different
          // small-batch scoring bucket, re-validate once against the updated crossover.
          const int64_t updated_crossover = cm.ComputeCrossoverRows(4, eff_threads);
          if (updated_crossover > 0 && updated_crossover <= 64) {
            apply_small_winner(pick_small_winner(updated_crossover));
          }
        }
      }
    }
    (void)calibrated_gpu;
    reason = "Empirically selected fastest parity-verified CPU/GPU backends in C++.";
  }

  const auto t1 = std::chrono::steady_clock::now();
  model->compress_time_s_ = std::chrono::duration<double>(t1 - t0).count();
  if (out_compress_time_s != nullptr) {
    *out_compress_time_s = model->compress_time_s_;
  }

  const int64_t crossover =
      (model->gpu_kind_ != GpuBackendKind::kNone)
          ? model->cost_model_.ComputeCrossoverRows(4, eff_threads)
          : -1;

  model->plan_json_ = BuildPlanJson(
      *model, prof, effective_mode, cfg.goal, cfg.device_policy, model->cpu_kind_,
      model->gpu_kind_, cfg.sign_only, model->hybrid_leaf_cutoff_,
      model->hybrid_shallow_variant_, crossover, model->original_size_bytes_,
      model->compressed_size_bytes_, model->compress_time_s_, cpu_speedup_vs_native,
      reason, measured_cpu_ms, measured_gpu_ms);
  return model;
}

double ScoreSmallBatchCpuCandidate(const SmallBatchCpuTiming& timing,
                                   int64_t crossover_rows,
                                   int64_t cal_rows) {
  const double t1 = std::max(1e-12, timing.t_n1);
  // Only incorporate batch sizes strictly below crossover_rows so GPU-served sizes
  // (e.g. N=8 activating AVX2 when crossover <= 8) never skew CPU selection.
  if (crossover_rows <= 8 || cal_rows < 8) {
    return t1;
  }
  const double t_mid = (crossover_rows <= 16 || cal_rows < 16)
                           ? std::max(1e-12, timing.t_n8)
                           : std::max(1e-12, timing.t_n16);
  return std::sqrt(t1 * t_mid);
}

}  // namespace Compressor
}  // namespace Falcata
