/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * CUDA objective gradient fast-path keys must train the exact same model with or without each key:
 *   - gradient_fp64_lean (binary logloss, weighted/unweighted, scalar/chunked, extreme sigmoid/score/weight regimes)
 *   - softmax_registers (multiclass class scores in registers vs global scratch)
 *   - softmax_fp64_lean (multiclass cancellation-free reduced-FP64 softmax with Dekker FastTwoSum certification)
 *   - find_nonquant_thread (non-quantized fp64 thread-per-task level split finder vs block kernel)
 * Also covers wide-weight binary / one-vs-all init-score determinism across repeated runs.
 *
 * Moved from tests/python_package_test/test_cuda_gradient_keys.py.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "train_harness.hpp"

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

namespace {

#ifdef USE_CUDA

bool HasCudaDevice() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    cudaGetLastError();
    return false;
  }
  return true;
}

class GradientKeysOnCard : public testing::Test {
 protected:
  void SetUp() override {
    if (!HasCudaDevice()) {
      GTEST_SKIP() << "no CUDA device is visible";
    }
  }
};

/*! \brief Dataset wrapper supporting optional label, weight, and column-major FP64 init_score. */
class FullDataset {
 public:
  FullDataset(const std::vector<float>& x, int32_t rows, int32_t cols, const std::vector<float>& y,
              const std::string& params, const std::vector<float>& weight = {},
              const std::vector<double>& init_score_col_major = {}) {
    if (FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT32, rows, cols, 1, params.c_str(), nullptr, &handle_) !=
        0) {
      throw std::runtime_error(std::string("FLC_DatasetCreateFromMat failed: ") + FLC_GetLastError());
    }
    SetFieldOrThrow("label", y.data(), rows, C_API_DTYPE_FLOAT32);
    if (!weight.empty()) {
      SetFieldOrThrow("weight", weight.data(), rows, C_API_DTYPE_FLOAT32);
    }
    if (!init_score_col_major.empty()) {
      SetFieldOrThrow("init_score", init_score_col_major.data(), static_cast<int32_t>(init_score_col_major.size()),
                      C_API_DTYPE_FLOAT64);
    }
  }
  ~FullDataset() {
    if (handle_ != nullptr) {
      EXPECT_EQ(FLC_DatasetFree(handle_), 0) << FLC_GetLastError();
    }
  }
  FullDataset(const FullDataset&) = delete;
  FullDataset& operator=(const FullDataset&) = delete;

  DatasetHandle handle() const { return handle_; }

 private:
  void SetFieldOrThrow(const char* name, const void* ptr, int32_t len, int dtype) {
    if (FLC_DatasetSetField(handle_, name, ptr, len, dtype) != 0) {
      const std::string error = FLC_GetLastError();
      FLC_DatasetFree(handle_);
      handle_ = nullptr;
      throw std::runtime_error(std::string("FLC_DatasetSetField(") + name + ") failed: " + error);
    }
  }

  DatasetHandle handle_ = nullptr;
};

/*! \brief Drops any line mentioning "cuda_plan", matching Python's comparison filter. */
std::string StripPlanLines(const std::string& model) {
  std::istringstream lines(model);
  std::string out;
  for (std::string line; std::getline(lines, line);) {
    if (line.find("cuda_plan") == std::string::npos) {
      out += line;
      out.push_back('\n');
    }
  }
  return out;
}

std::string TrainStripped(const FullDataset& ds, const std::string& params, int rounds) {
  BoosterHandle handle = nullptr;
  if (FLC_BoosterCreate(ds.handle(), params.c_str(), &handle) != 0) {
    throw std::runtime_error(std::string("FLC_BoosterCreate failed: ") + FLC_GetLastError());
  }
  int finished = 0;
  for (int i = 0; i < rounds; ++i) {
    EXPECT_EQ(FLC_BoosterUpdateOneIter(handle, &finished), 0) << FLC_GetLastError();
  }
  int64_t out_len = 0;
  EXPECT_EQ(FLC_BoosterSaveModelToString(handle, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, 0, &out_len, nullptr), 0)
      << FLC_GetLastError();
  std::vector<char> buf(static_cast<size_t>(out_len) + 1, '\0');
  EXPECT_EQ(FLC_BoosterSaveModelToString(handle, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, out_len, &out_len, buf.data()),
            0)
      << FLC_GetLastError();
  EXPECT_EQ(FLC_BoosterFree(handle), 0) << FLC_GetLastError();
  return StripPlanLines(std::string(buf.data()));
}

std::vector<double> QuantileEdges(std::vector<double> values, int k) {
  std::sort(values.begin(), values.end());
  std::vector<double> edges;
  edges.reserve(static_cast<size_t>(k - 1));
  const double n = static_cast<double>(values.size() - 1);
  for (int i = 1; i < k; ++i) {
    const double pos = (static_cast<double>(i) / static_cast<double>(k)) * n;
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(lo + 1, values.size() - 1);
    const double frac = pos - static_cast<double>(lo);
    edges.push_back(values[lo] * (1.0 - frac) + values[hi] * frac);
  }
  return edges;
}

float Digitize(double v, const std::vector<double>& edges) {
  return static_cast<float>(std::upper_bound(edges.begin(), edges.end(), v) - edges.begin());
}

std::string FormatDouble(double v) {
  std::ostringstream oss;
  oss.precision(17);
  oss << v;
  return oss.str();
}

struct GradientKeyCase {
  const char* name;
  const char* objective;
  const char* extra;
  int num_class;  // 0 for binary
  bool quantized;
  bool weighted;
};

TEST_F(GradientKeysOnCard, GradientKeysAreBitIdentical) {
  constexpr int32_t kRows = 30011;
  constexpr int32_t kCols = 12;
  const char* kKeys[] = {"gradient_fp64_lean", "softmax_registers", "softmax_fp64_lean"};
  const GradientKeyCase kCases[] = {
      {"binary_q", "binary", "", 0, true, false},
      {"binary_nq", "binary", "", 0, false, false},
      {"binary_sig03_q", "binary", "sigmoid=0.3", 0, true, false},
      {"binary_sig40_nq", "binary", "sigmoid=4.0", 0, false, false},
      {"binary_unbalance_q", "binary", "is_unbalance=true", 0, true, false},
      {"binary_weighted_q", "binary", "", 0, true, true},
      {"mc3_q", "multiclass", "num_class=3", 3, true, false},
      {"mc7_nq_w", "multiclass", "num_class=7", 7, false, true},
      {"mc12_q", "multiclass", "num_class=12", 12, true, false},
      {"mc20_q", "multiclass", "num_class=20", 20, true, false},
      {"mc40_q", "multiclass", "num_class=40", 40, true, false},
      {"mc40_nq_w", "multiclass", "num_class=40", 40, false, true},
      {"mc64_q_w", "multiclass", "num_class=64", 64, true, true},
  };

  for (const auto& tc : kCases) {
    SCOPED_TRACE(tc.name);
    std::mt19937 rng(5);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> unif(0.5, 2.0);
    std::vector<float> x(static_cast<size_t>(kRows) * kCols);
    std::vector<double> signal(kRows);
    for (int32_t r = 0; r < kRows; ++r) {
      const size_t base = static_cast<size_t>(r) * kCols;
      for (int32_t c = 0; c < kCols; ++c) {
        x[base + c] = static_cast<float>(normal(rng));
      }
      signal[r] = static_cast<double>(x[base]) + 0.5 * static_cast<double>(x[base + 1]) * x[base + 2] +
                  0.3 * normal(rng);
    }
    std::vector<float> y(kRows);
    if (tc.num_class > 0) {
      const auto edges = QuantileEdges(signal, tc.num_class);
      for (int32_t r = 0; r < kRows; ++r) {
        y[r] = Digitize(signal[r], edges);
      }
    } else {
      for (int32_t r = 0; r < kRows; ++r) {
        y[r] = signal[r] > 0.4 ? 1.0f : 0.0f;
      }
    }
    std::vector<float> weight;
    if (tc.weighted) {
      weight.resize(kRows);
      for (int32_t r = 0; r < kRows; ++r) {
        weight[r] = static_cast<float>(unif(rng));
      }
    }

    const std::string base_plan = tc.quantized ? "auto" : "auto,nonquant_deterministic:on";
    std::string params = std::string("device_type=cuda objective=") + tc.objective +
                         " num_leaves=63 max_depth=7 min_data_in_leaf=5 learning_rate=0.5" +
                         " use_quantized_grad=" + (tc.quantized ? "true" : "false") +
                         " verbosity=-1 seed=7";
    if (tc.extra[0] != '\0') {
      params += std::string(" ") + tc.extra;
    }

    const FullDataset ds(x, kRows, kCols, y, params + " cuda_plan=" + base_plan, weight);
    const std::string ref = TrainStripped(ds, params + " cuda_plan=" + base_plan, 30);
    for (const char* key : kKeys) {
      SCOPED_TRACE(key);
      const std::string got = TrainStripped(ds, params + " cuda_plan=" + base_plan + "," + key + ":off", 30);
      ASSERT_EQ(got, ref) << tc.name << " key=" << key;
    }
  }
}

TEST_F(GradientKeysOnCard, WideWeightBinaryTrainingIsDeterministic) {
  constexpr int32_t kRows = 100000;
  constexpr int32_t kCols = 20;
  struct Case {
    const char* name;
    const char* objective;
    bool unbalance;
    bool quantized;
    const char* extra;
  };
  const Case kCases[] = {
      {"quant_bagged", "binary", true, true, "bagging_fraction=0.6 bagging_freq=1"},
      {"nonquant", "binary", true, false, "cuda_plan=auto,device_tree:off,nonquant_deterministic:on"},
      {"multiclassova", "multiclassova", false, true, "num_class=4"},
  };

  for (const auto& tc : kCases) {
    SCOPED_TRACE(tc.name);
    std::mt19937 rng(1);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> unif(-20.0, 20.0);
    std::vector<float> x(static_cast<size_t>(kRows) * kCols);
    for (float& v : x) {
      v = static_cast<float>(normal(rng));
    }
    std::vector<double> w_coef(8);
    for (double& c : w_coef) {
      c = normal(rng);
    }
    std::vector<double> signal(kRows);
    std::vector<float> weight(kRows);
    for (int32_t r = 0; r < kRows; ++r) {
      double s = 0.0;
      const size_t base = static_cast<size_t>(r) * kCols;
      for (int c = 0; c < 8; ++c) {
        s += static_cast<double>(x[base + c]) * w_coef[c];
      }
      signal[r] = s;
      weight[r] = static_cast<float>(std::exp(unif(rng)));
    }
    std::vector<float> y(kRows);
    if (std::string(tc.objective) == "multiclassova") {
      const auto edges = QuantileEdges(signal, 4);
      for (int32_t r = 0; r < kRows; ++r) {
        y[r] = Digitize(signal[r], edges);
      }
    } else {
      std::vector<double> sorted_sig = signal;
      std::nth_element(sorted_sig.begin(), sorted_sig.begin() + kRows / 2, sorted_sig.end());
      const double med = sorted_sig[kRows / 2];
      for (int32_t r = 0; r < kRows; ++r) {
        y[r] = (signal[r] + normal(rng) > med) ? 1.0f : 0.0f;
      }
    }
    std::string params = std::string("device_type=cuda objective=") + tc.objective +
                         " sigmoid=1.7 num_leaves=63 max_depth=7 min_data_in_leaf=5 learning_rate=0.2" +
                         " verbosity=-1 seed=3 use_quantized_grad=" + (tc.quantized ? "true" : "false") + " " +
                         tc.extra;
    if (tc.unbalance) {
      params += " is_unbalance=true";
    }
    const FullDataset ds(x, kRows, kCols, y, params, weight);
    const std::string first = TrainStripped(ds, params, 20);
    for (int rep = 1; rep < 3; ++rep) {
      ASSERT_EQ(TrainStripped(ds, params, 20), first) << tc.name << " rep=" << rep;
    }
  }
}

TEST_F(GradientKeysOnCard, SoftmaxFp64LeanExtremeConfidenceAndTies) {
  constexpr int32_t kRows = 8009;
  constexpr int32_t kCols = 8;
  const int kClasses[] = {2, 3, 7, 12, 24, 32, 48};
  for (int num_class : kClasses) {
    for (bool weighted : {false, true}) {
      SCOPED_TRACE("num_class=" + std::to_string(num_class) + " weighted=" + (weighted ? "1" : "0"));
      std::mt19937 rng(static_cast<uint32_t>(100 + num_class * 13 + (weighted ? 1 : 0)));
      std::normal_distribution<double> normal(0.0, 1.0);
      std::uniform_real_distribution<double> unif(-6.0, 6.0);
      std::vector<float> x(static_cast<size_t>(kRows) * kCols);
      for (float& v : x) {
        v = static_cast<float>(normal(rng));
      }
      std::vector<float> proj;
      if (num_class > kCols) {
        proj.resize(static_cast<size_t>(kCols) * num_class);
        for (float& v : proj) {
          v = static_cast<float>(normal(rng));
        }
      }
      std::vector<float> y(kRows);
      for (int32_t r = 0; r < kRows; ++r) {
        const size_t base = static_cast<size_t>(r) * kCols;
        int best = 0;
        double best_v = -std::numeric_limits<double>::infinity();
        for (int k = 0; k < num_class; ++k) {
          double logit = 0.0;
          if (num_class <= kCols) {
            logit = x[base + k];
          } else {
            for (int c = 0; c < kCols; ++c) {
              logit += static_cast<double>(x[base + c]) * proj[static_cast<size_t>(c) * num_class + k];
            }
          }
          if (logit > best_v) {
            best_v = logit;
            best = k;
          }
        }
        y[r] = static_cast<float>(best);
      }
      std::vector<float> weight;
      if (weighted) {
        weight.resize(kRows);
        for (int32_t r = 0; r < kRows; ++r) {
          weight[r] = static_cast<float>(std::exp(unif(rng)));
        }
      }
      const std::string params =
          "device_type=cuda objective=multiclass num_class=" + std::to_string(num_class) +
          " num_leaves=31 max_depth=6 min_data_in_leaf=5 learning_rate=1.2"
          " use_quantized_grad=false verbosity=-1 seed=11";
      const std::string base_plan = "auto,nonquant_deterministic:on";
      const FullDataset ds(x, kRows, kCols, y, params + " cuda_plan=" + base_plan, weight);
      const std::string ref = TrainStripped(ds, params + " cuda_plan=" + base_plan + ",softmax_fp64_lean:off", 25);
      const std::string lean = TrainStripped(ds, params + " cuda_plan=" + base_plan + ",softmax_fp64_lean:on", 25);
      ASSERT_EQ(lean, ref);
    }
  }
}

TEST_F(GradientKeysOnCard, SoftmaxFp64LeanInitScoreEdgeCases) {
  constexpr int32_t kRows = 2048;
  constexpr int32_t kCols = 4;
  const int kClasses[] = {2, 8, 9, 16, 17, 32, 48};
  for (int num_class : kClasses) {
    for (bool weighted : {false, true}) {
      SCOPED_TRACE("num_class=" + std::to_string(num_class) + " weighted=" + (weighted ? "1" : "0"));
      std::mt19937 rng(static_cast<uint32_t>(700 + num_class * 17 + (weighted ? 1 : 0)));
      std::normal_distribution<double> normal(0.0, 1.0);
      auto unif = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };

      std::vector<float> x(static_cast<size_t>(kRows) * kCols);
      for (float& v : x) {
        v = static_cast<float>(normal(rng));
      }
      std::vector<float> y(kRows);
      // Column-major FP64 init_score: index k * kRows + r.
      std::vector<double> init(static_cast<size_t>(kRows) * num_class, 0.0);
      auto set_init = [&](int32_t r, int k, double v) { init[static_cast<size_t>(k) * kRows + r] = v; };
      for (int32_t r = 0; r < kRows; ++r) {
        y[r] = static_cast<float>(r % num_class);
        const int kmax = r % num_class;
        const int k2 = (kmax + 1) % num_class;
        const int k3 = (kmax + 2) % num_class;
        const double base_score = unif(-50.0, 50.0);
        const int mode = r % 8;
        if (mode == 0) {
          for (int k = 0; k < num_class; ++k) set_init(r, k, base_score - unif(0.5, 5.0));
          set_init(r, kmax, base_score);
          set_init(r, k2, base_score);
        } else if (mode == 1) {
          for (int k = 0; k < num_class; ++k) set_init(r, k, base_score - unif(0.5, 5.0));
          set_init(r, kmax, base_score);
          set_init(r, k2, base_score);
          set_init(r, k3, base_score);
        } else if (mode == 2) {
          for (int k = 0; k < num_class; ++k) set_init(r, k, base_score - unif(40.0, 60.0));
          set_init(r, kmax, base_score);
        } else if (mode == 3) {
          for (int k = 0; k < num_class; ++k) set_init(r, k, base_score - unif(12.0, 37.0));
          set_init(r, kmax, base_score);
        } else if (mode == 4) {
          for (int k = 0; k < num_class; ++k) set_init(r, k, base_score - unif(87.0, 105.0));
          set_init(r, kmax, base_score);
        } else if (mode == 5) {
          for (int k = 0; k < num_class; ++k) set_init(r, k, base_score - unif(651.0, 750.0));
          set_init(r, kmax, base_score);
        } else if (mode == 6) {
          for (int k = 0; k < num_class; ++k) set_init(r, k, base_score - unif(705.0, 900.0));
          set_init(r, kmax, base_score);
          set_init(r, k2, base_score - unif(0.1, 15.0));
        } else {
          for (int k = 0; k < num_class; ++k) set_init(r, k, base_score - unif(0.0, 12.0));
          set_init(r, kmax, base_score);
        }
      }

      const std::string params =
          "device_type=cuda objective=multiclass num_class=" + std::to_string(num_class) +
          " num_leaves=4 max_depth=2 min_data_in_leaf=1 min_sum_hessian_in_leaf=0.0"
          " learning_rate=1.0 boost_from_average=false use_quantized_grad=false verbosity=-1 seed=19";
      const std::string base_plan = "auto,nonquant_deterministic:on";

      if (!weighted) {
        const FullDataset ds(x, kRows, kCols, y, params + " cuda_plan=" + base_plan, {}, init);
        const std::string ref = TrainStripped(ds, params + " cuda_plan=" + base_plan + ",softmax_fp64_lean:off", 1);
        const std::string lean = TrainStripped(ds, params + " cuda_plan=" + base_plan + ",softmax_fp64_lean:on", 1);
        ASSERT_EQ(lean, ref);
      } else {
        std::vector<float> w_small(kRows);
        for (int32_t r = 0; r < kRows; ++r) {
          w_small[r] = static_cast<float>(unif(0.5, 2.0));
          if (r % 16 == 0) w_small[r] = 0.0f;
          if (r % 16 == 1) w_small[r] = 1e-30f;
        }
        const FullDataset ds1(x, kRows, kCols, y, params + " cuda_plan=" + base_plan, w_small, init);
        ASSERT_EQ(TrainStripped(ds1, params + " cuda_plan=" + base_plan + ",softmax_fp64_lean:on", 1),
                  TrainStripped(ds1, params + " cuda_plan=" + base_plan + ",softmax_fp64_lean:off", 1))
            << "small/zero weights";

        std::vector<float> w_huge(kRows);
        for (int32_t r = 0; r < kRows; ++r) {
          w_huge[r] = static_cast<float>(unif(0.5e30, 1.5e30));
        }
        const FullDataset ds2(x, kRows, kCols, y, params + " cuda_plan=" + base_plan, w_huge, init);
        ASSERT_EQ(TrainStripped(ds2, params + " cuda_plan=" + base_plan + ",softmax_fp64_lean:on", 1),
                  TrainStripped(ds2, params + " cuda_plan=" + base_plan + ",softmax_fp64_lean:off", 1))
            << "huge weights";
      }
    }
  }
}

TEST_F(GradientKeysOnCard, FindNonquantThreadIsBitIdentical) {
  constexpr int32_t kRows = 4096;
  constexpr int32_t kCols = 1024;
  struct Mode {
    const char* name;
    const char* extra;
  };
  const Mode kModes[] = {
      {"dense_rev", ""},
      {"nan_head", "zero_as_missing=false"},
      {"zero_missing", "zero_as_missing=true"},
      {"bynode_ff", "feature_fraction=0.6 feature_fraction_bynode=0.6"},
  };

  for (const auto& m : kModes) {
    SCOPED_TRACE(m.name);
    std::mt19937 rng(42);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    std::vector<float> x(static_cast<size_t>(kRows) * kCols);
    for (float& v : x) {
      v = static_cast<float>(normal(rng));
    }
    const std::string name(m.name);
    if (name == "nan_head") {
      for (float& v : x) {
        if (unif(rng) < 0.15) v = std::numeric_limits<float>::quiet_NaN();
      }
    } else if (name == "zero_missing") {
      for (float& v : x) {
        if (unif(rng) < 0.35) v = 0.0f;
      }
    }
    std::vector<float> y(kRows);
    for (int32_t r = 0; r < kRows; ++r) {
      const size_t base = static_cast<size_t>(r) * kCols;
      const double x0 = std::isnan(x[base]) ? 0.0 : x[base];
      const double x1 = std::isnan(x[base + 1]) ? 0.0 : x[base + 1];
      const double x2 = std::isnan(x[base + 2]) ? 0.0 : x[base + 2];
      y[r] = static_cast<float>(x0 + 0.7 * x1 - 0.5 * x2 + 0.2 * normal(rng));
    }
    std::string params =
        "device_type=cuda objective=regression quant_mode=none num_leaves=63 max_depth=6"
        " min_data_in_leaf=10 learning_rate=0.2 verbosity=-1 seed=7";
    if (m.extra[0] != '\0') {
      params += std::string(" ") + m.extra;
    }
    const std::string base_plan = "auto,nonquant_deterministic:on";
    const FullDataset ds(x, kRows, kCols, y, params + " cuda_plan=" + base_plan);
    const std::string ref = TrainStripped(ds, params + " cuda_plan=" + base_plan + ",find_nonquant_thread:off", 8);
    const std::string opt = TrainStripped(ds, params + " cuda_plan=" + base_plan + ",find_nonquant_thread:on", 8);
    ASSERT_EQ(opt, ref);
  }
}

TEST_F(GradientKeysOnCard, BinaryLoglossLeanEdgeCases) {
  constexpr int32_t kRows = 4096;
  constexpr int32_t kCols = 4;
  const double kSig[] = {1.0, 0.3, 4.0, std::ldexp(1.0, -15), std::ldexp(1.0, 15), std::ldexp(1.0, -17),
                         std::ldexp(1.0, 17), std::strtod("0x1.000002ff8p0", nullptr)};
  const char* kWeightModes[] = {"none", "moderate", "extreme"};
  const double kLogChoices[] = {std::log(2.0), std::log(3.0), std::log(7.0), -std::log(3.0)};
  const float kFtzEdge = std::strtof("0x1.004p-93", nullptr);

  for (double sigmoid : kSig) {
    for (bool is_unbalance : {false, true}) {
      for (const char* weight_mode : kWeightModes) {
        for (bool quantized : {false, true}) {
          SCOPED_TRACE("sigmoid=" + FormatDouble(sigmoid) + " unbal=" + (is_unbalance ? "1" : "0") +
                       " w=" + weight_mode + " q=" + (quantized ? "1" : "0"));
          std::mt19937 rng(static_cast<uint32_t>(900 + (is_unbalance ? 7 : 0) + (quantized ? 29 : 0)));
          std::normal_distribution<double> normal(0.0, 1.0);
          auto unif = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
          auto sign = [&]() { return (rng() & 1u) ? 1.0 : -1.0; };

          std::vector<float> x(static_cast<size_t>(kRows) * kCols);
          for (float& v : x) {
            v = static_cast<float>(normal(rng));
          }
          std::vector<float> y(kRows);
          std::vector<double> init(kRows, 0.0);
          const double scale = 1.0 / sigmoid;
          for (int32_t i = 0; i < kRows; ++i) {
            y[i] = (i % 3 == 0) ? 1.0f : 0.0f;
            switch (i % 10) {
              case 0:
                init[i] = 0.0;
                break;
              case 1:
                init[i] = sign() * std::pow(2.0, unif(-75.0, -58.0));
                break;
              case 2:
                init[i] = unif(-1e-5, 1e-5) * scale;
                break;
              case 3:
                init[i] = unif(-12.0, 12.0) * scale;
                break;
              case 4:
                init[i] = unif(-60.0, 60.0) * scale;
                break;
              case 5:
                init[i] = sign() * unif(60.5, 95.0) * scale;
                break;
              case 6:
                init[i] = sign() * unif(200.0, 750.0) * scale;
                break;
              case 7:
                init[i] = kLogChoices[rng() % 4] * scale;
                break;
              case 8:
                init[i] = sign() * 60.0 * scale;
                break;
              default:
                init[i] = unif(-3.0, 3.0) * scale;
                break;
            }
          }
          std::vector<float> weight;
          if (std::string(weight_mode) == "moderate") {
            weight.resize(kRows);
            for (int32_t i = 0; i < kRows; ++i) {
              weight[i] = static_cast<float>(std::exp(unif(-4.0, 4.0)));
            }
          } else if (std::string(weight_mode) == "extreme") {
            weight.resize(kRows);
            for (int32_t i = 0; i < kRows; ++i) {
              weight[i] = static_cast<float>(std::exp(unif(-10.0, 10.0)));
              if (i % 64 == 0) weight[i] = 0.0f;
              if (i % 64 == 1) weight[i] = kFtzEdge;
              if (i % 64 == 2) weight[i] = 1e-30f;
              if (i % 64 == 3) weight[i] = 1e12f;
            }
          }
          const std::string params =
              "device_type=cuda objective=binary sigmoid=" + FormatDouble(sigmoid) +
              " is_unbalance=" + (is_unbalance ? "true" : "false") +
              " num_leaves=8 max_depth=3 min_data_in_leaf=1 min_sum_hessian_in_leaf=0.0"
              " learning_rate=0.5 boost_from_average=false use_quantized_grad=" +
              (quantized ? "true" : "false") + " verbosity=-1 seed=23";
          const std::string base_plan = quantized ? "auto,grad_minmax_fuse:on" : "auto,nonquant_deterministic:on";
          const FullDataset ds(x, kRows, kCols, y, params + " cuda_plan=" + base_plan, weight, init);
          const std::string ref = TrainStripped(ds, params + " cuda_plan=" + base_plan + ",gradient_fp64_lean:off", 2);
          const std::string lean = TrainStripped(ds, params + " cuda_plan=" + base_plan + ",gradient_fp64_lean:on", 2);
          ASSERT_EQ(lean, ref);
        }
      }
    }
  }
}

#endif  // USE_CUDA

}  // namespace
