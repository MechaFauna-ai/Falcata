/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * CUDA vector-leaf multi-target training and prediction: one shared-structure tree per iteration whose leaves carry
 * one output per target, split gain summed over targets. Covers duplicated/negated targets against scalar, categorical
 * splits, bagging, hybrid/selective vs classic, quantized 16-bit and 32-bit accumulators, 257-bin na_missing_head,
 * distinct targets exact leaf means and permutation invariance, max_bin tiers, min_gain zero survivors, plateau
 * tie-breaking, extreme scales, missing modes, and bit-identical CUDA vs CPU prediction matrices.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/utils/json11.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <regex>
#include <set>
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

using json11_internal_lightgbm::Json;
using train_harness::ScopedSwitch;
using train_harness::StderrCapture;

constexpr int32_t kNRows = 4000;
constexpr int32_t kNFeatures = 10;
constexpr const char* kQuant16 = "quant_mode=fixedpoint num_grad_quant_bins=16";
constexpr const char* kQuant32 = "quant_mode=fixedpoint num_grad_quant_bins=64";

#define CAPI_OK(expr) ASSERT_EQ((expr), 0) << FLC_GetLastError()

bool HasCudaDevice() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

class VectorLeafCudaOnCard : public testing::Test {
 protected:
  void SetUp() override {
    if (!HasCudaDevice()) {
      GTEST_SKIP() << "no CUDA device is visible";
    }
  }
};

std::string MakeParams(const std::map<std::string, std::string>& base, const std::string& extra = "") {
  std::map<std::string, std::string> merged = base;
  std::istringstream in(extra);
  for (std::string tok; in >> tok;) {
    const size_t eq = tok.find('=');
    if (eq != std::string::npos) merged[tok.substr(0, eq)] = tok.substr(eq + 1);
  }
  if (merged.count("quant_mode") && merged["quant_mode"] == "none") {
    std::string plan = merged.count("cuda_plan") ? merged["cuda_plan"] : "auto";
    if (plan.find("nonquant_deterministic") == std::string::npos) {
      merged["cuda_plan"] = plan + ",nonquant_deterministic:on";
    }
  }
  std::ostringstream out;
  bool first = true;
  for (const auto& [k, v] : merged) {
    if (!first) out << ' ';
    out << k << '=' << v;
    first = false;
  }
  return out.str();
}

std::string VectorParams(int num_targets, const std::string& extra = "") {
  return MakeParams({{"device_type", "cuda"},
                     {"quant_mode", "none"},
                     {"objective", "multi_regression"},
                     {"metric", "multi_rmse"},
                     {"num_class", std::to_string(num_targets)},
                     {"tree_mode", "vector_leaf"},
                     {"boost_from_average", "false"},
                     {"num_leaves", "15"},
                     {"min_data_in_leaf", "20"},
                     {"learning_rate", "0.1"},
                     {"seed", "7"},
                     {"verbosity", "-1"},
                     {"cuda_plan", "auto,nonquant_deterministic:on"}},
                    extra);
}

std::string ScalarParams(const std::string& extra = "") {
  return MakeParams({{"device_type", "cuda"},
                     {"quant_mode", "none"},
                     {"objective", "regression"},
                     {"boost_from_average", "false"},
                     {"num_leaves", "15"},
                     {"min_data_in_leaf", "20"},
                     {"learning_rate", "0.1"},
                     {"seed", "7"},
                     {"verbosity", "-1"},
                     {"cuda_plan", "auto,nonquant_deterministic:on"}},
                    extra);
}

struct Matrix {
  int32_t rows = 0;
  int32_t cols = 0;
  std::vector<double> x;
  // column-major [target * rows + row]
  std::vector<float> y;
  int num_targets = 1;
};

struct Model {
  BoosterHandle handle = nullptr;
  Model() = default;
  ~Model() {
    if (handle != nullptr) {
      EXPECT_EQ(FLC_BoosterFree(handle), 0) << FLC_GetLastError();
    }
  }
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;
  Model(Model&& other) noexcept : handle(other.handle) { other.handle = nullptr; }
  Model& operator=(Model&& other) noexcept {
    if (this != &other) {
      if (handle != nullptr) {
        EXPECT_EQ(FLC_BoosterFree(handle), 0) << FLC_GetLastError();
      }
      handle = other.handle;
      other.handle = nullptr;
    }
    return *this;
  }

  static Model FromString(const std::string& text) {
    Model m;
    int it = 0;
    if (FLC_BoosterLoadModelFromString(text.c_str(), &it, &m.handle) != 0) {
      throw std::runtime_error(std::string("LoadModelFromString failed: ") + FLC_GetLastError());
    }
    return m;
  }

  static std::pair<Model, std::vector<double>> TrainWithEval(const Matrix& train, const Matrix* valid,
                                                             const std::string& params, int rounds,
                                                             const std::string& ds_extra = "") {
    DatasetHandle ds = nullptr;
    const std::string ds_p = ds_extra.empty() ? params : (params + " " + ds_extra);
    if (FLC_DatasetCreateFromMat(train.x.data(), C_API_DTYPE_FLOAT64, train.rows, train.cols, 1, ds_p.c_str(), nullptr,
                                 &ds) != 0) {
      throw std::runtime_error(std::string("DatasetCreateFromMat failed: ") + FLC_GetLastError());
    }
    if (FLC_DatasetSetField(ds, "label", train.y.data(), train.rows * train.num_targets, C_API_DTYPE_FLOAT32) != 0) {
      const std::string err = FLC_GetLastError();
      FLC_DatasetFree(ds);
      throw std::runtime_error("DatasetSetField failed: " + err);
    }
    DatasetHandle vds = nullptr;
    if (valid != nullptr) {
      if (FLC_DatasetCreateFromMat(valid->x.data(), C_API_DTYPE_FLOAT64, valid->rows, valid->cols, 1, ds_p.c_str(), ds,
                                   &vds) != 0) {
        const std::string err = FLC_GetLastError();
        FLC_DatasetFree(ds);
        throw std::runtime_error("Valid DatasetCreateFromMat failed: " + err);
      }
      if (FLC_DatasetSetField(vds, "label", valid->y.data(), valid->rows * valid->num_targets, C_API_DTYPE_FLOAT32) !=
          0) {
        const std::string err = FLC_GetLastError();
        FLC_DatasetFree(vds);
        FLC_DatasetFree(ds);
        throw std::runtime_error("Valid DatasetSetField failed: " + err);
      }
    }
    Model m;
    if (FLC_BoosterCreate(ds, params.c_str(), &m.handle) != 0) {
      const std::string err = FLC_GetLastError();
      if (vds != nullptr) FLC_DatasetFree(vds);
      FLC_DatasetFree(ds);
      throw std::runtime_error("BoosterCreate failed: " + err);
    }
    if (vds != nullptr) {
      EXPECT_EQ(FLC_BoosterAddValidData(m.handle, vds), 0) << FLC_GetLastError();
    }
    std::vector<double> curve;
    const int eval_idx = vds != nullptr ? 1 : 0;
    int finished = 0;
    for (int i = 0; i < rounds; ++i) {
      if (FLC_BoosterUpdateOneIter(m.handle, &finished) != 0) {
        const std::string err = FLC_GetLastError();
        if (vds != nullptr) FLC_DatasetFree(vds);
        FLC_DatasetFree(ds);
        throw std::runtime_error("UpdateOneIter failed: " + err);
      }
      int cnt = 0;
      if (FLC_BoosterGetEvalCounts(m.handle, &cnt) != 0 || cnt < 1) {
        const std::string err = FLC_GetLastError();
        if (vds != nullptr) FLC_DatasetFree(vds);
        FLC_DatasetFree(ds);
        throw std::runtime_error("GetEvalCounts failed or empty (cnt=" + std::to_string(cnt) + "): " + err);
      }
      std::vector<double> vals(static_cast<size_t>(cnt), 0.0);
      int out_len = 0;
      if (FLC_BoosterGetEval(m.handle, eval_idx, &out_len, vals.data()) != 0 || out_len < 1) {
        const std::string err = FLC_GetLastError();
        if (vds != nullptr) FLC_DatasetFree(vds);
        FLC_DatasetFree(ds);
        throw std::runtime_error("GetEval failed or empty (out_len=" + std::to_string(out_len) + "): " + err);
      }
      curve.push_back(vals[0]);
    }
    if (vds != nullptr) {
      EXPECT_EQ(FLC_DatasetFree(vds), 0) << FLC_GetLastError();
    }
    EXPECT_EQ(FLC_DatasetFree(ds), 0) << FLC_GetLastError();
    return {std::move(m), std::move(curve)};
  }

  static Model Train(const Matrix& data, const std::string& params, int rounds, const std::string& ds_extra = "") {
    DatasetHandle ds = nullptr;
    const std::string ds_p = ds_extra.empty() ? params : (params + " " + ds_extra);
    if (FLC_DatasetCreateFromMat(data.x.data(), C_API_DTYPE_FLOAT64, data.rows, data.cols, 1, ds_p.c_str(), nullptr,
                                 &ds) != 0) {
      throw std::runtime_error(std::string("DatasetCreateFromMat failed: ") + FLC_GetLastError());
    }
    if (FLC_DatasetSetField(ds, "label", data.y.data(), data.rows * data.num_targets, C_API_DTYPE_FLOAT32) != 0) {
      const std::string err = FLC_GetLastError();
      FLC_DatasetFree(ds);
      throw std::runtime_error("DatasetSetField failed: " + err);
    }
    Model m;
    if (FLC_BoosterCreate(ds, params.c_str(), &m.handle) != 0) {
      const std::string err = FLC_GetLastError();
      FLC_DatasetFree(ds);
      throw std::runtime_error("BoosterCreate failed: " + err);
    }
    int finished = 0;
    for (int i = 0; i < rounds; ++i) {
      if (FLC_BoosterUpdateOneIter(m.handle, &finished) != 0) {
        const std::string err = FLC_GetLastError();
        FLC_DatasetFree(ds);
        throw std::runtime_error("UpdateOneIter failed: " + err);
      }
    }
    EXPECT_EQ(FLC_DatasetFree(ds), 0) << FLC_GetLastError();
    return m;
  }

  std::string Text() const {
    int64_t len = 0;
    EXPECT_EQ(FLC_BoosterSaveModelToString(handle, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, 0, &len, nullptr), 0);
    std::vector<char> buf(static_cast<size_t>(len));
    EXPECT_EQ(FLC_BoosterSaveModelToString(handle, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, len, &len, buf.data()), 0);
    return buf.data();
  }

  std::vector<int> TreeNumLeaves() const {
    int64_t len = 0;
    EXPECT_EQ(FLC_BoosterDumpModel(handle, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, 0, &len, nullptr), 0);
    std::vector<char> buf(static_cast<size_t>(len) + 1, '\0');
    EXPECT_EQ(FLC_BoosterDumpModel(handle, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, len, &len, buf.data()), 0);
    std::string err;
    const Json j = Json::parse(std::string(buf.data()), &err);
    EXPECT_TRUE(err.empty()) << err;
    std::vector<int> out;
    for (const Json& t : j["tree_info"].array_items()) out.push_back(t["num_leaves"].int_value());
    EXPECT_FALSE(out.empty());
    return out;
  }

  std::string TreeInfoJson() const {
    int64_t len = 0;
    EXPECT_EQ(FLC_BoosterDumpModel(handle, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, 0, &len, nullptr), 0);
    std::vector<char> buf(static_cast<size_t>(len) + 1, '\0');
    EXPECT_EQ(FLC_BoosterDumpModel(handle, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, len, &len, buf.data()), 0);
    std::string err;
    const Json j = Json::parse(std::string(buf.data()), &err);
    EXPECT_TRUE(err.empty()) << err;
    return j["tree_info"].dump();
  }

  std::vector<double> PredictCpu(const std::vector<double>& x, int32_t rows, int32_t cols,
                                 int type = C_API_PREDICT_NORMAL, int start_it = 0, int num_it = -1,
                                 const std::string& params = "", bool f32 = false, bool fortran = false) const {
    int64_t len = 0;
    EXPECT_EQ(FLC_BoosterCalcNumPredict(handle, rows, type, start_it, num_it, &len), 0) << FLC_GetLastError();
    std::vector<double> out(static_cast<size_t>(len), -7.25e19);
    if (rows == 0) return out;
    std::vector<float> xf;
    std::vector<double> xd;
    const void* ptr = nullptr;
    int dtype = f32 ? C_API_DTYPE_FLOAT32 : C_API_DTYPE_FLOAT64;
    if (fortran) {
      if (f32) {
        xf.resize(static_cast<size_t>(rows) * cols);
        for (int32_t r = 0; r < rows; ++r) {
          for (int32_t c = 0; c < cols; ++c) {
            xf[static_cast<size_t>(c) * rows + r] = static_cast<float>(x[static_cast<size_t>(r) * cols + c]);
          }
        }
        ptr = xf.data();
      } else {
        xd.resize(static_cast<size_t>(rows) * cols);
        for (int32_t r = 0; r < rows; ++r) {
          for (int32_t c = 0; c < cols; ++c) {
            xd[static_cast<size_t>(c) * rows + r] = x[static_cast<size_t>(r) * cols + c];
          }
        }
        ptr = xd.data();
      }
    } else if (f32) {
      xf.resize(x.size());
      for (size_t i = 0; i < x.size(); ++i) xf[i] = static_cast<float>(x[i]);
      ptr = xf.data();
    } else {
      ptr = x.data();
    }
    int64_t out_len = -1;
    EXPECT_EQ(FLC_BoosterPredictForMat(handle, ptr, dtype, rows, cols, fortran ? 0 : 1, type, start_it, num_it,
                                       params.c_str(), &out_len, out.data()),
              0)
        << FLC_GetLastError();
    EXPECT_EQ(out_len, len);
    return out;
  }

  std::vector<double> PredictCuda(const std::vector<double>& x, int32_t rows, int32_t cols, bool deterministic,
                                  int type = C_API_PREDICT_NORMAL, int start_it = 0, int num_it = -1,
                                  const std::string& params = "", bool f32 = false, bool fortran = false) const {
    int64_t len = 0;
    EXPECT_EQ(FLC_BoosterCalcNumPredict(handle, rows, type, start_it, num_it, &len), 0) << FLC_GetLastError();
    std::vector<double> out(static_cast<size_t>(len), 3.75e19);
    if (rows == 0) return out;
    std::vector<float> xf;
    std::vector<double> xd;
    const void* ptr = nullptr;
    int dtype = f32 ? C_API_DTYPE_FLOAT32 : C_API_DTYPE_FLOAT64;
    if (fortran) {
      if (f32) {
        xf.resize(static_cast<size_t>(rows) * cols);
        for (int32_t r = 0; r < rows; ++r) {
          for (int32_t c = 0; c < cols; ++c) {
            xf[static_cast<size_t>(c) * rows + r] = static_cast<float>(x[static_cast<size_t>(r) * cols + c]);
          }
        }
        ptr = xf.data();
      } else {
        xd.resize(static_cast<size_t>(rows) * cols);
        for (int32_t r = 0; r < rows; ++r) {
          for (int32_t c = 0; c < cols; ++c) {
            xd[static_cast<size_t>(c) * rows + r] = x[static_cast<size_t>(r) * cols + c];
          }
        }
        ptr = xd.data();
      }
    } else if (f32) {
      xf.resize(x.size());
      for (size_t i = 0; i < x.size(); ++i) xf[i] = static_cast<float>(x[i]);
      ptr = xf.data();
    } else {
      ptr = x.data();
    }
    int64_t stats[4] = {0, 0, 0, 0};
    const int64_t row_stride = fortran ? 1 : cols;
    const int64_t col_stride = fortran ? rows : 1;
    int64_t out_len = -1;
    EXPECT_EQ(FLC_BoosterPredictForMatCUDA(handle, ptr, dtype, rows, cols, row_stride, col_stride, 0, nullptr, type,
                                           start_it, num_it, params.c_str(), deterministic ? 1 : 0, &out_len,
                                           out.data(), stats),
              0)
        << FLC_GetLastError();
    EXPECT_EQ(out_len, len);
    return out;
  }
};

std::vector<float> StackColMajor(const std::vector<std::vector<float>>& cols) {
  if (cols.empty()) return {};
  const size_t n = cols[0].size();
  std::vector<float> out(cols.size() * n);
  for (size_t t = 0; t < cols.size(); ++t) {
    std::copy(cols[t].begin(), cols[t].end(), out.begin() + t * n);
  }
  return out;
}

Matrix MakeBaseData(uint32_t seed = 20260827) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  Matrix m{kNRows, kNFeatures, std::vector<double>(static_cast<size_t>(kNRows) * kNFeatures), {}, 2};
  std::vector<float> y0(kNRows), y1(kNRows);
  for (int32_t r = 0; r < kNRows; ++r) {
    for (int32_t c = 0; c < kNFeatures; ++c) m.x[static_cast<size_t>(r) * kNFeatures + c] = normal(rng);
    const double* row = m.x.data() + static_cast<size_t>(r) * kNFeatures;
    y0[r] = static_cast<float>(2.0 * row[0] - 1.5 * row[3] + (row[5] > 0.25 ? 1.0 : -1.0) + 0.05 * normal(rng));
    y1[r] = static_cast<float>(-1.0 * row[0] + 0.5 * row[7] + (row[2] > -0.5 ? 0.5 : -0.5) + 0.05 * normal(rng));
  }
  m.y = StackColMajor({y0, y1});
  return m;
}

Matrix DuplicateTarget(const Matrix& base, int target_count) {
  Matrix m = base;
  m.num_targets = target_count;
  std::vector<float> y0(base.y.begin(), base.y.begin() + base.rows);
  std::vector<std::vector<float>> cols(target_count, y0);
  m.y = StackColMajor(cols);
  return m;
}

Matrix ScalarOf(const Matrix& base) {
  Matrix m = base;
  m.num_targets = 1;
  m.y.assign(base.y.begin(), base.y.begin() + base.rows);
  return m;
}

std::pair<Matrix, std::string> MakeCatData(uint32_t seed = 20260828) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::uniform_int_distribution<int> d3(0, 2);
  std::uniform_int_distribution<int> d12(0, 11);
  const double small_eff[3] = {1.5, -0.5, -1.0};
  const int32_t cols = kNFeatures + 2;
  Matrix m{kNRows, cols, std::vector<double>(static_cast<size_t>(kNRows) * cols), {}, 2};
  std::vector<float> y0(kNRows), y1(kNRows);
  for (int32_t r = 0; r < kNRows; ++r) {
    double* row = m.x.data() + static_cast<size_t>(r) * cols;
    for (int32_t c = 0; c < kNFeatures; ++c) row[c] = normal(rng);
    const int cs = d3(rng);
    const int cl = d12(rng);
    row[kNFeatures] = static_cast<double>(cs);
    row[kNFeatures + 1] = static_cast<double>(cl);
    const double se = small_eff[cs];
    const double le = -2.0 + 4.0 * cl / 11.0;
    y0[r] = static_cast<float>(1.5 * row[0] + se + le + 0.05 * normal(rng));
    y1[r] = static_cast<float>(-0.8 * row[2] + 0.5 * se - le + 0.05 * normal(rng));
  }
  m.y = StackColMajor({y0, y1});
  return {std::move(m), "categorical_feature=10,11"};
}

Matrix MakeMultiTargetLabels(int num_targets, uint32_t seed = 20260902) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  Matrix m{kNRows, kNFeatures, std::vector<double>(static_cast<size_t>(kNRows) * kNFeatures), {}, num_targets};
  std::vector<std::vector<float>> cols(num_targets, std::vector<float>(kNRows));
  for (int32_t r = 0; r < kNRows; ++r) {
    double* row = m.x.data() + static_cast<size_t>(r) * kNFeatures;
    for (int32_t c = 0; c < kNFeatures; ++c) row[c] = normal(rng);
    const double base = 2.0 * row[0] - 1.5 * row[3] + (row[5] > 0.25 ? 1.0 : -1.0);
    for (int t = 0; t < num_targets; ++t) {
      const double scale = std::pow(3.0, t);
      cols[t][r] = static_cast<float>((base + 0.4 * row[(t + 1) % kNFeatures] + 0.05 * normal(rng)) * scale);
    }
  }
  m.y = StackColMajor(cols);
  return m;
}

void AssertSameLeafPartition(const std::vector<double>& a, const std::vector<double>& b, int32_t rows) {
  ASSERT_EQ(a.size(), b.size());
  const int trees = static_cast<int>(a.size() / rows);
  ASSERT_GT(trees, 0);
  for (int t = 0; t < trees; ++t) {
    std::set<std::pair<int64_t, int64_t>> pairs;
    std::set<int64_t> left, right;
    for (int32_t r = 0; r < rows; ++r) {
      const int64_t la = static_cast<int64_t>(a[static_cast<size_t>(r) * trees + t]);
      const int64_t rb = static_cast<int64_t>(b[static_cast<size_t>(r) * trees + t]);
      pairs.insert({la, rb});
      left.insert(la);
      right.insert(rb);
    }
    ASSERT_EQ(pairs.size(), left.size());
    ASSERT_EQ(pairs.size(), right.size());
  }
}

void AssertAllClose(const std::vector<double>& a, const std::vector<double>& b, double rtol, double atol) {
  ASSERT_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    const double tol = atol + rtol * std::abs(b[i]);
    ASSERT_LE(std::abs(a[i] - b[i]), tol) << "idx=" << i << " a=" << a[i] << " b=" << b[i];
  }
}

void AssertBitEqual(const std::vector<double>& a, const std::vector<double>& b) {
  ASSERT_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    uint64_t ua = 0, ub = 0;
    std::memcpy(&ua, &a[i], sizeof(ua));
    std::memcpy(&ub, &b[i], sizeof(ub));
    ASSERT_EQ(ua, ub) << "idx=" << i << " a=" << a[i] << " b=" << b[i];
  }
}

std::string RepairTreeSizes(const std::string& model) {
  const size_t start = model.find("Tree=0\n");
  const size_t end = model.find("end of trees\n", start);
  const std::string payload = model.substr(start, end - start);
  static const std::regex kTree(R"((^|\n)Tree=\d+\n)");
  std::vector<size_t> pos;
  for (std::sregex_iterator it(payload.begin(), payload.end(), kTree), it_end; it != it_end; ++it) {
    size_t p = static_cast<size_t>(it->position());
    if (payload[p] == '\n') ++p;
    pos.push_back(p);
  }
  pos.push_back(payload.size());
  std::ostringstream sz;
  sz << "tree_sizes=";
  for (size_t i = 0; i + 1 < pos.size(); ++i) {
    if (i > 0) sz << ' ';
    sz << (pos[i + 1] - pos[i]);
  }
  return std::regex_replace(model, std::regex(R"((^|\n)tree_sizes=[^\n]*)"), "$1" + sz.str(),
                            std::regex_constants::format_first_only);
}

std::string WidenVectorModel(const std::string& model, int src_dim, int dst_dim) {
  std::mt19937 rng(20261210 + dst_dim);
  std::uniform_real_distribution<double> sc(0.4, 1.8), bi(-0.1, 0.1);
  std::vector<double> scales(dst_dim), biases(dst_dim);
  for (int d = 0; d < dst_dim; ++d) {
    scales[d] = sc(rng);
    biases[d] = bi(rng);
  }
  std::istringstream in(model);
  std::ostringstream out;
  out << std::setprecision(17);
  for (std::string line; std::getline(in, line);) {
    if (line.rfind("num_class=", 0) == 0) {
      out << "num_class=" << dst_dim << '\n';
    } else if (line.rfind("objective=", 0) == 0) {
      out << "objective=multi_regression num_class:" << dst_dim << '\n';
    } else if (line.rfind("leaf_value_dim=", 0) == 0) {
      out << "leaf_value_dim=" << dst_dim << '\n';
    } else if (line.rfind("leaf_value=", 0) == 0) {
      std::istringstream vs(line.substr(11));
      std::vector<double> vals;
      for (double v = 0.0; vs >> v;) vals.push_back(v);
      const size_t n_leaves = vals.size() / src_dim;
      out << "leaf_value=";
      bool first = true;
      for (size_t l = 0; l < n_leaves; ++l) {
        for (int d = 0; d < dst_dim; ++d) {
          if (!first) out << ' ';
          out << (vals[l * src_dim + (d % src_dim)] * scales[d] + biases[d]);
          first = false;
        }
      }
      out << '\n';
    } else {
      out << line << '\n';
    }
  }
  return RepairTreeSizes(out.str());
}

void InjectSpecialValues(std::vector<double>* x, int32_t rows, int32_t cols, std::mt19937* rng) {
  const double specials[] = {0.0, -0.0, 1e-36, -1e-36, 1e-35, 2e-35, std::numeric_limits<double>::infinity(),
                             -std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()};
  const int32_t ns = std::min<int32_t>(rows, 9);
  for (int32_t r = 0; r < ns; ++r) {
    for (int32_t c = 0; c < cols; ++c) (*x)[static_cast<size_t>(r) * cols + c] = specials[r];
  }
  std::uniform_real_distribution<double> u(0.0, 1.0);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (int32_t r = ns; r < rows; ++r) {
    for (int32_t c = 0; c < cols; ++c) {
      if (u(*rng) < 0.08) (*x)[static_cast<size_t>(r) * cols + c] = nan;
    }
  }
}

void AssertCudaMatchesCpuExact(const Model& m, const std::vector<double>& x, int32_t rows, int32_t cols,
                               int start_it = 0, int num_it = -1, const std::string& params = "", bool f32 = false,
                               bool fortran = false) {
  const auto cpu = m.PredictCpu(x, rows, cols, C_API_PREDICT_NORMAL, start_it, num_it, params, f32, fortran);
  for (bool det : {false, true}) {
    const auto gpu = m.PredictCuda(x, rows, cols, det, C_API_PREDICT_NORMAL, start_it, num_it, params, f32, fortran);
    AssertBitEqual(gpu, cpu);
  }
}

double MeanSq(const std::vector<double>& pred, const std::vector<float>& y, int32_t rows, int num_targets, int t) {
  double s = 0.0;
  for (int32_t r = 0; r < rows; ++r) {
    const double d = pred[static_cast<size_t>(r) * num_targets + t] - y[static_cast<size_t>(t) * rows + r];
    s += d * d;
  }
  return s / rows;
}

double Variance(const std::vector<float>& y, int32_t rows, int t) {
  double mean = 0.0;
  for (int32_t r = 0; r < rows; ++r) mean += y[static_cast<size_t>(t) * rows + r];
  mean /= rows;
  double s = 0.0;
  for (int32_t r = 0; r < rows; ++r) {
    const double d = y[static_cast<size_t>(t) * rows + r] - mean;
    s += d * d;
  }
  return s / rows;
}

int SumNumCat(const std::string& text) {
  int total = 0;
  std::istringstream in(text);
  for (std::string line; std::getline(in, line);) {
    if (line.rfind("num_cat=", 0) == 0) total += std::stoi(line.substr(8));
  }
  return total;
}

TEST_F(VectorLeafCudaOnCard, DuplicatedAndNegatedTargetsMatchScalar) {
  const Matrix base = MakeBaseData();
  const Matrix dup = DuplicateTarget(base, 2);
  const Matrix scal = ScalarOf(base);
  const Model vm = Model::Train(dup, VectorParams(2), 20);
  const Model sm = Model::Train(scal, ScalarParams(), 20);
  EXPECT_EQ(vm.PredictCpu(base.x, base.rows, base.cols, C_API_PREDICT_LEAF_INDEX),
            sm.PredictCpu(base.x, base.rows, base.cols, C_API_PREDICT_LEAF_INDEX));
  const auto vp = vm.PredictCpu(base.x, base.rows, base.cols);
  const auto sp = sm.PredictCpu(base.x, base.rows, base.cols);
  for (int32_t r = 0; r < base.rows; ++r) {
    EXPECT_NEAR(vp[r * 2 + 0], sp[r], 1e-9 + 1e-9 * std::abs(sp[r]));
    EXPECT_NEAR(vp[r * 2 + 1], sp[r], 1e-9 + 1e-9 * std::abs(sp[r]));
  }

  Matrix neg = base;
  std::vector<float> y0(base.y.begin(), base.y.begin() + base.rows), ny0(base.rows);
  for (int32_t r = 0; r < base.rows; ++r) ny0[r] = -y0[r];
  neg.y = StackColMajor({y0, ny0});
  const Model nm = Model::Train(neg, VectorParams(2), 20);
  const auto np = nm.PredictCpu(base.x, base.rows, base.cols);
  for (int32_t r = 0; r < base.rows; ++r) {
    EXPECT_NEAR(np[r * 2 + 1], -np[r * 2 + 0], 1e-9 + 1e-9 * std::abs(np[r * 2 + 0]));
  }
}

int CountOccurrences(const std::string& text, const std::string& needle) {
  int count = 0;
  for (size_t pos = text.find(needle); pos != std::string::npos; pos = text.find(needle, pos + needle.size())) {
    ++count;
  }
  return count;
}

Matrix SliceRows(const Matrix& src, int32_t begin, int32_t end) {
  const int32_t rows = end - begin;
  Matrix out{rows, src.cols, {}, {}, src.num_targets};
  out.x.assign(src.x.begin() + static_cast<size_t>(begin) * src.cols,
               src.x.begin() + static_cast<size_t>(end) * src.cols);
  out.y.resize(static_cast<size_t>(rows) * src.num_targets);
  for (int t = 0; t < src.num_targets; ++t) {
    std::copy_n(src.y.begin() + static_cast<size_t>(t) * src.rows + begin, rows,
                out.y.begin() + static_cast<size_t>(t) * rows);
  }
  return out;
}

void AssertVectorMatchesScalar(const std::vector<double>& vp, const std::vector<double>& sp, int32_t rows,
                               int num_targets, double rtol = 1e-9, double atol = 1e-9) {
  ASSERT_EQ(vp.size(), static_cast<size_t>(rows) * num_targets);
  ASSERT_EQ(sp.size(), static_cast<size_t>(rows));
  for (int32_t r = 0; r < rows; ++r) {
    const double tol = atol + rtol * std::abs(sp[r]);
    for (int t = 0; t < num_targets; ++t) {
      EXPECT_NEAR(vp[static_cast<size_t>(r) * num_targets + t], sp[r], tol) << "row=" << r << " target=" << t;
    }
  }
}

TEST_F(VectorLeafCudaOnCard, CategoricalAndBagging) {
  const auto [cat, ds_extra] = MakeCatData();
  const Model cm = Model::Train(cat, VectorParams(2), 20, ds_extra);
  const auto cp = cm.PredictCpu(cat.x, cat.rows, cat.cols);
  for (int t = 0; t < 2; ++t) EXPECT_LT(MeanSq(cp, cat.y, cat.rows, 2, t), 0.25 * Variance(cat.y, cat.rows, t));
  const std::string ctext = cm.Text();
  EXPECT_GT(SumNumCat(ctext), 0);
  EXPECT_EQ(CountOccurrences(ctext, "leaf_value_dim=2"), static_cast<int>(cm.TreeNumLeaves().size()));
  AssertBitEqual(Model::FromString(ctext).PredictCpu(cat.x, cat.rows, cat.cols), cp);

  const Matrix cdup = DuplicateTarget(cat, 2);
  const Model cvm = Model::Train(cdup, VectorParams(2), 20, ds_extra);
  const Model csm = Model::Train(ScalarOf(cat), ScalarParams(), 20, ds_extra);
  EXPECT_EQ(cvm.PredictCpu(cat.x, cat.rows, cat.cols, C_API_PREDICT_LEAF_INDEX),
            csm.PredictCpu(cat.x, cat.rows, cat.cols, C_API_PREDICT_LEAF_INDEX));
  AssertVectorMatchesScalar(cvm.PredictCpu(cat.x, cat.rows, cat.cols), csm.PredictCpu(cat.x, cat.rows, cat.cols),
                            cat.rows, 2);

  const Matrix base = MakeBaseData();
  const std::string bag = "bagging_fraction=0.7 bagging_freq=1";
  // Bagging trains and validation loss strictly decreases over 20 rounds.
  const Matrix tr = SliceRows(base, 0, base.rows / 2);
  const Matrix va = SliceRows(base, base.rows / 2, base.rows);
  const auto [btr, bcurve] = Model::TrainWithEval(tr, &va, VectorParams(2, bag), 20);
  ASSERT_EQ(bcurve.size(), 20u);
  EXPECT_LT(bcurve.back(), bcurve.front());
  const auto bpred = btr.PredictCpu(base.x, base.rows, base.cols);
  ASSERT_EQ(bpred.size(), static_cast<size_t>(base.rows) * 2);
  for (double v : bpred) EXPECT_TRUE(std::isfinite(v));

  const Model bvm = Model::Train(DuplicateTarget(base, 2), VectorParams(2, bag), 20);
  const Model bsm = Model::Train(ScalarOf(base), ScalarParams(bag), 20);
  EXPECT_EQ(bvm.PredictCpu(base.x, base.rows, base.cols, C_API_PREDICT_LEAF_INDEX),
            bsm.PredictCpu(base.x, base.rows, base.cols, C_API_PREDICT_LEAF_INDEX));
  AssertVectorMatchesScalar(bvm.PredictCpu(base.x, base.rows, base.cols), bsm.PredictCpu(base.x, base.rows, base.cols),
                            base.rows, 2);
}

TEST_F(VectorLeafCudaOnCard, HybridAndSelectiveMatchClassicAndScalar) {
  // Confirm selective growth actually engages for vector-leaf budget-limited shape.
  {
    const ScopedSwitch sw("FALCATA_DEBUG", "debug");
    StderrCapture err;
    const Matrix base = MakeBaseData(0);
    (void)Model::Train(base, VectorParams(2, "num_leaves=31 max_depth=10"), 5);
    ASSERT_NE(err.Take().find("[selective]"), std::string::npos);
  }
  for (const std::string mode : {"hybrid", "selective"}) {
    const std::string shape = mode == "hybrid" ? "num_leaves=15 max_depth=4" : "num_leaves=31 max_depth=10";
    for (int t : {2, 4}) {
      SCOPED_TRACE(mode + " T=" + std::to_string(t));
      const Matrix data = MakeMultiTargetLabels(t, mode == "hybrid" ? 20260901 : 20260902);
      const Model h = Model::Train(data, VectorParams(t, shape + " cuda_plan=auto"), 20);
      const Model c = Model::Train(data, VectorParams(t, shape + " cuda_plan=auto,hybrid:off"), 20);
      AssertSameLeafPartition(h.PredictCpu(data.x, data.rows, data.cols, C_API_PREDICT_LEAF_INDEX),
                              c.PredictCpu(data.x, data.rows, data.cols, C_API_PREDICT_LEAF_INDEX), data.rows);
      AssertAllClose(h.PredictCpu(data.x, data.rows, data.cols), c.PredictCpu(data.x, data.rows, data.cols), 1e-9,
                     1e-9);
      EXPECT_EQ(h.TreeNumLeaves(), c.TreeNumLeaves());
    }
    const Matrix base = MakeBaseData();
    const Model vm = Model::Train(DuplicateTarget(base, 2), VectorParams(2, shape + " cuda_plan=auto"), 20);
    const Model sm = Model::Train(ScalarOf(base), ScalarParams(shape + " cuda_plan=auto"), 20);
    AssertSameLeafPartition(vm.PredictCpu(base.x, base.rows, base.cols, C_API_PREDICT_LEAF_INDEX),
                            sm.PredictCpu(base.x, base.rows, base.cols, C_API_PREDICT_LEAF_INDEX), base.rows);
    const auto vp = vm.PredictCpu(base.x, base.rows, base.cols);
    const auto sp = sm.PredictCpu(base.x, base.rows, base.cols);
    for (int32_t r = 0; r < base.rows; ++r) {
      EXPECT_NEAR(vp[r * 2 + 0], sp[r], 1e-6 + 1e-5 * std::abs(sp[r]));
      EXPECT_NEAR(vp[r * 2 + 1], sp[r], 1e-6 + 1e-5 * std::abs(sp[r]));
    }
  }
}

TEST_F(VectorLeafCudaOnCard, QuantizedQualityBaggingAndParity) {
  for (const auto& [t, qp] :
       std::vector<std::pair<int, const char*>>{{2, kQuant16}, {4, kQuant16}, {4, kQuant32}}) {
    SCOPED_TRACE("T=" + std::to_string(t) + " " + qp);
    const Matrix data = MakeMultiTargetLabels(t);
    const auto [qm, curve] = Model::TrainWithEval(data, nullptr, VectorParams(t, qp), 30);
    ASSERT_EQ(curve.size(), 30u);
    EXPECT_LT(curve.back(), 0.5 * curve.front());
    const auto qp_pred = qm.PredictCpu(data.x, data.rows, data.cols);
    for (int k = 0; k < t; ++k) {
      EXPECT_LT(MeanSq(qp_pred, data.y, data.rows, t, k), 0.15 * Variance(data.y, data.rows, k));
    }
    const std::string qtext = qm.Text();
    EXPECT_EQ(CountOccurrences(qtext, "leaf_value_dim=" + std::to_string(t)),
              static_cast<int>(qm.TreeNumLeaves().size()));
    AssertBitEqual(Model::FromString(qtext).PredictCpu(data.x, data.rows, data.cols), qp_pred);
    if (std::string(qp) == kQuant16) {
      const Model ref = Model::Train(data, VectorParams(t), 30);
      const auto rp = ref.PredictCpu(data.x, data.rows, data.cols);
      for (int k = 0; k < t; ++k) {
        EXPECT_LT(MeanSq(qp_pred, data.y, data.rows, t, k), 1.25 * MeanSq(rp, data.y, data.rows, t, k) + 1e-12);
      }
    }
  }
  // Quantized duplicated target matches scalar exactly (leaf IDs and values).
  {
    const Matrix base = MakeBaseData();
    const Model qv = Model::Train(DuplicateTarget(base, 2), VectorParams(2, kQuant16), 20);
    const Model qs = Model::Train(ScalarOf(base), ScalarParams(kQuant16), 20);
    EXPECT_EQ(qv.PredictCpu(base.x, base.rows, base.cols, C_API_PREDICT_LEAF_INDEX),
              qs.PredictCpu(base.x, base.rows, base.cols, C_API_PREDICT_LEAF_INDEX));
    AssertVectorMatchesScalar(qv.PredictCpu(base.x, base.rows, base.cols), qs.PredictCpu(base.x, base.rows, base.cols),
                              base.rows, 2);
  }
  const Matrix d4 = MakeMultiTargetLabels(4);
  const std::string bag = "bagging_fraction=0.7 bagging_freq=1";
  const Model bagq = Model::Train(d4, VectorParams(4, std::string(kQuant16) + " " + bag), 60);
  const Model unbagq = Model::Train(d4, VectorParams(4, kQuant16), 60);
  const Model bagf = Model::Train(d4, VectorParams(4, bag), 60);
  const auto bp = bagq.PredictCpu(d4.x, d4.rows, d4.cols);
  const auto up = unbagq.PredictCpu(d4.x, d4.rows, d4.cols);
  const auto fp = bagf.PredictCpu(d4.x, d4.rows, d4.cols);
  for (int k = 0; k < 4; ++k) {
    EXPECT_LT(MeanSq(bp, d4.y, d4.rows, 4, k), 1.5 * MeanSq(up, d4.y, d4.rows, 4, k) + 1e-12);
    EXPECT_LT(MeanSq(bp, d4.y, d4.rows, 4, k), 1.5 * MeanSq(fp, d4.y, d4.rows, 4, k) + 1e-12);
    EXPECT_LT(MeanSq(bp, d4.y, d4.rows, 4, k), 0.15 * Variance(d4.y, d4.rows, k));
  }
  // quantized hybrid and selective match classic and duplicated scalar
  for (const char* qp : {kQuant16, kQuant32}) {
    const ScopedSwitch sw("FALCATA_DEBUG", "debug");
    StderrCapture err;
    const Matrix base = MakeBaseData(0);
    (void)Model::Train(base, VectorParams(2, std::string("num_leaves=31 max_depth=10 ") + qp), 5);
    ASSERT_NE(err.Take().find("[selective]"), std::string::npos) << qp;
  }
  const Matrix d3 = MakeMultiTargetLabels(3);
  for (const std::string shape : {"num_leaves=15 max_depth=4", "num_leaves=31 max_depth=10"}) {
    for (const char* qp : {kQuant16, kQuant32}) {
      const Model h = Model::Train(d3, VectorParams(3, shape + " " + qp + " cuda_plan=auto"), 20);
      const Model c = Model::Train(d3, VectorParams(3, shape + " " + qp + " cuda_plan=auto,hybrid:off"), 20);
      AssertSameLeafPartition(h.PredictCpu(d3.x, d3.rows, d3.cols, C_API_PREDICT_LEAF_INDEX),
                              c.PredictCpu(d3.x, d3.rows, d3.cols, C_API_PREDICT_LEAF_INDEX), d3.rows);
      AssertAllClose(h.PredictCpu(d3.x, d3.rows, d3.cols), c.PredictCpu(d3.x, d3.rows, d3.cols), 1e-12, 1e-12);
      EXPECT_EQ(h.TreeNumLeaves(), c.TreeNumLeaves());
    }
  }
  {
    const Matrix base = MakeBaseData();
    const std::string sel_q = std::string("num_leaves=31 max_depth=10 ") + kQuant16 + " cuda_plan=auto";
    const Model sv = Model::Train(DuplicateTarget(base, 2), VectorParams(2, sel_q), 20);
    const Model ss = Model::Train(ScalarOf(base), ScalarParams(sel_q), 20);
    EXPECT_EQ(sv.PredictCpu(base.x, base.rows, base.cols, C_API_PREDICT_LEAF_INDEX),
              ss.PredictCpu(base.x, base.rows, base.cols, C_API_PREDICT_LEAF_INDEX));
    AssertVectorMatchesScalar(sv.PredictCpu(base.x, base.rows, base.cols), ss.PredictCpu(base.x, base.rows, base.cols),
                              base.rows, 2);
  }
}

TEST_F(VectorLeafCudaOnCard, TargetsSweepAndMissingAndTiesAndCompact) {
  for (int t : {2, 4, 5, 8, 16}) {
    std::mt19937 rng(20261128 + t);
    std::normal_distribution<double> n(0.0, 1.0);
    constexpr int32_t kR = 4000, kC = 16;
    Matrix data{kR, kC, std::vector<double>(static_cast<size_t>(kR) * kC), {}, t};
    std::vector<std::vector<float>> cols(t, std::vector<float>(kR));
    for (int32_t r = 0; r < kR; ++r) {
      double* row = data.x.data() + static_cast<size_t>(r) * kC;
      for (int32_t c = 0; c < kC; ++c) row[c] = n(rng);
      const double base = 2.0 * row[0] - 1.5 * row[3] + (row[5] > 0.2 ? 1.0 : -1.0);
      for (int k = 0; k < t; ++k) {
        cols[k][r] = static_cast<float>((base + 0.5 * row[(k + 1) % kC] + 0.05 * n(rng)) * (1.0 + 0.25 * k));
      }
    }
    data.y = StackColMajor(cols);
    for (const std::string mode : {"fp64", "q16", "q32"}) {
      SCOPED_TRACE("T=" + std::to_string(t) + " " + mode);
      std::string extra = "num_leaves=15 max_depth=4 lambda_l2=1.0";
      if (mode == "q16") extra += std::string(" ") + kQuant16;
      if (mode == "q32") extra += std::string(" ") + kQuant32;
      const Model h = Model::Train(data, VectorParams(t, extra + " cuda_plan=auto"), 12);
      const Model c = Model::Train(data, VectorParams(t, extra + " cuda_plan=auto,hybrid:off"), 12);
      const auto hp = h.PredictCpu(data.x, kR, kC);
      for (double v : hp) EXPECT_TRUE(std::isfinite(v));
      for (int k = 0; k < t; ++k) {
        EXPECT_LT(MeanSq(hp, data.y, kR, t, k), 0.35 * Variance(data.y, kR, k));
      }
      AssertSameLeafPartition(h.PredictCpu(data.x, kR, kC, C_API_PREDICT_LEAF_INDEX),
                              c.PredictCpu(data.x, kR, kC, C_API_PREDICT_LEAF_INDEX), kR);
      const double tol = mode == "fp64" ? 1e-9 : 1e-12;
      AssertAllClose(hp, c.PredictCpu(data.x, kR, kC), tol, tol);
    }
  }
  // feature_fraction compact tasks
  const Matrix d8 = MakeMultiTargetLabels(8, 20261201);
  for (const std::string mode : {"fp64", "q16"}) {
    std::string extra = "num_leaves=15 max_depth=4 feature_fraction=0.5 feature_fraction_seed=19";
    if (mode == "q16") extra += std::string(" ") + kQuant16;
    const Model h = Model::Train(d8, VectorParams(8, extra + " cuda_plan=auto"), 12);
    const Model c = Model::Train(d8, VectorParams(8, extra + " cuda_plan=auto,hybrid:off"), 12);
    AssertSameLeafPartition(h.PredictCpu(d8.x, d8.rows, d8.cols, C_API_PREDICT_LEAF_INDEX),
                            c.PredictCpu(d8.x, d8.rows, d8.cols, C_API_PREDICT_LEAF_INDEX), d8.rows);
    const double tol = mode == "fp64" ? 1e-9 : 1e-12;
    AssertAllClose(h.PredictCpu(d8.x, d8.rows, d8.cols), c.PredictCpu(d8.x, d8.rows, d8.cols), tol, tol);
  }
  // categorical many targets (T=5, 16)
  for (int t : {5, 16}) {
    SCOPED_TRACE("cat many T=" + std::to_string(t));
    const auto [cat, ds_extra] = MakeCatData(20261131 + t);
    const Matrix cdup = DuplicateTarget(cat, t);
    const Model h = Model::Train(cdup, VectorParams(t, "max_depth=4 lambda_l2=1.0 cuda_plan=auto"), 12, ds_extra);
    const Model c =
        Model::Train(cdup, VectorParams(t, "max_depth=4 lambda_l2=1.0 cuda_plan=auto,hybrid:off"), 12, ds_extra);
    const Model s = Model::Train(ScalarOf(cat), ScalarParams("max_depth=4 lambda_l2=1.0 cuda_plan=auto,hybrid:off"),
                                 12, ds_extra);
    AssertSameLeafPartition(h.PredictCpu(cat.x, cat.rows, cat.cols, C_API_PREDICT_LEAF_INDEX),
                            c.PredictCpu(cat.x, cat.rows, cat.cols, C_API_PREDICT_LEAF_INDEX), cat.rows);
    const auto hp = h.PredictCpu(cat.x, cat.rows, cat.cols);
    const auto cp = c.PredictCpu(cat.x, cat.rows, cat.cols);
    const auto sp = s.PredictCpu(cat.x, cat.rows, cat.cols);
    AssertAllClose(hp, cp, 1e-9, 1e-9);
    EXPECT_EQ(c.PredictCpu(cat.x, cat.rows, cat.cols, C_API_PREDICT_LEAF_INDEX),
              s.PredictCpu(cat.x, cat.rows, cat.cols, C_API_PREDICT_LEAF_INDEX));
    AssertVectorMatchesScalar(cp, sp, cat.rows, t);
    EXPECT_GT(SumNumCat(c.Text()), 0);
  }
}

TEST_F(VectorLeafCudaOnCard, NanZeroMissingTiesAndPlateau) {
  // na_missing_head and zero_as_missing across fp64, q16, q32 (T=5, 16)
  for (int t : {5, 16}) {
    std::mt19937 rng(20261129 + t);
    std::normal_distribution<double> n(0.0, 1.0);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr int32_t kR = 4000, kC = 12;
    Matrix m{kR, kC, std::vector<double>(kR * kC), {}, t};
    std::vector<std::vector<float>> cols(t, std::vector<float>(kR));
    for (int32_t r = 0; r < kR; ++r) {
      double* row = m.x.data() + static_cast<size_t>(r) * kC;
      for (int32_t c = 0; c < kC; ++c) {
        double v = n(rng);
        if (c < 6 && u(rng) < 0.6) v = 0.0;
        if (u(rng) < 0.1) v = nan;
        row[c] = v;
      }
      const double c0 = std::isnan(row[0]) ? -2.0 : row[0];
      const double c6 = std::isnan(row[6]) ? 1.5 : row[6];
      const double base = 1.8 * c0 - 1.2 * c6 + (std::isnan(row[1]) ? 1.2 : -0.4);
      for (int k = 0; k < t; ++k) {
        const double xk = std::isnan(row[(k + 2) % kC]) ? 0.0 : row[(k + 2) % kC];
        cols[k][r] = static_cast<float>((base + 0.3 * xk + 0.05 * n(rng)) * (1.0 + 0.2 * k));
      }
    }
    m.y = StackColMajor(cols);
    for (const std::string mode : {"fp64", "q16", "q32"}) {
      for (bool zam : {false, true}) {
        std::string extra = std::string("num_leaves=15 max_depth=4 lambda_l2=0.5 zero_as_missing=") +
                            (zam ? "true" : "false");
        if (mode == "q16") extra += std::string(" ") + kQuant16;
        if (mode == "q32") extra += std::string(" ") + kQuant32;
        const Model h = Model::Train(m, VectorParams(t, extra + " cuda_plan=auto"), 10);
        const Model c = Model::Train(m, VectorParams(t, extra + " cuda_plan=auto,hybrid:off"), 10);
        AssertSameLeafPartition(h.PredictCpu(m.x, kR, kC, C_API_PREDICT_LEAF_INDEX),
                                c.PredictCpu(m.x, kR, kC, C_API_PREDICT_LEAF_INDEX), kR);
        const double tol = mode == "fp64" ? 1e-9 : 1e-12;
        AssertAllClose(h.PredictCpu(m.x, kR, kC), c.PredictCpu(m.x, kR, kC), tol, tol);
      }
    }
  }
  // Exact tie-breaking on duplicate/constant columns and lambda_l2 (T=5, 16)
  for (int t : {5, 16}) {
    std::mt19937 rng(20261130 + t);
    std::normal_distribution<double> n(0.0, 1.0);
    constexpr int32_t kR = 3000, kC = 9;
    Matrix m{kR, kC, std::vector<double>(kR * kC), {}, t};
    std::vector<float> y0(kR);
    for (int32_t r = 0; r < kR; ++r) {
      const double f0 = n(rng), f1 = n(rng);
      double* row = m.x.data() + static_cast<size_t>(r) * kC;
      row[0] = row[1] = f0;
      row[2] = row[3] = f1;
      row[4] = 0.0;
      for (int32_t c = 5; c < kC; ++c) row[c] = n(rng);
      y0[r] = static_cast<float>(2.0 * f0 - 1.5 * f1 + (f0 > 0.0 ? 0.8 : -0.8) + 0.05 * n(rng));
    }
    m.y = StackColMajor(std::vector<std::vector<float>>(t, y0));
    Matrix sm_data{kR, kC, m.x, y0, 1};
    for (const std::string l2 : {"0.0", "1.0", "10.0"}) {
      for (const std::string mode : {"fp64", "q16"}) {
        SCOPED_TRACE("ties T=" + std::to_string(t) + " l2=" + l2 + " " + mode);
        std::string extra = "num_leaves=15 max_depth=4 lambda_l2=" + l2 + " cuda_plan=auto,hybrid:off";
        if (mode == "q16") extra += std::string(" ") + kQuant16;
        const Model vm = Model::Train(m, VectorParams(t, extra), 12);
        const Model sc = Model::Train(sm_data, ScalarParams(extra), 12);
        EXPECT_EQ(vm.PredictCpu(m.x, kR, kC, C_API_PREDICT_LEAF_INDEX),
                  sc.PredictCpu(m.x, kR, kC, C_API_PREDICT_LEAF_INDEX));
        AssertVectorMatchesScalar(vm.PredictCpu(m.x, kR, kC), sc.PredictCpu(m.x, kR, kC), kR, t);
      }
    }
  }
  // Plateau many-survivors tie-breaking (T=8)
  for (int mb : {31, 63, 255}) {
    std::mt19937 rng(20261212 + mb);
    std::normal_distribution<double> n(0.0, 1.0);
    std::uniform_int_distribution<int> grid(0, 59);
    constexpr int32_t kR = 2400, kC = 5;
    Matrix m{kR, kC, std::vector<double>(kR * kC), {}, 8};
    std::vector<float> y0(kR);
    for (int32_t r = 0; r < kR; ++r) {
      const double x0 = -3.0 + 6.0 * grid(rng) / 59.0;
      double* row = m.x.data() + static_cast<size_t>(r) * kC;
      row[0] = row[1] = x0;
      for (int32_t c = 2; c < kC; ++c) row[c] = n(rng);
      y0[r] = static_cast<float>(x0 < -1.0 ? -2.0 : (x0 > 1.0 ? 2.0 : 0.0));
    }
    m.y = StackColMajor(std::vector<std::vector<float>>(8, y0));
    Matrix sm_data{kR, kC, m.x, y0, 1};
    for (const std::string mode : {"fp64", "q16", "q32"}) {
      SCOPED_TRACE("plateau mb=" + std::to_string(mb) + " " + mode);
      std::string extra =
          "max_bin=" + std::to_string(mb) + " min_data_in_bin=1 num_leaves=15 max_depth=4 lambda_l2=0.0";
      if (mode == "q16") extra += std::string(" ") + kQuant16;
      if (mode == "q32") extra += std::string(" ") + kQuant32;
      const Model vh0 = Model::Train(m, VectorParams(8, extra + " cuda_plan=auto"), 4);
      const Model vc0 = Model::Train(m, VectorParams(8, extra + " cuda_plan=auto,hybrid:off"), 4);
      AssertSameLeafPartition(vh0.PredictCpu(m.x, kR, kC, C_API_PREDICT_LEAF_INDEX),
                              vc0.PredictCpu(m.x, kR, kC, C_API_PREDICT_LEAF_INDEX), kR);
      const double tol = mode == "fp64" ? 1e-9 : 1e-12;
      AssertAllClose(vh0.PredictCpu(m.x, kR, kC), vc0.PredictCpu(m.x, kR, kC), tol, tol);
      const Model vh = Model::Train(m, VectorParams(8, extra + " min_gain_to_split=8e-5 cuda_plan=auto"), 6);
      const Model vc = Model::Train(m, VectorParams(8, extra + " min_gain_to_split=8e-5 cuda_plan=auto,hybrid:off"), 6);
      const Model sc =
          Model::Train(sm_data, ScalarParams(extra + " min_gain_to_split=1e-5 cuda_plan=auto,hybrid:off"), 6);
      AssertSameLeafPartition(vh.PredictCpu(m.x, kR, kC, C_API_PREDICT_LEAF_INDEX),
                              vc.PredictCpu(m.x, kR, kC, C_API_PREDICT_LEAF_INDEX), kR);
      AssertAllClose(vh.PredictCpu(m.x, kR, kC), vc.PredictCpu(m.x, kR, kC), tol, tol);
      EXPECT_EQ(vc.PredictCpu(m.x, kR, kC, C_API_PREDICT_LEAF_INDEX),
                sc.PredictCpu(m.x, kR, kC, C_API_PREDICT_LEAF_INDEX));
      AssertVectorMatchesScalar(vc.PredictCpu(m.x, kR, kC), sc.PredictCpu(m.x, kR, kC), kR, 8);
    }
  }
  // Missing values across warp tiers (max_bin=15, 63, 255; T=2, 8, 16; fp64, q16, q32 -> 27 combinations)
  for (int mb : {15, 63, 255}) {
    for (int t : {2, 8, 16}) {
      std::mt19937 rng(20261214 + mb + t);
      std::normal_distribution<double> n(0.0, 1.0);
      std::uniform_real_distribution<double> u(0.0, 1.0);
      const double nan = std::numeric_limits<double>::quiet_NaN();
      constexpr int32_t kR = 2400, kC = 8;
      Matrix m{kR, kC, std::vector<double>(kR * kC), {}, t};
      std::vector<float> y0(kR);
      for (int32_t r = 0; r < kR; ++r) {
        double* row = m.x.data() + static_cast<size_t>(r) * kC;
        for (int32_t c = 0; c < kC; ++c) {
          double v = n(rng);
          if (c < 4 && u(rng) < 0.55) v = 0.0;
          if (u(rng) < 0.12) v = nan;
          row[c] = v;
        }
        const double x0 = std::isnan(row[0]) ? -1.5 : row[0];
        const double x4 = std::isnan(row[4]) ? 1.2 : row[4];
        y0[r] = static_cast<float>(1.6 * x0 - 1.1 * x4 + 0.05 * n(rng));
      }
      m.y = StackColMajor(std::vector<std::vector<float>>(t, y0));
      Matrix sm_data{kR, kC, m.x, y0, 1};
      for (const std::string mode : {"fp64", "q16", "q32"}) {
        for (bool zam : {false, true}) {
          SCOPED_TRACE("missing mb=" + std::to_string(mb) + " T=" + std::to_string(t) + " " + mode +
                       " zam=" + (zam ? "1" : "0"));
          std::string extra = "max_bin=" + std::to_string(mb) +
                              " num_leaves=15 max_depth=4 lambda_l2=0.5 zero_as_missing=" +
                              (zam ? "true" : "false");
          if (mode == "q16") extra += std::string(" ") + kQuant16;
          if (mode == "q32") extra += std::string(" ") + kQuant32;
          const Model vh = Model::Train(m, VectorParams(t, extra + " cuda_plan=auto"), 5);
          const Model vc = Model::Train(m, VectorParams(t, extra + " cuda_plan=auto,hybrid:off"), 5);
          const Model sc = Model::Train(sm_data, ScalarParams(extra + " cuda_plan=auto,hybrid:off"), 5);
          AssertSameLeafPartition(vh.PredictCpu(m.x, kR, kC, C_API_PREDICT_LEAF_INDEX),
                                  vc.PredictCpu(m.x, kR, kC, C_API_PREDICT_LEAF_INDEX), kR);
          EXPECT_EQ(vc.PredictCpu(m.x, kR, kC, C_API_PREDICT_LEAF_INDEX),
                    sc.PredictCpu(m.x, kR, kC, C_API_PREDICT_LEAF_INDEX));
          const double tol = mode == "fp64" ? 1e-9 : 1e-12;
          AssertAllClose(vh.PredictCpu(m.x, kR, kC), vc.PredictCpu(m.x, kR, kC), tol, tol);
        }
      }
    }
  }
}

TEST_F(VectorLeafCudaOnCard, Quantized257BinNaMissingHead) {
  std::mt19937 rng(20261202);
  std::normal_distribution<double> n(0.0, 0.02);
  std::vector<double> xf;
  xf.insert(xf.end(), 1200, 0.0);
  for (int v = 1; v < 256; ++v) xf.insert(xf.end(), 6, static_cast<double>(v));
  xf.insert(xf.end(), 300, std::numeric_limits<double>::quiet_NaN());
  std::shuffle(xf.begin(), xf.end(), rng);
  const int32_t rows = static_cast<int32_t>(xf.size());
  std::vector<float> y0(rows);
  for (int32_t r = 0; r < rows; ++r) {
    const double base = std::isnan(xf[r]) ? -1.5 : (xf[r] == 0.0 ? 2.0 : (xf[r] == 255.0 ? 25.0 : -0.5));
    y0[r] = static_cast<float>(base + n(rng));
  }
  const std::vector<float> scales = {1.0f, 2.0f, 4.0f, 8.0f};
  std::vector<std::vector<float>> cols(4, std::vector<float>(rows));
  for (int t = 0; t < 4; ++t) {
    for (int32_t r = 0; r < rows; ++r) cols[t][r] = y0[r] * scales[t];
  }
  Matrix data{rows, 1, xf, StackColMajor(cols), 4};
  Matrix sdata{rows, 1, xf, y0, 1};
  const std::string common =
      "max_bin=257 min_data_in_bin=1 bin_construct_sample_cnt=100000 num_leaves=7 max_depth=3 "
      "min_data_in_leaf=20 learning_rate=1.0 lambda_l2=0.0 ";
  {
    DatasetHandle check_ds = nullptr;
    const std::string check_p = VectorParams(4, common + kQuant16);
    CAPI_OK(FLC_DatasetCreateFromMat(xf.data(), C_API_DTYPE_FLOAT64, rows, 1, 1, check_p.c_str(), nullptr, &check_ds));
    int num_bin = 0;
    const int rc = FLC_DatasetGetFeatureNumBin(check_ds, 0, &num_bin);
    FLC_DatasetFree(check_ds);
    ASSERT_EQ(rc, 0) << FLC_GetLastError();
    ASSERT_EQ(num_bin, 257);
  }
  for (const char* qp : {kQuant16, kQuant32}) {
    const Model vh = Model::Train(data, VectorParams(4, common + qp + " cuda_plan=auto"), 1);
    const Model vc = Model::Train(data, VectorParams(4, common + qp + " cuda_plan=auto,hybrid:off"), 1);
    const Model sc =
        Model::Train(sdata, ScalarParams(common + qp + " cuda_plan=auto,hybrid:off,robust_scale:off"), 1);
    const auto sp = sc.PredictCpu(xf, rows, 1);
    for (const Model* v : {&vh, &vc}) {
      const auto vp = v->PredictCpu(xf, rows, 1);
      for (int32_t r = 0; r < rows; ++r) {
        EXPECT_NEAR(vp[r * 4 + 0], sp[r], 1e-9 + 1e-9 * std::abs(sp[r]));
        for (int t = 0; t < 4; ++t) {
          EXPECT_NEAR(vp[r * 4 + t], scales[t] * vp[r * 4 + 0], 1e-9 + 1e-9 * std::abs(scales[t] * vp[r * 4 + 0]));
        }
      }
    }
  }
}

TEST_F(VectorLeafCudaOnCard, DistinctTargetsExactMeansAndPermutation) {
  std::mt19937 rng(20261203);
  std::normal_distribution<double> n(0.0, 1.0);
  constexpr int32_t kR = 4000, kC = 12;
  constexpr int kT = 8;
  Matrix m{kR, kC, std::vector<double>(kR * kC), {}, kT};
  std::vector<std::vector<float>> cols(kT, std::vector<float>(kR));
  for (int32_t r = 0; r < kR; ++r) {
    double* row = m.x.data() + static_cast<size_t>(r) * kC;
    for (int32_t c = 0; c < kC; ++c) row[c] = n(rng);
    for (int t = 0; t < kT; ++t) {
      const double sign = (t % 2 == 0) ? 1.0 : -1.0;
      const double scale = 0.5 + 1.5 * t;
      const double sig =
          sign * (1.8 * row[t % kC] - 1.1 * row[(t + 3) % kC] + (row[(t + 5) % kC] > 0.0 ? 1.0 : -1.0)) + 0.05 * n(rng);
      cols[t][r] = static_cast<float>(scale * sig);
    }
  }
  m.y = StackColMajor(cols);
  const std::vector<int> perm = {5, 1, 2, 3, 4, 0, 6, 7};
  std::vector<std::vector<float>> pcols(kT);
  for (int t = 0; t < kT; ++t) pcols[t] = cols[perm[t]];
  Matrix pm{kR, kC, m.x, StackColMajor(pcols), kT};

  for (const std::string mode : {"fp64", "q16", "q32"}) {
    std::string extra = "num_leaves=15 max_depth=4 min_data_in_leaf=20 learning_rate=1.0 lambda_l2=0.0 cuda_plan=auto";
    if (mode == "q16") extra += std::string(" ") + kQuant16;
    if (mode == "q32") extra += std::string(" ") + kQuant32;
    const Model bm = Model::Train(m, VectorParams(kT, extra), 1);
    const auto leaf = bm.PredictCpu(m.x, kR, kC, C_API_PREDICT_LEAF_INDEX);
    const auto pred = bm.PredictCpu(m.x, kR, kC);
    std::map<int, std::vector<double>> sum;
    std::map<int, int> cnt;
    for (int32_t r = 0; r < kR; ++r) {
      const int l = static_cast<int>(leaf[r]);
      if (!sum.count(l)) sum[l].assign(kT, 0.0);
      ++cnt[l];
      for (int t = 0; t < kT; ++t) sum[l][t] += m.y[static_cast<size_t>(t) * kR + r];
    }
    std::vector<double> stds(kT);
    for (int t = 0; t < kT; ++t) stds[t] = std::sqrt(Variance(m.y, kR, t));
    for (int32_t r = 0; r < kR; ++r) {
      const int l = static_cast<int>(leaf[r]);
      for (int t = 0; t < kT; ++t) {
        const double mean = sum[l][t] / cnt[l];
        if (mode == "fp64") {
          EXPECT_NEAR(pred[r * kT + t], mean, 1e-10 + 1e-10 * std::abs(mean));
        } else {
          EXPECT_LT(std::abs(pred[r * kT + t] - mean), 0.08 * stds[t] + 1e-6);
        }
      }
    }
    const Model sm = Model::Train(pm, VectorParams(kT, extra), 1);
    AssertSameLeafPartition(leaf, sm.PredictCpu(m.x, kR, kC, C_API_PREDICT_LEAF_INDEX), kR);
    const auto sp = sm.PredictCpu(m.x, kR, kC);
    const double tol = mode == "fp64" ? 1e-10 : 1e-12;
    for (int32_t r = 0; r < kR; ++r) {
      for (int t = 0; t < kT; ++t) {
        EXPECT_NEAR(sp[r * kT + t], pred[r * kT + perm[t]], tol + tol * std::abs(pred[r * kT + perm[t]]));
      }
    }
  }
}

TEST_F(VectorLeafCudaOnCard, MaxBinMinGainPlateauExtremeAndMissing) {
  // Max bin tiers
  for (int mb : {15, 31, 63, 127, 255}) {
    std::mt19937 rng(20261210 + mb);
    std::normal_distribution<double> n(0.0, 1.0);
    Matrix m{3000, 10, std::vector<double>(30000), {}, 8};
    std::vector<float> y0(3000);
    for (int32_t r = 0; r < 3000; ++r) {
      double* row = m.x.data() + static_cast<size_t>(r) * 10;
      for (int32_t c = 0; c < 10; ++c) row[c] = n(rng);
      y0[r] = static_cast<float>(2.0 * row[0] - 1.4 * row[3] + (row[5] > 0.2 ? 1.0 : -1.0) +
                                 0.5 * row[7] * row[1] + 0.05 * n(rng));
    }
    m.y = StackColMajor(std::vector<std::vector<float>>(8, y0));
    Matrix sm_data{3000, 10, m.x, y0, 1};
    for (const std::string mode : {"fp64", "q16", "q32"}) {
      SCOPED_TRACE("max_bin=" + std::to_string(mb) + " " + mode);
      std::string extra = "max_bin=" + std::to_string(mb) + " num_leaves=15 max_depth=4 lambda_l2=1.0";
      if (mode == "q16") extra += std::string(" ") + kQuant16;
      if (mode == "q32") extra += std::string(" ") + kQuant32;
      const Model vh = Model::Train(m, VectorParams(8, extra + " cuda_plan=auto"), 8);
      const Model vc = Model::Train(m, VectorParams(8, extra + " cuda_plan=auto,hybrid:off"), 8);
      const Model sc = Model::Train(sm_data, ScalarParams(extra + " cuda_plan=auto,hybrid:off"), 8);
      AssertSameLeafPartition(vh.PredictCpu(m.x, 3000, 10, C_API_PREDICT_LEAF_INDEX),
                              vc.PredictCpu(m.x, 3000, 10, C_API_PREDICT_LEAF_INDEX), 3000);
      EXPECT_EQ(vc.PredictCpu(m.x, 3000, 10, C_API_PREDICT_LEAF_INDEX),
                sc.PredictCpu(m.x, 3000, 10, C_API_PREDICT_LEAF_INDEX));
      const double tol = mode == "fp64" ? 1e-9 : 1e-12;
      const auto vhp = vh.PredictCpu(m.x, 3000, 10);
      const auto vcp = vc.PredictCpu(m.x, 3000, 10);
      AssertAllClose(vhp, vcp, tol, tol);
      AssertVectorMatchesScalar(vcp, sc.PredictCpu(m.x, 3000, 10), 3000, 8);
    }
  }
  // Min-gain partial pruning (scalar 5.0) and zero survivors (scalar 1e9) across max_bin and precision modes.
  for (int mb : {15, 63, 255}) {
    std::mt19937 rng(20261211 + mb);
    std::normal_distribution<double> n(0.0, 1.0);
    Matrix m{2500, 8, std::vector<double>(20000), {}, 4};
    std::vector<float> y0(2500);
    for (int32_t r = 0; r < 2500; ++r) {
      double* row = m.x.data() + static_cast<size_t>(r) * 8;
      for (int32_t c = 0; c < 8; ++c) row[c] = n(rng);
      y0[r] = static_cast<float>(1.5 * row[0] - 0.9 * row[2] + 0.05 * n(rng));
    }
    m.y = StackColMajor(std::vector<std::vector<float>>(4, y0));
    Matrix sm_data{2500, 8, m.x, y0, 1};
    for (const std::string mode : {"fp64", "q16", "q32"}) {
      for (double scalar_mg : {5.0, 1e9}) {
        SCOPED_TRACE("min_gain mb=" + std::to_string(mb) + " " + mode + " mg=" + std::to_string(scalar_mg));
        std::ostringstream mg_s, mg_v;
        mg_s << scalar_mg;
        mg_v << (scalar_mg * 4.0);
        std::string base_extra = "max_bin=" + std::to_string(mb) + " num_leaves=15 max_depth=4 lambda_l2=2.0";
        if (mode == "q16") base_extra += std::string(" ") + kQuant16;
        if (mode == "q32") base_extra += std::string(" ") + kQuant32;
        const std::string ve = base_extra + " min_gain_to_split=" + mg_v.str();
        const std::string se = base_extra + " min_gain_to_split=" + mg_s.str();
        const Model vh = Model::Train(m, VectorParams(4, ve + " cuda_plan=auto"), 6);
        const Model vc = Model::Train(m, VectorParams(4, ve + " cuda_plan=auto,hybrid:off"), 6);
        const Model sc = Model::Train(sm_data, ScalarParams(se + " cuda_plan=auto,hybrid:off"), 6);
        AssertSameLeafPartition(vh.PredictCpu(m.x, 2500, 8, C_API_PREDICT_LEAF_INDEX),
                                vc.PredictCpu(m.x, 2500, 8, C_API_PREDICT_LEAF_INDEX), 2500);
        const auto vhp = vh.PredictCpu(m.x, 2500, 8);
        const auto vcp = vc.PredictCpu(m.x, 2500, 8);
        if (scalar_mg >= 1e8) {
          const std::vector<int> leaves = vh.TreeNumLeaves();
          ASSERT_FALSE(leaves.empty());
          for (int nl : leaves) EXPECT_EQ(nl, 1);
          EXPECT_EQ(vh.TreeInfoJson(), vc.TreeInfoJson());
          AssertBitEqual(vhp, vcp);
        } else {
          int max_nl = 0;
          for (int nl : vc.TreeNumLeaves()) max_nl = std::max(max_nl, nl);
          EXPECT_GT(max_nl, 1);
          EXPECT_EQ(vc.PredictCpu(m.x, 2500, 8, C_API_PREDICT_LEAF_INDEX),
                    sc.PredictCpu(m.x, 2500, 8, C_API_PREDICT_LEAF_INDEX));
          const auto scp = sc.PredictCpu(m.x, 2500, 8);
          AssertVectorMatchesScalar(vhp, scp, 2500, 4);
          AssertVectorMatchesScalar(vcp, scp, 2500, 4);
        }
      }
    }
  }
  // Extreme gradient scales across max_bin=15 and 255
  for (double scale : {1e-12, 1e13}) {
    for (int mb : {15, 255}) {
      SCOPED_TRACE("scale=" + std::to_string(scale) + " mb=" + std::to_string(mb));
      std::mt19937 rng(20261213 + mb);
      std::normal_distribution<double> n(0.0, 1.0);
      Matrix m{2000, 6, std::vector<double>(12000), {}, 4};
      std::vector<float> y0(2000);
      for (int32_t r = 0; r < 2000; ++r) {
        double* row = m.x.data() + static_cast<size_t>(r) * 6;
        for (int32_t c = 0; c < 6; ++c) row[c] = n(rng);
        y0[r] = static_cast<float>((2.0 * row[0] - 1.5 * row[2] + (row[4] > 0.0 ? 1.0 : -1.0)) * scale);
      }
      m.y = StackColMajor(std::vector<std::vector<float>>(4, y0));
      Matrix sm_data{2000, 6, m.x, y0, 1};
      const std::string extra = "max_bin=" + std::to_string(mb) + " max_depth=4 lambda_l2=1.0";
      const Model vh = Model::Train(m, VectorParams(4, extra + " cuda_plan=auto"), 5);
      const Model vc = Model::Train(m, VectorParams(4, extra + " cuda_plan=auto,hybrid:off"), 5);
      const Model sc = Model::Train(sm_data, ScalarParams(extra + " cuda_plan=auto,hybrid:off"), 5);
      AssertSameLeafPartition(vh.PredictCpu(m.x, 2000, 6, C_API_PREDICT_LEAF_INDEX),
                              vc.PredictCpu(m.x, 2000, 6, C_API_PREDICT_LEAF_INDEX), 2000);
      EXPECT_EQ(vc.PredictCpu(m.x, 2000, 6, C_API_PREDICT_LEAF_INDEX),
                sc.PredictCpu(m.x, 2000, 6, C_API_PREDICT_LEAF_INDEX));
      AssertVectorMatchesScalar(vc.PredictCpu(m.x, 2000, 6), sc.PredictCpu(m.x, 2000, 6), 2000, 4, 1e-9,
                                1e-9 * scale);
    }
  }
}

TEST_F(VectorLeafCudaOnCard, PredictExactParityTargetsBatchesMissingCatWideAndSlicing) {
  const Matrix base_data = MakeMultiTargetLabels(4, 20261212);
  const Model base_model = Model::Train(base_data, VectorParams(4, "num_leaves=31"), 70);
  const std::string base_text = base_model.Text();

  for (int num_output : {2, 3, 4, 8, 12, 16, 32, 40, 64, 100, 130, 300}) {
    SCOPED_TRACE("num_output=" + std::to_string(num_output));
    const Model m = (num_output == 4) ? Model::FromString(base_text)
                                      : Model::FromString(WidenVectorModel(base_text, 4, num_output));
    std::mt19937 rng(20261211 + num_output);
    std::normal_distribution<double> n(0.0, 1.0);
    std::vector<double> x(static_cast<size_t>(5000) * kNFeatures);
    for (double& v : x) v = n(rng);
    InjectSpecialValues(&x, 5000, kNFeatures, &rng);
    for (bool f32 : {true, false}) {
      for (int32_t nr : {1, 7, 64, 5000}) {
        AssertCudaMatchesCpuExact(m, x, nr, kNFeatures, 0, -1, "", f32, false);
      }
      AssertCudaMatchesCpuExact(m, x, 513, kNFeatures, 0, -1, "", f32, true);
    }
  }

  // Missing modes
  {
    std::mt19937 rng(20261213);
    std::normal_distribution<double> n(0.0, 1.0);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Matrix m{2000, 12, std::vector<double>(24000), {}, 2};
    std::vector<float> y0(2000), y1(2000);
    for (int32_t r = 0; r < 2000; ++r) {
      double* row = m.x.data() + static_cast<size_t>(r) * 12;
      for (int32_t c = 0; c < 12; ++c) {
        double v = n(rng);
        if (u(rng) < 0.15) v = 0.0;
        if (u(rng) < 0.10) v = nan;
        row[c] = v;
      }
      auto cl = [](double v) { return std::isnan(v) ? 0.0 : v; };
      y0[r] = static_cast<float>(1.5 * cl(row[0]) - cl(row[1]) + 0.05 * n(rng));
      y1[r] = static_cast<float>(-0.8 * cl(row[2]) + cl(row[3]) + 0.05 * n(rng));
    }
    m.y = StackColMajor({y0, y1});
    std::vector<double> xt(600 * 12);
    for (double& v : xt) v = n(rng);
    InjectSpecialValues(&xt, 600, 12, &rng);
    for (const std::string extra : {"", "zero_as_missing=true", "use_missing=false"}) {
      const Model bm = Model::Train(m, VectorParams(2, extra), 40);
      for (bool f32 : {true, false}) {
        AssertCudaMatchesCpuExact(bm, xt, 600, 12, 0, -1, "", f32, false);
        AssertCudaMatchesCpuExact(bm, xt, 17, 12, 0, -1, "", f32, false);
      }
    }
  }

  // Categorical predict parity
  {
    const auto [cat, ds_extra] = MakeCatData(20261214);
    const std::string ct = Model::Train(cat, VectorParams(2), 40, ds_extra).Text();
    std::mt19937 rng(20261215);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<double> xt(cat.x.begin(), cat.x.begin() + static_cast<size_t>(600) * cat.cols);
    for (int32_t r = 0; r < 600; ++r) {
      if (u(rng) < 0.05) xt[static_cast<size_t>(r) * cat.cols + kNFeatures] = std::numeric_limits<double>::quiet_NaN();
      if (u(rng) < 0.05) xt[static_cast<size_t>(r) * cat.cols + kNFeatures + 1] = -3.0;
    }
    for (int num_output : {4, 32, 64}) {
      const Model bm = Model::FromString(WidenVectorModel(ct, 2, num_output));
      for (bool f32 : {true, false}) {
        AssertCudaMatchesCpuExact(bm, xt, 600, cat.cols, 0, -1, "", f32, false);
        AssertCudaMatchesCpuExact(bm, xt, 33, cat.cols, 0, -1, "", f32, false);
      }
    }
  }

  // Wide unstaged (2000 cols)
  {
    std::mt19937 rng(20261216);
    std::normal_distribution<double> n(0.0, 1.0);
    constexpr int32_t kR = 800, kC = 2000;
    Matrix wm{kR, kC, std::vector<double>(static_cast<size_t>(kR) * kC), {}, 2};
    std::vector<float> y0(kR), y1(kR);
    for (int32_t r = 0; r < kR; ++r) {
      double* row = wm.x.data() + static_cast<size_t>(r) * kC;
      for (int32_t c = 0; c < kC; ++c) row[c] = n(rng);
      y0[r] = static_cast<float>(2.0 * row[0] - 1.5 * row[1995] + row[1999] + 0.05 * n(rng));
      y1[r] = static_cast<float>(-1.2 * row[500] + 1.8 * row[1998] + 0.05 * n(rng));
    }
    wm.y = StackColMajor({y0, y1});
    const std::string wt = Model::Train(wm, VectorParams(2, "num_leaves=15 min_data_in_leaf=10"), 30).Text();
    std::vector<double> xt(static_cast<size_t>(600) * kC);
    for (double& v : xt) v = n(rng);
    InjectSpecialValues(&xt, 600, kC, &rng);
    for (int num_output : {4, 32}) {
      const Model bm = Model::FromString(WidenVectorModel(wt, 2, num_output));
      AssertCudaMatchesCpuExact(bm, xt, 600, kC, 0, -1, "", true, false);
      AssertCudaMatchesCpuExact(bm, xt, 19, kC, 0, -1, "", true, false);
      AssertCudaMatchesCpuExact(bm, xt, 600, kC, 0, -1, "", false, false);
    }
  }

  // Slicing, shape check disabled, and single-leaf trees
  {
    const Matrix d8 = MakeMultiTargetLabels(8, 20261218);
    const Model sm = Model::Train(d8, VectorParams(8, "num_leaves=15"), 80);
    std::mt19937 rng(20261217);
    std::normal_distribution<double> n(0.0, 1.0);
    std::vector<double> xt(static_cast<size_t>(500) * kNFeatures);
    for (double& v : xt) v = n(rng);
    InjectSpecialValues(&xt, 500, kNFeatures, &rng);
    for (const auto& [st, num] :
         std::vector<std::pair<int, int>>{{0, 1}, {0, 15}, {0, 64}, {10, 50}, {75, 5}, {80, 0}, {100, 10}}) {
      AssertCudaMatchesCpuExact(sm, xt, 500, kNFeatures, st, num, "", true, false);
      AssertCudaMatchesCpuExact(sm, xt, 17, kNFeatures, st, num, "", true, false);
    }
    std::vector<double> x_fewer(static_cast<size_t>(500) * 4);
    for (int32_t r = 0; r < 500; ++r) {
      std::copy_n(xt.begin() + static_cast<size_t>(r) * kNFeatures, 4, x_fewer.begin() + static_cast<size_t>(r) * 4);
    }
    AssertCudaMatchesCpuExact(sm, x_fewer, 500, 4, 0, -1, "predict_disable_shape_check=true", true, false);
    std::vector<double> x_extra(static_cast<size_t>(500) * (kNFeatures + 5), 1.0);
    for (int32_t r = 0; r < 500; ++r) {
      std::copy_n(xt.begin() + static_cast<size_t>(r) * kNFeatures, kNFeatures,
                  x_extra.begin() + static_cast<size_t>(r) * (kNFeatures + 5));
    }
    AssertCudaMatchesCpuExact(sm, x_extra, 500, kNFeatures + 5, 0, -1, "predict_disable_shape_check=true", true, false);

    Matrix stump_d{200, kNFeatures, std::vector<double>(d8.x.begin(), d8.x.begin() + 200 * kNFeatures), {}, 8};
    std::vector<std::vector<float>> scols(8, std::vector<float>(200));
    for (int t = 0; t < 8; ++t) {
      std::copy_n(d8.y.begin() + static_cast<size_t>(t) * d8.rows, 200, scols[t].begin());
    }
    stump_d.y = StackColMajor(scols);
    const Model stumps = Model::Train(stump_d, VectorParams(8, "min_data_in_leaf=500"), 5);
    AssertCudaMatchesCpuExact(stumps, xt, 500, kNFeatures, 0, -1, "", true, false);
    AssertCudaMatchesCpuExact(stumps, xt, 11, kNFeatures, 0, -1, "", true, false);
  }
}

#else

TEST(VectorLeafCudaOnCard, DeviceChecks) { GTEST_SKIP() << "built without CUDA"; }

#endif  // USE_CUDA

}  // namespace
