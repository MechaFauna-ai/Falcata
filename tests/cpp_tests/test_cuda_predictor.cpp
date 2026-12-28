/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * The native CUDA predictor against the CPU predictor on every model kind, input layout and kernel shape.
 *
 * Both predictors route a float32 input with thresholds rounded down to float and see values with |x| <= 1e-35 as
 * zero, so leaf indices and feature contributions are bit-identical. Raw scores:
 * - deterministic=1 adds each output's leaf values in tree order, as the CPU predictor does: bit-identical;
 * - the default mode adds them in the canonical pairwise order (groups of 8 iterations in order from 0.0, then the
 *   complete binary tree over the groups). PairwiseReference builds that sum from the CPU predictor's per-iteration
 *   scores, and the default mode must equal it bit for bit, in every batch, layout and kernel shape.
 * Every comparison is exact unless it says otherwise. FALCATA_DEBUG predict_* switches are changed inside this
 * process; a booster made after the change has no packed device copy from before it.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/utils/json11.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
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

using json11_internal_lightgbm::Json;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
#ifdef USE_CUDA
using train_harness::ScopedSwitch;
constexpr double kInf = std::numeric_limits<double>::infinity();
#endif

/*! \brief A dense row-major matrix of doubles. */
struct Matrix {
  int rows = 0;
  int cols = 0;
  std::vector<double> v;

  Matrix() = default;
  Matrix(int r, int c) : rows(r), cols(c), v(static_cast<size_t>(r) * c, 0.0) {}
  double& at(int r, int c) { return v[static_cast<size_t>(r) * cols + c]; }
  double at(int r, int c) const { return v[static_cast<size_t>(r) * cols + c]; }

  /*! \brief Rows [first, first + count), every `step`-th of them. */
  Matrix Rows(int first, int count, int step = 1) const {
    Matrix out((count + step - 1) / step, cols);
    for (int r = 0; r < out.rows; ++r) {
      std::copy_n(v.begin() + static_cast<size_t>(first + r * step) * cols, cols,
                  out.v.begin() + static_cast<size_t>(r) * cols);
    }
    return out;
  }
  Matrix Head(int count) const { return Rows(0, std::min(count, rows)); }
  /*! \brief The first `n` columns; columns past the matrix's own repeat its first ones. */
  Matrix Cols(int n) const {
    Matrix out(rows, n);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < n; ++c) {
        out.at(r, c) = at(r, c % cols);
      }
    }
    return out;
  }
  Matrix Stack(const Matrix& below) const {
    Matrix out = *this;
    out.rows += below.rows;
    out.v.insert(out.v.end(), below.v.begin(), below.v.end());
    return out;
  }
};

/*! \brief A matrix as the C API takes it: element type and order. */
struct Layout {
  bool f32 = false;
  bool fortran = false;
};

#ifdef USE_CUDA
const std::vector<Layout> kLayouts = {{false, false}, {false, true}, {true, false}, {true, true}};
#endif

struct Buffer {
  std::vector<float> f;
  std::vector<double> d;
  int type = C_API_DTYPE_FLOAT64;
  const void* data() const {
    return type == C_API_DTYPE_FLOAT32 ? static_cast<const void*>(f.data()) : static_cast<const void*>(d.data());
  }
  size_t bytes() const { return f.size() * sizeof(float) + d.size() * sizeof(double); }
};

Buffer Arrange(const Matrix& x, const Layout& layout) {
  Buffer out;
  out.type = layout.f32 ? C_API_DTYPE_FLOAT32 : C_API_DTYPE_FLOAT64;
  for (size_t i = 0; i < x.v.size(); ++i) {
    const size_t outer = layout.fortran ? i % x.rows : i / x.cols;
    const size_t inner = layout.fortran ? i / x.rows : i % x.cols;
    const double value = x.at(static_cast<int>(outer), static_cast<int>(inner));
    if (layout.f32) {
      out.f.push_back(static_cast<float>(value));
    } else {
      out.d.push_back(value);
    }
  }
  return out;
}

/*! \brief Normal draws with `zero` and then `nan` shares of the cells replaced, and integer codes in `categorical`. */
Matrix Features(std::mt19937* rng, int rows, int cols, double nan = 0.1, double zero = 0.1,
                const std::vector<int>& categorical = {}) {
  std::normal_distribution<double> normal(0.0, 1.0);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  std::uniform_int_distribution<int> code(0, 39);
  Matrix x(rows, cols);
  for (double& value : x.v) {
    value = normal(*rng);
    if (uniform(*rng) < zero) {
      value = 0.0;
    }
    if (uniform(*rng) < nan) {
      value = kNaN;
    }
  }
  for (const int c : categorical) {
    for (int r = 0; r < rows; ++r) {
      x.at(r, c) = code(*rng);
      if (uniform(*rng) < 0.05) x.at(r, c) = kNaN;
      if (uniform(*rng) < 0.02) x.at(r, c) = -3;  // negative categories go right
    }
  }
  return x;
}

double Value(double v) { return std::isnan(v) ? 0.0 : v; }

/*! \brief Sum of the first `count` columns of each row, a missing value counting as zero. */
std::vector<float> SumOfColumns(const Matrix& x, int count) {
  std::vector<float> out;
  for (int r = 0; r < x.rows; ++r) {
    double sum = 0.0;
    for (int c = 0; c < std::min(count, x.cols); ++c) sum += Value(x.at(r, c));
    out.push_back(static_cast<float>(sum));
  }
  return out;
}

/*! \brief The class of each value: how many of the sorted cuts lie below it. */
std::vector<float> Digitize(const std::vector<float>& values, const std::vector<double>& quantiles) {
  std::vector<float> sorted = values;
  std::sort(sorted.begin(), sorted.end());
  std::vector<float> out;
  for (const float v : values) {
    float k = 0;
    for (const double q : quantiles) {
      k += v >= sorted[static_cast<size_t>(q * (sorted.size() - 1))] ? 1 : 0;
    }
    out.push_back(k);
  }
  return out;
}

template <typename F>
std::vector<float> Map(std::vector<float> values, F f) {
  for (float& v : values) v = static_cast<float>(f(v));
  return values;
}

std::string Base(const std::string& more, const std::string& device = "cpu") {
  // later keys do not override earlier ones: what a case sets comes first
  return more + " device_type=" + device +
         " verbosity=-1 num_leaves=15 min_data_in_leaf=5 learning_rate=0.3 seed=7 deterministic=true";
}

#define CAPI_OK(call)                                                      \
  do {                                                                     \
    if ((call) != 0) {                                                     \
      throw std::runtime_error(std::string(#call) + ": " + FLC_GetLastError()); \
    }                                                                      \
  } while (0)

/*! \brief A booster: trained on a matrix here, or read back from a model. */
class Model {
 public:
  Model(const std::string& params, const Matrix& x, const std::vector<float>& label, int rounds,
        const std::string& data_params = "", const std::vector<int32_t>& group = {}) {
    try {
      const std::string all = data_params.empty() ? params : data_params + " " + params;
      CAPI_OK(FLC_DatasetCreateFromMat(x.v.data(), C_API_DTYPE_FLOAT64, x.rows, x.cols, 1, all.c_str(), nullptr,
                                       &train_));
      // vector-leaf labels are one column per output
      CAPI_OK(FLC_DatasetSetField(train_, "label", label.data(), static_cast<int>(label.size()),
                                  C_API_DTYPE_FLOAT32));
      if (!group.empty()) {
        CAPI_OK(FLC_DatasetSetField(train_, "group", group.data(), static_cast<int>(group.size()), C_API_DTYPE_INT32));
      }
      CAPI_OK(FLC_BoosterCreate(train_, params.c_str(), &booster_));
      Update(rounds);
    } catch (...) {
      if (booster_ != nullptr) {
        FLC_BoosterFree(booster_);
        booster_ = nullptr;
      }
      if (train_ != nullptr) {
        FLC_DatasetFree(train_);
        train_ = nullptr;
      }
      throw;
    }
  }
  static std::unique_ptr<Model> FromString(const std::string& text) {
    std::unique_ptr<Model> model(new Model());
    int iterations = 0;
    CAPI_OK(FLC_BoosterLoadModelFromString(text.c_str(), &iterations, &model->booster_));
    return model;
  }
  ~Model() {
    if (booster_ != nullptr) {
      EXPECT_EQ(FLC_BoosterFree(booster_), 0) << FLC_GetLastError();
    }
    if (train_ != nullptr) {
      EXPECT_EQ(FLC_DatasetFree(train_), 0) << FLC_GetLastError();
    }
  }
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  BoosterHandle handle() const { return booster_; }
  void Update(int rounds) {
    int finished = 0;
    for (int i = 0; i < rounds; ++i) CAPI_OK(FLC_BoosterUpdateOneIter(booster_, &finished));
  }
  int Iterations() const {
    int out = 0;
    CAPI_OK(FLC_BoosterGetCurrentIteration(booster_, &out));
    return out;
  }
  int Outputs() const {
    int out = 0;
    CAPI_OK(FLC_BoosterNumModelPerIteration(booster_, &out));
    return out;
  }
  std::string Text() const {
    int64_t length = 0;
    CAPI_OK(FLC_BoosterSaveModelToString(booster_, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, 0, &length, nullptr));
    std::vector<char> text(static_cast<size_t>(length));
    CAPI_OK(FLC_BoosterSaveModelToString(booster_, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, length, &length,
                                         text.data()));
    return text.data();
  }
  /*! \brief The root node of every tree. */
  std::vector<Json> Trees() const {
    int64_t length = 0;
    CAPI_OK(FLC_BoosterDumpModel(booster_, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, 0, &length, nullptr));
    std::vector<char> text(static_cast<size_t>(length) + 1, '\0');
    CAPI_OK(FLC_BoosterDumpModel(booster_, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, length, &length, text.data()));
    std::string error;
    const Json dump = Json::parse(text.data(), &error);
    if (!error.empty()) throw std::runtime_error("model dump: " + error);
    std::vector<Json> roots;
    for (const Json& tree : dump["tree_info"].array_items()) roots.push_back(tree["tree_structure"]);
    return roots;
  }

 private:
  Model() = default;
  DatasetHandle train_ = nullptr;
  BoosterHandle booster_ = nullptr;
};

bool IsSplit(const Json& node) { return !node["split_index"].is_null(); }

struct Slice {
  int start = 0;
  int num = -1;
};

int64_t Length(const Model& model, int rows, int type, const Slice& s) {
  int64_t length = 0;
  CAPI_OK(FLC_BoosterCalcNumPredict(model.handle(), rows, type, s.start, s.num, &length));
  return length;
}

/*! \brief The CPU predictor on a host matrix. Leaf indices come back as doubles. */
std::vector<double> Cpu(const Model& model, const Matrix& x, int type, const Slice& s = {},
                        const std::string& params = "", const Layout& layout = {}) {
  const Buffer in = Arrange(x, layout);
  std::vector<double> out(static_cast<size_t>(Length(model, x.rows, type, s)));
  double none = 0.0;
  int64_t length = 0;
  CAPI_OK(FLC_BoosterPredictForMat(model.handle(), x.rows > 0 ? in.data() : &none, in.type, x.rows, x.cols,
                                   layout.fortran ? 0 : 1, type, s.start, s.num, params.c_str(), &length,
                                   out.empty() ? &none : out.data()));
  out.resize(static_cast<size_t>(length));
  return out;
}

#ifdef USE_CUDA
/*! \brief Parameters for the training labels of one model kind. */
struct Kind {
  std::string name;
  std::unique_ptr<Model> model;
  Matrix x;
};

std::vector<Kind> BuildZoo() {
  std::mt19937 rng(20261117);
  std::normal_distribution<float> noise(0.0f, 0.1f);
  const int n = 2000;
  const Matrix x = Features(&rng, n, 12);
  const std::vector<float> y = Map(SumOfColumns(x, 3), [&](float v) { return v + noise(rng); });
  const std::vector<float> yb = Map(y, [](float v) { return v > 0 ? 1 : 0; });
  const std::vector<float> yk = Digitize(y, {0.25, 0.5, 0.75});
  const Matrix xc = Features(&rng, n, 8, 0.1, 0.1, {1, 4});
  std::vector<float> yc;
  for (int r = 0; r < n; ++r) {
    yc.push_back(static_cast<float>(std::fmod(Value(xc.at(r, 1)), 3.0) + Value(xc.at(r, 0))));
  }
  Matrix filled = x;
  for (double& v : filled.v) v = Value(v);
  std::vector<Kind> zoo;
  const auto add = [&](const std::string& name, const std::string& params, const Matrix& data,
                       const std::vector<float>& label, const std::string& data_params = "") {
    zoo.push_back({name, std::make_unique<Model>(Base(params), data, label, 25, data_params), data});
  };
  add("regression", "objective=regression", x, y);
  add("regression_zero_missing", "objective=regression zero_as_missing=true", x, y);
  add("regression_no_missing", "objective=regression use_missing=false", x, y);
  add("binary", "objective=binary", x, yb);
  add("multiclass", "objective=multiclass num_class=4", x, yk);
  add("multiclassova", "objective=multiclassova num_class=4", x, yk);
  add("xentropy", "objective=cross_entropy", x, yb);
  add("poisson", "objective=poisson", x, Map(y, [](float v) { return std::abs(v); }));
  add("rf", "objective=regression boosting=rf bagging_fraction=0.5 bagging_freq=1", x, y);
  add("dart", "objective=regression boosting=dart", x, y);
  add("linear_tree", "objective=regression linear_tree=true", filled, y, "linear_tree=true");
  add("linear_tree_nan", "objective=regression linear_tree=true", x, y, "linear_tree=true");
  add("categorical", "objective=regression max_cat_to_onehot=1", xc, yc, "categorical_feature=1,4");
  add("categorical_onehot", "objective=regression", xc, yc, "categorical_feature=1,4");
  add("deep", "objective=regression num_leaves=255 min_data_in_leaf=1 max_depth=-1", x, y);
  add("stumps", "objective=regression num_leaves=2", x, y);
  return zoo;
}

/*! \brief The zoo of this process, trained once (on the host) and freed in TearDownTestSuite. */
std::vector<Kind>& ZooStorage() {
  static std::vector<Kind> zoo;
  return zoo;
}

const std::vector<Kind>& Zoo() {
  std::vector<Kind>& zoo = ZooStorage();
  if (zoo.empty()) {
    zoo = BuildZoo();
  }
  return zoo;
}

// (a C string: GCC takes a std::string temporary for the source of the returned reference)
const Kind& FromZoo(const char* name) {
  for (const Kind& kind : Zoo()) {
    if (kind.name == name) return kind;
  }
  throw std::runtime_error(std::string("no model ") + name);
}

bool Linear(const Kind& kind) { return kind.name.rfind("linear_tree", 0) == 0; }

/*! \brief Rows exactly on, just below and just above the model's thresholds, plus special values. */
Matrix Probes(const Model& model, const Matrix& x, std::mt19937* rng) {
  std::vector<std::pair<int, double>> thresholds;
  std::vector<Json> stack = model.Trees();
  while (!stack.empty()) {
    const Json node = stack.back();
    stack.pop_back();
    if (!IsSplit(node)) continue;
    if (node["decision_type"].string_value() == "<=") {
      thresholds.emplace_back(node["split_feature"].int_value(), node["threshold"].number_value());
    }
    stack.push_back(node["right_child"]);
    stack.push_back(node["left_child"]);
  }
  thresholds.resize(std::min<size_t>(thresholds.size(), 400));
  std::uniform_int_distribution<int> row(0, x.rows - 1);
  Matrix out(0, x.cols);
  const size_t expected_rows = 64 + thresholds.size() * 4 + 11;
  out.v.reserve(expected_rows * static_cast<size_t>(x.cols));
  const auto add = [&](const Matrix& one) {
    out.rows += one.rows;
    out.v.insert(out.v.end(), one.v.begin(), one.v.end());
  };
  for (int i = 0; i < 64; ++i) add(x.Rows(row(*rng), 1));
  for (const auto& t : thresholds) {
    const Matrix base = x.Rows(row(*rng), 1);
    for (const double v : {t.second, std::nextafter(t.second, -kInf), std::nextafter(t.second, kInf),
                           static_cast<double>(static_cast<float>(t.second))}) {
      Matrix one = base;
      one.at(0, t.first) = v;
      add(one);
    }
  }
  for (const double v : {0.0, -0.0, 1e-36, -1e-36, 1e-35, 2e-35, kInf, -kInf, kNaN, 1e300, -1e300}) {
    Matrix one = x.Rows(0, 1);
    std::fill(one.v.begin(), one.v.end(), v);
    add(one);
  }
  return out;
}
#endif  // USE_CUDA

/*! \brief The number of values whose bits differ, with every NaN equal to every NaN; sizes must agree. */
size_t Differing(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return std::max(a.size(), b.size());
  size_t out = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::isnan(a[i]) && std::isnan(b[i])) continue;
    out += std::memcmp(&a[i], &b[i], sizeof(double)) != 0 ? 1 : 0;
  }
  return out;
}

TEST(CUDAPredictor, CostInputsReportTheSplitNodesPerRow) {
  std::mt19937 rng(1);
  std::normal_distribution<double> noise(0.0, 0.1);
  const Matrix x = Features(&rng, 3000, 6, 0.0, 0.0);
  std::vector<float> y;
  for (int r = 0; r < x.rows; ++r) {
    y.push_back(static_cast<float>(x.at(r, 0) + std::sin(3 * x.at(r, 1)) + noise(rng)));
  }
  int usable = 0;
#ifdef USE_CUDA
  ASSERT_EQ(FLC_HasCUDAPredictor(&usable), 0) << FLC_GetLastError();
#endif
  // sum over the trees of the range: each split node's training rows over the rows at the root
  const auto splits = [](const Model& model, int start, int num) {
    const std::vector<Json> trees = model.Trees();
    const int k = model.Outputs();
    const int total = static_cast<int>(trees.size()) / k;
    const int end = num <= 0 ? total : std::min(total, start + num);
    double out = 0.0;
    for (int t = start * k; t < end * k; ++t) {
      if (!IsSplit(trees[t])) continue;
      const double root = trees[t]["internal_count"].number_value();
      std::vector<Json> stack = {trees[t]};
      while (!stack.empty()) {
        const Json node = stack.back();
        stack.pop_back();
        if (!IsSplit(node)) continue;
        out += node["internal_count"].number_value() / root;
        stack.push_back(node["left_child"]);
        stack.push_back(node["right_child"]);
      }
    }
    return out;
  };
  // sum over the trees of the mean depth of their leaves
  const auto leaf_depths = [](const Model& model) {
    double out = 0.0;
    for (const Json& tree : model.Trees()) {
      std::vector<std::pair<Json, int>> stack = {{tree, 0}};
      double depth = 0.0;
      int leaves = 0;
      while (!stack.empty()) {
        const auto [node, level] = stack.back();
        stack.pop_back();
        if (!IsSplit(node)) {
          depth += level;
          ++leaves;
          continue;
        }
        stack.emplace_back(node["left_child"], level + 1);
        stack.emplace_back(node["right_child"], level + 1);
      }
      out += depth / leaves;
    }
    return out;
  };
  const auto inputs = [](const Model& model, int start, int num, int what) {
    std::vector<double> values(3, 0.0);
    CAPI_OK(FLC_BoosterCUDAPredictCostInputs(model.handle(), start, num, "", what, values.data()));
    return values;
  };
  for (const int leaves : {2, 7, 31}) {
    SCOPED_TRACE(leaves);
    const Model model(Base("objective=regression num_leaves=" + std::to_string(leaves)), x, y, 12);
    for (const auto& [start, num] : std::vector<std::pair<int, int>>{{0, -1}, {3, 4}, {0, 1}}) {
      const std::vector<double> values = inputs(model, start, num, 3);
      const double expected = splits(model, start, num);
      EXPECT_NEAR(values[0], expected, 1e-12 * std::abs(expected));
      if (leaves == 2) {
        EXPECT_EQ(values[0], num <= 0 ? 12 - start : num);
      }
      if (usable != 0) {
        EXPECT_GT(values[1], 0);
      } else {
        EXPECT_EQ(values[1], -1.0);
      }
    }
    // only what is asked for
    EXPECT_EQ(inputs(model, 0, -1, 1)[1], -1.0);
    EXPECT_EQ(inputs(model, 0, -1, 1)[2], 0.0);
    EXPECT_EQ(inputs(model, 0, -1, 2)[0], -1.0);
    // a model read back from text keeps its row counts, so the same number
    const auto again = Model::FromString(model.Text());
    const double text_expected = splits(model, 0, -1);
    EXPECT_NEAR(inputs(*again, 0, -1, 3)[0], text_expected, 1e-12 * std::abs(text_expected));
    // a binary model saved without row counts: the mean leaf depth of each tree
    int64_t length = 0;
    char* blob = nullptr;
    CAPI_OK(FLC_BoosterSaveModelToBinaryOwned(model.handle(), 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, 0, 0, 0, 0,
                                              &length, &blob));
    int iterations = 0;
    BoosterHandle bare = nullptr;
    const int loaded = FLC_BoosterCreateFromBinary(blob, length, &iterations, &bare);
    FLC_FreeOwnedBuffer(blob);
    ASSERT_EQ(loaded, 0) << FLC_GetLastError();
    std::vector<double> values(3, 0.0);
    EXPECT_EQ(FLC_BoosterCUDAPredictCostInputs(bare, 0, -1, "", 1, values.data()), 0) << FLC_GetLastError();
    const double depth_expected = leaf_depths(model);
    EXPECT_NEAR(values[0], depth_expected, 1e-12 * std::abs(depth_expected));
    EXPECT_EQ(FLC_BoosterFree(bare), 0);
  }
  // multiclass: every class's trees count
  const std::vector<float> yk = Digitize(y, {0.33, 0.66});
  const Model multi(Base("objective=multiclass num_class=3"), x, yk, 5);
  EXPECT_EQ(multi.Trees().size(), 15u);
  const double multi_all = splits(multi, 0, -1);
  const double multi_slice = splits(multi, 1, 2);
  EXPECT_NEAR(inputs(multi, 0, -1, 3)[0], multi_all, 1e-12 * std::abs(multi_all));
  EXPECT_NEAR(inputs(multi, 1, 2, 3)[0], multi_slice, 1e-12 * std::abs(multi_slice));
  // single-leaf trees pass no split node
  const Model flat(Base("objective=regression min_data_in_leaf=10000"), x, y, 3);
  EXPECT_EQ(inputs(flat, 0, -1, 3)[0], 0.0);
}

TEST(CUDAPredictor, CpuPredictionIgnoresTrainingOnlyParameters) {
  const std::vector<std::string> training_only = {
      "quant_mode=fixedpoint", "use_quantized_grad=true", "tree_mode=vector_leaf", "device_type=cuda",
      "quant_mode=fixedpoint tree_mode=vector_leaf",
      "quant_mode=fixedpoint use_quantized_grad=true device_type=cuda cuda_precision=fp32"};
  for (const std::string objective : {"regression", "binary", "multiclass", "lambdarank", "poisson"}) {
    SCOPED_TRACE(objective);
    std::mt19937 rng(8);
    const Matrix x = Features(&rng, 600, 6, 0.05, 0.0);
    std::vector<float> y = SumOfColumns(x, 3);
    std::string extra;
    std::vector<int32_t> group;
    if (objective == "binary") {
      y = Map(y, [](float v) { return v > 0 ? 1 : 0; });
    } else if (objective == "poisson") {
      y = Map(y, [](float v) { return std::abs(v); });
    } else if (objective == "multiclass") {
      y = Map(y, [](float v) { return (v >= -1) + (v >= 0) + (v >= 1); });
      extra = " num_class=4";
    } else if (objective == "lambdarank") {
      y = Map(y, [](float v) { return (v >= -1) + (v >= 0) + (v >= 1); });
      group.assign(6, 100);
    }
    const Model model(Base("objective=" + objective + extra), x, y, 8, "", group);
    for (const int type : {C_API_PREDICT_NORMAL, C_API_PREDICT_RAW_SCORE, C_API_PREDICT_LEAF_INDEX,
                           C_API_PREDICT_CONTRIB}) {
      const std::vector<double> reference = Cpu(model, x, type);
      for (const std::string& params : training_only) {
        EXPECT_EQ(Differing(Cpu(model, x, type, {}, params), reference), 0u) << type << ' ' << params;
      }
    }
  }
}

#ifdef USE_CUDA

bool HasCudaDevice() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

class CUDAPredictorOnCard : public testing::Test {
 protected:
  static void TearDownTestSuite() { ZooStorage().clear(); }
  void SetUp() override {
    if (!HasCudaDevice()) {
      GTEST_SKIP() << "no CUDA device is visible";
    }
  }
};

struct CudaBuffer {
  void* ptr = nullptr;
  ~CudaBuffer() {
    if (ptr != nullptr) cudaFree(ptr);
  }
  CudaBuffer() = default;
  CudaBuffer(const CudaBuffer&) = delete;
  CudaBuffer& operator=(const CudaBuffer&) = delete;
};

struct Gpu {
  std::vector<double> out;
  std::vector<int64_t> stats = std::vector<int64_t>(4, 0);  // model bytes, buffer bytes, chunks, rows per chunk
};

/*! \brief The CUDA predictor; `on_device` puts input and output in card memory. Leaf indices come back as doubles. */
Gpu Card(const Model& model, const Matrix& x, int type, int deterministic, const Slice& s = {},
         const std::string& params = "", const Layout& layout = {}, bool on_device = false) {
  const Buffer in = Arrange(x, layout);
  const size_t length = static_cast<size_t>(Length(model, x.rows, type, s));
  const size_t item = type == C_API_PREDICT_LEAF_INDEX ? sizeof(int32_t) : sizeof(double);
  std::vector<char> out(length * item + 1);
  double none = 0.0;
  const void* data = x.rows > 0 ? in.data() : static_cast<const void*>(&none);
  void* result = out.data();
  CudaBuffer device_in;
  CudaBuffer device_out;
  if (on_device) {
    const cudaError_t alloc_in = cudaMalloc(&device_in.ptr, in.bytes());
    if (alloc_in != cudaSuccess) {
      throw std::runtime_error(std::string("cudaMalloc(in): ") + cudaGetErrorString(alloc_in));
    }
    const cudaError_t alloc_out = cudaMalloc(&device_out.ptr, length * item);
    if (alloc_out != cudaSuccess) {
      throw std::runtime_error(std::string("cudaMalloc(out): ") + cudaGetErrorString(alloc_out));
    }
    const cudaError_t h2d = cudaMemcpy(device_in.ptr, data, in.bytes(), cudaMemcpyHostToDevice);
    if (h2d != cudaSuccess) {
      throw std::runtime_error(std::string("cudaMemcpy(H2D): ") + cudaGetErrorString(h2d));
    }
    data = device_in.ptr;
    result = device_out.ptr;
  }
  Gpu gpu;
  int64_t written = 0;
  const int code = FLC_BoosterPredictForMatCUDA(
      model.handle(), data, in.type, x.rows, x.cols, layout.fortran ? 1 : x.cols, layout.fortran ? x.rows : 1,
      on_device ? 1 : 0, nullptr, type, s.start, s.num, params.c_str(), deterministic, &written, result,
      gpu.stats.data());
  const std::string error = code == 0 ? "" : FLC_GetLastError();
  if (on_device && code == 0) {
    const cudaError_t d2h = cudaMemcpy(out.data(), device_out.ptr, length * item, cudaMemcpyDeviceToHost);
    if (d2h != cudaSuccess) {
      throw std::runtime_error(std::string("cudaMemcpy(D2H): ") + cudaGetErrorString(d2h));
    }
  }
  if (code != 0) throw std::runtime_error("FLC_BoosterPredictForMatCUDA: " + error);
  EXPECT_EQ(static_cast<size_t>(written), length);
  gpu.out.resize(length);
  for (size_t i = 0; i < length; ++i) {
    if (type == C_API_PREDICT_LEAF_INDEX) {
      gpu.out[i] = reinterpret_cast<const int32_t*>(out.data())[i];
    } else {
      gpu.out[i] = reinterpret_cast<const double*>(out.data())[i];
    }
  }
  return gpu;
}

/*! \brief The deterministic mode equals the CPU predictor bit for bit. */
void Same(const Model& model, const Matrix& x, int type, const Slice& s = {}, const std::string& params = "",
          const Layout& layout = {}) {
  EXPECT_EQ(Differing(Card(model, x, type, 1, s, params, layout).out, Cpu(model, x, type, s, params, layout)), 0u)
      << "type " << type << " iterations " << s.start << '+' << s.num << " rows " << x.rows << " cols " << x.cols
      << " f32 " << layout.f32 << " fortran " << layout.fortran << ' ' << params;
}

/*!
 * \brief The default mode's raw scores from the CPU predictor's score of each iteration alone: groups of 8 iterations
 * of the range added in order from 0.0, then pairs of group sums, pairs of those, and so on.
 */
std::vector<double> PairwiseReference(const Model& model, const Matrix& x, const Slice& s = {},
                                      const Layout& layout = {}) {
  const int total = model.Iterations();
  const int start = std::min(std::max(s.start, 0), total);
  const int end = s.num <= 0 ? total : std::min(total, start + s.num);
  const size_t size = static_cast<size_t>(x.rows) * model.Outputs();
  std::vector<std::vector<double>> sums;
  for (int it = start; it < end; ++it) {
    if ((it - start) % 8 == 0) sums.emplace_back(size, 0.0);
    const std::vector<double> one = Cpu(model, x, C_API_PREDICT_RAW_SCORE, {it, 1}, "", layout);
    for (size_t i = 0; i < size; ++i) sums.back()[i] += one[i];
  }
  if (sums.empty()) sums.emplace_back(size, 0.0);
  while (sums.size() > 1) {
    if (sums.size() % 2 != 0) sums.emplace_back(size, 0.0);
    std::vector<std::vector<double>> next;
    for (size_t p = 0; p < sums.size(); p += 2) {
      for (size_t i = 0; i < size; ++i) sums[p][i] += sums[p + 1][i];
      next.push_back(std::move(sums[p]));
    }
    sums = std::move(next);
  }
  return sums[0];
}

/*! \brief The default mode equals the canonical pairwise sum bit for bit, and the in-order sum up to rounding. */
std::vector<double> Pairwise(const Model& model, const Matrix& x, const Slice& s = {}, const Layout& layout = {}) {
  const std::vector<double> gpu = Card(model, x, C_API_PREDICT_RAW_SCORE, 0, s, "", layout).out;
  EXPECT_EQ(Differing(gpu, PairwiseReference(model, x, s, layout)), 0u)
      << "iterations " << s.start << '+' << s.num << " rows " << x.rows;
  const std::vector<double> cpu = Cpu(model, x, C_API_PREDICT_RAW_SCORE, s, "", layout);
  double largest = 0.0;
  for (const double v : cpu) largest = std::isfinite(v) ? std::max(largest, std::abs(v)) : largest;
  size_t mismatch_count = 0;
  for (size_t i = 0; i < cpu.size() && i < gpu.size(); ++i) {
    const bool same = std::isnan(cpu[i]) ? std::isnan(gpu[i])
                      : std::isinf(cpu[i]) ? (gpu[i] == cpu[i])
                      : gpu[i] == cpu[i] ||
                            std::abs(gpu[i] - cpu[i]) <= 1e-12 * (1.0 + largest) + 1e-12 * std::abs(cpu[i]);
    mismatch_count += same ? 0 : 1;
  }
  EXPECT_EQ(mismatch_count, 0u) << "default mode against the in-order sum";
  return gpu;
}

const std::vector<Slice> kSlices = {{0, 1}, {3, 7}, {10, -1}, {24, 5}, {30, 2}};

TEST_F(CUDAPredictorOnCard, BitIdenticalToCpu) {
  for (const Kind& kind : Zoo()) {
    SCOPED_TRACE(kind.name);
    std::mt19937 rng(static_cast<uint32_t>(kind.name.size()));
    const Matrix rows = kind.x.Head(500).Stack(Probes(*kind.model, kind.x, &rng));
    for (const Layout& layout : kLayouts) {
      Same(*kind.model, rows, C_API_PREDICT_RAW_SCORE, {}, "", layout);
      Same(*kind.model, rows, C_API_PREDICT_NORMAL, {}, "", layout);
      Same(*kind.model, rows, C_API_PREDICT_LEAF_INDEX, {}, "", layout);
      if (!Linear(kind)) {
        Same(*kind.model, rows.Head(300), C_API_PREDICT_CONTRIB, {}, "", layout);
        Same(*kind.model, rows.Head(300), C_API_PREDICT_CONTRIB, {5, 11}, "", layout);
      }
      for (const Slice& s : kSlices) {
        Same(*kind.model, rows, C_API_PREDICT_RAW_SCORE, s, "", layout);
        Same(*kind.model, rows, C_API_PREDICT_LEAF_INDEX, s, "", layout);
      }
    }
  }
}

TEST_F(CUDAPredictorOnCard, DefaultModeIsThePairwiseSum) {
  for (const std::string name : {"regression", "regression_zero_missing", "binary", "multiclass", "multiclassova",
                                 "rf", "dart", "linear_tree_nan", "categorical", "deep", "stumps"}) {
    SCOPED_TRACE(name);
    const Kind& kind = FromZoo(name.c_str());
    std::mt19937 rng(static_cast<uint32_t>(name.size()) + 100);
    const Matrix rows = kind.x.Head(400).Stack(Probes(*kind.model, kind.x, &rng));
    for (const Layout& layout : kLayouts) {
      Pairwise(*kind.model, rows, {}, layout);
      for (const Slice& s : {Slice{0, 1}, Slice{3, 7}, Slice{10, -1}, Slice{24, 5}, Slice{30, 2}, Slice{0, 9},
                             Slice{1, 17}}) {
        Pairwise(*kind.model, rows, s, layout);
      }
      // converted scores come from the pairwise sum (close to the CPU's); leaves and contributions ignore the mode
      const std::vector<double> normal = Card(*kind.model, rows, C_API_PREDICT_NORMAL, 0, {}, "", layout).out;
      const std::vector<double> cpu = Cpu(*kind.model, rows, C_API_PREDICT_NORMAL, {}, "", layout);
      ASSERT_EQ(normal.size(), cpu.size());
      size_t mismatch_count = 0;
      for (size_t i = 0; i < cpu.size(); ++i) {
        const bool same = std::isnan(cpu[i]) ? std::isnan(normal[i])
                          : std::isinf(cpu[i]) ? (normal[i] == cpu[i])
                          : normal[i] == cpu[i] ||
                                std::abs(normal[i] - cpu[i]) <= 1e-12 + 1e-12 * std::abs(cpu[i]);
        mismatch_count += same ? 0 : 1;
      }
      EXPECT_EQ(mismatch_count, 0u);
      EXPECT_EQ(Differing(Card(*kind.model, rows, C_API_PREDICT_LEAF_INDEX, 0, {}, "", layout).out,
                          Cpu(*kind.model, rows, C_API_PREDICT_LEAF_INDEX, {}, "", layout)), 0u);
      if (!Linear(kind)) {
        EXPECT_EQ(Differing(Card(*kind.model, rows.Head(100), C_API_PREDICT_CONTRIB, 0, {}, "", layout).out,
                            Cpu(*kind.model, rows.Head(100), C_API_PREDICT_CONTRIB, {}, "", layout)), 0u);
      }
    }
  }
}

TEST_F(CUDAPredictorOnCard, DefaultModeDoesNotDependOnTheBatch) {
  std::mt19937 rng(77);
  const Matrix x = Features(&rng, 3000, 30);
  const std::vector<float> y = SumOfColumns(x, 4);
  const std::vector<float> yk = Map(y, [](float v) { return (v >= -1) + (v >= 0) + (v >= 1); });
  const Layout f32{true, false};
  for (const bool multiclass : {false, true}) {
    SCOPED_TRACE(multiclass);
    const Model model(Base(multiclass ? "objective=multiclass num_class=4 num_leaves=31"
                                      : "objective=regression num_leaves=31"),
                      x, multiclass ? yk : y, multiclass ? 120 : 300);
    const Matrix test = Features(&rng, 2500, 30);
    const std::vector<double> full = Pairwise(model, test, {}, f32);
    const size_t k = static_cast<size_t>(model.Outputs());
    const auto part = [&](int first, int count, int step) {
      std::vector<double> out;
      for (int r = first; r < first + count; r += step) {
        out.insert(out.end(), full.begin() + r * k, full.begin() + (r + 1) * k);
      }
      return out;
    };
    for (const auto& [lo, hi] : std::vector<std::pair<int, int>>{{0, 1}, {7, 8}, {0, 3}, {100, 233}, {1999, 2500},
                                                                 {5, 1205}}) {
      const Matrix rows = test.Rows(lo, hi - lo);
      EXPECT_EQ(Differing(Card(model, rows, C_API_PREDICT_RAW_SCORE, 0, {}, "", f32).out, part(lo, hi - lo, 1)), 0u)
          << lo << ':' << hi;
      EXPECT_EQ(Differing(Card(model, rows, C_API_PREDICT_RAW_SCORE, 0, {}, "", f32, true).out,
                          part(lo, hi - lo, 1)), 0u) << "device memory " << lo << ':' << hi;
    }
    EXPECT_EQ(Differing(Card(model, test, C_API_PREDICT_RAW_SCORE, 0, {}, "", {true, true}).out, full), 0u);
    EXPECT_EQ(Differing(Card(model, test.Rows(0, 2500, 7), C_API_PREDICT_RAW_SCORE, 0, {}, "", f32).out,
                        part(0, 2500, 7)), 0u);
  }
}

TEST_F(CUDAPredictorOnCard, ShapeCheckAndEmptyInputs) {
  const Kind& kind = FromZoo("regression");
  EXPECT_THROW(
      {
        try {
          Card(*kind.model, kind.x.Cols(11), C_API_PREDICT_NORMAL, 0);
        } catch (const std::runtime_error& error) {
          EXPECT_NE(std::string(error.what()).find("number of features"), std::string::npos) << error.what();
          throw;
        }
      },
      std::runtime_error);
  for (const int cols : {9, 14}) {
    Same(*kind.model, kind.x.Cols(cols), C_API_PREDICT_RAW_SCORE, {}, "predict_disable_shape_check=true");
  }
  const Kind& multi = FromZoo("multiclass");
  Same(*multi.model, multi.x.Head(0), C_API_PREDICT_RAW_SCORE);
  Same(*multi.model, multi.x.Head(0), C_API_PREDICT_LEAF_INDEX);
  Same(*multi.model, multi.x.Head(1), C_API_PREDICT_NORMAL);
}

TEST_F(CUDAPredictorOnCard, EarlyStopMatchesCpu) {
  const Kind& regression = FromZoo("regression");
  Same(*regression.model, regression.x, C_API_PREDICT_NORMAL, {}, "pred_early_stop=true");
  for (const std::string name : {"binary", "multiclass"}) {
    const Kind& kind = FromZoo(name.c_str());
    const std::string stop = "pred_early_stop=true pred_early_stop_freq=3 pred_early_stop_margin=0.5";
    Same(*kind.model, kind.x, C_API_PREDICT_RAW_SCORE, {}, stop);
    Same(*kind.model, kind.x, C_API_PREDICT_NORMAL, {}, stop);
    for (const std::string bad : {"pred_early_stop=true pred_early_stop_freq=0",
                                  "pred_early_stop=true pred_early_stop_margin=-1.0"}) {
      for (const bool card : {false, true}) {
        try {
          if (card) {
            Card(*kind.model, kind.x.Head(10), C_API_PREDICT_NORMAL, 1, {}, bad);
          } else {
            Cpu(*kind.model, kind.x.Head(10), C_API_PREDICT_NORMAL, {}, bad);
          }
          ADD_FAILURE() << "accepted " << bad << " card " << card;
        } catch (const std::runtime_error& error) {
          EXPECT_NE(std::string(error.what()).find("Check failed"), std::string::npos) << error.what();
        }
      }
    }
  }
}

/*! \brief Both predictors refuse contributions with a message naming `why`. */
void RefusesContributions(const Model& model, const Matrix& x, const std::string& why) {
  for (const bool card : {false, true}) {
    try {
      if (card) {
        Card(model, x, C_API_PREDICT_CONTRIB, 1);
      } else {
        Cpu(model, x, C_API_PREDICT_CONTRIB);
      }
      ADD_FAILURE() << "contributions accepted, card " << card;
    } catch (const std::runtime_error& error) {
      EXPECT_NE(std::string(error.what()).find(why), std::string::npos) << error.what();
    }
  }
}

TEST_F(CUDAPredictorOnCard, LinearTreesRefuseContributions) {
  const Kind& kind = FromZoo("linear_tree");
  RefusesContributions(*kind.model, kind.x.Head(10), "linear trees");
}

TEST_F(CUDAPredictorOnCard, ModelChangesReachTheDeviceCopy) {
  std::mt19937 rng(3);
  const Matrix x = Features(&rng, 500, 5, 0.0, 0.0);
  std::vector<float> y;
  for (int r = 0; r < x.rows; ++r) y.push_back(static_cast<float>(x.at(r, 0) - x.at(r, 1)));
  Model model(Base("objective=regression"), x, y, 5);
  Same(model, x, C_API_PREDICT_RAW_SCORE);
  const std::vector<double> five = Cpu(model, x, C_API_PREDICT_RAW_SCORE);
  model.Update(1);  // one more tree
  Same(model, x, C_API_PREDICT_RAW_SCORE);
  EXPECT_NE(Differing(Cpu(model, x, C_API_PREDICT_RAW_SCORE), five), 0u);
  ASSERT_EQ(FLC_BoosterSetLeafValue(model.handle(), 0, 0, 123.25), 0) << FLC_GetLastError();
  Same(model, x, C_API_PREDICT_RAW_SCORE);
  ASSERT_EQ(FLC_BoosterRollbackOneIter(model.handle()), 0) << FLC_GetLastError();
  Same(model, x, C_API_PREDICT_RAW_SCORE);
}

TEST_F(CUDAPredictorOnCard, CudaTrainedModels) {
  std::mt19937 rng(11);
  const Matrix x = Features(&rng, 3000, 20);
  const std::vector<float> y = SumOfColumns(x, 4);
  const std::vector<float> yk = Map(y, [](float v) { return (v >= -1) + (v >= 0) + (v >= 1); });
  const Layout f32{true, false};
  for (const bool multiclass : {false, true}) {
    SCOPED_TRACE(multiclass);
    const Model model(Base(multiclass ? "objective=multiclass num_class=4 num_leaves=63"
                                      : "objective=regression num_leaves=63", "cuda"),
                      x, multiclass ? yk : y, 30);
    Same(model, x, C_API_PREDICT_RAW_SCORE, {}, "", f32);
    Same(model, x, C_API_PREDICT_NORMAL, {}, "", f32);
    Same(model, x, C_API_PREDICT_LEAF_INDEX, {}, "", f32);
    Same(model, x.Head(500), C_API_PREDICT_CONTRIB, {}, "", f32);
  }
}

TEST_F(CUDAPredictorOnCard, VectorLeafModels) {
  std::mt19937 rng(5);
  const Matrix x = Features(&rng, 2000, 6, 0.0, 0.0);
  // one column of labels per output, column after column
  std::vector<float> y;
  for (int k = 0; k < 3; ++k) {
    for (int r = 0; r < x.rows; ++r) {
      y.push_back(static_cast<float>(k == 0 ? x.at(r, 0) + x.at(r, 1) : k == 1 ? x.at(r, 2) - x.at(r, 0) : x.at(r, 3)));
    }
  }
  const Model model(Base("objective=multi_regression metric=multi_rmse num_class=3 tree_mode=vector_leaf", "cuda"), x,
                    y, 15);
  const Layout f32{true, false};
  Same(model, x, C_API_PREDICT_RAW_SCORE, {}, "", f32);
  Same(model, x, C_API_PREDICT_NORMAL, {}, "", f32);
  Same(model, x, C_API_PREDICT_LEAF_INDEX, {}, "", f32);
  RefusesContributions(model, x.Head(10), "vector-leaf");
}

TEST_F(CUDAPredictorOnCard, RandomModelShapes) {
  std::mt19937 rng(424242);
  const auto pick = [&](const std::vector<int>& values) {
    return values[std::uniform_int_distribution<size_t>(0, values.size() - 1)(rng)];
  };
  for (int i = 0; i < 12; ++i) {
    SCOPED_TRACE(i);
    const int features = pick({1, 3, 17, 64, 300});
    const int classes = pick({1, 1, 3});
    const int num_leaves = pick({2, 7, 31, 127});
    const int max_depth = pick({-1, 3, 8});
    const int zero_as_missing = pick({0, 0, 1});
    std::string params = std::string("objective=") + (classes > 1 ? "multiclass num_class=3" : "regression") +
                         " num_leaves=" + std::to_string(num_leaves) +
                         " max_depth=" + std::to_string(max_depth) + " learning_rate=0.2 seed=" +
                         std::to_string(i) + (zero_as_missing == 1 ? " zero_as_missing=true" : "");
    const Matrix x = Features(&rng, 1500, features, pick({0, 5, 60}) / 100.0);
    std::vector<float> label = SumOfColumns(x, 3);
    if (classes > 1) label = Digitize(label, {1.0 / 3, 2.0 / 3});
    const Model model(Base(params), x, label, std::uniform_int_distribution<int>(1, 39)(rng));
    const Matrix test = Features(&rng, 700, features, 0.2).Stack(Probes(model, x, &rng));
    for (const Layout& layout : {Layout{true, false}, Layout{false, false}}) {
      Same(model, test, C_API_PREDICT_RAW_SCORE, {}, "", layout);
      Same(model, test, C_API_PREDICT_LEAF_INDEX, {}, "", layout);
      Same(model, test.Head(200), C_API_PREDICT_CONTRIB, {}, "", layout);
    }
  }
}

TEST_F(CUDAPredictorOnCard, ManyModelsAtOnceEqualOneByOne) {
  const std::vector<std::string> names = {"regression", "multiclass", "binary", "linear_tree_nan", "categorical"};
  for (const int deterministic : {0, 1}) {
    SCOPED_TRACE(deterministic);
    std::vector<BoosterHandle> handles;
    std::vector<Buffer> inputs;
    std::vector<std::vector<double>> outputs;
    std::vector<const void*> data;
    std::vector<void*> results;
    std::vector<int32_t> rows, cols, starts, nums;
    std::vector<int32_t> row_strides, col_strides;
    for (const std::string& name : names) {
      const Kind& kind = FromZoo(name.c_str());
      const Matrix x = kind.x.Head(200 + static_cast<int>(name.size()));
      handles.push_back(kind.model->handle());
      inputs.push_back(Arrange(x, {false, false}));
      outputs.emplace_back(Length(*kind.model, x.rows, C_API_PREDICT_RAW_SCORE, {}));
      rows.push_back(x.rows);
      cols.push_back(x.cols);
      row_strides.push_back(x.cols);
      col_strides.push_back(1);
      starts.push_back(2);
      nums.push_back(11);
      outputs.back().resize(static_cast<size_t>(Length(*kind.model, x.rows, C_API_PREDICT_RAW_SCORE, {2, 11})));
    }
    for (size_t i = 0; i < names.size(); ++i) {
      data.push_back(inputs[i].data());
      results.push_back(outputs[i].data());
    }
    std::vector<int64_t> lengths(names.size(), 0);
    ASSERT_EQ(FLC_BoostersPredictForMatCUDA(
                  static_cast<int>(names.size()), handles.data(), data.data(), C_API_DTYPE_FLOAT64, rows.data(),
                  cols.data(), row_strides.data(), col_strides.data(), 0, nullptr, C_API_PREDICT_RAW_SCORE,
                  starts.data(), nums.data(), "", deterministic, results.data(), lengths.data()),
              0) << FLC_GetLastError();
    for (size_t i = 0; i < names.size(); ++i) {
      const Kind& kind = FromZoo(names[i].c_str());
      EXPECT_EQ(Differing(outputs[i], Card(*kind.model, kind.x.Head(rows[i]), C_API_PREDICT_RAW_SCORE, deterministic,
                                           {2, 11}).out), 0u) << names[i];
    }
  }
}

TEST_F(CUDAPredictorOnCard, EveryKernelShapeIsExact) {
  const std::vector<std::string> shapes = {
      "predict_kernel=row",
      "predict_kernel=row,predict_ilp=1",
      "predict_kernel=row,predict_ilp=8",
      "predict_kernel=tile",
      "predict_kernel=tile,predict_ilp=1,predict_tile_rows=5,predict_tile_trees=7",
      "predict_kernel=tile,predict_ilp=4,predict_tile_rows=40",
      "predict_kernel=tile,predict_tile_rows=3,predict_tile_trees=1",
      "predict_chunk_rows=37",
      "predict_tile_rows=1",
      "predict_tile_rows=3,predict_wave_groups=1,predict_ilp=1",
      "predict_tile_rows=32,predict_wave_groups=8,predict_ilp=4",
      "predict_spans=1",
      "predict_spans=5,predict_wave_groups=2",
      "predict_target_blocks=100000,predict_ilp=2",
      "predict_stage=0",
      "predict_stage=1,predict_tile_rows=2",
      "predict_chunk_rows=37,predict_spans=3",
      "predict_compact=0",
      "predict_compact=0,predict_stage=0,predict_spans=4",
      "predict_group_lanes=1",
      "predict_group_lanes=2,predict_compact=0",
      "predict_group_lanes=2,predict_stage=1,predict_tile_rows=2,predict_out_chunk=3",
      "predict_group_lanes=4,predict_stage=0,predict_spans=3",
      "predict_group_lanes=4,predict_stage=1,predict_tile_rows=1",
      "predict_group_lanes=8,predict_tile_rows=3",
      "predict_wave_groups=64,predict_threads=64",
      "predict_group_lanes=1,predict_task_groups=2",
      "predict_group_lanes=1,predict_task_groups=8,predict_spans=3",
      "predict_group_lanes=1,predict_task_groups=4,predict_out_chunk=1,predict_compact=0",
      "predict_out_chunk=3",
  };
  const std::vector<Slice> ranges = {{0, -1}, {4, 9}, {1, 17}};
  // the CPU's side does not depend on the shape
  struct Request {
    size_t kind;
    Layout layout;
    int type;
    Slice slice;
    int deterministic;
    std::vector<double> expected;
  };
  std::vector<Request> requests;
  const std::vector<Kind>& zoo = Zoo();
  for (size_t k = 0; k < zoo.size(); ++k) {
    for (const Layout& layout : kLayouts) {
      const auto add = [&](int type, const Slice& s) {
        requests.push_back({k, layout, type, s, 1, Cpu(*zoo[k].model, zoo[k].x, type, s, "", layout)});
      };
      add(C_API_PREDICT_RAW_SCORE, {});
      add(C_API_PREDICT_NORMAL, {});
      add(C_API_PREDICT_LEAF_INDEX, {});
      add(C_API_PREDICT_RAW_SCORE, {4, 9});
      if (!Linear(zoo[k])) add(C_API_PREDICT_CONTRIB, {});
      for (const Slice& s : ranges) {
        requests.push_back({k, layout, C_API_PREDICT_RAW_SCORE, s, 0,
                            PairwiseReference(*zoo[k].model, zoo[k].x, s, layout)});
      }
    }
  }
  std::vector<std::string> texts;
  for (const Kind& kind : zoo) texts.push_back(kind.model->Text());
  for (const std::string& shape : shapes) {
    SCOPED_TRACE(shape);
    const ScopedSwitch debug("FALCATA_DEBUG", shape.c_str());
    std::vector<std::unique_ptr<Model>> fresh;
    for (const std::string& text : texts) fresh.push_back(Model::FromString(text));
    for (const Request& r : requests) {
      const Gpu gpu = Card(*fresh[r.kind], zoo[r.kind].x, r.type, r.deterministic, r.slice, "", r.layout);
      ASSERT_EQ(Differing(gpu.out, r.expected), 0u)
          << zoo[r.kind].name << " type " << r.type << " iterations " << r.slice.start << '+' << r.slice.num
          << " deterministic " << r.deterministic << " f32 " << r.layout.f32 << " fortran " << r.layout.fortran;
      // that the switch reached the predictor at all
      if (shape.find("predict_chunk_rows=37") != std::string::npos) {
        ASSERT_EQ(gpu.stats[2], (zoo[r.kind].x.rows + 36) / 37) << shape;
      }
    }
  }
}

/*! \brief Contributions equal the CPU's bit for bit. */
void SameContributions(const Model& model, const Matrix& x, const Layout& layout = {true, false},
                       const std::string& params = "") {
  Same(model, x, C_API_PREDICT_CONTRIB, {}, params, layout);
}

/*! \brief One chain of `depth` splits, each on a feature of its own. */
std::string ChainModel(int depth) {
  const auto list = [](int n, auto value) {
    std::ostringstream out;
    for (int i = 0; i < n; ++i) out << (i > 0 ? " " : "") << value(i);
    return out.str();
  };
  const int leaves = depth + 1;
  std::ostringstream m;
  m << "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\n"
    << "max_feature_idx=" << depth - 1 << "\nobjective=regression\n"
    << "feature_names=" << list(depth, [](int i) { return "f" + std::to_string(i); }) << '\n'
    << "feature_infos=" << list(depth, [](int) { return "[-1:1]"; }) << "\n\n"
    << "Tree=0\nnum_leaves=" << leaves << "\nnum_cat=0\n"
    << "split_feature=" << list(depth, [](int i) { return i; }) << '\n'
    << "split_gain=" << list(depth, [](int) { return 1; }) << '\n'
    << "threshold=" << list(depth, [](int) { return 0; }) << '\n'
    << "decision_type=" << list(depth, [](int) { return 10; }) << '\n'
    << "left_child=" << list(depth, [&](int i) { return i < depth - 1 ? i + 1 : -1; }) << '\n'
    << "right_child=" << list(depth, [](int i) { return -(i + 2); }) << '\n'
    << "leaf_value=" << list(leaves, [&](int i) { return (i - depth / 2.0) * 0.1; }) << '\n'
    << "leaf_weight=" << list(leaves, [](int) { return 10; }) << '\n'
    << "leaf_count=" << list(leaves, [](int) { return 10; }) << '\n'
    << "internal_value=" << list(depth, [](int) { return 0; }) << '\n'
    << "internal_weight=" << list(depth, [&](int i) { return (leaves - i) * 10; }) << '\n'
    << "internal_count=" << list(depth, [&](int i) { return (leaves - i) * 10; }) << '\n'
    << "is_linear=0\nshrinkage=1\n\nend of trees\n";
  return m.str();
}

TEST_F(CUDAPredictorOnCard, TreeShapAcrossShapesAndZeroCover) {
  std::mt19937 rng(20261201);
  std::normal_distribution<float> noise(0.0f, 0.1f);
  const Matrix x = Features(&rng, 2500, 24, 0.08, 0.08);
  std::vector<float> y = SumOfColumns(x, 4);
  for (int r = 0; r < x.rows; ++r) y[r] += static_cast<float>(0.5 * Value(x.at(r, 0) * x.at(r, 5))) + noise(rng);
  const std::vector<float> yb = Map(y, [](float v) { return v > 0 ? 1 : 0; });
  const std::vector<float> yk = Digitize(y, {0.2, 0.4, 0.6, 0.8});
  const Matrix xc = Features(&rng, 2500, 12, 0.05, 0.05, {1, 4, 7});
  std::vector<float> yc;
  for (int r = 0; r < xc.rows; ++r) {
    yc.push_back(static_cast<float>(std::fmod(Value(xc.at(r, 1)), 5.0) - std::fmod(Value(xc.at(r, 4)), 3.0) +
                                    Value(xc.at(r, 0))));
  }
  const auto random = [&](int rows, int cols) { return Features(&rng, rows, cols, 0.0, 0.0); };
  const std::vector<Layout> layouts = {{true, false}, {false, false}, {true, true}};
  const auto check = [&](const std::string& name, const std::string& params, const Matrix& data,
                         const std::vector<float>& label, int rounds, const std::string& data_params = "") {
    SCOPED_TRACE(name);
    const Model model(Base(params), data, label, rounds, data_params);
    const Matrix special = Probes(model, data, &rng);
    for (const Layout& layout : layouts) SameContributions(model, special, layout);
    for (const int rows : {1, 33, 2000, 33, 1}) SameContributions(model, data.Head(rows));
    if (name == "reg_d3") {
      SameContributions(model, random(14000, data.cols));
      SameContributions(model, data.Head(64).Cols(data.cols - 4), {true, false}, "predict_disable_shape_check=true");
      SameContributions(model, data.Head(64).Cols(data.cols + 3), {true, false}, "predict_disable_shape_check=true");
    } else if (name == "mc5_d6") {
      SameContributions(model, random(4000, data.cols));
    }
  };
  check("reg_d3", "objective=regression max_depth=3 num_leaves=8", x, y, 12);
  check("reg_d6", "objective=regression max_depth=6 num_leaves=63", x, y, 12);
  check("reg_zero_missing", "objective=regression max_depth=6 num_leaves=63 zero_as_missing=true", x, y, 8);
  check("reg_d10", "objective=regression max_depth=10 num_leaves=255 min_data_in_leaf=2", x, y, 8);
  check("binary_d6", "objective=binary max_depth=6 num_leaves=31", x, yb, 10);
  check("mc5_d6", "objective=multiclass num_class=5 max_depth=6 num_leaves=31", x, yk, 6);
  check("cat_d6", "objective=regression max_depth=6 num_leaves=31 max_cat_to_onehot=1", xc, yc, 10,
        "categorical_feature=1,4,7");
  check("single_leaf", "objective=regression min_data_in_leaf=10000", x, y, 4);

  // a leaf of zero cover: TreeSHAP skips a child of zero weight, and a kernel that walks it divides by zero
  const Model trained(Base("objective=regression max_depth=4 num_leaves=15 zero_as_missing=true"), x, y, 4);
  std::istringstream lines(trained.Text());
  std::string patched;
  bool zeroed = false;
  for (std::string line; std::getline(lines, line);) {
    if (line.rfind("tree_sizes=", 0) == 0) continue;
    if (!zeroed && line.rfind("leaf_count=", 0) == 0) {
      const size_t space = line.find(' ');
      line = "leaf_count=0" + (space == std::string::npos ? std::string() : line.substr(space));
      zeroed = true;
    }
    patched += line + '\n';
  }
  ASSERT_TRUE(zeroed);
  const auto zero = Model::FromString(patched);
  SameContributions(*zero, x.Head(64));
  SameContributions(*zero, random(14000, x.cols));

  // a chain deeper than 64 levels, with cached scratch growing and reused
  constexpr int kDepth = 70;
  const auto deep = Model::FromString(ChainModel(kDepth));
  const Matrix xd = random(256, kDepth);
  for (const int rows : {1, 33, 256, 33, 256}) SameContributions(*deep, xd.Head(rows));
  {
    // several chunks of a host input, each lane with its own scratch
    const ScopedSwitch debug("FALCATA_DEBUG", "predict_chunk_rows=64");
    const auto chunked = Model::FromString(ChainModel(kDepth));
    const Gpu gpu = Card(*chunked, xd.Head(192), C_API_PREDICT_CONTRIB, 0, {}, "", {true, false});
    EXPECT_EQ(gpu.stats[2], 3);
    EXPECT_EQ(Differing(gpu.out, Cpu(*chunked, xd.Head(192), C_API_PREDICT_CONTRIB, {}, "", {true, false})), 0u);
  }
  // input and result in card memory
  for (const Model* model : {&trained, static_cast<const Model*>(deep.get())}) {
    const Matrix rows = model == &trained ? x.Head(64) : xd.Head(64);
    EXPECT_EQ(Differing(Card(*model, rows, C_API_PREDICT_CONTRIB, 0, {}, "", {true, false}, true).out,
                        Cpu(*model, rows, C_API_PREDICT_CONTRIB, {}, "", {true, false})), 0u);
  }
  // 450 features: a small batch stages the rows in shared memory, a large one leaves phi in card memory
  const Matrix wide = random(300, 450);
  std::vector<float> yw;
  for (int r = 0; r < wide.rows; ++r) {
    yw.push_back(static_cast<float>(wide.at(r, 0) - wide.at(r, 100) + wide.at(r, 400)));
  }
  const Model wide_model(Base("objective=regression max_depth=4 num_leaves=15"), wide, yw, 4);
  SameContributions(wide_model, wide.Head(64));
  SameContributions(wide_model, random(14000, 450));
}

TEST_F(CUDAPredictorOnCard, CompactAndPackedNodesAgree) {
  std::mt19937 rng(20261201);
  std::normal_distribution<float> noise(0.0f, 0.1f);
  const int n = 1500;
  const int d = 12;
  const Matrix x = Features(&rng, n, d);
  const std::vector<float> y = Map(SumOfColumns(x, 4), [&](float v) { return v + noise(rng); });
  const std::vector<float> yk = Digitize(y, {0.25, 0.5, 0.75});
  const Matrix xc = Features(&rng, n, d, 0.1, 0.1, {1, 4});
  std::vector<float> yc;
  for (int r = 0; r < n; ++r) {
    yc.push_back(static_cast<float>(std::fmod(Value(xc.at(r, 1)), 3.0) + Value(xc.at(r, 0))));
  }
  std::map<std::string, std::string> texts;
  const auto add = [&](const std::string& name, const std::string& params, const Matrix& data,
                       const std::vector<float>& label, int rounds, const std::string& data_params = "") {
    texts[name] = Model(Base(params), data, label, rounds, data_params).Text();
  };
  add("reg_fast_nan", "objective=regression num_leaves=31", x, y, 18);
  add("reg_240t", "objective=regression", x, y, 240);
  add("reg_zero_missing", "objective=regression zero_as_missing=true", x, y, 18);
  add("reg_no_missing", "objective=regression use_missing=false", x, y, 18);
  add("multiclass", "objective=multiclass num_class=4", x, yk, 18);
  add("categorical", "objective=regression max_cat_to_onehot=1", xc, yc, 18, "categorical_feature=1,4");
  add("single_leaf", "objective=regression min_data_in_leaf=1501", x, y, 18);

  const std::vector<double> specials = {0.0,  -0.0, 1e-36, -1e-36, 1e-35, -1e-35, 2e-35,
                                        -2e-35, kInf, -kInf, kNaN,  1e300, -1e300};
  Matrix special_rows(static_cast<int>(specials.size()), d);
  for (int r = 0; r < special_rows.rows; ++r) {
    for (int c = 0; c < d; ++c) special_rows.at(r, c) = specials[r];
  }
  // special values column-wise inside rows as well
  Matrix mixed = Features(&rng, 64, d, 0.0, 0.0);
  for (size_t i = 0; i < specials.size(); ++i) mixed.at(static_cast<int>(i) % 64, static_cast<int>(i) % d) = specials[i];
  Matrix large = Features(&rng, 4096, d);
  {
    const auto reference = Model::FromString(texts.at("reg_fast_nan"));
    const Matrix head = special_rows.Stack(mixed).Stack(Probes(*reference, x, &rng).Head(128));
    std::copy(head.v.begin(), head.v.end(), large.v.begin());
  }
  const std::vector<Matrix> batches = {special_rows.Rows(10, 1), special_rows.Rows(1, 1), special_rows.Rows(2, 1),
                                       mixed, large};
  std::map<std::string, std::map<std::string, int64_t>> model_bytes;
  for (const std::string flags : {"predict_compact=1", "predict_compact=0", "predict_compact=1,predict_stage=0",
                                  "predict_compact=1,predict_chunk_rows=512",
                                  "predict_compact=1,predict_kernel=row", "predict_compact=0,predict_kernel=row"}) {
    SCOPED_TRACE(flags);
    const ScopedSwitch debug("FALCATA_DEBUG", flags.c_str());
    for (const auto& [name, text] : texts) {
      SCOPED_TRACE(name);
      const auto model = Model::FromString(text);
      for (const Matrix& batch : batches) {
        for (const Layout& layout : kLayouts) Same(*model, batch, C_API_PREDICT_RAW_SCORE, {}, "", layout);
      }
      model_bytes[flags][name] =
          Card(*model, mixed, C_API_PREDICT_RAW_SCORE, 1, {}, "", {true, false}).stats[0];
      // fewer columns than the model's features: the staged rows are filled with zeros past them
      Same(*model, mixed.Cols(d - 3), C_API_PREDICT_RAW_SCORE, {}, "predict_disable_shape_check=true", {true, false});
    }
  }
  // the compact slots were built and used: they take less card memory than packed nodes
  for (const std::string name : {"reg_fast_nan", "categorical"}) {
    EXPECT_LT(model_bytes["predict_compact=1"][name], model_bytes["predict_compact=0"][name]) << name;
  }
}

TEST_F(CUDAPredictorOnCard, TiledLeafIndexEdgeCases) {
  std::mt19937 rng(20261201);
  std::normal_distribution<float> noise(0.0f, 0.1f);
  const Matrix x = Features(&rng, 600, 16);
  const std::vector<float> y = Map(SumOfColumns(x, 4), [&](float v) { return v + noise(rng); });
  const auto leaves = [](const Model& model, const Matrix& rows, const Slice& s, const Layout& layout,
                         const std::string& params = "") {
    Same(model, rows, C_API_PREDICT_LEAF_INDEX, s, params, layout);
  };
  const std::string lax = "predict_disable_shape_check=true";

  // 500 trees, edge row counts and tree counts
  const Model big(Base("objective=regression"), x, y, 500);
  Matrix test = Features(&rng, 4097, 16);
  const std::vector<double> specials = {kNaN, -0.0, 0.0, 1e-36, -1e-36, kInf, -kInf, 1e38, -1e38};
  for (size_t r = 0; r < specials.size(); ++r) {
    for (int c = 0; c < 16; ++c) test.at(static_cast<int>(r), c) = specials[r];
  }
  const Matrix probes = Probes(big, x, &rng).Rows(64, 96);
  std::copy(probes.v.begin(), probes.v.end(), test.v.begin() + specials.size() * 16);
  for (const Layout& layout : kLayouts) {
    for (const int rows : {0, 1, 17, 33, 4097}) {
      for (const Slice& s : {Slice{0, 1}, Slice{0, 3}, Slice{0, 127}, Slice{0, 129}, Slice{0, 500}, Slice{7, 129},
                             Slice{370, 130}, Slice{500, 5}}) {
        leaves(big, test.Head(rows), s, layout);
      }
    }
    leaves(big, test.Head(35).Cols(13), {}, layout, lax);
    leaves(big, test.Head(35).Cols(20), {}, layout, lax);
  }
  // models whose missing values are not all NaN
  for (const std::string extra : {"zero_as_missing=true", "use_missing=false"}) {
    const Model model(Base("objective=regression " + extra), x, y, 135);
    for (const Layout& layout : {Layout{true, false}, Layout{false, false}}) {
      leaves(model, test.Head(137), {}, layout);
      leaves(model, test.Head(137), {5, 129}, layout);
    }
  }
  // categorical splits
  const Matrix xc = Features(&rng, 1000, 12, 0.1, 0.1, {1, 4, 7});
  std::vector<float> yc;
  for (int r = 0; r < xc.rows; ++r) {
    yc.push_back(static_cast<float>(std::fmod(Value(xc.at(r, 1)), 5.0) + Value(xc.at(r, 0))));
  }
  const Model categorical(Base("objective=regression max_cat_to_onehot=1"), xc, yc, 135, "categorical_feature=1,4,7");
  Matrix xc_test = Features(&rng, 513, 12, 0.1, 0.1, {1, 4, 7});
  const std::vector<double> whole_rows = {kNaN, -0.0, kInf, -kInf};
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 12; ++c) xc_test.at(r, c) = whole_rows[r];
  }
  for (const Layout& layout : kLayouts) {
    for (const int rows : {1, 17, 33, 513}) {
      for (const Slice& s : {Slice{0, 1}, Slice{0, 127}, Slice{0, 129}, Slice{4, 130}}) {
        leaves(categorical, xc_test.Head(rows), s, layout);
      }
    }
  }
  // several trees per iteration
  const Model multi(Base("objective=multiclass num_class=4"), x, Digitize(y, {0.25, 0.5, 0.75}), 40);
  for (const Layout& layout : kLayouts) {
    for (const int rows : {1, 17, 33, 137}) {
      for (const Slice& s : {Slice{0, 1}, Slice{0, 32}, Slice{3, 33}, Slice{0, 40}}) {
        leaves(multi, test.Head(rows), s, layout);
      }
    }
  }
  // more than 2048 columns: rows stay in card memory
  const int width = 2100;
  const Matrix xw = Features(&rng, 250, width, 0.05, 0.0);
  std::vector<float> yw;
  for (int r = 0; r < xw.rows; ++r) {
    double sum = 0.0;
    for (int c = 0; c < 4; ++c) sum += Value(xw.at(r, c)) + Value(xw.at(r, width - 1 - c));
    yw.push_back(static_cast<float>(sum));
  }
  const Model wide(Base("objective=regression feature_fraction=0.5"), xw, yw, 135);
  int largest = -1;
  std::vector<Json> stack = wide.Trees();
  while (!stack.empty()) {
    const Json node = stack.back();
    stack.pop_back();
    if (!IsSplit(node)) continue;
    largest = std::max(largest, node["split_feature"].int_value());
    stack.push_back(node["left_child"]);
    stack.push_back(node["right_child"]);
  }
  ASSERT_GE(largest, 2048) << "the wide model splits on no feature past the staging limit";
  Matrix xw_test = Features(&rng, 129, width, 0.0, 0.0);
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < width; ++c) xw_test.at(r, c) = whole_rows[r];
  }
  for (const Layout& layout : {Layout{true, false}, Layout{false, false}}) {
    for (const int rows : {1, 17, 33, 129}) {
      leaves(wide, xw_test.Head(rows), {}, layout);
      leaves(wide, xw_test.Head(rows), {5, 129}, layout);
    }
    leaves(wide, xw_test.Head(35).Cols(width - 100), {}, layout, lax);
    leaves(wide, xw_test.Head(35).Cols(width + 32), {}, layout, lax);
  }
  // single-leaf trees
  const Model flat(Base("objective=regression min_data_in_leaf=10000"), x, y, 5);
  for (const Layout& layout : {Layout{true, false}, Layout{false, false}}) leaves(flat, test.Head(35), {}, layout);
}

#else  // USE_CUDA

TEST(CUDAPredictorOnCard, DeviceChecks) { GTEST_SKIP() << "built without CUDA"; }

#endif  // USE_CUDA

}  // namespace
