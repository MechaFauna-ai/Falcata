/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_REGRESSION_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_REGRESSION_OBJECTIVE_HPP_

#include <Falcata/meta.h>
#include <Falcata/network.h>
#include <Falcata/objective_function.h>
#include <Falcata/utils/array_args.h>
#include <Falcata/utils/exact_sum.h>
#include <Falcata/utils/threading.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <typeinfo>
#include <vector>

#include "distributional_math.hpp"

#ifdef USE_METAL
#include "../boosting/metal/metal_boosting_ops.hpp"
#endif  // USE_METAL

namespace Falcata {

#define PercentileFun(T, data_reader, cnt_data, alpha)                    \
  {                                                                       \
    if (cnt_data <= 1) {                                                  \
      return data_reader(0);                                              \
    }                                                                     \
    std::vector<T> ref_data(cnt_data);                                    \
    for (data_size_t i = 0; i < cnt_data; ++i) {                          \
      ref_data[i] = data_reader(i);                                       \
    }                                                                     \
    const double float_pos = static_cast<double>(cnt_data - 1) * (1.0 - alpha);   \
    const data_size_t pos = static_cast<data_size_t>(float_pos) + 1;      \
    if (pos < 1) {                                                        \
      return ref_data[ArrayArgs<T>::ArgMax(ref_data)];                    \
    } else if (pos >= cnt_data) {                                         \
      return ref_data[ArrayArgs<T>::ArgMin(ref_data)];                    \
    } else {                                                              \
      const double bias = float_pos - (pos - 1);                          \
      if (pos > cnt_data / 2) {                                           \
        ArrayArgs<T>::ArgMaxAtK(&ref_data, 0, cnt_data, pos - 1);         \
        T v1 = ref_data[pos - 1];                                         \
        T v2 = ref_data[pos + ArrayArgs<T>::ArgMax(ref_data.data() + pos, \
                                                   cnt_data - pos)];      \
        return static_cast<T>(v1 - (v1 - v2) * bias);                     \
      } else {                                                            \
        ArrayArgs<T>::ArgMaxAtK(&ref_data, 0, cnt_data, pos);             \
        T v2 = ref_data[pos];                                             \
        T v1 = ref_data[ArrayArgs<T>::ArgMin(ref_data.data(), pos)];      \
        return static_cast<T>(v1 - (v1 - v2) * bias);                     \
      }                                                                   \
    }                                                                     \
  }\

#define WeightedPercentileFun(T, data_reader, weight_reader, cnt_data, alpha) \
  {                                                                           \
    if (cnt_data <= 0) {                                                      \
      return static_cast<T>(0);                                               \
    }                                                                         \
    std::vector<data_size_t> sorted_idx;                                      \
    sorted_idx.reserve(static_cast<size_t>(cnt_data));                        \
    for (data_size_t i = 0; i < cnt_data; ++i) {                              \
      if (static_cast<double>(weight_reader(i)) > 0.0) {                      \
        sorted_idx.push_back(i);                                              \
      }                                                                       \
    }                                                                         \
    const data_size_t active_cnt = static_cast<data_size_t>(sorted_idx.size()); \
    if (active_cnt == 0) {                                                    \
      return static_cast<T>(0);                                               \
    }                                                                         \
    if (active_cnt == 1) {                                                    \
      return data_reader(sorted_idx[0]);                                      \
    }                                                                         \
    std::stable_sort(sorted_idx.begin(), sorted_idx.end(),                    \
                     [&](data_size_t a, data_size_t b) {                      \
                       return data_reader(a) < data_reader(b);                \
                     });                                                      \
    std::vector<double> weighted_cdf(static_cast<size_t>(active_cnt));        \
    weighted_cdf[0] = static_cast<double>(weight_reader(sorted_idx[0]));      \
    for (data_size_t i = 1; i < active_cnt; ++i) {                            \
      weighted_cdf[i] =                                                       \
          weighted_cdf[i - 1] + static_cast<double>(weight_reader(sorted_idx[i])); \
    }                                                                         \
    const double threshold = weighted_cdf[active_cnt - 1] * (alpha);          \
    size_t pos = static_cast<size_t>(                                         \
        std::upper_bound(weighted_cdf.begin(), weighted_cdf.end(),            \
                         threshold) -                                         \
        weighted_cdf.begin());                                                \
    pos = std::min(pos, static_cast<size_t>(active_cnt - 1));                 \
    if (pos == 0 || pos == static_cast<size_t>(active_cnt - 1)) {             \
      return data_reader(sorted_idx[pos]);                                    \
    }                                                                         \
    CHECK_GE(threshold, weighted_cdf[pos - 1]);                               \
    CHECK_LT(threshold, weighted_cdf[pos]);                                   \
    T v1 = data_reader(sorted_idx[pos - 1]);                                  \
    T v2 = data_reader(sorted_idx[pos]);                                      \
    if (weighted_cdf[pos] - weighted_cdf[pos - 1] >= 1.0) {                   \
      return static_cast<T>((threshold - weighted_cdf[pos - 1]) /             \
                                (weighted_cdf[pos] - weighted_cdf[pos - 1]) * \
                                (v2 - v1) +                                   \
                            v1);                                              \
    } else {                                                                  \
      return static_cast<T>(v1);                                              \
    }                                                                         \
  }\

/*!
* \brief Objective function for regression
*/
class RegressionL2loss: public ObjectiveFunction {
 public:
  explicit RegressionL2loss(const Config& config)
      : deterministic_(config.deterministic) {
    sqrt_ = config.reg_sqrt;
  }

  explicit RegressionL2loss(const std::vector<std::string>& strs)
      : deterministic_(false) {
    sqrt_ = false;
    for (auto str : strs) {
      if (str == std::string("sqrt")) {
        sqrt_ = true;
      }
    }
  }

  ~RegressionL2loss() {
  }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    metadata.CheckNoNaNLabels("objective", GetName());
    num_data_ = num_data;
    label_ = metadata.label();
    if (sqrt_) {
      trans_label_.resize(num_data_);
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data; ++i) {
        trans_label_[i] = Common::Sign(label_[i]) * std::sqrt(std::fabs(label_[i]));
      }
      label_ = trans_label_.data();
    }
    weights_ = metadata.weights();
  }

  void GetGradients(const double* score, score_t* gradients,
                    score_t* hessians) const override {
    if (weights_ == nullptr) {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        gradients[i] = static_cast<score_t>(score[i] - label_[i]);
        hessians[i] = 1.0f;
      }
    } else {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        gradients[i] = static_cast<score_t>(static_cast<score_t>((score[i] - label_[i])) * weights_[i]);
        hessians[i] = static_cast<score_t>(weights_[i]);
      }
    }
  }

  bool GetPointwiseLoss(PointwiseLoss* out) const override {
    *out = PointwiseLoss();
    out->kind = PointwiseLoss::Kind::kL2;
    out->sqrt_label = sqrt_;
    return true;
  }

  bool GetDeviceGradientSpec(DeviceGradientSpec* out) const override {
    if (typeid(*this) != typeid(RegressionL2loss)) {
      return false;  // the losses that derive from this class have gradients of their own
    }
    *out = DeviceGradientSpec();
    out->kind = DeviceGradientSpec::Kind::kL2;
    out->label = label_;
    out->weights = weights_;
    return true;
  }

  const char* GetName() const override {
    return "regression";
  }

  void ConvertOutput(const double* input, double* output) const override {
    if (sqrt_) {
      output[0] = Common::Sign(input[0]) * input[0] * input[0];
    } else {
      output[0] = input[0];
    }
  }

  OutputTransform DescribeOutputTransform() const override {
    return OutputTransform{sqrt_ ? OutputTransformKind::kRegSqrt : OutputTransformKind::kNone, 1.0};
  }

  std::string ToString() const override {
    std::stringstream str_buf;
    str_buf << GetName();
    if (sqrt_) {
      str_buf << " sqrt";
    }
    return str_buf.str();
  }

  bool IsConstantHessian() const override {
    if (weights_ == nullptr) {
      return true;
    } else {
      return false;
    }
  }

  double BoostFromScore(int) const override {
    double suml = 0.0;
    double sumw = 0.0;
    if (weights_ != nullptr) {
      auto sums = ParallelExactDoubleSum2<data_size_t>(
          num_data_, [this](data_size_t i, double* sl, double* sw) {
            const double w = static_cast<double>(weights_[i]);
            *sl = static_cast<double>(label_[i]) * w;
            *sw = w;
          });
      suml = sums.first;
      sumw = sums.second;
    } else {
      sumw = static_cast<double>(num_data_);
      suml = ParallelExactDoubleSum<data_size_t>(
          num_data_, [this](data_size_t i) {
            return static_cast<double>(label_[i]);
          });
    }
    // the machines' label sums, as BinaryLogloss does: the boosting averages the init scores of the machines,
    // and an average of local means is not the global mean when the machines hold different numbers of rows
    if (Network::num_machines() > 1) {
      suml = Network::GlobalSyncUpBySum(suml);
      sumw = Network::GlobalSyncUpBySum(sumw);
    }
    return suml / sumw;
  }

  double BoostFromScoreWithRowMult(int class_id, const uint8_t* row_mult) const override {
    if (row_mult == nullptr) {
      return BoostFromScore(class_id);
    }
    auto sums = ParallelExactDoubleSum2<data_size_t>(
        num_data_, [this, row_mult](data_size_t i, double* sl, double* sw) {
          const uint8_t m = row_mult[i];
          if (m == 0u) return;
          const double w = (weights_ != nullptr) ? (static_cast<double>(weights_[i]) * static_cast<double>(m))
                                                 : static_cast<double>(m);
          *sl = static_cast<double>(label_[i]) * w;
          *sw = w;
        });
    double suml = sums.first;
    double sumw = sums.second;
    if (Network::num_machines() > 1) {
      suml = Network::GlobalSyncUpBySum(suml);
      sumw = Network::GlobalSyncUpBySum(sumw);
    }
    return (sumw > 0.0) ? (suml / sumw) : 0.0;
  }

 protected:
  bool sqrt_;
  /*! \brief Number of data */
  data_size_t num_data_;
  /*! \brief Pointer of label */
  const label_t* label_;
  /*! \brief Pointer of weights */
  const label_t* weights_;
  std::vector<label_t> trans_label_;
  const bool deterministic_;
};

/*!
* \brief L1 regression loss
*/
class RegressionL1loss: public RegressionL2loss {
 public:
  explicit RegressionL1loss(const Config& config): RegressionL2loss(config) {
  }

  explicit RegressionL1loss(const std::vector<std::string>& strs): RegressionL2loss(strs) {
  }

  ~RegressionL1loss() {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    RegressionL2loss::Init(metadata, num_data);
    any_nonpositive_weight_ = false;
    if (weights_ != nullptr) {
      for (data_size_t i = 0; i < num_data_; ++i) {
        if (!(static_cast<double>(weights_[i]) > 0.0)) {
          any_nonpositive_weight_ = true;
          break;
        }
      }
    }
  }

  void GetGradients(const double* score, score_t* gradients,
                    score_t* hessians) const override {
    if (weights_ == nullptr) {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double diff = score[i] - label_[i];
        gradients[i] = static_cast<score_t>(Common::Sign(diff));
        hessians[i] = 1.0f;
      }
    } else {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double diff = score[i] - label_[i];
        gradients[i] = static_cast<score_t>(Common::Sign(diff) * weights_[i]);
        hessians[i] = weights_[i];
      }
    }
  }

  double BoostFromScore(int) const override {
    const double alpha = 0.5;
    bool has_active = false;
    double score = 0.0;
    if (weights_ != nullptr) {
      for (data_size_t i = 0; i < num_data_; ++i) {
        if (static_cast<double>(weights_[i]) > 0.0) {
          has_active = true;
          break;
        }
      }
      if (has_active) {
        score = [&]() -> double {
          #define data_reader(i) (label_[i])
          #define weight_reader(i) (weights_[i])
          WeightedPercentileFun(label_t, data_reader, weight_reader, num_data_, alpha);
          #undef data_reader
          #undef weight_reader
        }();
      }
    } else if (num_data_ > 0) {
      has_active = true;
      score = [&]() -> double {
        #define data_reader(i) (label_[i])
        PercentileFun(label_t, data_reader, num_data_, alpha);
        #undef data_reader
      }();
    }
    if (Network::num_machines() > 1) {
      const double num_active = Network::GlobalSyncUpBySum(has_active ? 1.0 : 0.0);
      return (has_active && num_active > 0.0) ? score * Network::num_machines() / num_active : 0.0;
    }
    return score;
  }

  double BoostFromScoreWithRowMult(int class_id, const uint8_t* row_mult) const override {
    if (row_mult == nullptr) {
      return BoostFromScore(class_id);
    }
    std::vector<data_size_t> active;
    active.reserve(static_cast<size_t>(num_data_));
    bool has_gt1 = false;
    for (data_size_t i = 0; i < num_data_; ++i) {
      if (row_mult[i] > 0u && (weights_ == nullptr || static_cast<double>(weights_[i]) > 0.0)) {
        active.push_back(i);
        if (row_mult[i] > 1u) {
          has_gt1 = true;
        }
      }
    }
    const bool has_active = !active.empty();
    double score = 0.0;
    if (has_active) {
      const double alpha = 0.5;
      const data_size_t n_active = static_cast<data_size_t>(active.size());
      if (weights_ == nullptr && !has_gt1) {
        score = [&]() -> double {
          #define data_reader(k) (label_[active[(k)]])
          PercentileFun(label_t, data_reader, n_active, alpha);
          #undef data_reader
        }();
      } else {
        score = [&]() -> double {
          #define data_reader(k) (label_[active[(k)]])
          #define weight_reader(k) ((weights_ != nullptr ? static_cast<double>(weights_[active[(k)]]) : 1.0) * static_cast<double>(row_mult[active[(k)]]))
          WeightedPercentileFun(label_t, data_reader, weight_reader, n_active, alpha);
          #undef data_reader
          #undef weight_reader
        }();
      }
    }
    if (Network::num_machines() > 1) {
      const double num_active = Network::GlobalSyncUpBySum(has_active ? 1.0 : 0.0);
      return (has_active && num_active > 0.0) ? score * Network::num_machines() / num_active : 0.0;
    }
    return score;
  }

  bool HasRenewalRowFilter() const override { return any_nonpositive_weight_; }

  bool HasLabelledRow(const data_size_t* index_mapper, const data_size_t* bagging_mapper,
                      data_size_t num_data_in_leaf) const override {
    if (weights_ == nullptr) {
      return num_data_in_leaf > 0;
    }
    for (data_size_t i = 0; i < num_data_in_leaf; ++i) {
      const data_size_t row = (bagging_mapper == nullptr) ? index_mapper[i] : bagging_mapper[index_mapper[i]];
      if (weights_[row] > static_cast<label_t>(0)) {
        return true;
      }
    }
    return false;
  }

  bool IsRenewTreeOutput() const override { return true; }

  double RenewTreeOutput(double, std::function<double(const label_t*, int)> residual_getter,
                         const data_size_t* index_mapper,
                         const data_size_t* bagging_mapper,
                         data_size_t num_data_in_leaf) const override {
    const double alpha = 0.5;
    if (weights_ == nullptr) {
      if (bagging_mapper == nullptr) {
        #define data_reader(i) (residual_getter(label_, index_mapper[i]))
        PercentileFun(double, data_reader, num_data_in_leaf, alpha);
        #undef data_reader
      } else {
        #define data_reader(i) (residual_getter(label_, bagging_mapper[index_mapper[i]]))
        PercentileFun(double, data_reader, num_data_in_leaf, alpha);
        #undef data_reader
      }
    } else {
      if (bagging_mapper == nullptr) {
        #define data_reader(i) (residual_getter(label_, index_mapper[i]))
        #define weight_reader(i) (weights_[index_mapper[i]])
        WeightedPercentileFun(double, data_reader, weight_reader, num_data_in_leaf, alpha);
        #undef data_reader
        #undef weight_reader
      } else {
        #define data_reader(i) (residual_getter(label_, bagging_mapper[index_mapper[i]]))
        #define weight_reader(i) (weights_[bagging_mapper[index_mapper[i]]])
        WeightedPercentileFun(double, data_reader, weight_reader, num_data_in_leaf, alpha);
        #undef data_reader
        #undef weight_reader
      }
    }
  }

  bool GetPointwiseLoss(PointwiseLoss* out) const override {
    *out = PointwiseLoss();
    out->kind = PointwiseLoss::Kind::kL1;
    out->sqrt_label = sqrt_;
    return true;
  }

  const char* GetName() const override {
    return "regression_l1";
  }

 protected:
  bool any_nonpositive_weight_ = false;
};

/*!
* \brief Huber regression loss
*/
class RegressionHuberLoss: public RegressionL2loss {
 public:
  explicit RegressionHuberLoss(const Config& config): RegressionL2loss(config) {
    alpha_ = static_cast<double>(config.alpha);
    if (sqrt_) {
      Log::Warning("Cannot use sqrt transform in %s Regression, will auto disable it", GetName());
      sqrt_ = false;
    }
  }

  explicit RegressionHuberLoss(const std::vector<std::string>& strs): RegressionL2loss(strs) {
    if (sqrt_) {
      Log::Warning("Cannot use sqrt transform in %s Regression, will auto disable it", GetName());
      sqrt_ = false;
    }
  }

  ~RegressionHuberLoss() {
  }

  void GetGradients(const double* score, score_t* gradients,
                    score_t* hessians) const override {
    if (weights_ == nullptr) {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double diff = score[i] - label_[i];
        if (std::abs(diff) <= alpha_) {
          gradients[i] = static_cast<score_t>(diff);
        } else {
          gradients[i] = static_cast<score_t>(Common::Sign(diff) * alpha_);
        }
        hessians[i] = 1.0f;
      }
    } else {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double diff = score[i] - label_[i];
        if (std::abs(diff) <= alpha_) {
          gradients[i] = static_cast<score_t>(diff * weights_[i]);
        } else {
          gradients[i] = static_cast<score_t>(Common::Sign(diff) * static_cast<score_t>(weights_[i]) * alpha_);
        }
        hessians[i] = static_cast<score_t>(weights_[i]);
      }
    }
  }

  bool GetDeviceGradientSpec(DeviceGradientSpec* out) const override {
    if (typeid(*this) != typeid(RegressionHuberLoss)) {
      return false;
    }
    *out = DeviceGradientSpec();
    out->kind = DeviceGradientSpec::Kind::kHuber;
    out->label = label_;
    out->weights = weights_;
    out->param = alpha_;
    return true;
  }

  bool GetPointwiseLoss(PointwiseLoss* out) const override {
    *out = PointwiseLoss();
    out->kind = PointwiseLoss::Kind::kHuber;
    out->param = alpha_;
    out->sqrt_label = sqrt_;
    return true;
  }

  const char* GetName() const override {
    return "huber";
  }

 protected:
  /*! \brief delta for Huber loss */
  double alpha_;
};


// http://research.microsoft.com/en-us/um/people/zhang/INRIA/Publis/Tutorial-Estim/node24.html
class RegressionFairLoss: public RegressionL2loss {
 public:
  explicit RegressionFairLoss(const Config& config): RegressionL2loss(config) {
    c_ = static_cast<double>(config.fair_c);
  }

  explicit RegressionFairLoss(const std::vector<std::string>& strs): RegressionL2loss(strs) {
  }

  ~RegressionFairLoss() {}

  void GetGradients(const double* score, score_t* gradients,
                    score_t* hessians) const override {
    if (weights_ == nullptr) {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double x = score[i] - label_[i];
        gradients[i] = static_cast<score_t>(c_ * x / (std::fabs(x) + c_));
        hessians[i] = static_cast<score_t>(c_ * c_ / ((std::fabs(x) + c_) * (std::fabs(x) + c_)));
      }
    } else {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double x = score[i] - label_[i];
        gradients[i] = static_cast<score_t>(c_ * x / (std::fabs(x) + c_) * weights_[i]);
        hessians[i] = static_cast<score_t>(c_ * c_ / ((std::fabs(x) + c_) * (std::fabs(x) + c_)) * weights_[i]);
      }
    }
  }

  bool GetDeviceGradientSpec(DeviceGradientSpec* out) const override {
    if (typeid(*this) != typeid(RegressionFairLoss)) {
      return false;
    }
    *out = DeviceGradientSpec();
    out->kind = DeviceGradientSpec::Kind::kFair;
    out->label = label_;
    out->weights = weights_;
    out->param = c_;
    return true;
  }

  bool GetPointwiseLoss(PointwiseLoss* out) const override {
    *out = PointwiseLoss();
    out->kind = PointwiseLoss::Kind::kFair;
    out->param = c_;
    out->sqrt_label = sqrt_;
    return true;
  }

  const char* GetName() const override {
    return "fair";
  }

  bool IsConstantHessian() const override {
    return false;
  }

 protected:
  /*! \brief c for Fair loss */
  double c_;
};


/*!
* \brief Objective function for Poisson regression
*/
class RegressionPoissonLoss: public RegressionL2loss {
 public:
  explicit RegressionPoissonLoss(const Config& config): RegressionL2loss(config) {
    max_delta_step_ = static_cast<double>(config.poisson_max_delta_step);
    if (sqrt_) {
      Log::Warning("Cannot use sqrt transform in %s Regression, will auto disable it", GetName());
      sqrt_ = false;
    }
  }

  explicit RegressionPoissonLoss(const std::vector<std::string>& strs): RegressionL2loss(strs) {
  }

  ~RegressionPoissonLoss() {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    if (sqrt_) {
      Log::Warning("Cannot use sqrt transform in %s Regression, will auto disable it", GetName());
      sqrt_ = false;
    }
    RegressionL2loss::Init(metadata, num_data);
    // Safety check of labels
    label_t miny;
    double sumy;
    Common::ObtainMinMaxSum(label_, num_data_, &miny, static_cast<label_t*>(nullptr), &sumy);
    if (miny < 0.0f) {
      Log::Fatal("[%s]: at least one target label is negative", GetName());
    }
    // The sum is over all rows: one machine or one GPU can hold only zeros. The Booster checks it on the full data
    // before it hands the shards to several GPUs; several machines check it in BoostFromScore, which all of them call
    // (Init does not: a machine whose labels change rebuilds its objective alone).
    if (sumy == 0.0f && Network::num_machines() <= 1 && !IsDataShard()) {
      Log::Fatal("[%s]: sum of labels is zero", GetName());
    }
  }

  /* Parametrize with unbounded internal score "f"; then
   *  loss = exp(f) - label * f
   *  grad = exp(f) - label
   *  hess = exp(f)
   *
   * And the output is exp(f); so the associated metric get s=exp(f)
   * so that its loss = s - label * log(s); a little awkward maybe.
   *
   */
  void GetGradients(const double* score, score_t* gradients,
                    score_t* hessians) const override {
    double exp_max_delta_step_ = std::exp(max_delta_step_);
    if (weights_ == nullptr) {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        double exp_score = std::exp(score[i]);
        gradients[i] = static_cast<score_t>(exp_score - label_[i]);
        hessians[i] = static_cast<score_t>(exp_score * exp_max_delta_step_);
      }
    } else {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        double exp_score = std::exp(score[i]);
        gradients[i] = static_cast<score_t>((exp_score - label_[i]) * weights_[i]);
        hessians[i] = static_cast<score_t>(exp_score * exp_max_delta_step_ * weights_[i]);
      }
    }
  }

  void ConvertOutput(const double* input, double* output) const override {
    output[0] = std::exp(input[0]);
  }

  OutputTransform DescribeOutputTransform() const override {
    return OutputTransform{OutputTransformKind::kExp, 1.0};
  }

  bool GetDeviceGradientSpec(DeviceGradientSpec* out) const override {
    if (typeid(*this) != typeid(RegressionPoissonLoss)) {
      return false;
    }
    *out = DeviceGradientSpec();
    out->kind = DeviceGradientSpec::Kind::kPoisson;
    out->label = label_;
    out->weights = weights_;
    out->param = std::exp(max_delta_step_);
    return true;
  }

  bool GetPointwiseLoss(PointwiseLoss* out) const override {
    *out = PointwiseLoss();
    out->kind = PointwiseLoss::Kind::kPoisson;
    return true;
  }

  const char* GetName() const override {
    return "poisson";
  }

  double BoostFromScore(int) const override {
    const double mean = RegressionL2loss::BoostFromScore(0);
    if (!(mean > 0.0) && Network::num_machines() > 1) {  // (NaN: all weights are zero)
      Log::Fatal("[%s]: sum of labels is zero", GetName());
    }
    return Common::SafeLog(mean);
  }

  double BoostFromScoreWithRowMult(int class_id, const uint8_t* row_mult) const override {
    if (row_mult == nullptr) {
      return BoostFromScore(class_id);
    }
    return Common::SafeLog(RegressionL2loss::BoostFromScoreWithRowMult(0, row_mult));
  }

  double BoostFromScoreWithOffset(int /*class_id*/, const double* offset,
                                  const uint8_t* row_mult) const override {
    if (offset == nullptr || num_data_ <= 0) {
      return BoostFromScore(0);
    }
    double max_off = -std::numeric_limits<double>::infinity();
    for (data_size_t i = 0; i < num_data_; ++i) {
      const double rm = (row_mult != nullptr) ? static_cast<double>(row_mult[i]) : 1.0;
      const double w = ((weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0) * rm;
      if (w > 0.0 && offset[i] > max_off) {
        max_off = offset[i];
      }
    }
    max_off = MaxOverMachines(max_off);
    if (!std::isfinite(max_off)) {
      return 0.0;
    }
    double sum_wy = 0.0;
    double sum_we = 0.0;
    for (data_size_t i = 0; i < num_data_; ++i) {
      const double rm = (row_mult != nullptr) ? static_cast<double>(row_mult[i]) : 1.0;
      const double w = ((weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0) * rm;
      if (w > 0.0) {
        sum_wy += w * static_cast<double>(label_[i]);
        sum_we += w * std::exp(offset[i] - max_off);
      }
    }
    SumOverMachines(&sum_wy, &sum_we);
    if (sum_wy <= 0.0 && Network::num_machines() > 1) {
      Log::Fatal("[%s]: sum of labels is zero", GetName());
    }
    if (sum_wy <= 0.0 || sum_we <= 0.0) {
      return 0.0;
    }
    return std::log(sum_wy) - (max_off + std::log(sum_we));
  }

  bool IsConstantHessian() const override {
    return false;
  }

 protected:
  /*! \brief the starting score with an offset is that of all rows: the machines share its sums, as BoostFromScore
   *  does. An average of the machines' own scores is not the score of all rows */
  static void SumOverMachines(double* a, double* b) {
    if (Network::num_machines() > 1) {
      *a = Network::GlobalSyncUpBySum(*a);
      *b = Network::GlobalSyncUpBySum(*b);
    }
  }
  static double MaxOverMachines(const double a) {
    return Network::num_machines() > 1 ? Network::GlobalSyncUpByMax(a) : a;
  }

  /*! \brief used to safeguard optimization */
  double max_delta_step_;
};

class RegressionQuantileloss : public RegressionL2loss {
 public:
  explicit RegressionQuantileloss(const Config& config): RegressionL2loss(config) {
    alpha_ = static_cast<score_t>(config.alpha);
    if (!(alpha_ > 0 && alpha_ < 1)) {
      Log::Fatal("objective=quantile requires 0 < alpha < 1 (the quantile to predict), but alpha=%g",
                 config.alpha);
    }
  }

  explicit RegressionQuantileloss(const std::vector<std::string>& strs): RegressionL2loss(strs) {
  }

  ~RegressionQuantileloss() {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    RegressionL2loss::Init(metadata, num_data);
    any_nonpositive_weight_ = false;
    if (weights_ != nullptr) {
      for (data_size_t i = 0; i < num_data_; ++i) {
        if (!(static_cast<double>(weights_[i]) > 0.0)) {
          any_nonpositive_weight_ = true;
          break;
        }
      }
    }
  }

  void GetGradients(const double* score, score_t* gradients,
                    score_t* hessians) const override {
    if (weights_ == nullptr) {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        score_t delta = static_cast<score_t>(score[i] - label_[i]);
        if (delta >= 0) {
          gradients[i] = (1.0f - alpha_);
        } else {
          gradients[i] = -alpha_;
        }
        hessians[i] = 1.0f;
      }
    } else {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        score_t delta = static_cast<score_t>(score[i] - label_[i]);
        if (delta >= 0) {
          gradients[i] = static_cast<score_t>((1.0f - alpha_) * weights_[i]);
        } else {
          gradients[i] = static_cast<score_t>(-alpha_ * weights_[i]);
        }
        hessians[i] = static_cast<score_t>(weights_[i]);
      }
    }
  }

  bool GetPointwiseLoss(PointwiseLoss* out) const override {
    *out = PointwiseLoss();
    out->kind = PointwiseLoss::Kind::kQuantile;
    out->param = alpha_;
    out->sqrt_label = sqrt_;
    return true;
  }

  const char* GetName() const override {
    return "quantile";
  }

  double BoostFromScore(int) const override {
    bool has_active = false;
    double score = 0.0;
    if (weights_ != nullptr) {
      for (data_size_t i = 0; i < num_data_; ++i) {
        if (static_cast<double>(weights_[i]) > 0.0) {
          has_active = true;
          break;
        }
      }
      if (has_active) {
        score = [&]() -> double {
          #define data_reader(i) (label_[i])
          #define weight_reader(i) (weights_[i])
          WeightedPercentileFun(label_t, data_reader, weight_reader, num_data_, alpha_);
          #undef data_reader
          #undef weight_reader
        }();
      }
    } else if (num_data_ > 0) {
      has_active = true;
      score = [&]() -> double {
        #define data_reader(i) (label_[i])
        PercentileFun(label_t, data_reader, num_data_, alpha_);
        #undef data_reader
      }();
    }
    if (Network::num_machines() > 1) {
      const double num_active = Network::GlobalSyncUpBySum(has_active ? 1.0 : 0.0);
      return (has_active && num_active > 0.0) ? score * Network::num_machines() / num_active : 0.0;
    }
    return score;
  }

  double BoostFromScoreWithRowMult(int class_id, const uint8_t* row_mult) const override {
    if (row_mult == nullptr) {
      return BoostFromScore(class_id);
    }
    std::vector<data_size_t> active;
    active.reserve(static_cast<size_t>(num_data_));
    bool has_gt1 = false;
    for (data_size_t i = 0; i < num_data_; ++i) {
      if (row_mult[i] > 0u && (weights_ == nullptr || static_cast<double>(weights_[i]) > 0.0)) {
        active.push_back(i);
        if (row_mult[i] > 1u) {
          has_gt1 = true;
        }
      }
    }
    const bool has_active = !active.empty();
    double score = 0.0;
    if (has_active) {
      const data_size_t n_active = static_cast<data_size_t>(active.size());
      if (weights_ == nullptr && !has_gt1) {
        score = [&]() -> double {
          #define data_reader(k) (label_[active[(k)]])
          PercentileFun(label_t, data_reader, n_active, alpha_);
          #undef data_reader
        }();
      } else {
        score = [&]() -> double {
          #define data_reader(k) (label_[active[(k)]])
          #define weight_reader(k) ((weights_ != nullptr ? static_cast<double>(weights_[active[(k)]]) : 1.0) * static_cast<double>(row_mult[active[(k)]]))
          WeightedPercentileFun(label_t, data_reader, weight_reader, n_active, alpha_);
          #undef data_reader
          #undef weight_reader
        }();
      }
    }
    if (Network::num_machines() > 1) {
      const double num_active = Network::GlobalSyncUpBySum(has_active ? 1.0 : 0.0);
      return (has_active && num_active > 0.0) ? score * Network::num_machines() / num_active : 0.0;
    }
    return score;
  }

  bool HasRenewalRowFilter() const override { return any_nonpositive_weight_; }

  bool HasLabelledRow(const data_size_t* index_mapper, const data_size_t* bagging_mapper,
                      data_size_t num_data_in_leaf) const override {
    if (weights_ == nullptr) {
      return num_data_in_leaf > 0;
    }
    for (data_size_t i = 0; i < num_data_in_leaf; ++i) {
      const data_size_t row = (bagging_mapper == nullptr) ? index_mapper[i] : bagging_mapper[index_mapper[i]];
      if (weights_[row] > static_cast<label_t>(0)) {
        return true;
      }
    }
    return false;
  }

  bool IsRenewTreeOutput() const override { return true; }

  double RenewTreeOutput(double, std::function<double(const label_t*, int)> residual_getter,
                         const data_size_t* index_mapper,
                         const data_size_t* bagging_mapper,
                         data_size_t num_data_in_leaf) const override {
    if (weights_ == nullptr) {
      if (bagging_mapper == nullptr) {
        #define data_reader(i) (residual_getter(label_, index_mapper[i]))
        PercentileFun(double, data_reader, num_data_in_leaf, alpha_);
        #undef data_reader
      } else {
        #define data_reader(i) (residual_getter(label_, bagging_mapper[index_mapper[i]]))
        PercentileFun(double, data_reader, num_data_in_leaf, alpha_);
        #undef data_reader
      }
    } else {
      if (bagging_mapper == nullptr) {
        #define data_reader(i) (residual_getter(label_, index_mapper[i]))
        #define weight_reader(i) (weights_[index_mapper[i]])
        WeightedPercentileFun(double, data_reader, weight_reader, num_data_in_leaf, alpha_);
        #undef data_reader
        #undef weight_reader
      } else {
        #define data_reader(i) (residual_getter(label_, bagging_mapper[index_mapper[i]]))
        #define weight_reader(i) (weights_[bagging_mapper[index_mapper[i]]])
        WeightedPercentileFun(double, data_reader, weight_reader, num_data_in_leaf, alpha_);
        #undef data_reader
        #undef weight_reader
      }
    }
  }

 protected:
  score_t alpha_;
  bool any_nonpositive_weight_ = false;
};


/*!
* \brief MAPE Regression Loss
*/
class RegressionMAPELOSS : public RegressionL1loss {
 public:
  explicit RegressionMAPELOSS(const Config& config) : RegressionL1loss(config) {
  }

  explicit RegressionMAPELOSS(const std::vector<std::string>& strs) : RegressionL1loss(strs) {
  }

  ~RegressionMAPELOSS() {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    RegressionL1loss::Init(metadata, num_data);
    for (data_size_t i = 0; i < num_data_; ++i) {
      if (weights_ != nullptr && weights_[i] <= static_cast<label_t>(0)) {
        continue;
      }
      if (std::fabs(label_[i]) < 1) {
        Log::Warning(
          "Some label values are < 1 in absolute value. MAPE is unstable with such values, "
          "so Falcata rounds them to 1.0 when calculating MAPE.");
        break;
      }
    }
    label_weight_.resize(num_data);
    if (weights_ == nullptr) {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        const label_t lw = static_cast<label_t>(1.0f / std::max(1.0f, std::fabs(label_[i])));
        label_weight_[i] = (lw > static_cast<label_t>(0)) ? lw : std::numeric_limits<label_t>::denorm_min();
      }
    } else {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        if (weights_[i] > static_cast<label_t>(0)) {
          const label_t lw = static_cast<label_t>(1.0f / std::max(1.0f, std::fabs(label_[i])) * weights_[i]);
          label_weight_[i] = (lw > static_cast<label_t>(0)) ? lw : std::numeric_limits<label_t>::denorm_min();
        } else {
          label_weight_[i] = static_cast<label_t>(0);
        }
      }
    }
  }

  void GetGradients(const double* score, score_t* gradients,
                    score_t* hessians) const override {
    if (weights_ == nullptr) {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double diff = score[i] - label_[i];
        gradients[i] = static_cast<score_t>(Common::Sign(diff) * label_weight_[i]);
        hessians[i] = 1.0f;
      }
    } else {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double diff = score[i] - label_[i];
        gradients[i] = static_cast<score_t>(Common::Sign(diff) * label_weight_[i]);
        hessians[i] = weights_[i];
      }
    }
  }

  double BoostFromScore(int) const override {
    const double alpha = 0.5;
    bool has_active = false;
    for (data_size_t i = 0; i < num_data_; ++i) {
      if (static_cast<double>(label_weight_[i]) > 0.0) {
        has_active = true;
        break;
      }
    }
    double score = 0.0;
    if (has_active) {
      score = [&]() -> double {
        #define data_reader(i) (label_[i])
        #define weight_reader(i) (label_weight_[i])
        WeightedPercentileFun(label_t, data_reader, weight_reader, num_data_, alpha);
        #undef data_reader
        #undef weight_reader
      }();
    }
    if (Network::num_machines() > 1) {
      const double num_active = Network::GlobalSyncUpBySum(has_active ? 1.0 : 0.0);
      return (has_active && num_active > 0.0) ? score * Network::num_machines() / num_active : 0.0;
    }
    return score;
  }

  double BoostFromScoreWithRowMult(int class_id, const uint8_t* row_mult) const override {
    if (row_mult == nullptr) {
      return BoostFromScore(class_id);
    }
    std::vector<data_size_t> active;
    active.reserve(static_cast<size_t>(num_data_));
    for (data_size_t i = 0; i < num_data_; ++i) {
      if (row_mult[i] > 0u && static_cast<double>(label_weight_[i]) > 0.0) {
        active.push_back(i);
      }
    }
    const bool has_active = !active.empty();
    double score = 0.0;
    if (has_active) {
      const double alpha = 0.5;
      const data_size_t n_active = static_cast<data_size_t>(active.size());
      score = [&]() -> double {
        #define data_reader(k) (label_[active[(k)]])
        #define weight_reader(k) (static_cast<double>(label_weight_[active[(k)]]) * static_cast<double>(row_mult[active[(k)]]))
        WeightedPercentileFun(label_t, data_reader, weight_reader, n_active, alpha);
        #undef data_reader
        #undef weight_reader
      }();
    }
    if (Network::num_machines() > 1) {
      const double num_active = Network::GlobalSyncUpBySum(has_active ? 1.0 : 0.0);
      return (has_active && num_active > 0.0) ? score * Network::num_machines() / num_active : 0.0;
    }
    return score;
  }

  bool IsRenewTreeOutput() const override { return true; }

  double RenewTreeOutput(double, std::function<double(const label_t*, int)> residual_getter,
                         const data_size_t* index_mapper,
                         const data_size_t* bagging_mapper,
                         data_size_t num_data_in_leaf) const override {
    const double alpha = 0.5;
    if (bagging_mapper == nullptr) {
      #define data_reader(i) (residual_getter(label_, index_mapper[i]))
      #define weight_reader(i) (label_weight_[index_mapper[i]])
      WeightedPercentileFun(double, data_reader, weight_reader, num_data_in_leaf, alpha);
      #undef data_reader
      #undef weight_reader
    } else {
      #define data_reader(i) (residual_getter(label_, bagging_mapper[index_mapper[i]]))
      #define weight_reader(i) (label_weight_[bagging_mapper[index_mapper[i]]])
      WeightedPercentileFun(double, data_reader, weight_reader, num_data_in_leaf, alpha);
      #undef data_reader
      #undef weight_reader
    }
  }

  bool GetPointwiseLoss(PointwiseLoss* out) const override {
    *out = PointwiseLoss();
    out->kind = PointwiseLoss::Kind::kMAPE;
    out->sqrt_label = sqrt_;
    return true;
  }

  const char* GetName() const override {
    return "mape";
  }

  bool IsConstantHessian() const override {
    return weights_ == nullptr;
  }

 protected:
  std::vector<label_t> label_weight_;
};



/*!
* \brief Objective function for Gamma regression
*/
class RegressionGammaLoss : public RegressionPoissonLoss {
 public:
  explicit RegressionGammaLoss(const Config& config) : RegressionPoissonLoss(config) {
  }

  explicit RegressionGammaLoss(const std::vector<std::string>& strs) : RegressionPoissonLoss(strs) {
  }

  ~RegressionGammaLoss() {}

  void GetGradients(const double* score, score_t* gradients,
                    score_t* hessians) const override {
    if (weights_ == nullptr) {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        double exp_score = std::exp(-score[i]);
        gradients[i] = static_cast<score_t>(1.0 - label_[i] * exp_score);
        hessians[i] = static_cast<score_t>(label_[i] * exp_score);
      }
    } else {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        if (weights_[i] == 0.0) {
          gradients[i] = static_cast<score_t>(0.0);
          hessians[i] = static_cast<score_t>(0.0);
          continue;
        }
        double exp_score = std::exp(-score[i]);
        gradients[i] = static_cast<score_t>((1.0 - label_[i] * exp_score) * weights_[i]);
        hessians[i] = static_cast<score_t>(label_[i] * exp_score * weights_[i]);
      }
    }
  }

  double BoostFromScoreWithOffset(int /*class_id*/, const double* offset,
                                  const uint8_t* row_mult) const override {
    if (offset == nullptr || num_data_ <= 0) {
      return BoostFromScore(0);
    }
    double max_neg_off = -std::numeric_limits<double>::infinity();
    for (data_size_t i = 0; i < num_data_; ++i) {
      const double rm = (row_mult != nullptr) ? static_cast<double>(row_mult[i]) : 1.0;
      const double w = ((weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0) * rm;
      if (w > 0.0 && -offset[i] > max_neg_off) {
        max_neg_off = -offset[i];
      }
    }
    max_neg_off = MaxOverMachines(max_neg_off);
    if (!std::isfinite(max_neg_off)) {
      return 0.0;
    }
    double sum_wye = 0.0;
    double sum_w = 0.0;
    for (data_size_t i = 0; i < num_data_; ++i) {
      const double rm = (row_mult != nullptr) ? static_cast<double>(row_mult[i]) : 1.0;
      const double w = ((weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0) * rm;
      if (w > 0.0) {
        sum_wye += w * static_cast<double>(label_[i]) * std::exp(-offset[i] - max_neg_off);
        sum_w += w;
      }
    }
    SumOverMachines(&sum_wye, &sum_w);
    if (sum_wye <= 0.0 || sum_w <= 0.0) {
      return 0.0;
    }
    return (max_neg_off + std::log(sum_wye)) - std::log(sum_w);
  }

  bool GetDeviceGradientSpec(DeviceGradientSpec* out) const override {
    if (typeid(*this) != typeid(RegressionGammaLoss)) {
      return false;
    }
    *out = DeviceGradientSpec();
    out->kind = DeviceGradientSpec::Kind::kGamma;
    out->label = label_;
    out->weights = weights_;
    return true;
  }

  bool GetPointwiseLoss(PointwiseLoss* out) const override {
    *out = PointwiseLoss();
    out->kind = PointwiseLoss::Kind::kGamma;
    return true;
  }

  const char* GetName() const override {
    return "gamma";
  }
};

/*!
* \brief Objective function for Tweedie regression
*/
class RegressionTweedieLoss: public RegressionPoissonLoss {
 public:
  explicit RegressionTweedieLoss(const Config& config) : RegressionPoissonLoss(config) {
    rho_ = config.tweedie_variance_power;
  }

  explicit RegressionTweedieLoss(const std::vector<std::string>& strs) : RegressionPoissonLoss(strs) {
  }

  ~RegressionTweedieLoss() {}

  void GetGradients(const double* score, score_t* gradients,
                    score_t* hessians) const override {
    if (weights_ == nullptr) {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        double exp_2_score = std::exp((2 - rho_) * score[i]);
        double g = exp_2_score;
        double h = (2 - rho_) * exp_2_score;
        if (label_[i] != 0.0) {
          double exp_1_score = std::exp((1 - rho_) * score[i]);
          g -= label_[i] * exp_1_score;
          h -= label_[i] * (1 - rho_) * exp_1_score;
        }
        gradients[i] = static_cast<score_t>(g);
        hessians[i] = static_cast<score_t>(h);
      }
    } else {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        if (weights_[i] == 0.0) {
          gradients[i] = static_cast<score_t>(0.0);
          hessians[i] = static_cast<score_t>(0.0);
          continue;
        }
        double exp_2_score = std::exp((2 - rho_) * score[i]);
        double g = exp_2_score;
        double h = (2 - rho_) * exp_2_score;
        if (label_[i] != 0.0) {
          double exp_1_score = std::exp((1 - rho_) * score[i]);
          g -= label_[i] * exp_1_score;
          h -= label_[i] * (1 - rho_) * exp_1_score;
        }
        gradients[i] = static_cast<score_t>(g * weights_[i]);
        hessians[i] = static_cast<score_t>(h * weights_[i]);
      }
    }
  }

  double BoostFromScoreWithOffset(int /*class_id*/, const double* offset,
                                  const uint8_t* row_mult) const override {
    if (offset == nullptr || num_data_ <= 0) {
      return BoostFromScore(0);
    }
    const double c1 = 1.0 - rho_;
    const double c2 = 2.0 - rho_;
    double max_a = -std::numeric_limits<double>::infinity();
    double max_b = -std::numeric_limits<double>::infinity();
    for (data_size_t i = 0; i < num_data_; ++i) {
      const double rm = (row_mult != nullptr) ? static_cast<double>(row_mult[i]) : 1.0;
      const double w = ((weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0) * rm;
      if (w > 0.0) {
        const double a = c1 * offset[i];
        const double b = c2 * offset[i];
        if (a > max_a) max_a = a;
        if (b > max_b) max_b = b;
      }
    }
    max_a = MaxOverMachines(max_a);
    max_b = MaxOverMachines(max_b);
    if (!std::isfinite(max_a) || !std::isfinite(max_b)) {
      return 0.0;
    }
    double sum_num = 0.0;
    double sum_den = 0.0;
    for (data_size_t i = 0; i < num_data_; ++i) {
      const double rm = (row_mult != nullptr) ? static_cast<double>(row_mult[i]) : 1.0;
      const double w = ((weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0) * rm;
      if (w > 0.0) {
        sum_num += w * static_cast<double>(label_[i]) * std::exp(c1 * offset[i] - max_a);
        sum_den += w * std::exp(c2 * offset[i] - max_b);
      }
    }
    SumOverMachines(&sum_num, &sum_den);
    if (sum_num <= 0.0 || sum_den <= 0.0) {
      return 0.0;
    }
    return (max_a + std::log(sum_num)) - (max_b + std::log(sum_den));
  }

  bool GetDeviceGradientSpec(DeviceGradientSpec* out) const override {
    if (typeid(*this) != typeid(RegressionTweedieLoss)) {
      return false;
    }
    *out = DeviceGradientSpec();
    out->kind = DeviceGradientSpec::Kind::kTweedie;
    out->label = label_;
    out->weights = weights_;
    out->param = rho_;
    return true;
  }

  bool GetPointwiseLoss(PointwiseLoss* out) const override {
    *out = PointwiseLoss();
    out->kind = PointwiseLoss::Kind::kTweedie;
    out->param = rho_;
    return true;
  }

  const char* GetName() const override {
    return "tweedie";
  }

 protected:
  double rho_;
};

/*!
* \brief Objective function for Negative Binomial count regression with log link.
*        Parametrized by size/shape r = dispersion > 0 with Var(Y) = mu + mu^2 / r.
*/
class RegressionNegBinLoss : public RegressionPoissonLoss {
 public:
  static constexpr double kMinLogDispersion = -6.0;
  static constexpr double kMaxLogDispersion = 14.0;
  static constexpr int kDispersionUpdateInterval = 10;

  explicit RegressionNegBinLoss(const Config& config) : RegressionPoissonLoss(config) {
    dispersion_ = config.negbin_dispersion;
    if (!(dispersion_ > 0.0) || !std::isfinite(dispersion_)) {
      Log::Fatal("[negative_binomial]: negbin_dispersion must be finite and > 0, got %g", dispersion_);
    }
    config_dispersion_ = dispersion_;
    estimate_dispersion_ = config.negbin_estimate_dispersion;
    #ifdef USE_METAL
    use_metal_ = (config.device_type == std::string("metal"));
    #endif  // USE_METAL
    staged_dispersion_ = dispersion_;
    iter_count_ = 0;
  }

  explicit RegressionNegBinLoss(const std::vector<std::string>& strs) : RegressionPoissonLoss(strs) {
    dispersion_ = 1.0;
    estimate_dispersion_ = false;
    for (const auto& s : strs) {
      auto tokens = Common::Split(s.c_str(), ':');
      if (tokens.size() == 2 && tokens[0] == std::string("dispersion")) {
        double parsed = 1.0;
        Common::Atof(tokens[1].c_str(), &parsed);
        if (std::isfinite(parsed) && parsed > 0.0) {
          dispersion_ = parsed;
        }
      }
    }
    config_dispersion_ = dispersion_;
    staged_dispersion_ = dispersion_;
    iter_count_ = 0;
  }

  ~RegressionNegBinLoss() {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    RegressionPoissonLoss::Init(metadata, num_data);
    iter_count_ = 0;
    dispersion_history_.clear();
    // the moments of this machine's rows only: SyncInitialDispersion takes those of all rows. (A GPU's estimate is
    // never used: the ranks take the Booster's, NCCLGBDT::PushDispersionToRanks)
    dispersion_is_local_ = estimate_dispersion_ && Network::num_machines() > 1;
    if (estimate_dispersion_) {
      dispersion_ = EstimateMoMDispersion(/*all_rows=*/false);
    }
    staged_dispersion_ = dispersion_;
  }

  /*! \brief sums over all rows of the machines (CUDA: of the GPUs) from the sums over the local ones; every rank calls
   *  it together, so only the gradients use it */
  virtual void SumOverShards(double* values, int count) const {
    if (Network::num_machines() > 1) {
      for (int i = 0; i < count; ++i) {
        values[i] = Network::GlobalSyncUpBySum(values[i]);
      }
    }
  }

  /*! \brief the first gradients of a training on several machines: every machine takes the dispersion of all rows.
   *  Machines with their own dispersion would add up gradients of different losses */
  void SyncInitialDispersion() const {
    if (dispersion_is_local_) {
      dispersion_ = EstimateMoMDispersion(/*all_rows=*/true);
      // estimation switched on during the training: the earlier rounds hold the local estimate
      dispersion_history_.assign(dispersion_history_.size(), dispersion_);
      dispersion_is_local_ = false;
    }
  }

  double EstimateMoMDispersion(const bool all_rows) const {
    if (num_data_ <= 0 && !all_rows) {
      return dispersion_;
    }
    double sum_w = 0.0;
    double sum_wy = 0.0;
    double sum_wy2 = 0.0;
    for (data_size_t i = 0; i < num_data_; ++i) {
      const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
      const double y = static_cast<double>(label_[i]);
      sum_w += w;
      sum_wy += w * y;
      sum_wy2 += w * y * y;
    }
    if (all_rows) {
      double sums[3] = {sum_w, sum_wy, sum_wy2};
      SumOverShards(sums, 3);
      sum_w = sums[0];
      sum_wy = sums[1];
      sum_wy2 = sums[2];
    }
    if (sum_w <= 0.0) {
      return 1.0;
    }
    const double mean = sum_wy / sum_w;
    const double var = (sum_wy2 / sum_w) - mean * mean;
    const double excess = var - mean;
    if (excess > 1e-12 && mean > 0.0) {
      const double r0 = (mean * mean) / excess;
      const double log_r = DistClamp(std::log(r0), kMinLogDispersion, kMaxLogDispersion);
      return std::exp(log_r);
    }
    return 1.0e4;
  }

  double EstimateProfileMLEDispersionHost(const double* score, double init_r) const {
    double log_r = DistClamp(std::log(init_r > 0.0 ? init_r : 1.0), kMinLogDispersion, kMaxLogDispersion);
    for (int step = 0; step < 8; ++step) {
      const double r = std::exp(log_r);
      const double psi_r = DistDigamma(r);
      const double psi1_r = DistTrigamma(r);
      double sum_g = 0.0;
      double sum_h = 0.0;
      double sum_hf = 0.0;
      bool metal_done = false;
      #ifdef USE_METAL
      if (use_metal_) {
        metal_done = metal::MetalNegBinProfileMLESums(
            num_data_, score, label_, weights_, r, log_r, psi_r, psi1_r,
            &sum_g, &sum_h, &sum_hf);
      }
      #endif  // USE_METAL
      if (!metal_done) {
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(+:sum_g, sum_h, sum_hf)
        for (data_size_t i = 0; i < num_data_; ++i) {
          const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
          if (w <= 0.0) {
            continue;
          }
          const double y = static_cast<double>(label_[i]);
          const double m = DistClamp(score[i], -80.0, 80.0);
          const double delta = m - log_r;
          double p, q, log_inv_p;
          if (delta >= 0.0) {
            const double e = std::exp(-delta);
            q = 1.0 / (1.0 + e);
            p = e * q;
            log_inv_p = delta + std::log1p(e);
          } else {
            const double e = std::exp(delta);
            p = 1.0 / (1.0 + e);
            q = e * p;
            log_inv_p = std::log1p(e);
          }
          const double gu = r * (psi_r - DistDigamma(y + r) + log_inv_p + (y * p / r) - q);
          const double hu = r * r * (psi1_r - DistTrigamma(y + r)) - r * q * q - y * p * p + gu;
          const double hf = DistNegBinFisherLogR(std::exp(m), r, p, q);
          sum_g += w * gu;
          sum_h += w * hu;
          sum_hf += w * hf;
        }
      }
      double sums[3] = {sum_g, sum_h, sum_hf};
      SumOverShards(sums, 3);
      sum_g = sums[0];
      sum_h = sums[1];
      sum_hf = sums[2];
      const double denom = (std::isfinite(sum_h) && sum_h >= 0.1 * sum_hf && sum_h > 1e-12)
                               ? sum_h
                               : std::max(sum_hf, 1e-12);
      const double delta_u = DistClamp(sum_g / denom, -1.5, 1.5);
      const double next_log_r = DistClamp(log_r - delta_u, kMinLogDispersion, kMaxLogDispersion);
      if (std::fabs(next_log_r - log_r) < 1e-7) {
        log_r = next_log_r;
        break;
      }
      log_r = next_log_r;
    }
    return std::exp(log_r);
  }

  void GetGradients(const double* score, score_t* gradients,
                    score_t* hessians) const override {
    SyncInitialDispersion();
    double active_r = dispersion_;
    if (estimate_dispersion_ && iter_count_ > 0 && (iter_count_ % kDispersionUpdateInterval == 0)) {
      active_r = EstimateProfileMLEDispersionHost(score, dispersion_);
    }
    staged_dispersion_ = active_r;
    const double r = active_r;
    #ifdef USE_METAL
    if (use_metal_ &&
        metal::MetalNegBinGetGradients(num_data_, score, label_, weights_, r, gradients, hessians)) {
      return;
    }
    #endif  // USE_METAL
    const double log_r = std::log(r);
    if (weights_ == nullptr) {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double y = static_cast<double>(label_[i]);
        const double delta = score[i] - log_r;
        double p, q;
        if (delta >= 0.0) {
          const double e = std::exp(-delta);
          q = 1.0 / (1.0 + e);
          p = e * q;
        } else {
          const double e = std::exp(delta);
          p = 1.0 / (1.0 + e);
          q = e * p;
        }
        const double g = r * q - p * y;
        const double h = p * q * (y + r);
        gradients[i] = static_cast<score_t>(g);
        hessians[i] = static_cast<score_t>(h > 1e-16 ? h : 1e-16);
      }
    } else {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double w = static_cast<double>(weights_[i]);
        if (w == 0.0) {
          gradients[i] = static_cast<score_t>(0.0);
          hessians[i] = static_cast<score_t>(0.0);
          continue;
        }
        const double y = static_cast<double>(label_[i]);
        const double delta = score[i] - log_r;
        double p, q;
        if (delta >= 0.0) {
          const double e = std::exp(-delta);
          q = 1.0 / (1.0 + e);
          p = e * q;
        } else {
          const double e = std::exp(delta);
          p = 1.0 / (1.0 + e);
          q = e * p;
        }
        const double g = (r * q - p * y) * w;
        const double h = p * q * (y + r) * w;
        gradients[i] = static_cast<score_t>(g);
        hessians[i] = static_cast<score_t>(h > 1e-16 * w ? h : 1e-16 * w);
      }
    }
  }

  double BoostFromScoreWithOffset(int class_id, const double* offset,
                                  const uint8_t* row_mult) const override {
    SyncInitialDispersion();  // the machines add up gradients of the same loss below
    double c = RegressionPoissonLoss::BoostFromScoreWithOffset(class_id, offset, row_mult);
    if (offset == nullptr || num_data_ <= 0) {
      return c;
    }
    const double r = dispersion_;
    const double log_r = std::log(r);
    for (int it = 0; it < 8; ++it) {
      double g_sum = 0.0;
      double h_sum = 0.0;
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double rm = (row_mult != nullptr) ? static_cast<double>(row_mult[i]) : 1.0;
        const double w = ((weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0) * rm;
        if (w <= 0.0) {
          continue;
        }
        const double y = static_cast<double>(label_[i]);
        const double delta = offset[i] + c - log_r;
        double p, q;
        if (delta >= 0.0) {
          const double e = std::exp(-delta);
          q = 1.0 / (1.0 + e);
          p = e * q;
        } else {
          const double e = std::exp(delta);
          p = 1.0 / (1.0 + e);
          q = e * p;
        }
        g_sum += w * (r * q - p * y);
        h_sum += w * p * q * (y + r);
      }
      SumOverMachines(&g_sum, &h_sum);
      if (!(h_sum > 1e-16)) {
        break;
      }
      const double step = DistClamp(g_sum / h_sum, -2.0, 2.0);
      c -= step;
      if (std::fabs(step) < 1e-12) {
        break;
      }
    }
    return c;
  }

  void OnCommitIter() const override {
    dispersion_history_.push_back(dispersion_);
    dispersion_ = staged_dispersion_;
    ++iter_count_;
  }

  void OnDiscardIter() const override {
    staged_dispersion_ = dispersion_;
  }

  void OnRollbackIter() const override {
    if (!dispersion_history_.empty()) {
      dispersion_ = dispersion_history_.back();
      dispersion_history_.pop_back();
    }
    staged_dispersion_ = dispersion_;
    if (iter_count_ > 0) {
      --iter_count_;
    }
  }

  void OnResetState() const override {
    iter_count_ = 0;
    dispersion_history_.clear();
    staged_dispersion_ = dispersion_;
  }

  bool HasStatefulIterHistory() const override { return true; }

  void TransferStateFrom(const ObjectiveFunction* prev) const override {
    if (prev == nullptr) {
      return;
    }
    if (const auto* prev_nb = dynamic_cast<const RegressionNegBinLoss*>(prev)) {
      // Preserve estimated/running dispersion across unrelated rebuilds (e.g., training data or
      // metadata refresh, learning_rate/other objective param resets, or changing the unused
      // negbin_dispersion while negbin_estimate_dispersion=true), but let an explicit change to
      // fixed negbin_dispersion or toggling negbin_estimate_dispersion take effect cleanly
      // (including across subsequent rollbacks).
      const bool keep_dispersion =
          (prev_nb->estimate_dispersion_ == estimate_dispersion_) &&
          (estimate_dispersion_ || prev_nb->config_dispersion_ == config_dispersion_);
      if (keep_dispersion) {
        dispersion_ = prev_nb->dispersion_;
        staged_dispersion_ = prev_nb->staged_dispersion_;
        dispersion_history_ = prev_nb->dispersion_history_;
        dispersion_is_local_ = prev_nb->dispersion_is_local_;
      } else {
        dispersion_history_.assign(prev_nb->dispersion_history_.size(), dispersion_);
      }
      iter_count_ = prev_nb->iter_count_;
      return;
    }
    const double prev_r = prev->GetNegBinDispersion();
    if (prev_r > 0.0 && std::isfinite(prev_r)) {
      dispersion_ = prev_r;
      staged_dispersion_ = prev_r;
      dispersion_is_local_ = false;
    }
  }

  double GetNegBinDispersion() const override {
    return dispersion_;
  }

  bool GetPointwiseLoss(PointwiseLoss* out) const override {
    *out = PointwiseLoss();
    out->kind = PointwiseLoss::Kind::kNegativeBinomial;
    out->param = staged_dispersion_;
    return true;
  }

  const char* GetName() const override {
    return "negative_binomial";
  }

  std::string ToString() const override {
    std::ostringstream str_buf;
    str_buf << GetName() << " dispersion:" << std::setprecision(17) << dispersion_;
    return str_buf.str();
  }

 protected:
  mutable double dispersion_ = 1.0;
  mutable double staged_dispersion_ = 1.0;
  double config_dispersion_ = 1.0;
  mutable int iter_count_ = 0;
  mutable std::vector<double> dispersion_history_;
  bool estimate_dispersion_ = false;
  /*! \brief dispersion_ is the estimate of this machine's rows alone */
  mutable bool dispersion_is_local_ = false;
  #ifdef USE_METAL
  bool use_metal_ = false;
  #endif  // USE_METAL
};

#undef PercentileFun
#undef WeightedPercentileFun

}  // namespace Falcata
#endif   // FALCATA_SRC_OBJECTIVE_REGRESSION_OBJECTIVE_HPP_
