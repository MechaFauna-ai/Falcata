/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_MULTICLASS_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_MULTICLASS_OBJECTIVE_HPP_

#include <Falcata/network.h>
#include <Falcata/objective_function.h>

#include <string>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "binary_objective.hpp"

#if defined(_MSC_VER)
#define FALCATA_MC_OBJ_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define FALCATA_MC_OBJ_RESTRICT __restrict__
#else
#define FALCATA_MC_OBJ_RESTRICT
#endif

namespace Falcata {
/*!
* \brief Objective function for multiclass classification, use softmax as objective functions
*/
class MulticlassSoftmax: public ObjectiveFunction {
 public:
  explicit MulticlassSoftmax(const Config& config) {
    num_class_ = config.num_class;
    // In random forest mode (boosting=rf), gradients are computed once at the initial class prior and never updated.
    // Using the softmax Hessian f * p_k * (1 - p_k) scales each class's leaf Newton steps by 1 / (f * p_k * (1 - p_k)),
    // making rare-class leaves 100x+ larger than common-class leaves and causing argmax/softmax to overpredict rare
    // classes (#779). Fit class-k indicator targets y_k with unit Hessian instead so each leaf stores its class share
    // (smoothed toward init_score -- p_k under fresh boost_from_average=true, 0 otherwise -- when lambda_l2 > 0), and
    // normalize the forest's averaged class shares at prediction time.
    class_share_ = config.boosting == std::string("rf");
    // This factor is to rescale the redundant form of K-classification, to the non-redundant form.
    // In the traditional settings of K-classification, there is one redundant class, whose output is set to 0 (like the class 0 in binary classification).
    // This is from the Friedman GBDT paper.
    factor_ = static_cast<double>(num_class_) / (num_class_ - 1.0f);
  }

  explicit MulticlassSoftmax(const std::vector<std::string>& strs) {
    num_class_ = -1;
    class_share_ = false;
    for (auto str : strs) {
      if (str == std::string("class_share")) {
        class_share_ = true;
        continue;
      }
      auto tokens = Common::Split(str.c_str(), ':');
      if (tokens.size() == 2) {
        if (tokens[0] == std::string("num_class")) {
          Common::Atoi(tokens[1].c_str(), &num_class_);
        }
      }
    }
    if (num_class_ < 0) {
      Log::Fatal("Objective should contain num_class field");
    }
    factor_ = static_cast<double>(num_class_) / (num_class_ - 1.0f);
  }

  ~MulticlassSoftmax() {
  }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    metadata.CheckNoNaNLabels("objective", GetName());
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    label_int_.resize(num_data_);
    class_init_probs_.resize(num_class_, 0.0);
    double sum_weight = 0.0;
    for (int i = 0; i < num_data_; ++i) {
      // range first: casting a label beyond int (or inf) to int is undefined behaviour
      if (!(label_[i] > -1.0f && label_[i] < static_cast<label_t>(num_class_))) {
        Log::Fatal("Label must be in [0, %d), but found %g in label", num_class_, static_cast<double>(label_[i]));
      }
      label_int_[i] = static_cast<int>(label_[i]);
      if (label_int_[i] < 0 || label_int_[i] >= num_class_) {
        Log::Fatal("Label must be in [0, %d), but found %d in label", num_class_, label_int_[i]);
      }
      if (weights_ == nullptr) {
        class_init_probs_[label_int_[i]] += 1.0;
      } else {
        class_init_probs_[label_int_[i]] += weights_[i];
        sum_weight += weights_[i];
      }
    }
    if (weights_ == nullptr) {
      sum_weight = num_data_;
    }
    if (Network::num_machines() > 1) {
      sum_weight = Network::GlobalSyncUpBySum(sum_weight);
      for (int i = 0; i < num_class_; ++i) {
        class_init_probs_[i] = Network::GlobalSyncUpBySum(class_init_probs_[i]);
      }
    }
    for (int i = 0; i < num_class_; ++i) {
      class_init_probs_[i] /= sum_weight;
    }
  }

  void GetGradients(const double* score, score_t* gradients, score_t* hessians) const override {
    if (num_data_ <= 0 || num_class_ <= 0) {
      return;
    }
    if (class_share_) {
      if (weights_ == nullptr) {
        GetGradientsClassShareImpl<false>(score, gradients, hessians);
      } else {
        GetGradientsClassShareImpl<true>(score, gradients, hessians);
      }
      return;
    }
    if (weights_ == nullptr) {
      GetGradientsImpl<false>(score, gradients, hessians);
    } else {
      GetGradientsImpl<true>(score, gradients, hessians);
    }
  }

  bool IsConstantHessian() const override {
    return class_share_ && weights_ == nullptr;
  }

  bool GetDeviceGradientSpec(DeviceGradientSpec* out) const override {
    if (class_share_) {
      return false;
    }
    *out = DeviceGradientSpec();
    out->kind = DeviceGradientSpec::Kind::kSoftmax;
    out->label = label_;
    out->weights = weights_;
    out->factor = factor_;
    return true;
  }

  void ConvertOutput(const double* input, double* output) const override {
    if (!class_share_) {
      Common::Softmax(input, output, num_class_);
      return;
    }
    double sum = 0.0;
    double max_val = 0.0;
    bool has_nan = false;
    for (int k = 0; k < num_class_; ++k) {
      const double v = input[k];
      if (std::isnan(v)) {
        has_nan = true;
      } else {
        const double c = v > 0.0 ? v : 0.0;
        output[k] = c;
        if (c > max_val) {
          max_val = c;
        }
        sum += c;
      }
    }
    if (has_nan) {
      const double nan_val = std::numeric_limits<double>::quiet_NaN();
      for (int k = 0; k < num_class_; ++k) {
        output[k] = nan_val;
      }
    } else if (std::isinf(sum) && std::isfinite(max_val) && max_val > 0.0) {
      // Finite positive values overflowed sum to +inf: rescale by max_val so the row still sums to 1.
      double scaled_sum = 0.0;
      for (int k = 0; k < num_class_; ++k) {
        output[k] /= max_val;
        scaled_sum += output[k];
      }
      for (int k = 0; k < num_class_; ++k) {
        output[k] /= scaled_sum;
      }
    } else if (sum > 0.0) {
      for (int k = 0; k < num_class_; ++k) {
        output[k] /= sum;
      }
    } else {
      const double uniform = 1.0 / static_cast<double>(num_class_);
      for (int k = 0; k < num_class_; ++k) {
        output[k] = uniform;
      }
    }
  }

  OutputTransform DescribeOutputTransform() const override {
    return OutputTransform{class_share_ ? OutputTransformKind::kNormalize : OutputTransformKind::kSoftmax, 1.0};
  }

  const char* GetName() const override {
    return "multiclass";
  }

  std::string ToString() const override {
    std::stringstream str_buf;
    str_buf << GetName() << " ";
    str_buf << "num_class:" << num_class_;
    if (class_share_) {
      str_buf << " class_share";
    }
    return str_buf.str();
  }

  bool SkipEmptyClass() const override { return true; }

  int NumModelPerIteration() const override { return num_class_; }

  int NumPredictOneRow() const override { return num_class_; }

  bool NeedAccuratePrediction() const override { return false; }

  double BoostFromScore(int class_id) const override {
    if (class_share_) {
      const double p = class_init_probs_[class_id];
      return std::isfinite(p) ? p : 0.0;
    }
    return std::log(std::max<double>(kEpsilon, class_init_probs_[class_id]));
  }

  double BoostFromScoreWithRowMult(int class_id, const uint8_t* row_mult) const override {
    if (row_mult == nullptr) {
      return BoostFromScore(class_id);
    }
    double class_w = 0.0;
    double sum_w = 0.0;
    for (data_size_t i = 0; i < num_data_; ++i) {
      const uint8_t m = row_mult[i];
      if (m == 0u) continue;
      const double w = (weights_ != nullptr) ? (static_cast<double>(weights_[i]) * static_cast<double>(m))
                                             : static_cast<double>(m);
      if (label_int_[i] == class_id) {
        class_w += w;
      }
      sum_w += w;
    }
    if (Network::num_machines() > 1) {
      class_w = Network::GlobalSyncUpBySum(class_w);
      sum_w = Network::GlobalSyncUpBySum(sum_w);
    }
    const double prob = (sum_w > 0.0) ? (class_w / sum_w) : 0.0;
    if (class_share_) {
      return std::isfinite(prob) ? prob : 0.0;
    }
    return std::log(std::max<double>(kEpsilon, prob));
  }

  bool ClassNeedTrain(int class_id) const override {
    if (std::fabs(class_init_probs_[class_id]) <= kEpsilon
        || std::fabs(class_init_probs_[class_id]) >= 1.0 - kEpsilon) {
      return false;
    } else {
      return true;
    }
  }

  bool ClassNeedTrainWithRowMult(int class_id, const uint8_t* row_mult) const override {
    if (row_mult == nullptr) {
      return ClassNeedTrain(class_id);
    }
    double class_w = 0.0;
    double sum_w = 0.0;
    for (data_size_t i = 0; i < num_data_; ++i) {
      const uint8_t m = row_mult[i];
      if (m == 0u) continue;
      const double w = (weights_ != nullptr) ? (static_cast<double>(weights_[i]) * static_cast<double>(m))
                                             : static_cast<double>(m);
      if (label_int_[i] == class_id) {
        class_w += w;
      }
      sum_w += w;
    }
    if (Network::num_machines() > 1) {
      class_w = Network::GlobalSyncUpBySum(class_w);
      sum_w = Network::GlobalSyncUpBySum(sum_w);
    }
    if (sum_w <= 0.0) {
      return false;
    }
    const double prob = class_w / sum_w;
    return !(std::fabs(prob) <= kEpsilon || std::fabs(prob) >= 1.0 - kEpsilon);
  }

 protected:
  static constexpr data_size_t kMaxSoftmaxTileRows = 64;
  static constexpr int kMaxTiledClasses = 4096;

  static inline data_size_t SelectSoftmaxTileRows(int num_class) {
    if (num_class <= 56) {
      return 64;
    } else if (num_class <= 112) {
      return 32;
    } else if (num_class <= 224) {
      return 16;
    } else {
      return 8;
    }
  }

  template <bool USE_WEIGHTS>
  void GetGradientsImpl(const double* score, score_t* gradients, score_t* hessians) const {
    const size_t stride = static_cast<size_t>(num_data_);
    const double factor = factor_;
    const int* labels_data = label_int_.data();
    if (num_class_ > kMaxTiledClasses) {
      [[maybe_unused]] const int num_threads = std::max(1, OMP_NUM_THREADS());
      #pragma omp parallel num_threads(num_threads)
      {
        std::vector<double> rec(static_cast<size_t>(num_class_));
        #pragma omp for schedule(static)
        for (data_size_t i = 0; i < num_data_; ++i) {
          for (int k = 0; k < num_class_; ++k) {
            const size_t idx = stride * static_cast<size_t>(k) + static_cast<size_t>(i);
            rec[k] = static_cast<double>(score[idx]);
          }
          Common::Softmax(&rec);
          const int label = labels_data[i];
          const label_t w = USE_WEIGHTS ? weights_[i] : static_cast<label_t>(1.0f);
          for (int k = 0; k < num_class_; ++k) {
            const double p = rec[k];
            const size_t idx = stride * static_cast<size_t>(k) + static_cast<size_t>(i);
            if constexpr (USE_WEIGHTS) {
              gradients[idx] = static_cast<score_t>((label == k ? (p - 1.0f) : p) * w);
              hessians[idx] = static_cast<score_t>((factor * p * (1.0f - p)) * w);
            } else {
              (void)w;
              gradients[idx] = static_cast<score_t>(label == k ? (p - 1.0f) : p);
              hessians[idx] = static_cast<score_t>(factor * p * (1.0f - p));
            }
          }
        }
      }
      return;
    }

    const data_size_t tile_rows = SelectSoftmaxTileRows(num_class_);
    const data_size_t num_tiles = (num_data_ - 1) / tile_rows + 1;
    [[maybe_unused]] const int num_threads = std::max(1, std::min<int>(OMP_NUM_THREADS(), static_cast<int>(num_tiles)));
    #pragma omp parallel num_threads(num_threads)
    {
      std::vector<double> exp_buf(static_cast<size_t>(tile_rows) * static_cast<size_t>(num_class_));
      double max_val[kMaxSoftmaxTileRows];
      double wsum[kMaxSoftmaxTileRows];
      #pragma omp for schedule(static)
      for (data_size_t tile = 0; tile < num_tiles; ++tile) {
        const data_size_t i0 = tile * tile_rows;
        const data_size_t b = std::min(tile_rows, num_data_ - i0);
        const size_t b_sz = static_cast<size_t>(b);
        double* exp_base = exp_buf.data();

        // Pass 1: stage score tile into L1-resident buffer and find row-wise max in exact k = 0..K-1 order.
        {
          const double* score_0 = score + static_cast<size_t>(i0);
          for (data_size_t j = 0; j < b; ++j) {
            const double s = score_0[j];
            exp_base[j] = s;
            max_val[j] = s;
          }
        }
        for (int k = 1; k < num_class_; ++k) {
          const double* score_k = score + static_cast<size_t>(k) * stride + static_cast<size_t>(i0);
          double* exp_k = exp_base + static_cast<size_t>(k) * b_sz;
          for (data_size_t j = 0; j < b; ++j) {
            const double s = score_k[j];
            exp_k[j] = s;
            max_val[j] = std::max(s, max_val[j]);
          }
        }

        // Pass 2: exp(s - max_val) in-place and accumulate wsum in exact k = 0..K-1 order.
        for (data_size_t j = 0; j < b; ++j) {
          wsum[j] = 0.0;
        }
        for (int k = 0; k < num_class_; ++k) {
          double* exp_k = exp_base + static_cast<size_t>(k) * b_sz;
          #if defined(_MSC_VER)
          #pragma loop(no_vector)
          #endif
          for (data_size_t j = 0; j < b; ++j) {
            const double e = std::exp(exp_k[j] - max_val[j]);
            exp_k[j] = e;
            wsum[j] += e;
          }
        }

        // Pass 3a: branchless vectorizable exact IEEE-754 division p = exp / wsum and contiguous grad/hess writes.
        const label_t* FALCATA_MC_OBJ_RESTRICT weights_tile = USE_WEIGHTS ? (weights_ + i0) : nullptr;
        for (int k = 0; k < num_class_; ++k) {
          const double* FALCATA_MC_OBJ_RESTRICT exp_k = exp_base + static_cast<size_t>(k) * b_sz;
          const size_t offset = static_cast<size_t>(k) * stride + static_cast<size_t>(i0);
          score_t* FALCATA_MC_OBJ_RESTRICT grad_k = gradients + offset;
          score_t* FALCATA_MC_OBJ_RESTRICT hess_k = hessians + offset;
          if constexpr (USE_WEIGHTS) {
            for (data_size_t j = 0; j < b; ++j) {
              const double p = exp_k[j] / wsum[j];
              const label_t w = weights_tile[j];
              grad_k[j] = static_cast<score_t>(p * w);
              hess_k[j] = static_cast<score_t>((factor * p * (1.0f - p)) * w);
            }
          } else {
            (void)weights_tile;
            for (data_size_t j = 0; j < b; ++j) {
              const double p = exp_k[j] / wsum[j];
              grad_k[j] = static_cast<score_t>(p);
              hess_k[j] = static_cast<score_t>(factor * p * (1.0f - p));
            }
          }
        }

        // Pass 3b: adjust only the single true-class gradient per row in the tile (exact bit-identical p - 1.0f).
        const int* FALCATA_MC_OBJ_RESTRICT labels_tile = labels_data + i0;
        for (data_size_t j = 0; j < b; ++j) {
          const int lbl = labels_tile[j];
          const double p = exp_base[static_cast<size_t>(lbl) * b_sz + static_cast<size_t>(j)] / wsum[j];
          const size_t offset = static_cast<size_t>(lbl) * stride + static_cast<size_t>(i0 + j);
          if constexpr (USE_WEIGHTS) {
            gradients[offset] = static_cast<score_t>((p - 1.0f) * weights_tile[j]);
          } else {
            gradients[offset] = static_cast<score_t>(p - 1.0f);
          }
        }
      }
    }
  }

  template <bool USE_WEIGHTS>
  void GetGradientsClassShareImpl(const double* score, score_t* gradients, score_t* hessians) const {
    const size_t stride = static_cast<size_t>(num_data_);
    const int* labels_data = label_int_.data();
    [[maybe_unused]] const int num_threads = std::max(1, OMP_NUM_THREADS());
    for (int k = 0; k < num_class_; ++k) {
      const size_t offset = stride * static_cast<size_t>(k);
      const double* score_k = score + offset;
      score_t* grad_k = gradients + offset;
      score_t* hess_k = hessians + offset;
      #pragma omp parallel for num_threads(num_threads) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double s = score_k[i];
        const double diff = (labels_data[i] == k) ? (s - 1.0) : s;
        if constexpr (USE_WEIGHTS) {
          const double w = static_cast<double>(weights_[i]);
          grad_k[i] = static_cast<score_t>(diff * w);
          hess_k[i] = static_cast<score_t>(w);
        } else {
          grad_k[i] = static_cast<score_t>(diff);
          hess_k[i] = static_cast<score_t>(1.0f);
        }
      }
    }
  }

  double factor_;
  bool class_share_ = false;
  /*! \brief Number of data */
  data_size_t num_data_ = 0;
  /*! \brief Number of classes */
  int num_class_ = 0;
  /*! \brief Pointer of label */
  const label_t* label_ = nullptr;
  /*! \brief Corresponding integers of label_ */
  std::vector<int> label_int_;
  /*! \brief Weights for data */
  const label_t* weights_ = nullptr;
  std::vector<double> class_init_probs_;
};

/*!
* \brief Objective function for multiclass classification, use one-vs-all binary objective function
*/
class MulticlassOVA: public ObjectiveFunction {
 public:
  explicit MulticlassOVA(const Config& config) {
    num_class_ = config.num_class;
    for (int i = 0; i < num_class_; ++i) {
      binary_loss_.emplace_back(
        new BinaryLogloss(config, [i](label_t label) { return static_cast<int>(label) == i; }));
    }
    sigmoid_ = config.sigmoid;
  }

  explicit MulticlassOVA(const std::vector<std::string>& strs) {
    num_class_ = -1;
    sigmoid_ = -1;
    for (auto str : strs) {
      auto tokens = Common::Split(str.c_str(), ':');
      if (tokens.size() == 2) {
        if (tokens[0] == std::string("num_class")) {
          Common::Atoi(tokens[1].c_str(), &num_class_);
        } else if (tokens[0] == std::string("sigmoid")) {
          Common::AtofPrecise(tokens[1].c_str(), &sigmoid_);
        }
      }
    }
    if (num_class_ < 0) {
      Log::Fatal("Objective should contain num_class field");
    }
    if (!std::isfinite(sigmoid_) || sigmoid_ <= 0.0) {
      Log::Fatal("Sigmoid parameter %f should be greater than zero", sigmoid_);
    }
  }

  ~MulticlassOVA() {
  }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    metadata.CheckNoNaNLabels("objective", GetName());
    num_data_ = num_data;
    label_ = metadata.label();
    for (int i = 0; i < num_class_; ++i) {
      binary_loss_[i]->Init(metadata, num_data);
    }
    rm_is_full_dataset_ = true;
    last_rm_owner_ = nullptr;
    last_rm_version_ = 0;
  }

  void UpdateRowMult(const uint8_t* host_row_mult,
                     const uint8_t* /*cuda_row_mult*/ = nullptr,
                     const void* owner = nullptr,
                     uint64_t version = 0) const override {
    if (num_class_ <= 0 || binary_loss_.empty() || !binary_loss_[0]->is_unbalance()) {
      return;
    }
    if (host_row_mult == nullptr) {
      if (!rm_is_full_dataset_) {
        for (int i = 0; i < num_class_; ++i) {
          binary_loss_[i]->RestoreInitLabelWeights();
        }
        rm_is_full_dataset_ = true;
        last_rm_owner_ = nullptr;
        last_rm_version_ = 0;
      }
      return;
    }
    if (owner != nullptr && !rm_is_full_dataset_ &&
        last_rm_owner_ == owner && last_rm_version_ == version) {
      return;
    }
    std::vector<int64_t> counts(static_cast<size_t>(num_class_) + 1u, 0);
    CountActiveClassHistHost(host_row_mult, &counts);
    if (Network::num_machines() > 1) {
      counts = Network::GlobalSum(&counts);
    }
    const int64_t total_active = counts[static_cast<size_t>(num_class_)];
    for (int c = 0; c < num_class_; ++c) {
      const int64_t pos = counts[static_cast<size_t>(c)];
      const int64_t neg = total_active - pos;
      binary_loss_[c]->ApplyCountedLabelWeights(pos, neg, /*is_full_init=*/false, owner, version);
    }
    rm_is_full_dataset_ = false;
    last_rm_owner_ = owner;
    last_rm_version_ = version;
  }

  bool GetDeviceGradientSpec(DeviceGradientSpec* out) const override {
    DeviceGradientSpec spec;
    for (const auto& loss : binary_loss_) {
      DeviceGradientSpec one;
      if (!loss->GetLogisticSpec(&one)) {
        return false;
      }
      spec.class_weights.emplace_back(one.negative_weight, one.positive_weight);
      spec.sigmoid = one.sigmoid;
      spec.weights = one.weights;
    }
    spec.kind = DeviceGradientSpec::Kind::kOneVsAll;
    spec.label = label_;
    *out = spec;
    return !binary_loss_.empty();
  }

  void GetGradients(const double* score, score_t* gradients, score_t* hessians) const override {
    for (int i = 0; i < num_class_; ++i) {
      int64_t offset = static_cast<int64_t>(num_data_) * i;
      binary_loss_[i]->GetGradients(score + offset, gradients + offset, hessians + offset);
    }
  }

  const char* GetName() const override {
    return "multiclassova";
  }

  void ConvertOutput(const double* input, double* output) const override {
    for (int i = 0; i < num_class_; ++i) {
      output[i] = 1.0f / (1.0f + std::exp(-sigmoid_ * input[i]));
    }
  }

  OutputTransform DescribeOutputTransform() const override {
    return OutputTransform{OutputTransformKind::kSigmoid, sigmoid_};
  }

  std::string ToString() const override {
    std::stringstream str_buf;
    str_buf << GetName() << " ";
    str_buf << "num_class:" << num_class_ << " ";
    str_buf << "sigmoid:" << CommonC::DoubleToRoundTripString(sigmoid_);
    return str_buf.str();
  }

  bool SkipEmptyClass() const override { return true; }

  int NumModelPerIteration() const override { return num_class_; }

  int NumPredictOneRow() const override { return num_class_; }

  bool NeedAccuratePrediction() const override { return false; }

  double BoostFromScore(int class_id) const override {
    return binary_loss_[class_id]->BoostFromScore(0);
  }

  double BoostFromScoreWithRowMult(int class_id, const uint8_t* row_mult) const override {
    return binary_loss_[class_id]->BoostFromScoreWithRowMult(0, row_mult);
  }

  bool ClassNeedTrain(int class_id) const override {
    return binary_loss_[class_id]->ClassNeedTrain(0);
  }

  bool ClassNeedTrainWithRowMult(int class_id, const uint8_t* row_mult) const override {
    return binary_loss_[class_id]->ClassNeedTrainWithRowMult(0, row_mult);
  }

 protected:
  void CountActiveClassHistHost(const uint8_t* row_mult, std::vector<int64_t>* out_counts) const {
    out_counts->assign(static_cast<size_t>(num_class_) + 1u, 0);
    if (label_ == nullptr || num_data_ <= 0 || num_class_ <= 0) {
      return;
    }
    const int n_threads = std::max(1, OMP_NUM_THREADS());
    const size_t stride = static_cast<size_t>(num_class_) + 1u;
    std::vector<int64_t> tls(static_cast<size_t>(n_threads) * stride, 0);
    #pragma omp parallel num_threads(n_threads)
    {
      const int tid = omp_get_thread_num();
      int64_t* local = tls.data() + static_cast<size_t>(tid) * stride;
      #pragma omp for schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        if (row_mult != nullptr && row_mult[i] == 0u) {
          continue;
        }
        const int c = static_cast<int>(label_[i]);
        if (c >= 0 && c < num_class_) {
          ++local[static_cast<size_t>(c)];
        }
        ++local[static_cast<size_t>(num_class_)];
      }
    }
    for (int t = 0; t < n_threads; ++t) {
      const int64_t* local = tls.data() + static_cast<size_t>(t) * stride;
      for (size_t j = 0; j < stride; ++j) {
        (*out_counts)[j] += local[j];
      }
    }
  }

  /*! \brief Number of data */
  data_size_t num_data_ = 0;
  /*! \brief Number of classes */
  int num_class_ = 0;
  const label_t* label_ = nullptr;
  mutable bool rm_is_full_dataset_ = true;
  mutable const void* last_rm_owner_ = nullptr;
  mutable uint64_t last_rm_version_ = 0;
  std::vector<std::unique_ptr<BinaryLogloss>> binary_loss_;
  double sigmoid_;
};

}  // namespace Falcata

#undef FALCATA_MC_OBJ_RESTRICT

#endif   // FALCATA_SRC_OBJECTIVE_MULTICLASS_OBJECTIVE_HPP_
