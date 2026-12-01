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
    // This factor is to rescale the redundant form of K-classification, to the non-redundant form.
    // In the traditional settings of K-classification, there is one redundant class, whose output is set to 0 (like the class 0 in binary classification).
    // This is from the Friedman GBDT paper.
    factor_ = static_cast<double>(num_class_) / (num_class_ - 1.0f);
  }

  explicit MulticlassSoftmax(const std::vector<std::string>& strs) {
    num_class_ = -1;
    for (auto str : strs) {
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
    if (weights_ == nullptr) {
      GetGradientsImpl<false>(score, gradients, hessians);
    } else {
      GetGradientsImpl<true>(score, gradients, hessians);
    }
  }

  void ConvertOutput(const double* input, double* output) const override {
    Common::Softmax(input, output, num_class_);
  }

  OutputTransform DescribeOutputTransform() const override {
    return OutputTransform{OutputTransformKind::kSoftmax, 1.0};
  }

  const char* GetName() const override {
    return "multiclass";
  }

  std::string ToString() const override {
    std::stringstream str_buf;
    str_buf << GetName() << " ";
    str_buf << "num_class:" << num_class_;
    return str_buf.str();
  }

  bool SkipEmptyClass() const override { return true; }

  int NumModelPerIteration() const override { return num_class_; }

  int NumPredictOneRow() const override { return num_class_; }

  bool NeedAccuratePrediction() const override { return false; }

  double BoostFromScore(int class_id) const override {
    return std::log(std::max<double>(kEpsilon, class_init_probs_[class_id]));
  }

  bool ClassNeedTrain(int class_id) const override {
    if (std::fabs(class_init_probs_[class_id]) <= kEpsilon
        || std::fabs(class_init_probs_[class_id]) >= 1.0 - kEpsilon) {
      return false;
    } else {
      return true;
    }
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
      const int num_threads = std::max(1, OMP_NUM_THREADS());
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
    const int num_threads = std::max(1, std::min<int>(OMP_NUM_THREADS(), static_cast<int>(num_tiles)));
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

  double factor_;
  /*! \brief Number of data */
  data_size_t num_data_;
  /*! \brief Number of classes */
  int num_class_;
  /*! \brief Pointer of label */
  const label_t* label_;
  /*! \brief Corresponding integers of label_ */
  std::vector<int> label_int_;
  /*! \brief Weights for data */
  const label_t* weights_;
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
          Common::Atof(tokens[1].c_str(), &sigmoid_);
        }
      }
    }
    if (num_class_ < 0) {
      Log::Fatal("Objective should contain num_class field");
    }
    if (sigmoid_ <= 0.0) {
      Log::Fatal("Sigmoid parameter %f should be greater than zero", sigmoid_);
    }
  }

  ~MulticlassOVA() {
  }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    num_data_ = num_data;
    for (int i = 0; i < num_class_; ++i) {
      binary_loss_[i]->Init(metadata, num_data);
    }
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
    str_buf << "sigmoid:" << sigmoid_;
    return str_buf.str();
  }

  bool SkipEmptyClass() const override { return true; }

  int NumModelPerIteration() const override { return num_class_; }

  int NumPredictOneRow() const override { return num_class_; }

  bool NeedAccuratePrediction() const override { return false; }

  double BoostFromScore(int class_id) const override {
    return binary_loss_[class_id]->BoostFromScore(0);
  }

  bool ClassNeedTrain(int class_id) const override {
    return binary_loss_[class_id]->ClassNeedTrain(0);
  }

 protected:
  /*! \brief Number of data */
  data_size_t num_data_;
  /*! \brief Number of classes */
  int num_class_;
  std::vector<std::unique_ptr<BinaryLogloss>> binary_loss_;
  double sigmoid_;
};

}  // namespace Falcata

#undef FALCATA_MC_OBJ_RESTRICT

#endif   // FALCATA_SRC_OBJECTIVE_MULTICLASS_OBJECTIVE_HPP_
