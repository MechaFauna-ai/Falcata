/*!
 * Copyright (c) 2017-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2017-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_SCORE_UPDATER_HPP_
#define FALCATA_SRC_BOOSTING_SCORE_UPDATER_HPP_

#include <Falcata/dataset.h>
#include <Falcata/meta.h>
#include <Falcata/tree.h>
#include <Falcata/tree_learner.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace Falcata {
/*!
* \brief Used to store and update score for data
*/
class ScoreUpdater {
 public:
  /*!
  * \brief Constructor, will pass a const pointer of dataset
  * \param data This class will bind with this data set
  */
  ScoreUpdater(const Dataset* data, int num_tree_per_iteration) : data_(data) {
    num_data_ = data->num_data();
    int64_t total_size = static_cast<int64_t>(num_data_) * num_tree_per_iteration;
    score_.resize(total_size);
    // default start score is zero
    std::memset(score_.data(), 0, total_size * sizeof(double));
    has_init_score_ = false;
    const double* init_score = data->metadata().init_score();
    // if exists initial score, will start from it
    if (init_score != nullptr) {
      if ((data->metadata().num_init_score() % num_data_) != 0
          || (data->metadata().num_init_score() / num_data_) != num_tree_per_iteration) {
        Log::Fatal("Number of class for initial score error");
      }
      has_init_score_ = true;
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (total_size >= 1024)
      for (int64_t i = 0; i < total_size; ++i) {
        score_[i] = init_score[i];
      }
    }
  }
  /*! \brief Destructor */
  virtual ~ScoreUpdater() {
  }

  inline bool has_init_score() const { return has_init_score_; }

  inline const Dataset* data() const { return data_; }

  virtual void SetData(const Dataset* data) {
    CHECK_NOTNULL(data);
    CHECK_EQ(data->num_data(), num_data_);
    data_ = data;
  }

  virtual double* mutable_cuda_score() { return nullptr; }

  /*! \brief Scores that a device trainer keeps to itself until somebody reads them on the host */
  class DeviceScores {
   public:
    virtual ~DeviceScores() = default;
    virtual void CopyToHost(double* out) = 0;
  };

  /*! \brief The current scores are in device_scores; the host copy is filled in when it is first needed */
  void SetDeviceScores(std::shared_ptr<DeviceScores> device_scores) {
    std::lock_guard<std::mutex> lock(device_scores_mutex_);
    device_scores_ = std::move(device_scores);
  }

  /*! \brief Changes whenever the host scores may have been written; a device copy of an older version is stale */
  uint64_t host_version() const { return host_version_; }

  virtual inline void AddScore(double val, int cur_tree_id) {
    WillWriteHost();
    Common::FunctionTimer fun_timer("ScoreUpdater::AddScore", global_timer);
    const size_t offset = static_cast<size_t>(num_data_) * cur_tree_id;
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_data_ >= 1024)
    for (int i = 0; i < num_data_; ++i) {
      score_[offset + i] += val;
    }
  }

  /*! \brief Add a host-side per-row score delta vector across all output planes (size == score_size()). */
  virtual void AddHostScoreDelta(const double* delta, size_t total_size) {
    WillWriteHost();
    CHECK_EQ(total_size, score_.size());
    if (total_size == 0) {
      return;
    }
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (total_size >= 1024)
    for (int64_t i = 0; i < static_cast<int64_t>(total_size); ++i) {
      score_[static_cast<size_t>(i)] += delta[static_cast<size_t>(i)];
    }
  }

  virtual inline void MultiplyScore(double val, int cur_tree_id) {
    WillWriteHost();
    const size_t offset = static_cast<size_t>(num_data_) * cur_tree_id;
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_data_ >= 1024)
    for (int i = 0; i < num_data_; ++i) {
      score_[offset + i] *= val;
    }
  }

  /*! \brief Copy all output-plane scores from another ScoreUpdater of identical size. */
  virtual void CopyFrom(const ScoreUpdater& other) {
    WillWriteHost();
    CHECK_EQ(score_.size(), other.score_.size());
    if (!score_.empty()) {
      std::memcpy(score_.data(), other.score(), score_.size() * sizeof(double));
    }
  }

  /*! \brief Set this->score[i] = cur_f[i] + beta * (cur_f[i] - prev_f[i]) across all planes. */
  virtual void NesterovUpdateLookahead(const ScoreUpdater& cur_f, const ScoreUpdater& prev_f, double beta) {
    WillWriteHost();
    const int64_t total_size = static_cast<int64_t>(score_.size());
    CHECK_EQ(cur_f.score_.size(), score_.size());
    CHECK_EQ(prev_f.score_.size(), score_.size());
    const double* cf = cur_f.score();
    const double* pf = prev_f.score();
    double* dst = score_.data();
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (total_size >= 1024)
    for (int64_t i = 0; i < total_size; ++i) {
      dst[i] = cf[i] + beta * (cf[i] - pf[i]);
    }
  }

  /*! \brief Compute sum_i m_i * gradients[i] * (this->score[i] - prev_f[i]) for O'Donoghue-Candes restart.
   *         When row_mult != nullptr, rows with m_i == 0 are skipped and active rows are weighted by m_i. */
  virtual double NesterovGradDot(const ScoreUpdater& prev_f,
                                 const score_t* gradients,
                                 const uint8_t* row_mult = nullptr) const {
    const int64_t total_size = static_cast<int64_t>(score_.size());
    CHECK_EQ(prev_f.score_.size(), score_.size());
    CHECK_NOTNULL(gradients);
    const double* cf = score();
    const double* pf = prev_f.score();
    double dot = 0.0;
    if (row_mult == nullptr) {
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) reduction(+:dot) if (total_size >= 1024)
      for (int64_t i = 0; i < total_size; ++i) {
        dot += static_cast<double>(gradients[i]) * (cf[i] - pf[i]);
      }
    } else if (num_data_ > 0) {
      const int64_t n = static_cast<int64_t>(num_data_);
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) reduction(+:dot) if (total_size >= 1024)
      for (int64_t i = 0; i < total_size; ++i) {
        const uint8_t m = row_mult[i % n];
        if (m == 0u) {
          continue;
        }
        dot += static_cast<double>(m) * static_cast<double>(gradients[i]) * (cf[i] - pf[i]);
      }
    }
    return dot;
  }

  /*! \brief Validate that ResetToInitScore() will succeed before mutating booster state. */
  void ValidateResetToInitScore(int num_outputs) const {
    const int64_t total_size = static_cast<int64_t>(num_data_) * static_cast<int64_t>(num_outputs);
    if (total_size <= 0 || data_ == nullptr) {
      return;
    }
    const double* init_score = data_->metadata().init_score();
    if (init_score != nullptr && data_->metadata().num_init_score() != total_size) {
      Log::Fatal("ResetToInitScore: Dataset init_score size (%" PRId64 ") does not match expected score size (%" PRId64 ").",
                 data_->metadata().num_init_score(), total_size);
    }
  }

  /*! \brief Reset scores to 0.0 unconditionally (ignoring Dataset init_score). */
  virtual void ZeroScores() {
    WillWriteHost();
    if (!score_.empty()) {
      std::memset(score_.data(), 0, score_.size() * sizeof(double));
    }
  }

  /*! \brief Reset scores to Dataset init_score (or 0.0 if unset), validating init_score length. */
  virtual void ResetToInitScore() {
    WillWriteHost();
    const int64_t total_size = static_cast<int64_t>(score_.size());
    if (total_size <= 0) {
      return;
    }
    const double* init_score = data_->metadata().init_score();
    if (init_score != nullptr) {
      if (data_->metadata().num_init_score() != total_size) {
        Log::Fatal("ResetToInitScore: Dataset init_score size (%" PRId64 ") does not match expected score size (%" PRId64 ").",
                   data_->metadata().num_init_score(), total_size);
      }
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (total_size >= 1024)
      for (int64_t i = 0; i < total_size; ++i) {
        score_[i] = init_score[i];
      }
    } else {
      std::memset(score_.data(), 0, static_cast<size_t>(total_size) * sizeof(double));
    }
  }
  /*!
  * \brief Using tree model to get prediction number, then adding to scores for all data
  *        Note: this function generally will be used on validation data too.
  * \param tree Trained tree model
  * \param cur_tree_id Current tree for multiclass training
  */
  virtual inline void AddScore(const Tree* tree, int cur_tree_id) {
    WillWriteHost();
    Common::FunctionTimer fun_timer("ScoreUpdater::AddScore", global_timer);
    const size_t offset = static_cast<size_t>(num_data_) * cur_tree_id;
    tree->AddPredictionToScore(data_, num_data_, score_.data() + offset);
  }
  /*!
  * \brief Adding prediction score, only used for training data.
  *        The training data is partitioned into tree leaves after training
  *        Based on which We can get prediction quickly.
  * \param tree_learner
  * \param cur_tree_id Current tree for multiclass training
  */
  virtual inline void AddScore(const TreeLearner* tree_learner, const Tree* tree, int cur_tree_id) {
    WillWriteHost();
    Common::FunctionTimer fun_timer("ScoreUpdater::AddScore", global_timer);
    const size_t offset = static_cast<size_t>(num_data_) * cur_tree_id;
    tree_learner->AddPredictionToScore(tree, score_.data() + offset);
  }
  /*!
  * \brief Using tree model to get prediction number, then adding to scores for parts of data
  *        Used for prediction of training out-of-bag data
  * \param tree Trained tree model
  * \param data_indices Indices of data that will be processed
  * \param data_cnt Number of data that will be processed
  * \param cur_tree_id Current tree for multiclass training
  */
  virtual inline void AddScore(const Tree* tree, const data_size_t* data_indices,
                       data_size_t data_cnt, int cur_tree_id) {
    WillWriteHost();
    Common::FunctionTimer fun_timer("ScoreUpdater::AddScore", global_timer);
    const size_t offset = static_cast<size_t>(num_data_) * cur_tree_id;
    tree->AddPredictionToScore(data_, data_indices, data_cnt, score_.data() + offset);
  }
  /*! \brief Pointer of score */
  virtual inline const double* score() const {
    SyncHost();
    return score_.data();
  }

  inline double* mutable_score() {
    WillWriteHost();
    return score_.data();
  }

  inline size_t score_size() const { return score_.size(); }

  inline data_size_t num_data() const { return num_data_; }

  /*! \brief Disable copy */
  ScoreUpdater& operator=(const ScoreUpdater&) = delete;
  /*! \brief Disable copy */
  ScoreUpdater(const ScoreUpdater&) = delete;

 protected:
  /*! \brief Bring the host scores up to date */
  void SyncHost() const {
    std::lock_guard<std::mutex> lock(device_scores_mutex_);
    if (device_scores_ != nullptr) {
      device_scores_->CopyToHost(score_.data());
      device_scores_ = nullptr;
    }
  }
  void WillWriteHost() {
    SyncHost();
    ++host_version_;
  }

  /*! \brief Number of total data */
  data_size_t num_data_;
  /*! \brief Pointer of data set */
  const Dataset* data_;
  /*! \brief Scores for data set */
  mutable std::vector<double, Common::AlignmentAllocator<double, kAlignedSize>> score_;
  bool has_init_score_;
  /*! \brief Non-null while the newest scores are on a device only */
  mutable std::shared_ptr<DeviceScores> device_scores_;
  mutable std::mutex device_scores_mutex_;
  uint64_t host_version_ = 0;
};

}  // namespace Falcata
#endif  // FALCATA_SRC_BOOSTING_SCORE_UPDATER_HPP_
