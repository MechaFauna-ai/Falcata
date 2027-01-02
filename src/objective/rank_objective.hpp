/*!
 * Copyright (c) 2020-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2020-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_RANK_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_RANK_OBJECTIVE_HPP_

#include <Falcata/metric.h>
#include <Falcata/objective_function.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace Falcata {

/*!
 * \brief Objective function for Ranking
 */
class RankingObjective : public ObjectiveFunction {
 public:
  explicit RankingObjective(const Config& config)
      : seed_(config.objective_seed) {
    learning_rate_ = config.learning_rate;
    position_bias_regularization_ = config.lambdarank_position_bias_regularization;
  }

  explicit RankingObjective(const std::vector<std::string>&) : seed_(0) {}

  ~RankingObjective() {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    metadata.CheckNoNaNLabels("objective", GetName());
    num_data_ = num_data;
    // get label
    label_ = metadata.label();
    // get weights
    weights_ = metadata.weights();
    // get positions
    positions_ = metadata.positions();
    // get position ids
    position_ids_ = metadata.position_ids();
    // get number of different position ids
    num_position_ids_ = static_cast<data_size_t>(metadata.num_position_ids());
    // get boundaries
    query_boundaries_ = metadata.query_boundaries();
    if (query_boundaries_ == nullptr) {
      Log::Fatal("Ranking tasks require query information");
    }
    num_queries_ = metadata.num_queries();
    if (num_data_ > 0 && (num_queries_ <= 0 || query_boundaries_[num_queries_] != num_data_)) {
      Log::Fatal("Ranking tasks require valid query boundaries spanning all %d rows (got num_queries=%d).",
                 num_data_, num_queries_);
    }
    // initialize position bias vectors
    pos_biases_.resize(num_position_ids_, 0.0);
  }

  void GetGradientsWithSampledQueries(const double* score, const data_size_t num_sampled_queries, const data_size_t* sampled_query_indices,
                    score_t* gradients, score_t* hessians) const override {
    const data_size_t num_queries = (sampled_query_indices == nullptr ? num_queries_ : num_sampled_queries);
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(guided)
    for (data_size_t i = 0; i < num_queries; ++i) {
      const data_size_t query_index = (sampled_query_indices == nullptr ? i : sampled_query_indices[i]);
      const data_size_t start = query_boundaries_[query_index];
      const data_size_t cnt = query_boundaries_[query_index + 1] - query_boundaries_[query_index];
      std::vector<double> score_adjusted;
      if (num_position_ids_ > 0) {
        score_adjusted.reserve(cnt);
        for (data_size_t j = 0; j < cnt; ++j) {
          score_adjusted.push_back(score[start + j] + pos_biases_[positions_[start + j]]);
        }
      }
      GetGradientsForOneQuery(query_index, cnt, label_ + start, num_position_ids_ > 0 ? score_adjusted.data() : score + start,
                              gradients + start, hessians + start);
      if (weights_ != nullptr) {
        for (data_size_t j = 0; j < cnt; ++j) {
          gradients[start + j] =
              static_cast<score_t>(gradients[start + j] * weights_[start + j]);
          hessians[start + j] =
              static_cast<score_t>(hessians[start + j] * weights_[start + j]);
        }
      }
    }
    if (num_position_ids_ > 0) {
      UpdatePositionBiasFactors(gradients, hessians);
    }
  }

  void GetGradients(const double* score, score_t* gradients, score_t* hessians) const override {
    GetGradientsWithSampledQueries(score, num_queries_, nullptr, gradients, hessians);
  }

  virtual void GetGradientsForOneQuery(data_size_t query_id, data_size_t cnt,
                                       const label_t* label,
                                       const double* score, score_t* lambdas,
                                       score_t* hessians) const = 0;

  virtual void UpdatePositionBiasFactors(const score_t* /*lambdas*/, const score_t* /*hessians*/) const {}

  virtual bool SupportsPositionDebiasing() const { return false; }

  virtual bool NeedsGlobalSortIndices() const { return true; }

  const char* GetName() const override = 0;

  std::string ToString() const override {
    std::stringstream str_buf;
    str_buf << GetName();
    return str_buf.str();
  }

  bool NeedAccuratePrediction() const override { return false; }

  OutputTransform DescribeOutputTransform() const override {
    return OutputTransform{OutputTransformKind::kNone, 1.0};
  }

 protected:
  int seed_;
  data_size_t num_queries_;
  /*! \brief Number of data */
  data_size_t num_data_;
  /*! \brief Pointer of label */
  const label_t* label_;
  /*! \brief Pointer of weights */
  const label_t* weights_;
  /*! \brief Pointer of positions */
  const data_size_t* positions_;
  /*! \brief Pointer of position IDs */
  const std::string* position_ids_;
  /*! \brief Pointer of label */
  data_size_t num_position_ids_;
  /*! \brief Query boundaries */
  const data_size_t* query_boundaries_;
  /*! \brief Position bias factors */
  mutable std::vector<label_t> pos_biases_;
  /*! \brief Learning rate to update position bias factors */
  double learning_rate_;
  /*! \brief Position bias regularization */
  double position_bias_regularization_;
};

/*!
 * \brief Objective function for LambdaRank with NDCG
 */
class LambdarankNDCG : public RankingObjective {
 public:
  explicit LambdarankNDCG(const Config& config)
      : RankingObjective(config),
        sigmoid_(config.sigmoid),
        norm_(config.lambdarank_norm),
        truncation_level_(config.lambdarank_truncation_level) {
    label_gain_ = config.label_gain;
    // initialize DCG calculator
    DCGCalculator::DefaultLabelGain(&label_gain_);
    DCGCalculator::Init(label_gain_);
    sigmoid_table_.clear();
    inverse_max_dcgs_.clear();
    if (sigmoid_ <= 0.0) {
      Log::Fatal("Sigmoid param %f should be greater than zero", sigmoid_);
    }
  }

  explicit LambdarankNDCG(const std::vector<std::string>& strs)
      : RankingObjective(strs) {}

  ~LambdarankNDCG() {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    RankingObjective::Init(metadata, num_data);
    DCGCalculator::CheckMetadata(metadata, num_queries_);
    DCGCalculator::CheckLabel(label_, num_data_, &label_gain_);
    inverse_max_dcgs_.resize(num_queries_);
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (data_size_t i = 0; i < num_queries_; ++i) {
      inverse_max_dcgs_[i] = DCGCalculator::CalMaxDCGAtK(
          truncation_level_, label_ + query_boundaries_[i],
          query_boundaries_[i + 1] - query_boundaries_[i], &label_gain_);

      if (inverse_max_dcgs_[i] > 0.0) {
        inverse_max_dcgs_[i] = 1.0f / inverse_max_dcgs_[i];
      }
    }
    // construct Sigmoid table to speed up Sigmoid transform
    ConstructSigmoidTable();
  }

  void GetGradientsWithSampledQueries(const double* score,
                                      const data_size_t num_sampled_queries,
                                      const data_size_t* sampled_query_indices,
                                      score_t* gradients,
                                      score_t* hessians) const override {
    const data_size_t num_queries =
        (sampled_query_indices == nullptr ? num_queries_ : num_sampled_queries);
#pragma omp parallel num_threads(OMP_NUM_THREADS())
    {
      LambdarankQueryWorkspace ws;
#pragma omp for schedule(guided) nowait
      for (data_size_t i = 0; i < num_queries; ++i) {
        const data_size_t query_index =
            (sampled_query_indices == nullptr ? i : sampled_query_indices[i]);
        const data_size_t start = query_boundaries_[query_index];
        const data_size_t cnt =
            query_boundaries_[query_index + 1] - query_boundaries_[query_index];
        const double* query_score = score + start;
        if (num_position_ids_ > 0) {
          ws.score_adjusted.resize(static_cast<size_t>(cnt));
          for (data_size_t j = 0; j < cnt; ++j) {
            ws.score_adjusted[static_cast<size_t>(j)] =
                score[start + j] + pos_biases_[positions_[start + j]];
          }
          query_score = ws.score_adjusted.data();
        }
        GetGradientsForOneQueryImpl(query_index, cnt, label_ + start, query_score,
                                    gradients + start, hessians + start, &ws);
        if (weights_ != nullptr) {
          for (data_size_t j = 0; j < cnt; ++j) {
            gradients[start + j] =
                static_cast<score_t>(gradients[start + j] * weights_[start + j]);
            hessians[start + j] =
                static_cast<score_t>(hessians[start + j] * weights_[start + j]);
          }
        }
      }
    }
    if (num_position_ids_ > 0) {
      UpdatePositionBiasFactors(gradients, hessians);
    }
  }

  inline void GetGradientsForOneQuery(data_size_t query_id, data_size_t cnt,
                                      const label_t* label, const double* score,
                                      score_t* lambdas,
                                      score_t* hessians) const override {
    LambdarankQueryWorkspace ws;
    GetGradientsForOneQueryImpl(query_id, cnt, label, score, lambdas, hessians, &ws);
  }

  inline double GetSigmoid(double score) const {
    if (score <= min_sigmoid_input_) {
      // too small, use lower bound
      return sigmoid_table_[0];
    } else if (score >= max_sigmoid_input_) {
      // too large, use upper bound
      return sigmoid_table_[_sigmoid_bins - 1];
    } else {
      return sigmoid_table_[static_cast<size_t>((score - min_sigmoid_input_) *
                                                sigmoid_table_idx_factor_)];
    }
  }

  void ConstructSigmoidTable() {
    // get boundary
    min_sigmoid_input_ = min_sigmoid_input_ / sigmoid_ / 2;
    max_sigmoid_input_ = -min_sigmoid_input_;
    sigmoid_table_.resize(_sigmoid_bins);
    // get score to bin factor
    sigmoid_table_idx_factor_ =
        _sigmoid_bins / (max_sigmoid_input_ - min_sigmoid_input_);
    // cache
    for (size_t i = 0; i < _sigmoid_bins; ++i) {
      const double score = i / sigmoid_table_idx_factor_ + min_sigmoid_input_;
      sigmoid_table_[i] = 1.0f / (1.0f + std::exp(score * sigmoid_));
    }
  }

  void UpdatePositionBiasFactors(const score_t* lambdas, const score_t* hessians) const override {
    /// get number of threads
    const int num_threads = OMP_NUM_THREADS();
    const size_t n_pos = static_cast<size_t>(std::max<data_size_t>(num_position_ids_, 0));
    const size_t n_thr = static_cast<size_t>(std::max<int>(num_threads, 1));
    if (n_pos > 0 && n_thr > std::numeric_limits<size_t>::max() / n_pos) {
      Log::Fatal("Position bias buffer size overflow (num_position_ids=%d, num_threads=%d)",
                 num_position_ids_, num_threads);
    }
    const size_t buf_len = n_pos * n_thr;
    // create per-thread buffers for first and second derivatives of utility w.r.t. position bias factors
    std::vector<double> bias_first_derivatives(buf_len, 0.0);
    std::vector<double> bias_second_derivatives(buf_len, 0.0);
    std::vector<int> instance_counts(buf_len, 0);
    #pragma omp parallel for schedule(guided) num_threads(num_threads)
    for (data_size_t i = 0; i < num_data_; i++) {
      // get thread ID
      const size_t tid = static_cast<size_t>(omp_get_thread_num());
      const size_t offset = tid * n_pos + static_cast<size_t>(positions_[i]);
      // accumulate first derivatives of utility w.r.t. position bias factors, for each position
      bias_first_derivatives[offset] -= lambdas[i];
      // accumulate second derivatives of utility w.r.t. position bias factors, for each position
      bias_second_derivatives[offset] -= hessians[i];
      instance_counts[offset]++;
    }
    #pragma omp parallel for schedule(guided) num_threads(num_threads)
    for (data_size_t i = 0; i < num_position_ids_; i++) {
      double bias_first_derivative = 0.0;
      double bias_second_derivative = 0.0;
      int instance_count = 0;
      // aggregate derivatives from per-thread buffers
      for (int tid = 0; tid < num_threads; tid++) {
        const size_t offset = static_cast<size_t>(tid) * n_pos + static_cast<size_t>(i);
        bias_first_derivative += bias_first_derivatives[offset];
        bias_second_derivative += bias_second_derivatives[offset];
        instance_count += instance_counts[offset];
      }
      // L2 regularization on position bias factors
      bias_first_derivative -= pos_biases_[i] * position_bias_regularization_ * instance_count;
      bias_second_derivative -= position_bias_regularization_ * instance_count;
      // do Newton-Raphson step to update position bias factors
      pos_biases_[i] += learning_rate_ * bias_first_derivative / (std::abs(bias_second_derivative) + 0.001);
    }
    LogDebugPositionBiasFactors();
  }

  bool SupportsPositionDebiasing() const override { return true; }

  const char* GetName() const override { return "lambdarank"; }

 protected:
  struct ScoreGain {
    double score;
    double gain;
  };

  struct GradHess {
    score_t lam;
    score_t hes;
  };

  struct LambdarankQueryWorkspace {
    static constexpr data_size_t kStackCap = 256;

    // Inline stack buffers avoid all heap allocations for typical queries (cnt <= 256).
    DCGCalculator::ScoreIndex stack_score_idx[kStackCap];
    int stack_label[kStackCap];
    ScoreGain stack_sg[kStackCap];
    GradHess stack_gh[kStackCap];

    std::vector<DCGCalculator::ScoreIndex> heap_score_idx;
    std::vector<int> heap_label;
    std::vector<ScoreGain> heap_sg;
    std::vector<GradHess> heap_gh;
    std::vector<double> score_adjusted;

    DCGCalculator::ScoreIndex* AcquireScoreIdx(data_size_t cnt) {
      if (cnt <= kStackCap) {
        return stack_score_idx;
      }
      heap_score_idx.resize(static_cast<size_t>(cnt));
      return heap_score_idx.data();
    }

    void AcquireGathered(data_size_t cnt, int** labels_out, ScoreGain** sg_out,
                         GradHess** gh_out) {
      if (cnt <= kStackCap) {
        *labels_out = stack_label;
        *sg_out = stack_sg;
        *gh_out = stack_gh;
        return;
      }
      const size_t sz = static_cast<size_t>(cnt);
      heap_label.resize(sz);
      heap_sg.resize(sz);
      heap_gh.resize(sz);
      *labels_out = heap_label.data();
      *sg_out = heap_sg.data();
      *gh_out = heap_gh.data();
    }
  };

  template <bool DoScoreNorm, bool InSigmoidBounds>
  inline double AccumulatePairs(const data_size_t effective_cnt,
                                const double inverse_max_dcg,
                                const int* sorted_label,
                                const ScoreGain* sorted_sg,
                                GradHess* sorted_gh) const {
    static constexpr data_size_t kChunk = 64;
    static constexpr double kSignD[2] = {-1.0, 1.0};
    static constexpr score_t kSignS[2] = {static_cast<score_t>(-1.0f), static_cast<score_t>(1.0f)};
    const data_size_t max_i =
        std::min<data_size_t>(effective_cnt - 1, truncation_level_);
    const double* const discounts = DCGCalculator::GetDiscountPtr();
    const double* const sigmoid_table = sigmoid_table_.data();
    const double min_sig = min_sigmoid_input_;
    const double max_sig = max_sigmoid_input_;
    const double sig_idx_factor = sigmoid_table_idx_factor_;
    const int32_t max_sig_idx = static_cast<int32_t>(_sigmoid_bins - 1);
    const double neg_sigmoid = -sigmoid_;
    const double sigmoid_sq = sigmoid_ * sigmoid_;
    double sum_lambdas = 0.0;

    if (effective_cnt <= 16) {
      for (data_size_t i = 0; i < max_i; ++i) {
        const int label_i = sorted_label[i];
        const double score_i = sorted_sg[i].score;
        const double gain_i = sorted_sg[i].gain;
        const double discount_i = discounts[i];
        score_t lam_i = sorted_gh[i].lam;
        score_t hes_i = sorted_gh[i].hes;

        for (data_size_t j = i + 1; j < effective_cnt; ++j) {
          const int label_j = sorted_label[j];
          if (label_i == label_j) {
            continue;
          }
          const int i_higher = static_cast<int>(label_i > label_j);
          const double sign_d = kSignD[i_higher];
          const double abs_delta = score_i - sorted_sg[j].score;
          const double delta_score = abs_delta * sign_d;
          const double dcg_gap = (gain_i - sorted_sg[j].gain) * sign_d;
          const double paired_discount = discount_i - discounts[j];
          double delta_pair_NDCG = (dcg_gap * paired_discount) * inverse_max_dcg;
          if constexpr (DoScoreNorm) {
            delta_pair_NDCG /= (0.01f + abs_delta);
          }
          int32_t sig_idx;
          if constexpr (InSigmoidBounds) {
            sig_idx = static_cast<int32_t>((delta_score - min_sig) * sig_idx_factor);
          } else {
            if (delta_score <= min_sig) {
              sig_idx = 0;
            } else if (delta_score >= max_sig) {
              sig_idx = max_sig_idx;
            } else {
              sig_idx = static_cast<int32_t>((delta_score - min_sig) * sig_idx_factor);
            }
          }
          const double p_sig = sigmoid_table[sig_idx];
          const double p_hess_raw = p_sig * (1.0f - p_sig);
          const double p_lambda = p_sig * (neg_sigmoid * delta_pair_NDCG);
          const double p_hessian = p_hess_raw * (sigmoid_sq * delta_pair_NDCG);
          const score_t d_lam = static_cast<score_t>(p_lambda);
          const score_t d_hes = static_cast<score_t>(p_hessian);
          const score_t signed_d_lam = d_lam * kSignS[i_higher];
          sorted_gh[j].lam -= signed_d_lam;
          sorted_gh[j].hes += d_hes;
          lam_i += signed_d_lam;
          hes_i += d_hes;
          sum_lambdas -= 2 * p_lambda;
        }
        sorted_gh[i].lam = lam_i;
        sorted_gh[i].hes = hes_i;
      }
      return sum_lambdas;
    }

    data_size_t act_j[kChunk + 1];
    int32_t act_sig_idx[kChunk];
    double act_ndcg[kChunk];
    score_t act_sign_s[kChunk];

    for (data_size_t i = 0; i < max_i; ++i) {
      const int label_i = sorted_label[i];
      const double score_i = sorted_sg[i].score;
      const double gain_i = sorted_sg[i].gain;
      const double discount_i = discounts[i];
      score_t lam_i = sorted_gh[i].lam;
      score_t hes_i = sorted_gh[i].hes;

      for (data_size_t j_begin = i + 1; j_begin < effective_cnt; j_begin += kChunk) {
        const data_size_t j_end = std::min<data_size_t>(j_begin + kChunk, effective_cnt);

        // Stage 1A: branchless compaction of active j (label_j != label_i) eliminates
        // random branch mispredictions on equal-label pairs.
        int n_act = 0;
        for (data_size_t j = j_begin; j < j_end; ++j) {
          act_j[n_act] = j;
          n_act += static_cast<int>(sorted_label[j] != label_i);
        }
        if (n_act == 0) {
          continue;
        }

        // Stage 1B: branchless delta_pair_NDCG + signed int32 sigmoid index + L1 prefetch
        // into the 8 MB sigmoid_table_ with zero loop-carried dependencies.
        for (int k = 0; k < n_act; ++k) {
          const data_size_t j = act_j[k];
          const int i_higher = static_cast<int>(label_i > sorted_label[j]);
          const double sign_d = kSignD[i_higher];
          // Non-NaN scores are descending, so score_i >= score_j and abs_delta >= 0.
          const double abs_delta = score_i - sorted_sg[j].score;
          const double delta_score = abs_delta * sign_d;
          const double dcg_gap = (gain_i - sorted_sg[j].gain) * sign_d;
          // Since i < j, discounts[i] > discounts[j], so fabs(high_discount - low_discount) == discount_i - discounts[j].
          const double paired_discount = discount_i - discounts[j];
          double delta_pair_NDCG = (dcg_gap * paired_discount) * inverse_max_dcg;
          if constexpr (DoScoreNorm) {
            delta_pair_NDCG /= (0.01f + abs_delta);
          }
          int32_t sig_idx;
          if constexpr (InSigmoidBounds) {
            sig_idx = static_cast<int32_t>((delta_score - min_sig) * sig_idx_factor);
          } else {
            if (delta_score <= min_sig) {
              sig_idx = 0;
            } else if (delta_score >= max_sig) {
              sig_idx = max_sig_idx;
            } else {
              sig_idx = static_cast<int32_t>((delta_score - min_sig) * sig_idx_factor);
            }
          }
          PREFETCH_T0(sigmoid_table + sig_idx);
          act_sig_idx[k] = sig_idx;
          act_ndcg[k] = delta_pair_NDCG;
          act_sign_s[k] = kSignS[i_higher];
        }

        // Stage 2: consume prefetched sigmoid values and accumulate in exact ascending j order.
        for (int k = 0; k < n_act; ++k) {
          const double p_sig = sigmoid_table[act_sig_idx[k]];
          const double delta_pair_NDCG = act_ndcg[k];
          const double p_hess_raw = p_sig * (1.0f - p_sig);
          const double p_lambda = p_sig * (neg_sigmoid * delta_pair_NDCG);
          const double p_hessian = p_hess_raw * (sigmoid_sq * delta_pair_NDCG);
          const score_t d_lam = static_cast<score_t>(p_lambda);
          const score_t d_hes = static_cast<score_t>(p_hessian);
          // IEEE-754: x - y == x + (-y) bit-identically (including signed zeros).
          const score_t signed_d_lam = d_lam * act_sign_s[k];
          const data_size_t j = act_j[k];
          sorted_gh[j].lam -= signed_d_lam;
          sorted_gh[j].hes += d_hes;
          lam_i += signed_d_lam;
          hes_i += d_hes;
          // lambda is negative, so use minus to accumulate
          sum_lambdas -= 2 * p_lambda;
        }
      }
      sorted_gh[i].lam = lam_i;
      sorted_gh[i].hes = hes_i;
    }
    return sum_lambdas;
  }

  void GetGradientsForOneQueryFallback(data_size_t query_id, data_size_t cnt,
                                       const label_t* label, const double* score,
                                       score_t* lambdas,
                                       score_t* hessians) const {
    const double inverse_max_dcg = inverse_max_dcgs_[query_id];
    for (data_size_t i = 0; i < cnt; ++i) {
      lambdas[i] = 0.0f;
      hessians[i] = 0.0f;
    }
    std::vector<data_size_t> sorted_idx(static_cast<size_t>(cnt));
    for (data_size_t i = 0; i < cnt; ++i) {
      sorted_idx[static_cast<size_t>(i)] = i;
    }
    std::stable_sort(
        sorted_idx.begin(), sorted_idx.end(),
        [score](data_size_t a, data_size_t b) { return score[a] > score[b]; });
    const double best_score = score[sorted_idx[0]];
    data_size_t worst_idx = cnt - 1;
    if (worst_idx > 0 && score[sorted_idx[static_cast<size_t>(worst_idx)]] == kMinScore) {
      worst_idx -= 1;
    }
    const double worst_score = score[sorted_idx[static_cast<size_t>(worst_idx)]];
    double sum_lambdas = 0.0;
    for (data_size_t i = 0; i < cnt - 1 && i < truncation_level_; ++i) {
      const data_size_t idx_i = sorted_idx[static_cast<size_t>(i)];
      if (score[idx_i] == kMinScore) {
        continue;
      }
      for (data_size_t j = i + 1; j < cnt; ++j) {
        const data_size_t idx_j = sorted_idx[static_cast<size_t>(j)];
        if (score[idx_j] == kMinScore) {
          continue;
        }
        if (label[idx_i] == label[idx_j]) {
          continue;
        }
        data_size_t high_rank, low_rank;
        if (label[idx_i] > label[idx_j]) {
          high_rank = i;
          low_rank = j;
        } else {
          high_rank = j;
          low_rank = i;
        }
        const data_size_t high = sorted_idx[static_cast<size_t>(high_rank)];
        const int high_label = static_cast<int>(label[high]);
        const double high_score = score[high];
        const double high_label_gain = label_gain_[high_label];
        const double high_discount = DCGCalculator::GetDiscount(high_rank);
        const data_size_t low = sorted_idx[static_cast<size_t>(low_rank)];
        const int low_label = static_cast<int>(label[low]);
        const double low_score = score[low];
        const double low_label_gain = label_gain_[low_label];
        const double low_discount = DCGCalculator::GetDiscount(low_rank);

        const double delta_score = high_score - low_score;
        const double dcg_gap = high_label_gain - low_label_gain;
        const double paired_discount = std::fabs(high_discount - low_discount);
        double delta_pair_NDCG = dcg_gap * paired_discount * inverse_max_dcg;
        if (norm_ && best_score != worst_score) {
          delta_pair_NDCG /= (0.01f + std::fabs(delta_score));
        }
        double p_lambda = GetSigmoid(delta_score);
        double p_hessian = p_lambda * (1.0f - p_lambda);
        p_lambda *= -sigmoid_ * delta_pair_NDCG;
        p_hessian *= sigmoid_ * sigmoid_ * delta_pair_NDCG;
        lambdas[low] -= static_cast<score_t>(p_lambda);
        hessians[low] += static_cast<score_t>(p_hessian);
        lambdas[high] += static_cast<score_t>(p_lambda);
        hessians[high] += static_cast<score_t>(p_hessian);
        sum_lambdas -= 2 * p_lambda;
      }
    }
    if (norm_ && sum_lambdas > 0) {
      const double norm_factor = std::log2(1 + sum_lambdas) / sum_lambdas;
      for (data_size_t i = 0; i < cnt; ++i) {
        lambdas[i] = static_cast<score_t>(lambdas[i] * norm_factor);
        hessians[i] = static_cast<score_t>(hessians[i] * norm_factor);
      }
    }
  }

  inline void GetGradientsForOneQueryImpl(data_size_t query_id, data_size_t cnt,
                                          const label_t* label, const double* score,
                                          score_t* lambdas, score_t* hessians,
                                          LambdarankQueryWorkspace* ws) const {
    // an empty query (a zero group count) has no documents to rank; the code below
    // reads its best-ranked document
    if (cnt <= 0) {
      return;
    }
    if (cnt == 1 || truncation_level_ <= 0) {
      std::fill_n(lambdas, cnt, static_cast<score_t>(0.0f));
      std::fill_n(hessians, cnt, static_cast<score_t>(0.0f));
      return;
    }

    DCGCalculator::ScoreIndex* const score_idx = ws->AcquireScoreIdx(cnt);
    const label_t first_label = label[0];
    double prev_score = score[0];
    int diff_label = 0;
    int any_nan = static_cast<int>(std::isnan(prev_score));
    int unsorted = 0;
    score_idx[0] = {prev_score, 0};
    for (data_size_t i = 1; i < cnt; ++i) {
      const double s = score[i];
      diff_label |= static_cast<int>(label[i] != first_label);
      any_nan |= static_cast<int>(std::isnan(s));
      unsorted |= static_cast<int>(prev_score < s);
      prev_score = s;
      score_idx[i] = {s, i};
    }
    if (!diff_label) {
      std::fill_n(lambdas, cnt, static_cast<score_t>(0.0f));
      std::fill_n(hessians, cnt, static_cast<score_t>(0.0f));
      return;
    }
    if (any_nan) {
      GetGradientsForOneQueryFallback(query_id, cnt, label, score, lambdas, hessians);
      return;
    }

    if (unsorted) {
      if (cnt <= 16) {
        // Stable insertion sort: preserves ascending idx on score ties (including -0.0 / +0.0).
        for (data_size_t i = 1; i < cnt; ++i) {
          const DCGCalculator::ScoreIndex key = score_idx[i];
          data_size_t k = i;
          while (k > 0 && key.score > score_idx[k - 1].score) {
            score_idx[k] = score_idx[k - 1];
            --k;
          }
          score_idx[k] = key;
        }
      } else {
        std::sort(score_idx, score_idx + cnt,
                  [](const DCGCalculator::ScoreIndex& a, const DCGCalculator::ScoreIndex& b) {
                    return a.score != b.score ? a.score > b.score : a.idx < b.idx;
                  });
      }
    }

    // get best and worst score
    const double best_score = score_idx[0].score;
    data_size_t worst_idx = cnt - 1;
    if (worst_idx > 0 && score_idx[worst_idx].score == kMinScore) {
      worst_idx -= 1;
    }
    const double worst_score = score_idx[worst_idx].score;

    // Non-NaN scores are descending, so any kMinScore (-inf) entries sit contiguously at the tail.
    data_size_t effective_cnt = cnt;
    while (effective_cnt > 0 && score_idx[effective_cnt - 1].score == kMinScore) {
      --effective_cnt;
    }
    if (effective_cnt <= 1) {
      std::fill_n(lambdas, cnt, static_cast<score_t>(0.0f));
      std::fill_n(hessians, cnt, static_cast<score_t>(0.0f));
      return;
    }

    int* sorted_label = nullptr;
    ScoreGain* sorted_sg = nullptr;
    GradHess* sorted_gh = nullptr;
    ws->AcquireGathered(effective_cnt, &sorted_label, &sorted_sg, &sorted_gh);
    const double* const label_gain = label_gain_.data();
    for (data_size_t r = 0; r < effective_cnt; ++r) {
      const data_size_t doc = score_idx[r].idx;
      const int lbl = static_cast<int>(label[doc]);
      sorted_label[r] = lbl;
      sorted_sg[r] = {score_idx[r].score, label_gain[lbl]};
      sorted_gh[r] = {static_cast<score_t>(0.0f), static_cast<score_t>(0.0f)};
    }

    const bool do_score_norm = norm_ && (best_score != worst_score);
    const double min_eff_score = sorted_sg[effective_cnt - 1].score;
    const bool in_sig_bounds =
        std::isfinite(best_score) && std::isfinite(min_eff_score) &&
        ((best_score - min_eff_score) < max_sigmoid_input_ * 0.999);
    const double inverse_max_dcg = inverse_max_dcgs_[query_id];
    double sum_lambdas;
    if (do_score_norm) {
      sum_lambdas = in_sig_bounds
                        ? AccumulatePairs<true, true>(effective_cnt, inverse_max_dcg, sorted_label, sorted_sg, sorted_gh)
                        : AccumulatePairs<true, false>(effective_cnt, inverse_max_dcg, sorted_label, sorted_sg, sorted_gh);
    } else {
      sum_lambdas = in_sig_bounds
                        ? AccumulatePairs<false, true>(effective_cnt, inverse_max_dcg, sorted_label, sorted_sg, sorted_gh)
                        : AccumulatePairs<false, false>(effective_cnt, inverse_max_dcg, sorted_label, sorted_sg, sorted_gh);
    }

    if (norm_ && sum_lambdas > 0) {
      const double norm_factor = std::log2(1 + sum_lambdas) / sum_lambdas;
      for (data_size_t r = 0; r < effective_cnt; ++r) {
        const data_size_t doc = score_idx[r].idx;
        lambdas[doc] = static_cast<score_t>(sorted_gh[r].lam * norm_factor);
        hessians[doc] = static_cast<score_t>(sorted_gh[r].hes * norm_factor);
      }
    } else {
      for (data_size_t r = 0; r < effective_cnt; ++r) {
        const data_size_t doc = score_idx[r].idx;
        lambdas[doc] = sorted_gh[r].lam;
        hessians[doc] = sorted_gh[r].hes;
      }
    }
    for (data_size_t r = effective_cnt; r < cnt; ++r) {
      const data_size_t doc = score_idx[r].idx;
      lambdas[doc] = static_cast<score_t>(0.0f);
      hessians[doc] = static_cast<score_t>(0.0f);
    }
  }

  void LogDebugPositionBiasFactors() const {
    std::stringstream message_stream;
    message_stream << std::setw(15) << "position"
      << std::setw(15) << "bias_factor"
      << std::endl;
    Log::Debug("%s", message_stream.str().c_str());
    message_stream.str("");
    for (int i = 0; i < num_position_ids_; ++i) {
      message_stream << std::setw(15) << position_ids_[i]
        << std::setw(15) << pos_biases_[i];
      Log::Debug("%s", message_stream.str().c_str());
      message_stream.str("");
    }
  }
  /*! \brief Sigmoid param */
  double sigmoid_;
  /*! \brief Normalize the lambdas or not */
  bool norm_;
  /*! \brief Truncation position for max DCG */
  int truncation_level_;
  /*! \brief Cache inverse max DCG, speed up calculation */
  std::vector<double> inverse_max_dcgs_;
  /*! \brief Cache result for sigmoid transform to speed up */
  std::vector<double> sigmoid_table_;
  /*! \brief Gains for labels */
  std::vector<double> label_gain_;
  /*! \brief Number of bins in simoid table */
  size_t _sigmoid_bins = 1024 * 1024;
  /*! \brief Minimal input of sigmoid table */
  double min_sigmoid_input_ = -50;
  /*! \brief Maximal input of Sigmoid table */
  double max_sigmoid_input_ = 50;
  /*! \brief Factor that converts score to bin in Sigmoid table */
  double sigmoid_table_idx_factor_;
};

/*!
 * \brief Implementation of the learning-to-rank objective function, XE_NDCG
 * [arxiv.org/abs/1911.09798].
 */
class RankXENDCG : public RankingObjective {
 public:
  explicit RankXENDCG(const Config& config) : RankingObjective(config) {}

  explicit RankXENDCG(const std::vector<std::string>& strs)
      : RankingObjective(strs) {}

  ~RankXENDCG() {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    RankingObjective::Init(metadata, num_data);
    // Phi computes 2^label in double through an int: a label beyond the int range (or NaN)
    // is an undefined cast, and from 2^1024 on the gradients are inf/NaN
    for (data_size_t i = 0; i < num_data_; ++i) {
      if (!(std::fabs(label_[i]) < kMaxLabel)) {
        Log::Fatal("rank_xendcg: label must be in (-%d, %d), but found %f at row %d",
                   kMaxLabel, kMaxLabel, label_[i], i);
      }
    }
    for (data_size_t i = 0; i < num_queries_; ++i) {
      rands_.emplace_back(seed_ + i);
    }
  }

  inline void GetGradientsForOneQuery(data_size_t query_id, data_size_t cnt,
                                      const label_t* label, const double* score,
                                      score_t* lambdas,
                                      score_t* hessians) const override {
    // Skip groups with too few items.
    if (cnt <= 1) {
      for (data_size_t i = 0; i < cnt; ++i) {
        lambdas[i] = 0.0f;
        hessians[i] = 0.0f;
      }
      return;
    }

    // Turn scores into a probability distribution using Softmax.
    thread_local std::vector<double> rho;
    rho.resize(cnt);
    Common::Softmax(score, rho.data(), cnt);

    // An auxiliary buffer of parameters used to form the ground-truth
    // distribution and compute the loss.
    thread_local std::vector<double> params;
    params.resize(cnt);

    double inv_denominator = 0;
    for (data_size_t i = 0; i < cnt; ++i) {
      params[i] = Phi(label[i], rands_[query_id].NextFloat());
      inv_denominator += params[i];
    }
    // sum_labels will always be positive number
    inv_denominator = 1. / std::max<double>(kEpsilon, inv_denominator);

    // Approximate gradients and inverse Hessian.
    // First order terms.
    double sum_l1 = 0.0;
    for (data_size_t i = 0; i < cnt; ++i) {
      double term = -params[i] * inv_denominator + rho[i];
      lambdas[i] = static_cast<score_t>(term);
      // Params will now store terms needed to compute second-order terms.
      params[i] = term / (1. - rho[i]);
      sum_l1 += params[i];
    }
    // Second order terms.
    double sum_l2 = 0.0;
    for (data_size_t i = 0; i < cnt; ++i) {
      double term = rho[i] * (sum_l1 - params[i]);
      lambdas[i] += static_cast<score_t>(term);
      // Params will now store terms needed to compute third-order terms.
      params[i] = term / (1. - rho[i]);
      sum_l2 += params[i];
    }
    for (data_size_t i = 0; i < cnt; ++i) {
      lambdas[i] += static_cast<score_t>(rho[i] * (sum_l2 - params[i]));
      hessians[i] = static_cast<score_t>(rho[i] * (1.0 - rho[i]));
    }
  }

  static constexpr int kMaxLabel = 1024;

  double Phi(const label_t l, double g) const {
    return Common::Pow(2, static_cast<int>(l)) - g;
  }

  bool NeedsGlobalSortIndices() const override { return false; }

  const char* GetName() const override { return "rank_xendcg"; }

 protected:
  mutable std::vector<Random> rands_;
};

/*!
 * \brief Listwise QuerySoftMax ranking objective (CatBoost QuerySoftMax / ListNet).
 *
 * For each query with items i = 0..cnt-1 and total relevance Y = sum_i y_i > 0:
 *   p_i = softmax_i(beta * s)
 *   L   = -sum_i (y_i / Y) * log(p_i)
 *   g_i = beta * (p_i - y_i / Y)
 *   h_i = beta^2 * p_i * (1 - p_i)
 */
class QuerySoftMax : public RankingObjective {
 public:
  explicit QuerySoftMax(const Config& config)
      : RankingObjective(config), beta_(config.query_softmax_beta) {
    ValidateBeta();
  }

  explicit QuerySoftMax(const std::vector<std::string>& strs)
      : RankingObjective(strs), beta_(1.0) {
    for (size_t i = 1; i < strs.size(); ++i) {
      auto kv = Common::Split(strs[i].c_str(), ':');
      if (kv.size() == 2 && kv[0] == std::string("beta")) {
        double parsed = 1.0;
        if (!Common::AtofAndCheck(kv[1].c_str(), &parsed)) {
          Log::Fatal("query_softmax: invalid beta token '%s'", strs[i].c_str());
        }
        beta_ = parsed;
      }
    }
    ValidateBeta();
  }

  ~QuerySoftMax() {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    RankingObjective::Init(metadata, num_data);
    if (num_position_ids_ > 0) {
      Log::Warning("query_softmax does not model position bias; position metadata will be ignored.");
    }
    for (data_size_t i = 0; i < num_data_; ++i) {
      if (!std::isfinite(label_[i]) || label_[i] < static_cast<label_t>(0)) {
        Log::Fatal("query_softmax: label must be finite and >= 0, but found %g at row %d",
                   static_cast<double>(label_[i]), i);
      }
    }
  }

  inline void GetGradientsForOneQuery(data_size_t /*query_id*/, data_size_t cnt,
                                      const label_t* label, const double* score,
                                      score_t* lambdas,
                                      score_t* hessians) const override {
    if (cnt <= 1) {
      for (data_size_t i = 0; i < cnt; ++i) {
        lambdas[i] = static_cast<score_t>(0.0f);
        hessians[i] = static_cast<score_t>(0.0f);
      }
      return;
    }

    double sum_label = 0.0;
    for (data_size_t i = 0; i < cnt; ++i) {
      sum_label += static_cast<double>(label[i]);
    }
    if (!(sum_label > 0.0) || !std::isfinite(sum_label)) {
      std::fill_n(lambdas, cnt, static_cast<score_t>(0.0f));
      std::fill_n(hessians, cnt, static_cast<score_t>(0.0f));
      return;
    }

    double max_z = -std::numeric_limits<double>::infinity();
    for (data_size_t i = 0; i < cnt; ++i) {
      const double z = beta_ * score[i];
      if (!std::isfinite(z)) {
        std::fill_n(lambdas, cnt, static_cast<score_t>(0.0f));
        std::fill_n(hessians, cnt, static_cast<score_t>(0.0f));
        return;
      }
      if (z > max_z) {
        max_z = z;
      }
    }

    thread_local std::vector<double> exp_buf;
    exp_buf.resize(static_cast<size_t>(cnt));
    double sum_exp = 0.0;
    for (data_size_t i = 0; i < cnt; ++i) {
      const double e = std::exp(beta_ * score[i] - max_z);
      exp_buf[static_cast<size_t>(i)] = e;
      sum_exp += e;
    }
    if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
      std::fill_n(lambdas, cnt, static_cast<score_t>(0.0f));
      std::fill_n(hessians, cnt, static_cast<score_t>(0.0f));
      return;
    }

    const double inv_sum_exp = 1.0 / sum_exp;
    const double inv_sum_label = 1.0 / sum_label;
    const double beta2 = beta_ * beta_;
    for (data_size_t i = 0; i < cnt; ++i) {
      const double p = exp_buf[static_cast<size_t>(i)] * inv_sum_exp;
      const double target_p = static_cast<double>(label[i]) * inv_sum_label;
      lambdas[i] = static_cast<score_t>(beta_ * (p - target_p));
      hessians[i] = static_cast<score_t>(beta2 * p * (1.0 - p));
    }
  }

  bool NeedsGlobalSortIndices() const override { return false; }

  const char* GetName() const override { return "query_softmax"; }

  std::string ToString() const override {
    std::stringstream str_buf;
    str_buf << GetName() << " beta:" << std::setprecision(std::numeric_limits<double>::max_digits10) << beta_;
    return str_buf.str();
  }

 protected:
  void ValidateBeta() const {
    if (!std::isfinite(beta_) || beta_ <= 0.0 || !std::isfinite(static_cast<score_t>(beta_ * beta_))) {
      Log::Fatal("query_softmax_beta must be finite, > 0, and have finite squared scale in score_t, got %g", beta_);
    }
  }

  double beta_ = 1.0;
};

/*!
 * \brief Stochastic adjacent-pair ranking objective (YetiRank, Gulin et al. 2011).
 *
 * For each query, draws `yetirank_permutations` logistic-noise perturbations of the model scores,
 * sorts each perturbed ranking in descending order (ties broken by ascending row index), and
 * averages position-decayed (`yetirank_decay^r`) adjacent-pair logistic gradients and Hessians
 * weighted by `|y_a - y_b|`.
 */
class YetiRank : public RankingObjective {
 public:
  explicit YetiRank(const Config& config)
      : RankingObjective(config),
        sigmoid_(config.sigmoid),
        num_permutations_(config.yetirank_permutations),
        decay_(config.yetirank_decay) {
    ValidateParams();
  }

  explicit YetiRank(const std::vector<std::string>& strs)
      : RankingObjective(strs), sigmoid_(1.0), num_permutations_(10), decay_(0.85) {
    for (size_t i = 1; i < strs.size(); ++i) {
      auto kv = Common::Split(strs[i].c_str(), ':');
      if (kv.size() != 2) {
        continue;
      }
      if (kv[0] == std::string("sigmoid")) {
        double v = 1.0;
        if (!Common::AtofAndCheck(kv[1].c_str(), &v)) {
          Log::Fatal("yetirank: invalid sigmoid token '%s'", strs[i].c_str());
        }
        sigmoid_ = v;
      } else if (kv[0] == std::string("permutations")) {
        int v = 10;
        if (!Common::AtoiAndCheck(kv[1].c_str(), &v)) {
          Log::Fatal("yetirank: invalid permutations token '%s'", strs[i].c_str());
        }
        num_permutations_ = v;
      } else if (kv[0] == std::string("decay")) {
        double v = 0.85;
        if (!Common::AtofAndCheck(kv[1].c_str(), &v)) {
          Log::Fatal("yetirank: invalid decay token '%s'", strs[i].c_str());
        }
        decay_ = v;
      } else if (kv[0] == std::string("seed")) {
        int v = 0;
        if (!Common::AtoiAndCheck(kv[1].c_str(), &v)) {
          Log::Fatal("yetirank: invalid seed token '%s'", strs[i].c_str());
        }
        seed_ = v;
      }
    }
    ValidateParams();
  }

  ~YetiRank() {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    RankingObjective::Init(metadata, num_data);
    if (num_position_ids_ > 0) {
      Log::Warning("yetirank does not model position bias; position metadata will be ignored.");
    }
    for (data_size_t i = 0; i < num_data_; ++i) {
      if (!std::isfinite(label_[i])) {
        Log::Fatal("yetirank: label must be finite, but found %g at row %d",
                   static_cast<double>(label_[i]), i);
      }
    }
    data_size_t max_query_size = 1;
    for (data_size_t q = 0; q < num_queries_; ++q) {
      max_query_size = std::max(max_query_size, query_boundaries_[q + 1] - query_boundaries_[q]);
    }
    decay_powers_.resize(static_cast<size_t>(max_query_size));
    for (data_size_t r = 0; r < max_query_size; ++r) {
      decay_powers_[static_cast<size_t>(r)] = std::pow(decay_, static_cast<double>(r));
    }
    rands_.clear();
    rands_.reserve(static_cast<size_t>(num_queries_));
    for (data_size_t q = 0; q < num_queries_; ++q) {
      const int q_seed = static_cast<int>(static_cast<uint32_t>(seed_) + static_cast<uint32_t>(q));
      rands_.emplace_back(q_seed);
    }
  }

  inline void GetGradientsForOneQuery(data_size_t query_id, data_size_t cnt,
                                      const label_t* label, const double* score,
                                      score_t* lambdas,
                                      score_t* hessians) const override {
    if (cnt <= 1) {
      for (data_size_t i = 0; i < cnt; ++i) {
        lambdas[i] = static_cast<score_t>(0.0f);
        hessians[i] = static_cast<score_t>(0.0f);
      }
      return;
    }

    for (data_size_t i = 0; i < cnt; ++i) {
      if (!std::isfinite(score[i])) {
        std::fill_n(lambdas, cnt, static_cast<score_t>(0.0f));
        std::fill_n(hessians, cnt, static_cast<score_t>(0.0f));
        return;
      }
    }

    thread_local std::vector<double> perturbed;
    thread_local std::vector<data_size_t> idx;
    thread_local std::vector<double> acc_g;
    thread_local std::vector<double> acc_h;
    const size_t n = static_cast<size_t>(cnt);
    perturbed.resize(n);
    idx.resize(n);
    acc_g.assign(n, 0.0);
    acc_h.assign(n, 0.0);

    const double inv_sigmoid = 1.0 / sigmoid_;
    const double inv_perms = 1.0 / static_cast<double>(num_permutations_);
    constexpr double kClampEps = 1e-7;

    for (int p = 0; p < num_permutations_; ++p) {
      for (data_size_t i = 0; i < cnt; ++i) {
        double u = static_cast<double>(rands_[query_id].NextFloat());
        if (u < kClampEps) {
          u = kClampEps;
        } else if (u > 1.0 - kClampEps) {
          u = 1.0 - kClampEps;
        }
        perturbed[static_cast<size_t>(i)] = score[i] + inv_sigmoid * std::log(u / (1.0 - u));
        idx[static_cast<size_t>(i)] = i;
      }

      const double* const perturbed_ptr = perturbed.data();
      std::sort(idx.begin(), idx.end(), [perturbed_ptr](data_size_t a, data_size_t b) {
        const double pa = perturbed_ptr[static_cast<size_t>(a)];
        const double pb = perturbed_ptr[static_cast<size_t>(b)];
        return pa != pb ? pa > pb : a < b;
      });

      for (data_size_t r = 0; r + 1 < cnt; ++r) {
        const data_size_t a = idx[static_cast<size_t>(r)];
        const data_size_t b = idx[static_cast<size_t>(r + 1)];
        const label_t la = label[a];
        const label_t lb = label[b];
        if (la == lb) {
          continue;
        }
        const data_size_t high = (la > lb) ? a : b;
        const data_size_t low = (la > lb) ? b : a;
        const double diff_y = std::fabs(static_cast<double>(la) - static_cast<double>(lb));
        const double w = decay_powers_[static_cast<size_t>(r)] * diff_y * inv_perms;
        const double x = sigmoid_ * (score[high] - score[low]);
        const double abs_x = std::fabs(x);
        const double em = std::exp(-abs_x);
        const double denom = 1.0 + em;
        const double rho = (x >= 0.0) ? (em / denom) : (1.0 / denom);
        const double curvature = em / (denom * denom);
        const double dg = sigmoid_ * w * rho;
        const double dh = sigmoid_ * sigmoid_ * w * curvature;
        acc_g[static_cast<size_t>(high)] -= dg;
        acc_g[static_cast<size_t>(low)] += dg;
        acc_h[static_cast<size_t>(high)] += dh;
        acc_h[static_cast<size_t>(low)] += dh;
      }
    }

    for (data_size_t i = 0; i < cnt; ++i) {
      lambdas[i] = static_cast<score_t>(acc_g[static_cast<size_t>(i)]);
      hessians[i] = static_cast<score_t>(acc_h[static_cast<size_t>(i)]);
    }
  }

  const char* GetName() const override { return "yetirank"; }

  std::string ToString() const override {
    std::stringstream str_buf;
    str_buf << GetName()
            << " sigmoid:" << std::setprecision(std::numeric_limits<double>::max_digits10) << sigmoid_
            << " permutations:" << num_permutations_
            << " decay:" << std::setprecision(std::numeric_limits<double>::max_digits10) << decay_
            << " seed:" << seed_;
    return str_buf.str();
  }

 protected:
  void ValidateParams() const {
    if (!std::isfinite(sigmoid_) || sigmoid_ <= 0.0 || !std::isfinite(static_cast<score_t>(sigmoid_ * sigmoid_))) {
      Log::Fatal("yetirank: sigmoid must be finite, > 0, and have finite squared scale in score_t, got %g", sigmoid_);
    }
    if (num_permutations_ <= 0) {
      Log::Fatal("yetirank_permutations must be > 0, got %d", num_permutations_);
    }
    if (!std::isfinite(decay_) || decay_ <= 0.0 || decay_ > 1.0) {
      Log::Fatal("yetirank_decay must be in (0, 1], got %g", decay_);
    }
  }

  double sigmoid_ = 1.0;
  int num_permutations_ = 10;
  double decay_ = 0.85;
  std::vector<double> decay_powers_;
  mutable std::vector<Random> rands_;
};

}  // namespace Falcata
#endif  // FALCATA_SRC_OBJECTIVE_RANK_OBJECTIVE_HPP_
