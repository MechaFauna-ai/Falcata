/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_METRIC_RANK_METRIC_HPP_
#define FALCATA_SRC_METRIC_RANK_METRIC_HPP_

#include <Falcata/metric.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <string>
#include <sstream>
#include <vector>

namespace Falcata {

class NDCGMetric:public Metric {
 public:
  explicit NDCGMetric(const Config& config) {
    // get eval position
    eval_at_ = config.eval_at;
    label_gain_ = config.label_gain;
    DCGCalculator::DefaultEvalAt(&eval_at_);
    DCGCalculator::DefaultLabelGain(&label_gain_);
    // initialize DCG calculator
    DCGCalculator::Init(label_gain_);
  }

  ~NDCGMetric() {
  }
  void Init(const Metadata& metadata, data_size_t num_data) override {
    name_.clear();
    for (auto k : eval_at_) {
      name_.emplace_back(std::string("ndcg@") + std::to_string(k));
    }
    metadata.CheckNoNaNLabels("metric", name_.empty() ? "ndcg" : name_[0].c_str());
    num_data_ = num_data;
    // get label
    label_ = metadata.label();
    num_queries_ = metadata.num_queries();
    DCGCalculator::CheckMetadata(metadata, num_queries_);
    DCGCalculator::CheckLabel(label_, num_data_, &label_gain_);
    // get query boundaries
    query_boundaries_ = metadata.query_boundaries();
    if (query_boundaries_ == nullptr) {
      Log::Fatal("The NDCG metric requires query information");
    }
    // get query weights
    query_weights_ = metadata.query_weights();
    if (query_weights_ == nullptr) {
      sum_query_weights_ = static_cast<double>(num_queries_);
    } else {
      sum_query_weights_ = 0.0f;
      for (data_size_t i = 0; i < num_queries_; ++i) {
        sum_query_weights_ += query_weights_[i];
      }
    }
    const size_t num_eval = eval_at_.size();
    inverse_max_dcgs_.assign(static_cast<size_t>(num_queries_) * num_eval, 0.0);
    // cache the inverse max DCG for all queries, used to calculate NDCG
    #pragma omp parallel num_threads(OMP_NUM_THREADS())
    {
      std::vector<double> tmp_max_dcg(num_eval, 0.0);
      #pragma omp for schedule(static) nowait
      for (data_size_t i = 0; i < num_queries_; ++i) {
        DCGCalculator::CalMaxDCG(eval_at_, label_ + query_boundaries_[i],
                                 query_boundaries_[i + 1] - query_boundaries_[i],
                                 &tmp_max_dcg, &label_gain_);
        double* const dst = inverse_max_dcgs_.data() + static_cast<size_t>(i) * num_eval;
        for (size_t j = 0; j < num_eval; ++j) {
          if (tmp_max_dcg[j] > 0.0f) {
            dst[j] = 1.0f / tmp_max_dcg[j];
          } else {
            // marking negative for all negative queries.
            // if one meet this query, it's ndcg will be set as -1.
            dst[j] = -1.0f;
          }
        }
      }
    }
  }

  const std::vector<std::string>& GetName() const override {
    return name_;
  }

  double factor_to_bigger_better() const override {
    return 1.0f;
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction*) const override {
    const int num_threads = OMP_NUM_THREADS();
    const size_t num_eval = eval_at_.size();
    // Cache-line pad per-thread accumulators (8 doubles = 64 bytes) to eliminate false sharing.
    const size_t stride = ((num_eval + 7) / 8) * 8;
    std::vector<double> result_buffer(static_cast<size_t>(num_threads) * stride, 0.0);
    const double* const inv_max_dcgs = inverse_max_dcgs_.data();
    if (query_weights_ == nullptr) {
      #pragma omp parallel num_threads(num_threads)
      {
        const int tid = omp_get_thread_num();
        double local_res_stack[16];
        double tmp_dcg_stack[16];
        std::vector<double> local_res_heap;
        std::vector<double> tmp_dcg_heap;
        double* local_res = local_res_stack;
        double* tmp_dcg = tmp_dcg_stack;
        if (num_eval <= 16) {
          for (size_t j = 0; j < num_eval; ++j) {
            local_res_stack[j] = 0.0;
          }
        } else {
          local_res_heap.assign(num_eval, 0.0);
          tmp_dcg_heap.resize(num_eval, 0.0);
          local_res = local_res_heap.data();
          tmp_dcg = tmp_dcg_heap.data();
        }
        std::vector<DCGCalculator::ScoreIndex> dcg_ws;
        #pragma omp for schedule(static) nowait
        for (data_size_t i = 0; i < num_queries_; ++i) {
          const double* const query_inv = inv_max_dcgs + static_cast<size_t>(i) * num_eval;
          // if all doc in this query are all negative, let its NDCG=1
          if (query_inv[0] <= 0.0f) {
            for (size_t j = 0; j < num_eval; ++j) {
              local_res[j] += 1.0f;
            }
          } else {
            // calculate DCG
            const data_size_t start = query_boundaries_[i];
            const data_size_t cnt = query_boundaries_[i + 1] - start;
            DCGCalculator::CalDCG(eval_at_, label_ + start, score + start, cnt, tmp_dcg, &dcg_ws, &label_gain_);
            // calculate NDCG
            for (size_t j = 0; j < num_eval; ++j) {
              local_res[j] += tmp_dcg[j] * query_inv[j];
            }
          }
        }
        double* const out_row = result_buffer.data() + static_cast<size_t>(tid) * stride;
        for (size_t j = 0; j < num_eval; ++j) {
          out_row[j] = local_res[j];
        }
      }
    } else {
      #pragma omp parallel num_threads(num_threads)
      {
        const int tid = omp_get_thread_num();
        double local_res_stack[16];
        double tmp_dcg_stack[16];
        std::vector<double> local_res_heap;
        std::vector<double> tmp_dcg_heap;
        double* local_res = local_res_stack;
        double* tmp_dcg = tmp_dcg_stack;
        if (num_eval <= 16) {
          for (size_t j = 0; j < num_eval; ++j) {
            local_res_stack[j] = 0.0;
          }
        } else {
          local_res_heap.assign(num_eval, 0.0);
          tmp_dcg_heap.resize(num_eval, 0.0);
          local_res = local_res_heap.data();
          tmp_dcg = tmp_dcg_heap.data();
        }
        std::vector<DCGCalculator::ScoreIndex> dcg_ws;
        #pragma omp for schedule(static) nowait
        for (data_size_t i = 0; i < num_queries_; ++i) {
          const double* const query_inv = inv_max_dcgs + static_cast<size_t>(i) * num_eval;
          const label_t q_weight = query_weights_[i];
          // if all doc in this query are all negative, let its NDCG=1 (weighted like any other query)
          if (query_inv[0] <= 0.0f) {
            for (size_t j = 0; j < num_eval; ++j) {
              local_res[j] += q_weight;
            }
          } else {
            // calculate DCG
            const data_size_t start = query_boundaries_[i];
            const data_size_t cnt = query_boundaries_[i + 1] - start;
            DCGCalculator::CalDCG(eval_at_, label_ + start, score + start, cnt, tmp_dcg, &dcg_ws, &label_gain_);
            // calculate NDCG
            for (size_t j = 0; j < num_eval; ++j) {
              local_res[j] += tmp_dcg[j] * query_inv[j] * q_weight;
            }
          }
        }
        double* const out_row = result_buffer.data() + static_cast<size_t>(tid) * stride;
        for (size_t j = 0; j < num_eval; ++j) {
          out_row[j] = local_res[j];
        }
      }
    }
    // Get final average NDCG (exact ascending tid reduction order)
    std::vector<double> result(num_eval, 0.0);
    for (size_t j = 0; j < num_eval; ++j) {
      for (int i = 0; i < num_threads; ++i) {
        result[j] += result_buffer[static_cast<size_t>(i) * stride + j];
      }
      result[j] /= sum_query_weights_;
    }
    return result;
  }

 protected:
  /*! \brief Number of data */
  data_size_t num_data_;
  /*! \brief Pointer of label */
  const label_t* label_;
  /*! \brief Gain of each label */
  std::vector<double> label_gain_;
  /*! \brief Name of test set */
  std::vector<std::string> name_;
  /*! \brief Query boundaries information */
  const data_size_t* query_boundaries_;
  /*! \brief Number of queries */
  data_size_t num_queries_;
  /*! \brief Weights of queries */
  const label_t* query_weights_;
  /*! \brief Sum weights of queries */
  double sum_query_weights_;
  /*! \brief Evaluate position of NDCG */
  std::vector<data_size_t> eval_at_;
  /*! \brief Cache the inverse max dcg for all queries (flattened [num_queries_ * eval_at_.size()]) */
  std::vector<double> inverse_max_dcgs_;
};

}  // namespace Falcata

#endif   // FALCATA_SRC_METRIC_RANK_METRIC_HPP_
