/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifndef FALCATA_SRC_BOOSTING_MVS_HPP_
#define FALCATA_SRC_BOOSTING_MVS_HPP_

#include <Falcata/sample_strategy.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <Falcata/utils/row_mult.hpp>
#ifdef USE_CUDA
#include <Falcata/falcata_plan.h>
#include <Falcata/cuda/cuda_bagging.hpp>
#endif  // USE_CUDA

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace Falcata {

/*!
 * \brief Minimal Variance Sampling (MVS) strategy (Ibragimov & Gusev, NeurIPS 2019).
 *
 * Samples each row independently with probability p_i = max(p_floor, min(1, w_i / mu*)),
 * where w_i = sqrt(sum_k (g_{k,i}^2 + lambda * h_{k,i}^2)), p_floor = 1e-4 * bagging_fraction,
 * and mu* is solved deterministically via a log-spaced 1024-bin histogram and scalar bisection
 * so E[sum p_i] = bagging_fraction * num_data even on heavy-tailed gradients. Kept rows are
 * reweighted in-place by 1 / p_i in double precision to keep gradient and hessian sums unbiased.
 *
 * Uses identical Philox4x32-10 draws and the same log-spaced threshold solver on CPU and CUDA,
 * and runs 100% on GPU when boosting_on_gpu_ is active.
 */
class MVSStrategy : public SampleStrategy {
 public:
  MVSStrategy(const Config* config, const Dataset* train_data,
              const ObjectiveFunction* objective_function, int num_tree_per_iteration) {
    config_ = config;
    train_data_ = train_data;
    objective_function_ = objective_function;
    num_tree_per_iteration_ = num_tree_per_iteration;
    num_data_ = train_data->num_data();
  }

  ~MVSStrategy() override {}

  void Bagging(int iter, TreeLearner* tree_learner, score_t* gradients, score_t* hessians) override {
    if (num_data_ <= 0 || config_->bagging_fraction >= 1.0) {
      bag_data_cnt_ = num_data_;
      tree_learner->SetBaggingData(nullptr, nullptr, num_data_);
      return;
    }

    const int seed = config_->bagging_seed;
#ifdef USE_CUDA
    const bool gradients_on_cuda =
        config_->device_type == std::string("cuda") &&
        objective_function_ != nullptr &&
        objective_function_->IsCUDAObjective();
    if (gradients_on_cuda) {
      if (cuda_bag_data_indices_.Size() < static_cast<size_t>(num_data_)) {
        cuda_bag_data_indices_.ResizeDiscard(static_cast<size_t>(num_data_));
      }
      if (cuda_bag_pinned_cnt_ == nullptr) {
        CUDASUCCESS_OR_FATAL(AllocatePinnedHost(&cuda_bag_pinned_cnt_, sizeof(data_size_t), cudaHostAllocMapped));
        cuda_bag_mapped_cnt_device_ = static_cast<data_size_t*>(MappedHostDevicePointer(cuda_bag_pinned_cnt_));
      }
      bag_data_cnt_ = CUDAMVSSample(
          num_data_, num_tree_per_iteration_, config_->bagging_fraction, config_->mvs_reg,
          iter, seed, gradients, hessians,
          &cuda_bag_scratch_, &cuda_bag_block_buffer_,
          &cuda_mvs_stats_, &cuda_mvs_hist_cnt_, &cuda_mvs_hist_sum_,
          cuda_bag_data_indices_.RawData(),
          cuda_bag_pinned_cnt_, cuda_bag_mapped_cnt_device_,
          -1, 0,
#ifdef USE_NCCL
          nullptr,
#endif
          config_->deterministic || FalcataPlan::Get().nonquant_deterministic, &cuda_mvs_hist_exact_sum_);
      tree_learner->SetBaggingData(nullptr, cuda_bag_data_indices_.RawData(), bag_data_cnt_);
      return;
    }
#endif  // USE_CUDA

    // Host MVS path (parallel log-spaced 1024-bin threshold solver + Philox4x32-10 draw).
    constexpr int kMvsHistBins = 1024;
    constexpr double kMvsProbFloorRatio = 1e-4;
    const int num_planes = num_tree_per_iteration_;
    const double f = config_->bagging_fraction;
    const double p_floor = kMvsProbFloorRatio * f;

    // sums are taken per block of rows, not per thread: they, and with them the sample, round the same with any number of
    // threads
    const int num_blocks = static_cast<int>(std::min<data_size_t>(64, num_data_ / 4096 + 1));
    const auto block_begin = [this, num_blocks](int block) {
      return static_cast<data_size_t>(static_cast<int64_t>(num_data_) * block / num_blocks);
    };

    std::vector<double> block_g2(static_cast<size_t>(num_blocks), 0.0);
    std::vector<double> block_h2(static_cast<size_t>(num_blocks), 0.0);
    int any_nonfinite = 0;
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(|:any_nonfinite)
    for (int block = 0; block < num_blocks; ++block) {
      double local_g2 = 0.0;
      double local_h2 = 0.0;
      for (data_size_t i = block_begin(block); i < block_begin(block + 1); ++i) {
        for (int k = 0; k < num_planes; ++k) {
          const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(num_data_) + static_cast<size_t>(i);
          const double g = static_cast<double>(gradients[idx]);
          const double h = static_cast<double>(hessians[idx]);
          if (!std::isfinite(g) || !std::isfinite(h)) {
            any_nonfinite = 1;
          } else {
            local_g2 += g * g;
            local_h2 += h * h;
          }
        }
      }
      block_g2[static_cast<size_t>(block)] = local_g2;
      block_h2[static_cast<size_t>(block)] = local_h2;
    }
    double sum_g2 = 0.0;
    double sum_h2 = 0.0;
    for (int block = 0; block < num_blocks; ++block) {
      sum_g2 += block_g2[static_cast<size_t>(block)];
      sum_h2 += block_h2[static_cast<size_t>(block)];
    }
    if (any_nonfinite != 0 || !std::isfinite(sum_g2) || !std::isfinite(sum_h2)) {
      Log::Fatal("Non-finite gradients or hessians encountered during MVS sampling.");
    }

    const double lambda =
        (config_->mvs_reg >= 0.0) ? config_->mvs_reg : std::max(sum_g2 / std::max(sum_h2, 1e-12), 1e-6);

    const int nthreads = std::max(1, OMP_NUM_THREADS());
    std::vector<double> tls_min_pos(static_cast<size_t>(nthreads), 1e300);
    std::vector<double> tls_max(static_cast<size_t>(nthreads), 0.0);
    #pragma omp parallel num_threads(nthreads)
    {
      const int tid = omp_get_thread_num();
      double local_min_pos = 1e300;
      double local_max = 0.0;
      #pragma omp for schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        double w2 = 0.0;
        for (int k = 0; k < num_planes; ++k) {
          const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(num_data_) + static_cast<size_t>(i);
          const double g = static_cast<double>(gradients[idx]);
          const double h = static_cast<double>(hessians[idx]);
          w2 += g * g + lambda * h * h;
        }
        const double w = std::sqrt(w2);
        if (w > 0.0 && w < local_min_pos) {
          local_min_pos = w;
        }
        if (w > local_max) {
          local_max = w;
        }
      }
      tls_min_pos[static_cast<size_t>(tid)] = local_min_pos;
      tls_max[static_cast<size_t>(tid)] = local_max;
    }
    double w_min_pos = 1e300;
    double w_max = 0.0;
    for (int t = 0; t < nthreads; ++t) {
      if (tls_min_pos[static_cast<size_t>(t)] < w_min_pos) {
        w_min_pos = tls_min_pos[static_cast<size_t>(t)];
      }
      if (tls_max[static_cast<size_t>(t)] > w_max) {
        w_max = tls_max[static_cast<size_t>(t)];
      }
    }

    double mu = -1.0;
    if (w_max > 1e-30 && std::isfinite(w_max)) {
      const double lo_floor = std::max(w_min_pos, w_max * 1e-15);
      const double log_min = std::log(lo_floor);
      const double raw_log_max = std::log(w_max * (1.0 + 1e-12));
      const double log_max = (raw_log_max > log_min + 1e-12) ? raw_log_max : (log_min + 1e-12);
      const double inv_log_w = static_cast<double>(kMvsHistBins - 1) / (log_max - log_min);
      const double exp_log_min = std::exp(log_min);

      std::vector<uint64_t> block_cnt(static_cast<size_t>(num_blocks) * static_cast<size_t>(kMvsHistBins + 1), 0);
      std::vector<double> block_sum(static_cast<size_t>(num_blocks) * static_cast<size_t>(kMvsHistBins + 1), 0.0);

      #pragma omp parallel for num_threads(nthreads) schedule(static)
      for (int block = 0; block < num_blocks; ++block) {
        uint64_t* my_cnt = block_cnt.data() + static_cast<size_t>(block) * static_cast<size_t>(kMvsHistBins + 1);
        double* my_sum = block_sum.data() + static_cast<size_t>(block) * static_cast<size_t>(kMvsHistBins + 1);
        for (data_size_t i = block_begin(block); i < block_begin(block + 1); ++i) {
          double w2 = 0.0;
          for (int k = 0; k < num_planes; ++k) {
            const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(num_data_) + static_cast<size_t>(i);
            const double g = static_cast<double>(gradients[idx]);
            const double h = static_cast<double>(hessians[idx]);
            w2 += g * g + lambda * h * h;
          }
          const double w = std::sqrt(w2);
          int b = 0;
          if (w > exp_log_min) {
            b = 1 + static_cast<int>((std::log(w) - log_min) * inv_log_w);
            if (b < 1) {
              b = 1;
            } else if (b > kMvsHistBins) {
              b = kMvsHistBins;
            }
          }
          my_cnt[b] += 1;
          my_sum[b] += w;
        }
      }

      std::vector<uint64_t> hist_cnt(kMvsHistBins + 1, 0);
      std::vector<double> hist_sum(kMvsHistBins + 1, 0.0);
      for (int block = 0; block < num_blocks; ++block) {
        const size_t off = static_cast<size_t>(block) * static_cast<size_t>(kMvsHistBins + 1);
        for (int b = 0; b <= kMvsHistBins; ++b) {
          hist_cnt[b] += block_cnt[off + static_cast<size_t>(b)];
          hist_sum[b] += block_sum[off + static_cast<size_t>(b)];
        }
      }

      const double log_step = (log_max - log_min) / static_cast<double>(kMvsHistBins - 1);
      std::vector<double> bin_w_rep(kMvsHistBins + 1, 0.0);
      for (int b = 0; b <= kMvsHistBins; ++b) {
        if (hist_cnt[b] > 0) {
          bin_w_rep[b] = hist_sum[b] / static_cast<double>(hist_cnt[b]);
        } else {
          bin_w_rep[b] = (b == 0) ? 0.0 : std::exp(log_min + (static_cast<double>(b) - 0.5) * log_step);
        }
      }

      const double target = f * static_cast<double>(num_data_);
      auto eval_expected = [&](double cand_mu) -> double {
        double expected = 0.0;
        for (int b = 0; b <= kMvsHistBins; ++b) {
          const uint64_t c = hist_cnt[b];
          if (c == 0) continue;
          const double p = std::max(p_floor, std::min(1.0, bin_w_rep[b] / cand_mu));
          expected += static_cast<double>(c) * p;
        }
        return expected;
      };

      double lo = 1e-30;
      double hi = w_max / std::max(f - p_floor, 1e-12);
      while (eval_expected(hi) > target && hi < 1e200) {
        hi *= 2.0;
      }
      for (int it = 0; it < 60; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (eval_expected(mid) > target) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      mu = 0.5 * (lo + hi);
    }

    if (static_cast<data_size_t>(bag_data_indices_.size()) < num_data_) {
      bag_data_indices_.resize(static_cast<size_t>(num_data_));
    }
    std::vector<uint8_t> keep_flags(static_cast<size_t>(num_data_), 0);
    const uint32_t u_seed = static_cast<uint32_t>(seed);
    const uint32_t u_iter = static_cast<uint32_t>(iter);
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (data_size_t i = 0; i < num_data_; ++i) {
      const RowMultU32x4 r = RowMultPhilox10Host({static_cast<uint32_t>(i), u_iter, 0x4D565331u, 0u},
                                                 u_seed, 0x9E3779B9u);
      const double u = static_cast<double>(RowMultUniformHost(r.x));
      double p = f;
      if (mu >= 0.0) {
        double w2 = 0.0;
        for (int k = 0; k < num_planes; ++k) {
          const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(num_data_) + static_cast<size_t>(i);
          const double g = static_cast<double>(gradients[idx]);
          const double h = static_cast<double>(hessians[idx]);
          w2 += g * g + lambda * h * h;
        }
        const double w = std::sqrt(w2);
        p = (mu > 0.0) ? std::max(p_floor, std::min(1.0, w / mu)) : 1.0;
      }
      const bool keep = (u < p);
      keep_flags[static_cast<size_t>(i)] = keep ? 1u : 0u;
      if (keep && p < 1.0) {
        const double inv_p = 1.0 / p;
        for (int k = 0; k < num_planes; ++k) {
          const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(num_data_) + static_cast<size_t>(i);
          gradients[idx] = static_cast<score_t>(static_cast<double>(gradients[idx]) * inv_p);
          hessians[idx] = static_cast<score_t>(static_cast<double>(hessians[idx]) * inv_p);
        }
      }
    }

    data_size_t left_cnt = 0;
    data_size_t right_pos = num_data_;
    for (data_size_t i = 0; i < num_data_; ++i) {
      if (keep_flags[static_cast<size_t>(i)] != 0u) {
        bag_data_indices_[left_cnt++] = i;
      } else {
        bag_data_indices_[--right_pos] = i;
      }
    }
    // ascending, as from the other samplers: the scores of the left-out rows are updated with iterators that only move
    // forward in sparse columns
    std::reverse(bag_data_indices_.data() + left_cnt, bag_data_indices_.data() + num_data_);
    if (left_cnt == 0) {
      // Empty draw: zero rows were kept (so zero gradients/hessians were modified in place).
      // Fall back cleanly to keeping all rows with identity index permutation [0..num_data-1].
      for (data_size_t i = 0; i < num_data_; ++i) {
        bag_data_indices_[i] = i;
      }
      left_cnt = num_data_;
    }
    bag_data_cnt_ = left_cnt;

#ifdef USE_CUDA
    if (config_->device_type == std::string("cuda")) {
      if (cuda_bag_data_indices_.Size() < static_cast<size_t>(num_data_)) {
        cuda_bag_data_indices_.ResizeDiscard(static_cast<size_t>(num_data_));
      }
      CopyFromHostToCUDADevice<data_size_t>(cuda_bag_data_indices_.RawData(), bag_data_indices_.data(),
                                            static_cast<size_t>(num_data_), __FILE__, __LINE__);
      tree_learner->SetBaggingData(nullptr, cuda_bag_data_indices_.RawData(), bag_data_cnt_);
      return;
    }
#endif  // USE_CUDA
    tree_learner->SetBaggingData(nullptr, bag_data_indices_.data(), bag_data_cnt_);
  }

  void ResetSampleConfig(const Config* config, bool /*is_change_dataset*/) override {
    config_ = config;
    need_resize_gradients_ = (objective_function_ == nullptr);
    balanced_bagging_ = false;
    is_use_subset_ = false;
    if (config_->pos_bagging_fraction < 1.0 || config_->neg_bagging_fraction < 1.0) {
      Log::Fatal("pos_bagging_fraction / neg_bagging_fraction are not supported with data_sample_strategy=mvs");
    }
    if (config_->bagging_fraction <= 0.0 || config_->bagging_fraction > 1.0) {
      Log::Fatal("bagging_fraction must be in (0.0, 1.0] for data_sample_strategy=mvs (got %g)",
                 config_->bagging_fraction);
    }
    if (objective_function_ != nullptr && objective_function_->IsRenewTreeOutput()) {
      Log::Fatal("data_sample_strategy=mvs is not supported with leaf-renewal objectives (e.g. regression_l1, quantile, mape)");
    }
    Log::Info("Using MVS (bagging_fraction=%g, mvs_reg=%g)", config_->bagging_fraction, config_->mvs_reg);
    bag_data_indices_.resize(static_cast<size_t>(num_data_));
    bag_data_cnt_ = num_data_;
  }

  bool IsHessianChange() const override { return true; }

  bool SupportsCUDABagging() const override { return true; }

 private:
#ifdef USE_CUDA
  CUDAVector<double> cuda_mvs_stats_;
  CUDAVector<uint32_t> cuda_mvs_hist_cnt_;
  CUDAVector<double> cuda_mvs_hist_sum_;
  CUDAVector<ExactSumDigit> cuda_mvs_hist_exact_sum_;
#endif  // USE_CUDA
};

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_MVS_HPP_
