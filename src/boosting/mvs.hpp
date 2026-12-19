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
 * Samples each row independently with probability p_i = min(1, w_i / mu*), where
 * w_i = sqrt(sum_k (g_{k,i}^2 + lambda * h_{k,i}^2)) and mu* is solved via a 1-pass
 * 1024-bin histogram so E[sum p_i] = bagging_fraction * num_data. Kept rows are
 * reweighted in-place by 1 / p_i to preserve unbiased split gains and leaf values.
 *
 * Uses identical Philox4x32-10 draws and the identical 1024-bin threshold solver on
 * CPU and CUDA, and runs 100% on GPU when boosting_on_gpu_ is active.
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
        CUDASUCCESS_OR_FATAL(cudaHostAlloc(&cuda_bag_pinned_cnt_, sizeof(data_size_t), cudaHostAllocMapped));
        cuda_bag_mapped_cnt_device_ = static_cast<data_size_t*>(MappedHostDevicePointer(cuda_bag_pinned_cnt_));
      }
      bag_data_cnt_ = CUDAMVSSample(
          num_data_, num_tree_per_iteration_, config_->bagging_fraction, config_->mvs_reg,
          iter, seed, gradients, hessians,
          &cuda_bag_scratch_, &cuda_bag_block_buffer_,
          &cuda_mvs_stats_, &cuda_mvs_hist_cnt_, &cuda_mvs_hist_sum_,
          cuda_bag_data_indices_.RawData(),
          cuda_bag_pinned_cnt_, cuda_bag_mapped_cnt_device_);
      tree_learner->SetBaggingData(nullptr, cuda_bag_data_indices_.RawData(), bag_data_cnt_);
      return;
    }
#endif  // USE_CUDA

    // Host MVS path (identical 1024-bin threshold solver + Philox4x32-10 draw to GPU).
    constexpr int kMvsHistBins = 1024;
    const int num_planes = num_tree_per_iteration_;
    double sum_g2 = 0.0;
    double sum_h2 = 0.0;
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(+:sum_g2, sum_h2)
    for (data_size_t i = 0; i < num_data_; ++i) {
      for (int k = 0; k < num_planes; ++k) {
        const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(num_data_) + static_cast<size_t>(i);
        const double g = static_cast<double>(gradients[idx]);
        const double h = static_cast<double>(hessians[idx]);
        sum_g2 += g * g;
        sum_h2 += h * h;
      }
    }

    const double lambda =
        (config_->mvs_reg >= 0.0) ? config_->mvs_reg : std::max(sum_g2 / std::max(sum_h2, 1e-12), 1e-6);
    const double w_rms = std::sqrt((sum_g2 + lambda * sum_h2) / static_cast<double>(num_data_));
    double mu = -1.0;

    if (w_rms > 1e-15) {
      const double mu_hi = w_rms / config_->bagging_fraction;
      const double inv_bin_w = static_cast<double>(kMvsHistBins) / mu_hi;
      std::vector<uint64_t> hist_cnt(kMvsHistBins + 1, 0);
      std::vector<double> hist_sum(kMvsHistBins + 1, 0.0);
      for (data_size_t i = 0; i < num_data_; ++i) {
        double w2 = 0.0;
        for (int k = 0; k < num_planes; ++k) {
          const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(num_data_) + static_cast<size_t>(i);
          const double g = static_cast<double>(gradients[idx]);
          const double h = static_cast<double>(hessians[idx]);
          w2 += g * g + lambda * h * h;
        }
        const double w = std::sqrt(w2);
        int b = (w >= mu_hi) ? kMvsHistBins : static_cast<int>(w * inv_bin_w);
        if (b < 0) {
          b = 0;
        } else if (b > kMvsHistBins) {
          b = kMvsHistBins;
        }
        hist_cnt[b] += 1;
        hist_sum[b] += w;
      }

      std::vector<double> prefix_w(kMvsHistBins + 1, 0.0);
      std::vector<uint64_t> suffix_c(kMvsHistBins + 1, 0);
      for (int b = 0; b < kMvsHistBins; ++b) {
        prefix_w[b + 1] = prefix_w[b] + hist_sum[b];
      }
      suffix_c[kMvsHistBins] = hist_cnt[kMvsHistBins];
      for (int b = kMvsHistBins - 1; b >= 0; --b) {
        suffix_c[b] = suffix_c[b + 1] + hist_cnt[b];
      }

      const double target = config_->bagging_fraction * static_cast<double>(num_data_);
      const double bin_w = mu_hi / static_cast<double>(kMvsHistBins);
      const double e_top = static_cast<double>(suffix_c[kMvsHistBins]) + prefix_w[kMvsHistBins] / mu_hi;
      if (e_top >= target) {
        const double rem = target - static_cast<double>(suffix_c[kMvsHistBins]);
        mu = (rem > 1e-12 && prefix_w[kMvsHistBins] > 0.0) ? (prefix_w[kMvsHistBins] / rem) : mu_hi;
      } else {
        double e_hi = e_top;
        bool found = false;
        for (int b = kMvsHistBins - 1; b >= 1; --b) {
          const double mu_b = static_cast<double>(b) * bin_w;
          const double e_lo = static_cast<double>(suffix_c[b]) + prefix_w[b] / mu_b;
          if (e_lo >= target) {
            const double denom = e_lo - e_hi;
            double t = (denom > 1e-12) ? ((e_lo - target) / denom) : 0.0;
            t = std::min(1.0, std::max(0.0, t));
            mu = mu_b + t * bin_w;
            found = true;
            break;
          }
          e_hi = e_lo;
        }
        if (!found) {
          const double rem = target - static_cast<double>(suffix_c[1]);
          if (rem > 1e-12 && prefix_w[1] > 0.0) {
            mu = std::min(bin_w, std::max(1e-15, prefix_w[1] / rem));
          } else {
            mu = 1e-15;
          }
        }
      }
    }

    if (static_cast<data_size_t>(bag_data_indices_.size()) < num_data_) {
      bag_data_indices_.resize(static_cast<size_t>(num_data_));
    }
    data_size_t left_cnt = 0;
    data_size_t right_pos = num_data_;
    const uint32_t u_seed = static_cast<uint32_t>(seed);
    const uint32_t u_iter = static_cast<uint32_t>(iter);
    for (data_size_t i = 0; i < num_data_; ++i) {
      const RowMultU32x4 r = RowMultPhilox10Host({static_cast<uint32_t>(i), u_iter, 0x4D565331u, 0u},
                                                 u_seed, 0x9E3779B9u);
      const double u = static_cast<double>(RowMultUniformHost(r.x));
      bool keep = false;
      if (mu < 0.0) {
        keep = (u < config_->bagging_fraction);
      } else {
        double w2 = 0.0;
        for (int k = 0; k < num_planes; ++k) {
          const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(num_data_) + static_cast<size_t>(i);
          const double g = static_cast<double>(gradients[idx]);
          const double h = static_cast<double>(hessians[idx]);
          w2 += g * g + lambda * h * h;
        }
        const double w = std::sqrt(w2);
        const double p = (mu > 0.0) ? std::min(1.0, w / mu) : 1.0;
        keep = (u < p);
        if (keep && p < 1.0) {
          const float inv_p = static_cast<float>(1.0 / std::max(p, 1e-6));
          for (int k = 0; k < num_planes; ++k) {
            const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(num_data_) + static_cast<size_t>(i);
            gradients[idx] *= inv_p;
            hessians[idx] *= inv_p;
          }
        }
      }
      if (keep) {
        bag_data_indices_[left_cnt++] = i;
      } else {
        bag_data_indices_[--right_pos] = i;
      }
    }
    if (left_cnt == 0) {
      bag_data_indices_[0] = 0;
      left_cnt = 1;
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
#endif  // USE_CUDA
};

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_MVS_HPP_
