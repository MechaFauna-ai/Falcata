/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifndef FALCATA_SRC_BOOSTING_BAGGING_HPP_
#define FALCATA_SRC_BOOSTING_BAGGING_HPP_

#include <Falcata/utils/row_mult.hpp>
#ifdef USE_CUDA
#include <Falcata/cuda/cuda_bagging.hpp>
#include <Falcata/cuda/cuda_row_mult.hpp>
#endif  // USE_CUDA

#include <algorithm>
#include <string>
#include <vector>

namespace Falcata {

class BaggingSampleStrategy : public SampleStrategy {
 public:
  BaggingSampleStrategy(const Config* config, const Dataset* train_data, const ObjectiveFunction* objective_function, int num_tree_per_iteration)
    : need_re_bagging_(false), num_sampled_queries_(0) {
    config_ = config;
    train_data_ = train_data;
    num_data_ = train_data->num_data();
    num_queries_ = train_data->metadata().num_queries();
    query_boundaries_ = train_data->metadata().query_boundaries();
    objective_function_ = objective_function;
    num_tree_per_iteration_ = num_tree_per_iteration;
    num_threads_ = OMP_NUM_THREADS();
  }

  ~BaggingSampleStrategy() {}

  void SetRowMult(const uint8_t* row_mult, data_size_t num_data) override {
    if (row_mult == nullptr) {
      ClearRowMult();
      return;
    }
    if (num_data != num_data_) {
      Log::Fatal("row_mult length (%d) must match training dataset rows (%d)", num_data, num_data_);
    }
    if (config_ != nullptr && config_->bagging_by_query) {
      Log::Fatal("row_mult is not supported with bagging_by_query=true");
    }
    data_size_t active_cnt = 0;
    data_size_t first_active = 0;
    bool has_gt1 = false;
    InspectRowMultCPU(row_mult, num_data_, &active_cnt, &first_active, &has_gt1);
    if (active_cnt <= 0) {
      Log::Fatal("row_mult must have at least one non-zero entry");
    }
    host_row_mult_.assign(row_mult, row_mult + num_data_);
    row_mult_active_ = true;
    bag_on_device_ = false;
    row_mult_has_gt1_ = has_gt1;
    row_mult_using_effective_buf_ = false;
    effective_first_active_ = first_active;
    first_active_ = first_active;
    bag_data_cnt_ = active_cnt;
    is_use_subset_ = false;
    need_release_bag_ = false;
    need_re_bagging_ = true;
    bag_data_indices_.resize(static_cast<size_t>(num_data_));
    #ifdef USE_CUDA
    cuda_effective_row_mult_dirty_host_ = false;
    if (config_ != nullptr && config_->device_type == std::string("cuda")) {
      cuda_row_mult_.Resize(static_cast<size_t>(num_data_));
      CopyFromHostToCUDADevice<uint8_t>(cuda_row_mult_.RawData(), host_row_mult_.data(),
                                        static_cast<size_t>(num_data_), __FILE__, __LINE__);
      cuda_bag_data_indices_.Clear();
    }
    #endif  // USE_CUDA
  }

  void ClearRowMult() override {
    if (!row_mult_active_) {
      return;
    }
    row_mult_active_ = false;
    row_mult_has_gt1_ = false;
    row_mult_using_effective_buf_ = false;
    effective_first_active_ = 0;
    first_active_ = 0;
    host_row_mult_.clear();
    host_effective_row_mult_.clear();
    #ifdef USE_CUDA
    cuda_row_mult_.Clear();
    cuda_effective_row_mult_.Clear();
    cuda_effective_row_mult_dirty_host_ = false;
    #endif  // USE_CUDA
    if (config_ != nullptr) {
      const bool has_iter_bagging = ((config_->bagging_fraction < 1.0 || balanced_bagging_) && config_->bagging_freq > 0);
      if (has_iter_bagging) {
        need_re_bagging_ = true;
      } else {
        bag_data_cnt_ = num_data_;
        need_re_bagging_ = false;
        need_release_bag_ = true;
        bag_data_indices_.clear();
      }
    }
  }

  void Bagging(int iter, TreeLearner* tree_learner, score_t* /*gradients*/, score_t* /*hessians*/) override {
    Common::FunctionTimer fun_timer("GBDT::Bagging", global_timer);
    if (row_mult_active_) {
      const bool has_iter_bagging = ((config_->bagging_fraction < 1.0 || balanced_bagging_) && config_->bagging_freq > 0);
      if (!has_iter_bagging) {
        if (need_re_bagging_) {
          need_re_bagging_ = false;
          row_mult_using_effective_buf_ = false;
          #ifdef USE_CUDA
          if (config_->device_type == std::string("cuda") && tree_learner != nullptr) {
            if (cuda_bag_data_indices_.Size() < static_cast<size_t>(num_data_)) {
              cuda_bag_data_indices_.Resize(static_cast<size_t>(num_data_));
            }
            if (cuda_row_mult_pinned_meta_ == nullptr) {
              AllocatePinnedMappedHost(reinterpret_cast<void**>(&cuda_row_mult_pinned_meta_),
                                       2 * sizeof(data_size_t), __FILE__, __LINE__);
              cuda_row_mult_mapped_meta_device_ =
                  static_cast<data_size_t*>(MappedHostDevicePointer(cuda_row_mult_pinned_meta_));
            }
            bag_data_cnt_ = CUDACompactRowMult(cuda_row_mult_.RawDataReadOnly(), num_data_,
                                               &cuda_bag_scratch_, &cuda_bag_block_buffer_,
                                               cuda_bag_data_indices_.RawData(),
                                               cuda_row_mult_pinned_meta_,
                                               cuda_row_mult_mapped_meta_device_,
                                               &effective_first_active_);
            tree_learner->SetBaggingData(nullptr, cuda_bag_data_indices_.RawData(), bag_data_cnt_);
            return;
          }
          #endif  // USE_CUDA
          if (bag_data_indices_.size() < static_cast<size_t>(num_data_)) {
            bag_data_indices_.resize(static_cast<size_t>(num_data_));
          }
          bag_data_cnt_ = CompactRowMultCPU(host_row_mult_.data(), num_data_,
                                            bag_data_indices_.data(), &effective_first_active_);
          if (tree_learner != nullptr) {
            tree_learner->SetBaggingData(nullptr, bag_data_indices_.data(), bag_data_cnt_);
          }
        }
        return;
      }
      // Compose base row_mult with per-iteration bagging.
      if (iter % config_->bagging_freq == 0 || need_re_bagging_) {
        need_re_bagging_ = false;
        row_mult_using_effective_buf_ = true;
        #ifdef USE_CUDA
        if (config_->device_type == std::string("cuda") && tree_learner != nullptr) {
          const CUDAMetadata* cuda_meta =
              (train_data_ != nullptr) ? train_data_->metadata().cuda_metadata() : nullptr;
          const label_t* d_labels = (cuda_meta != nullptr) ? cuda_meta->cuda_label() : nullptr;
          if (!balanced_bagging_ || d_labels != nullptr) {
            if (cuda_bag_data_indices_.Size() < static_cast<size_t>(num_data_)) {
              cuda_bag_data_indices_.Resize(static_cast<size_t>(num_data_));
            }
            if (cuda_effective_row_mult_.Size() < static_cast<size_t>(num_data_)) {
              cuda_effective_row_mult_.Resize(static_cast<size_t>(num_data_));
            }
            if (cuda_row_mult_pinned_meta_ == nullptr) {
              AllocatePinnedMappedHost(reinterpret_cast<void**>(&cuda_row_mult_pinned_meta_),
                                       2 * sizeof(data_size_t), __FILE__, __LINE__);
              cuda_row_mult_mapped_meta_device_ =
                  static_cast<data_size_t*>(MappedHostDevicePointer(cuda_row_mult_pinned_meta_));
            }
            if (balanced_bagging_) {
              bag_data_cnt_ = CUDACompactRowMultWithBalancedBagging(
                  cuda_row_mult_.RawDataReadOnly(), d_labels, num_data_,
                  config_->pos_bagging_fraction, config_->neg_bagging_fraction, iter,
                  config_->bagging_seed, cuda_effective_row_mult_.RawData(), &cuda_bag_scratch_,
                  &cuda_bag_block_buffer_, cuda_bag_data_indices_.RawData(),
                  cuda_row_mult_pinned_meta_, cuda_row_mult_mapped_meta_device_,
                  &effective_first_active_);
            } else {
              bag_data_cnt_ = CUDACompactRowMultWithBagging(
                  cuda_row_mult_.RawDataReadOnly(), num_data_, config_->bagging_fraction, iter,
                  config_->bagging_seed, cuda_effective_row_mult_.RawData(), &cuda_bag_scratch_,
                  &cuda_bag_block_buffer_, cuda_bag_data_indices_.RawData(),
                  cuda_row_mult_pinned_meta_, cuda_row_mult_mapped_meta_device_,
                  &effective_first_active_);
            }
            cuda_effective_row_mult_dirty_host_ = true;
            tree_learner->SetBaggingData(nullptr, cuda_bag_data_indices_.RawData(), bag_data_cnt_);
            return;
          }
        } else if (config_->device_type == std::string("cuda") && tree_learner == nullptr && !balanced_bagging_) {
          // Host-partitioned multi-GPU caller (tree_learner == nullptr): use the exact same
          // Philox draw as RowMultBagBlockCountKernel so single-GPU and multi-GPU match bit-for-bit.
          if (bag_data_indices_.size() < static_cast<size_t>(num_data_)) {
            bag_data_indices_.resize(static_cast<size_t>(num_data_));
          }
          host_effective_row_mult_.assign(static_cast<size_t>(num_data_), 0u);
          const float frac = static_cast<float>(config_->bagging_fraction);
          const uint32_t seed = static_cast<uint32_t>(config_->bagging_seed);
          const uint32_t iter_u32 = static_cast<uint32_t>(iter);
          #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
          for (data_size_t i = 0; i < num_data_; ++i) {
            const uint8_t bm = host_row_mult_[static_cast<size_t>(i)];
            if (bm > 0u) {
              const RowMultU32x4 r = RowMultPhilox10Host(
                  {static_cast<uint32_t>(i), iter_u32, 0u, 0u}, seed, 0x9E3779B9u);
              if (RowMultUniformHost(r.x) < frac) {
                host_effective_row_mult_[static_cast<size_t>(i)] = bm;
              }
            }
          }
          bag_data_cnt_ = CompactRowMultCPU(host_effective_row_mult_.data(), num_data_,
                                            bag_data_indices_.data(), &effective_first_active_);
          cuda_effective_row_mult_dirty_host_ = false;
          return;
        }
        #endif  // USE_CUDA
        if (bag_data_indices_.size() < static_cast<size_t>(num_data_)) {
          bag_data_indices_.resize(static_cast<size_t>(num_data_));
        }
        auto iter_bag_cnt = bagging_runner_.Run<true>(
            num_data_,
            [=](int, data_size_t cur_start, data_size_t cur_cnt, data_size_t* left,
                data_size_t*) {
              if (balanced_bagging_) {
                return BalancedBaggingHelper(cur_start, cur_cnt, left);
              }
              return BaggingHelper(cur_start, cur_cnt, left);
            },
            bag_data_indices_.data());
        host_effective_row_mult_.assign(static_cast<size_t>(num_data_), 0u);
        for (data_size_t k = 0; k < iter_bag_cnt; ++k) {
          const data_size_t idx = bag_data_indices_[static_cast<size_t>(k)];
          host_effective_row_mult_[static_cast<size_t>(idx)] = host_row_mult_[static_cast<size_t>(idx)];
        }
        bag_data_cnt_ = CompactRowMultCPU(host_effective_row_mult_.data(), num_data_,
                                          bag_data_indices_.data(), &effective_first_active_);
        #ifdef USE_CUDA
        if (config_->device_type == std::string("cuda") && tree_learner != nullptr) {
          if (cuda_effective_row_mult_.Size() < static_cast<size_t>(num_data_)) {
            cuda_effective_row_mult_.Resize(static_cast<size_t>(num_data_));
          }
          if (cuda_bag_data_indices_.Size() < static_cast<size_t>(num_data_)) {
            cuda_bag_data_indices_.Resize(static_cast<size_t>(num_data_));
          }
          CopyFromHostToCUDADevice<uint8_t>(cuda_effective_row_mult_.RawData(), host_effective_row_mult_.data(),
                                            static_cast<size_t>(num_data_), __FILE__, __LINE__);
          CopyFromHostToCUDADevice<data_size_t>(cuda_bag_data_indices_.RawData(), bag_data_indices_.data(),
                                                static_cast<size_t>(num_data_), __FILE__, __LINE__);
          cuda_effective_row_mult_dirty_host_ = false;
          tree_learner->SetBaggingData(nullptr, cuda_bag_data_indices_.RawData(), bag_data_cnt_);
          return;
        }
        #endif  // USE_CUDA
        if (tree_learner != nullptr) {
          tree_learner->SetBaggingData(nullptr, bag_data_indices_.data(), bag_data_cnt_);
        }
      }
      return;
    }
    if (need_release_bag_) {
      // a reset turned bagging off: the learner still holds the last bag (its row indices, or the
      // subset dataset), so hand it every row again before it trains
      need_release_bag_ = false;
      if (tree_learner != nullptr) {
        tree_learner->SetBaggingData(nullptr, nullptr, num_data_);
      }
      #ifdef USE_CUDA
      // the CUDA learner read the last bag from this buffer until now
      if (bag_data_cnt_ >= num_data_) {
        cuda_bag_data_indices_.Clear();
      }
      #endif  // USE_CUDA
    }
    // if need bagging
    const bool bagging_enabled = (config_->bagging_fraction < 1.0 || balanced_bagging_) && config_->bagging_freq > 0;
    if (bag_on_device_) {
      if (!need_re_bagging_ && !(bagging_enabled && iter % config_->bagging_freq == 0)) {
        EnsureHostBag();
        if (tree_learner != nullptr) {
          tree_learner->SetBaggingData(nullptr, bag_data_indices_.data(), bag_data_cnt_);
        }
      }
      bag_on_device_ = false;
    }
    if ((bagging_enabled && iter % config_->bagging_freq == 0) ||
      need_re_bagging_) {
      need_re_bagging_ = false;
      if (config_->bagging_by_query && train_data_ != nullptr) {
        const data_size_t live_num_queries = train_data_->metadata().num_queries();
        const data_size_t* live_qb = train_data_->metadata().query_boundaries();
        if (live_num_queries != num_queries_ || live_qb != query_boundaries_) {
          num_queries_ = live_num_queries;
          query_boundaries_ = live_qb;
          bagging_runner_.ReSize(num_queries_);
          sampled_query_boundaries_.assign(static_cast<size_t>(num_queries_) + 1, 0);
          bag_query_indices_.resize(static_cast<size_t>(num_queries_));
          if (num_queries_ > 0) {
            ResetBaggingRands(false, std::max(num_data_, num_queries_));
          }
        }
      }
      #ifdef USE_CUDA
      // Device-side sampling. The host path below walks every row through a
      // stateful RNG and then copies the whole num_data index array over PCIe,
      // so its cost tracks the DATASET, not the sample, and grows with host
      // thread count. Philox is counter-based, so the device draws the same
      // kind of sample without any host state.
      // When tree_learner == nullptr (multi-GPU NCCL host-partitioned path),
      // fall through to populate host bag_data_indices_.
      const bool use_cuda_philox_host = (config_->device_type == std::string("cuda"));
      if (use_cuda_philox_host && tree_learner != nullptr) {
        const CUDAMetadata* cuda_meta =
            (train_data_ != nullptr) ? train_data_->metadata().cuda_metadata() : nullptr;
        const bool can_query_cuda =
            config_->bagging_by_query &&
            objective_function_ != nullptr && objective_function_->IsCUDAObjective() &&
            cuda_meta != nullptr && cuda_meta->cuda_query_boundaries() != nullptr && num_queries_ > 0;
        const bool can_balanced_cuda =
            !config_->bagging_by_query && balanced_bagging_ &&
            cuda_meta != nullptr && cuda_meta->cuda_label() != nullptr;
        const bool can_plain_cuda = !config_->bagging_by_query && !balanced_bagging_;
        if (can_query_cuda || can_balanced_cuda || can_plain_cuda) {
          if (cuda_bag_data_indices_.Size() < static_cast<size_t>(num_data_)) {
            cuda_bag_data_indices_.Resize(static_cast<size_t>(num_data_));
          }
          if (cuda_bag_pinned_cnt_ == nullptr) {
            AllocatePinnedMappedHost(reinterpret_cast<void**>(&cuda_bag_pinned_cnt_),
                                     sizeof(data_size_t), __FILE__, __LINE__);
            cuda_bag_mapped_cnt_device_ = static_cast<data_size_t*>(MappedHostDevicePointer(cuda_bag_pinned_cnt_));
          }
          if (can_query_cuda) {
            num_sampled_queries_ = 0;
            bag_data_cnt_ = CUDABaggingByQuerySample(
                num_data_, num_queries_, cuda_meta->cuda_query_boundaries(),
                config_->bagging_fraction, iter, config_->bagging_seed,
                &cuda_bag_scratch_, &cuda_bag_block_buffer_,
                cuda_bag_data_indices_.RawData(), cuda_bag_pinned_cnt_,
                cuda_bag_mapped_cnt_device_);
          } else if (can_balanced_cuda) {
            bag_data_cnt_ = CUDABalancedBaggingSample(
                num_data_, cuda_meta->cuda_label(),
                config_->pos_bagging_fraction, config_->neg_bagging_fraction,
                iter, config_->bagging_seed, &cuda_bag_scratch_,
                &cuda_bag_block_buffer_, cuda_bag_data_indices_.RawData(),
                cuda_bag_pinned_cnt_, cuda_bag_mapped_cnt_device_);
          } else {
            bag_data_cnt_ = CUDABaggingSample(
                num_data_, config_->bagging_fraction, iter, config_->bagging_seed,
                &cuda_bag_scratch_, &cuda_bag_block_buffer_,
                cuda_bag_data_indices_.RawData(), cuda_bag_pinned_cnt_,
                cuda_bag_mapped_cnt_device_);
          }
          // is_use_subset_ is always false on CUDA, so nothing reads the host
          // bag_data_indices_ array; leaving it unfilled is what buys the win.
          tree_learner->SetBaggingData(nullptr, cuda_bag_data_indices_.RawData(), bag_data_cnt_);
          return;
        }
      }
      #endif  // USE_CUDA
      if (!config_->bagging_by_query) {
        auto left_cnt = bagging_runner_.Run<true>(
          num_data_,
          [=](int, data_size_t cur_start, data_size_t cur_cnt, data_size_t* left,
              data_size_t*) {
            data_size_t cur_left_count = 0;
            #ifdef USE_CUDA
            if (use_cuda_philox_host) {
              if (balanced_bagging_) {
                cur_left_count = PhiloxBaggingPartition<true>(iter, cur_start, cur_cnt, left);
              } else {
                cur_left_count = PhiloxBaggingPartition<false>(iter, cur_start, cur_cnt, left);
              }
              return cur_left_count;
            }
            #endif  // USE_CUDA
            if (balanced_bagging_) {
              cur_left_count =
                  BalancedBaggingHelper(cur_start, cur_cnt, left);
            } else {
              cur_left_count = BaggingHelper(cur_start, cur_cnt, left);
            }
            return cur_left_count;
          },
          bag_data_indices_.data());
        bag_data_cnt_ = left_cnt;
      } else {
        num_sampled_queries_ = bagging_runner_.Run<true>(
          num_queries_,
          [=](int, data_size_t cur_start, data_size_t cur_cnt, data_size_t* left,
              data_size_t*) {
            data_size_t cur_left_count = 0;
            #ifdef USE_CUDA
            if (use_cuda_philox_host) {
              cur_left_count = PhiloxBaggingPartition<false>(iter, cur_start, cur_cnt, left);
              return cur_left_count;
            }
            #endif  // USE_CUDA
            cur_left_count = BaggingHelper(cur_start, cur_cnt, left);
            return cur_left_count;
          }, bag_query_indices_.data());

        sampled_query_boundaries_[0] = 0;
        const int cur_num_threads = OMP_NUM_THREADS();
        if (static_cast<int>(sampled_query_boundaries_thread_buffer_.size()) < cur_num_threads) {
          sampled_query_boundaries_thread_buffer_.resize(static_cast<size_t>(cur_num_threads), 0);
        }
        OMP_INIT_EX();
        #pragma omp parallel for schedule(static) num_threads(cur_num_threads)
        for (data_size_t i = 0; i < num_queries_; ++i) {
          OMP_LOOP_EX_BEGIN();
          sampled_query_boundaries_[i + 1] = query_boundaries_[bag_query_indices_[i] + 1] - query_boundaries_[bag_query_indices_[i]];
          OMP_LOOP_EX_END();
        }
        OMP_THROW_EX();

        const int num_blocks = Threading::For<data_size_t>(0, num_queries_ + 1, 128, [this](int thread_index, data_size_t start_index, data_size_t end_index) {
          for (data_size_t i = start_index + 1; i < end_index; ++i) {
            sampled_query_boundaries_[i] += sampled_query_boundaries_[i - 1];
          }
          sampled_query_boundaries_thread_buffer_[thread_index] = sampled_query_boundaries_[end_index - 1];
        });

        for (int thread_index = 1; thread_index < num_blocks; ++thread_index) {
          sampled_query_boundaries_thread_buffer_[thread_index] += sampled_query_boundaries_thread_buffer_[thread_index - 1];
        }

        Threading::For<data_size_t>(0, num_queries_ + 1, 128, [this](int thread_index, data_size_t start_index, data_size_t end_index) {
          if (thread_index > 0) {
            for (data_size_t i = start_index; i < end_index; ++i) {
              sampled_query_boundaries_[i] += sampled_query_boundaries_thread_buffer_[thread_index - 1];
            }
          }
        });

        bag_data_cnt_ = sampled_query_boundaries_[num_sampled_queries_];

        // Expand both in-bag queries [0, num_sampled_queries_) and out-of-bag queries
        // [num_sampled_queries_, num_queries_) so bag_data_indices_[bag_data_cnt_..num_data_-1]
        // contains the exact out-of-bag rows for GBDT::UpdateScore rather than stale/zero entries.
        Threading::For<data_size_t>(0, num_queries_, 1, [this](int /*thread_index*/, data_size_t start_index, data_size_t end_index) {
          for (data_size_t sampled_query_id = start_index; sampled_query_id < end_index; ++sampled_query_id) {
            const data_size_t query_index = bag_query_indices_[sampled_query_id];
            const data_size_t data_index_start = query_boundaries_[query_index];
            const data_size_t data_index_end = query_boundaries_[query_index + 1];
            const data_size_t sampled_query_start = sampled_query_boundaries_[sampled_query_id];
            for (data_size_t i = data_index_start; i < data_index_end; ++i) {
              bag_data_indices_[sampled_query_start + i - data_index_start] = i;
            }
          }
        });
      }
      Log::Debug("Re-bagging, using %d data to train", bag_data_cnt_);
      KeepDrawLabels();
      // set bagging data to tree learner
      if (!is_use_subset_) {
        #ifdef USE_CUDA
        if (config_->device_type == std::string("cuda")) {
          if (tree_learner != nullptr) {
            if (cuda_bag_data_indices_.Size() < static_cast<size_t>(num_data_)) {
              cuda_bag_data_indices_.Resize(static_cast<size_t>(num_data_));
            }
            CopyFromHostToCUDADevice<data_size_t>(cuda_bag_data_indices_.RawData(), bag_data_indices_.data(), static_cast<size_t>(num_data_), __FILE__, __LINE__);
            tree_learner->SetBaggingData(nullptr, cuda_bag_data_indices_.RawData(), bag_data_cnt_);
          }
        } else {
        #endif  // USE_CUDA
          if (tree_learner != nullptr) {
            tree_learner->SetBaggingData(nullptr, bag_data_indices_.data(), bag_data_cnt_);
          }
        #ifdef USE_CUDA
        }
        #endif  // USE_CUDA
      } else {
        // get subset
        tmp_subset_->ReSize(bag_data_cnt_);
        tmp_subset_->CopySubrow(train_data_, bag_data_indices_.data(),
                                bag_data_cnt_, false);
        #ifdef USE_CUDA
        if (config_->device_type == std::string("cuda")) {
          if (tree_learner != nullptr) {
            if (cuda_bag_data_indices_.Size() < static_cast<size_t>(num_data_)) {
              cuda_bag_data_indices_.Resize(static_cast<size_t>(num_data_));
            }
            CopyFromHostToCUDADevice<data_size_t>(cuda_bag_data_indices_.RawData(), bag_data_indices_.data(), static_cast<size_t>(num_data_), __FILE__, __LINE__);
            tree_learner->SetBaggingData(tmp_subset_.get(), cuda_bag_data_indices_.RawData(),
                                         bag_data_cnt_);
          }
        } else {
        #endif  // USE_CUDA
          if (tree_learner != nullptr) {
            tree_learner->SetBaggingData(tmp_subset_.get(), bag_data_indices_.data(),
                                         bag_data_cnt_);
          }
        #ifdef USE_CUDA
        }
        #endif  // USE_CUDA
      }
    }
  }

  void SetDisableSubsetBagging(bool disable) override {
    disable_subset_bagging_ = disable;
    if (disable && is_use_subset_) {
      is_use_subset_ = false;
      tmp_subset_.reset();
      const bool bagging_enabled = (config_->bagging_fraction < 1.0 || balanced_bagging_) && config_->bagging_freq > 0;
      if (bagging_enabled || bag_data_cnt_ < num_data_) {
        need_re_bagging_ = true;
      }
    }
  }

  void ResetSampleConfig(const Config* config, bool is_change_dataset) override {
    if (is_change_dataset && row_mult_active_) {
      ClearRowMult();
      need_release_bag_ = false;
    }
    if (row_mult_active_ && config->bagging_by_query) {
      Log::Fatal("row_mult is not supported with bagging_by_query=true");
    }
    need_resize_gradients_ = false;
    num_queries_ = train_data_->metadata().num_queries();
    query_boundaries_ = train_data_->metadata().query_boundaries();
    // if need bagging, create buffer
    data_size_t num_pos_data = 0;
    if (objective_function_ != nullptr) {
      num_pos_data = objective_function_->NumPositiveData();
    }
    const bool prev_balanced_bagging = balanced_bagging_;
    bool balance_bagging_cond = (config->pos_bagging_fraction < 1.0 || config->neg_bagging_fraction < 1.0) && (num_pos_data > 0);
    balanced_bagging_ = balance_bagging_cond;
    if ((config->bagging_fraction < 1.0 || balance_bagging_cond) && config->bagging_freq > 0) {
      if (config->bagging_by_query && (num_queries_ <= 0 || query_boundaries_ == nullptr)) {
        Log::Fatal("bagging_by_query requires query/group information (num_queries > 0).");
      }
      const bool need_no_subset =
          row_mult_active_ || disable_subset_bagging_ ||
          config->use_quantized_grad ||
          (config->tree_mode == std::string("vector_leaf") && config->num_class > 1) ||
          config->era_split_mode != std::string("none") ||
          !config->cegb_penalty_feature_lazy.empty() ||
          !config->cegb_penalty_feature_coupled.empty();
      if (!is_change_dataset && !need_release_bag_ && !(is_use_subset_ && need_no_subset) &&
        prev_balanced_bagging == balanced_bagging_ && !bag_data_indices_.empty() &&
        config_ != nullptr && config_->bagging_fraction == config->bagging_fraction && config_->bagging_freq == config->bagging_freq
        && config_->pos_bagging_fraction == config->pos_bagging_fraction && config_->neg_bagging_fraction == config->neg_bagging_fraction
        && config_->bagging_seed == config->bagging_seed && config_->bagging_by_query == config->bagging_by_query) {
        config_ = config;
        return;
      }
      const bool was_use_subset = is_use_subset_;
      config_ = config;
      bag_on_device_ = false;  // the next Bagging draws another one
      need_release_bag_ = false;  // the re-bagging below hands the learner its new bag
      if (balance_bagging_cond) {
        bag_data_cnt_ = static_cast<data_size_t>(num_pos_data * config_->pos_bagging_fraction)
                        + static_cast<data_size_t>((num_data_ - num_pos_data) * config_->neg_bagging_fraction);
      } else {
        bag_data_cnt_ = static_cast<data_size_t>(config_->bagging_fraction * num_data_);
      }
      bag_data_indices_.resize(num_data_);
      #ifdef USE_CUDA
      if (config_->device_type == std::string("cuda")) {
        // Leave empty until Bagging() writes valid row indices; HandBagToTreeLearner() checks Size()
        // and would otherwise hand uninitialized GPU memory to SetBaggingData (e.g. after RefitTrees).
        cuda_bag_data_indices_.Clear();
      }
      #endif  // USE_CUDA
      if (!config_->bagging_by_query) {
        bagging_runner_.ReSize(num_data_);
      } else {
        num_threads_ = OMP_NUM_THREADS();
        bagging_runner_.ReSize(num_queries_);
        sampled_query_boundaries_.resize(num_queries_ + 1, 0);
        sampled_query_boundaries_thread_buffer_.resize(num_threads_, 0);
        bag_query_indices_.resize(num_queries_);
      }
      ResetBaggingRands(is_change_dataset, config_->bagging_by_query ? std::max(num_data_, num_queries_) : num_data_);

      double average_bag_rate =
          (static_cast<double>(bag_data_cnt_) / num_data_) / config_->bagging_freq;
      is_use_subset_ = false;
      if (need_no_subset) {
        // Keep zero-copy index-based bagging active across ResetConfig, rotating feature views,
        // era-aware splitting, and coupled/per-object feature penalties (preserves original row indices
        // and prevents subset ResetForNewData from wiping forest-wide coupled history).
        is_use_subset_ = false;
        if (was_use_subset) {
          tmp_subset_.reset();
          need_release_bag_ = true;
          need_re_bagging_ = true;
        }
        if (row_mult_active_) {
          need_re_bagging_ = true;
        }
      } else if (config_->device_type != std::string("cuda") &&
                 config_->device_type != std::string("metal")) {
        const int group_threshold_usesubset = 100;
        const double average_bag_rate_threshold = 0.5;
        if (average_bag_rate <= average_bag_rate_threshold
            && (train_data_->num_feature_groups() < group_threshold_usesubset)) {
          if (tmp_subset_ == nullptr || is_change_dataset) {
            // at least one row, as GOSS does: bagging_fraction * num_data can round down to 0 on
            // a small dataset, and the subset is resized to each bag's actual count anyway
            tmp_subset_.reset(new Dataset(std::max<data_size_t>(1, bag_data_cnt_)));
            tmp_subset_->CopyFeatureMapperFrom(train_data_);
          }
          is_use_subset_ = true;
          Log::Debug("Use subset for bagging");
        }
      }

      need_re_bagging_ = true;

      if (is_use_subset_ && bag_data_cnt_ < num_data_) {
        // resize gradient vectors to copy the customized gradients for using subset data
        need_resize_gradients_ = true;
      }
    } else {
      // keep pointing at the current config: GBDT::ResetConfig frees the previous one, and the next reset that
      // enables bagging compares against config_ above (heap-use-after-free)
      config_ = config;
      bag_on_device_ = false;
      if (row_mult_active_) {
        need_release_bag_ = false;
        need_re_bagging_ = true;
        is_use_subset_ = false;
        bag_query_indices_.clear();
        num_sampled_queries_ = 0;
        bagging_runner_.ReSize(0);
      } else {
        bag_data_cnt_ = num_data_;
        // bagging was on until now: the learner must be given all rows back (see Bagging). That holds for the CUDA
        // learner too, whose partition kept training on the last bag and read it from cuda_bag_data_indices_ after
        // this branch had freed it; the buffer is released in Bagging once the learner has let go of it.
        need_release_bag_ = need_release_bag_ || !bag_data_indices_.empty();
        need_re_bagging_ = false;
        bag_data_indices_.clear();
        bag_query_indices_.clear();
        num_sampled_queries_ = 0;
        bagging_runner_.ReSize(0);
        is_use_subset_ = false;
      }
    }
  }

  bool HasDrawnBag() const override { return !need_re_bagging_; }

  bool GetDeviceSampleSpec(int /*iter*/, DeviceSampleSpec* out) const override {
    if (row_mult_active_ || config_->bagging_by_query || is_use_subset_ || need_re_bagging_ || need_release_bag_) {
      return false;
    }
    *out = DeviceSampleSpec();
    if ((config_->bagging_fraction >= 1.0 && !balanced_bagging_) || config_->bagging_freq <= 0) {
      return bag_data_cnt_ == num_data_;
    }
    out->kind = DeviceSampleSpec::Kind::kBagging;
    out->by_label = balanced_bagging_;
    out->positive_fraction = balanced_bagging_ ? config_->pos_bagging_fraction : config_->bagging_fraction;
    out->negative_fraction = balanced_bagging_ ? config_->neg_bagging_fraction : config_->bagging_fraction;
    out->freq = config_->bagging_freq;
    return true;
  }

  void OnDeviceSample(int iter, data_size_t count) override {
    if (iter % config_->bagging_freq == 0) {
      SkipDraws(1);
      KeepDrawLabels();
    }
    bag_data_cnt_ = count;
    bag_on_device_ = true;
  }

  bool IsHessianChange() const override {
    return false;
  }

  data_size_t num_sampled_queries() const override {
    return num_sampled_queries_;
  }

  const data_size_t* sampled_query_indices() const override {
    return (bag_query_indices_.empty() || bag_data_indices_.empty()) ? nullptr : bag_query_indices_.data();
  }

  bool SnapshotBaggingState(BaggingStateSnapshot* out) const override {
    if (out == nullptr || bag_on_device_ || is_use_subset_ || row_mult_active_ ||
        (config_ != nullptr && config_->bagging_by_query)) {
      return false;
    }
    out->bagging_rands = bagging_rands_;
    out->bagging_rands_seed = bagging_rands_seed_;
    out->bag_data_indices = bag_data_indices_;
    out->bag_data_cnt = bag_data_cnt_;
    out->need_re_bagging = need_re_bagging_;
    out->need_release_bag = need_release_bag_;
    return true;
  }

  bool SnapshotBaggingMeta(std::vector<Random>* out_rands,
                           int* out_seed,
                           data_size_t* out_bag_cnt,
                           bool* out_need_re_bagging,
                           bool* out_need_release_bag) const override {
    if (bag_on_device_ || is_use_subset_ || row_mult_active_ ||
        (config_ != nullptr && config_->bagging_by_query)) {
      return false;
    }
    if (out_rands != nullptr) *out_rands = bagging_rands_;
    if (out_seed != nullptr) *out_seed = bagging_rands_seed_;
    if (out_bag_cnt != nullptr) *out_bag_cnt = bag_data_cnt_;
    if (out_need_re_bagging != nullptr) *out_need_re_bagging = need_re_bagging_;
    if (out_need_release_bag != nullptr) *out_need_release_bag = need_release_bag_;
    return true;
  }

  void RestoreBaggingState(const BaggingStateSnapshot& snap, TreeLearner* tree_learner) override {
    bag_on_device_ = false;
    bagging_rands_ = snap.bagging_rands;
    bagging_rands_seed_ = snap.bagging_rands_seed;
    bag_data_indices_ = snap.bag_data_indices;
    bag_data_cnt_ = snap.bag_data_cnt;
    need_re_bagging_ = snap.need_re_bagging;
    need_release_bag_ = snap.need_release_bag;
    SyncLearnerBag(tree_learner);
  }

 protected:
  const label_t* ReplacedDrawLabels() const override {
    return (!draw_labels_.empty() && draw_labels_version_ != train_data_->field_version()) ? draw_labels_.data() : nullptr;
  }

  void EnsureHostBag() override {
    if (!bag_on_device_) {
      return;
    }
    bag_on_device_ = false;
    SkipDraws(-1);
    bag_data_cnt_ = bagging_runner_.Run<true>(
        num_data_,
        [this](int, data_size_t start, data_size_t cnt, data_size_t* left, data_size_t*) {
          if (!balanced_bagging_) return BaggingHelper(start, cnt, left);
          const label_t* labels = ReplacedDrawLabels();
          return BaggingPartition<true>(start, cnt, left, (labels != nullptr) ? labels : train_data_->metadata().label());
        },
        bag_data_indices_.data());
  }

 private:
  /*!
   * \brief Keep the labels that a balanced bag for several iterations was drawn by: a device draws its rows again from
   *        the random streams, and the labels may be set anew before the next draw
   */
  void KeepDrawLabels() {
    if (!balanced_bagging_ || config_->bagging_freq <= 1 || config_->device_type != std::string("metal")) {
      draw_labels_.clear();
    } else if (draw_labels_.empty() || draw_labels_version_ != train_data_->field_version()) {
      const label_t* labels = train_data_->metadata().label();
      draw_labels_.assign(labels, labels + num_data_);
      draw_labels_version_ = train_data_->field_version();
    }
  }

  /*! \brief Advance the random streams as times bags of all rows would (-1: take the last one back) */
  void SkipDraws(int times) {
    const auto whole = Random::Jump(static_cast<uint32_t>(bagging_rand_block_ * times));
    const size_t used = static_cast<size_t>((num_data_ + bagging_rand_block_ - 1) / bagging_rand_block_);
    for (size_t b = 0; b + 1 < used; ++b) {
      bagging_rands_[b].Skip(whole);
    }
    const data_size_t last = num_data_ - static_cast<data_size_t>(used - 1) * bagging_rand_block_;
    bagging_rands_[used - 1].Skip(Random::Jump(static_cast<uint32_t>(last * times)));
  }

  #ifdef USE_CUDA
  // Exact host mirror of BagKeep (Philox4x32-10) in src/boosting/cuda/cuda_bagging.cu so CUDA
  // host fallbacks (e.g. rf_device_objective:off, custom CPU objectives, NCCL host-partitioned
  // bagging) draw the exact same seeded bags as the GPU kernels.
  static inline bool HostBagPhiloxKeep(data_size_t id, float fraction, int iter, uint32_t seed) {
    uint32_t cx = static_cast<uint32_t>(id);
    uint32_t cy = static_cast<uint32_t>(iter);
    uint32_t cz = 0u;
    uint32_t cw = 0u;
    uint32_t kx = seed;
    uint32_t ky = 0x9E3779B9u;
    for (int r = 0; r < 10; ++r) {
      const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * static_cast<uint64_t>(cx);
      const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * static_cast<uint64_t>(cz);
      const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
      const uint32_t lo0 = static_cast<uint32_t>(p0);
      const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
      const uint32_t lo1 = static_cast<uint32_t>(p1);
      cx = hi1 ^ cy ^ kx;
      cy = lo1;
      cz = hi0 ^ cw ^ ky;
      cw = lo0;
      kx += 0x9E3779B9u;
      ky += 0xBB67AE85u;
    }
    const float u = static_cast<float>(cx >> 8) * 5.9604644775390625e-08f;
    return u < fraction;
  }

  template <bool BALANCED>
  data_size_t PhiloxBaggingPartition(int iter, data_size_t start, data_size_t cnt, data_size_t* buffer) {
    if (cnt <= 0) {
      return 0;
    }
    const auto* labels = BALANCED ? train_data_->metadata().label() : nullptr;
    const float pos_f = static_cast<float>(config_->pos_bagging_fraction);
    const float neg_f = static_cast<float>(config_->neg_bagging_fraction);
    const float plain_f = static_cast<float>(config_->bagging_fraction);
    const uint32_t seed = static_cast<uint32_t>(config_->bagging_seed);
    data_size_t cur_left_cnt = 0;
    data_size_t cur_right_pos = cnt;
    for (data_size_t i = 0; i < cnt; ++i) {
      const auto cur_idx = start + i;
      const float fraction = BALANCED ? (labels[cur_idx] > 0 ? pos_f : neg_f) : plain_f;
      if (HostBagPhiloxKeep(cur_idx, fraction, iter, seed)) {
        buffer[cur_left_cnt++] = cur_idx;
      } else {
        buffer[--cur_right_pos] = cur_idx;
      }
    }
    return cur_left_cnt;
  }
  #endif  // USE_CUDA

  template <bool BALANCED>
  data_size_t BaggingPartition(data_size_t start, data_size_t cnt, data_size_t* buffer, const label_t* labels) {
    if (cnt <= 0) {
      return 0;
    }
    data_size_t cur_left_cnt = 0;
    data_size_t cur_right_pos = cnt;
    for (data_size_t i = 0; i < cnt; ++i) {
      const auto cur_idx = start + i;
      const double fraction = BALANCED ?
        (labels[cur_idx] > 0 ? config_->pos_bagging_fraction : config_->neg_bagging_fraction) :
        config_->bagging_fraction;
      if (bagging_rands_[cur_idx / bagging_rand_block_].NextFloat() < fraction) {
        buffer[cur_left_cnt++] = cur_idx;
      } else {
        buffer[--cur_right_pos] = cur_idx;
      }
    }
    return cur_left_cnt;
  }

  data_size_t BaggingHelper(data_size_t start, data_size_t cnt, data_size_t* buffer) {
    return BaggingPartition<false>(start, cnt, buffer, nullptr);
  }

  data_size_t BalancedBaggingHelper(data_size_t start, data_size_t cnt, data_size_t* buffer) {
    return BaggingPartition<true>(start, cnt, buffer, train_data_->metadata().label());
  }

  /*! \brief whether need restart bagging in continued training */
  bool need_re_bagging_;
  /*! \brief a reset turned bagging off and the tree learner still holds the last bag */
  bool need_release_bag_ = false;
  /*! \brief number of threads */
  int num_threads_;
  /*! \brief cumulative row boundaries of all queries in bag_query_indices_ (in-bag first, then out-of-bag) */
  std::vector<data_size_t> sampled_query_boundaries_;
  /*! \brief buffer for calculating sampled_query_boundaries_ */
  std::vector<data_size_t> sampled_query_boundaries_thread_buffer_;
  /*! \brief partitioned query indices (in-bag in [0, num_sampled_queries_), out-of-bag in [num_sampled_queries_, num_queries_)) */
  std::vector<data_size_t, Common::AlignmentAllocator<data_size_t, kAlignedSize>> bag_query_indices_;
  /*! \brief number of queries in the training dataset */
  data_size_t num_queries_;
  /*! \brief number of in-bag queries */
  data_size_t num_sampled_queries_;
  /*! \brief query boundaries of the whole training dataset */
  const data_size_t* query_boundaries_;

  /*! \brief See KeepDrawLabels */
  std::vector<label_t> draw_labels_;
  uint64_t draw_labels_version_ = 0;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_BAGGING_HPP_
