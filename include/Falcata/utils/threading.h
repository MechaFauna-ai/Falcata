/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_UTILS_THREADING_H_
#define FALCATA_INCLUDE_FALCATA_UTILS_THREADING_H_

#include <Falcata/meta.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <atomic>
#include <functional>
#include <vector>

namespace Falcata {

class Threading {
 public:
  template <typename INDEX_T>
  static inline void BlockInfo(INDEX_T cnt, INDEX_T min_cnt_per_block,
                               int* out_nblock, INDEX_T* block_size) {
    int num_threads = OMP_NUM_THREADS();
    BlockInfo<INDEX_T>(num_threads, cnt, min_cnt_per_block, out_nblock,
                       block_size);
  }

  template <typename INDEX_T>
  static inline void BlockInfo(int num_threads, INDEX_T cnt,
                               INDEX_T min_cnt_per_block, int* out_nblock,
                               INDEX_T* block_size) {
    *out_nblock = std::min<int>(
        num_threads,
        static_cast<int>((cnt + min_cnt_per_block - 1) / min_cnt_per_block));
    if (*out_nblock > 1) {
      *block_size = SIZE_ALIGNED((cnt + (*out_nblock) - 1) / (*out_nblock));
    } else {
      *block_size = cnt;
    }
  }

  template <typename INDEX_T>
  static inline void BlockInfoForceSize(int num_threads, INDEX_T cnt,
                                        INDEX_T min_cnt_per_block,
                                        int* out_nblock, INDEX_T* block_size) {
    *out_nblock = std::min<int>(
        num_threads,
        static_cast<int>((cnt + min_cnt_per_block - 1) / min_cnt_per_block));
    if (*out_nblock > 1) {
      *block_size = (cnt + (*out_nblock) - 1) / (*out_nblock);
      // force the block size to the times of min_cnt_per_block
      *block_size = (*block_size + min_cnt_per_block - 1) / min_cnt_per_block *
                    min_cnt_per_block;
    } else {
      *block_size = cnt;
    }
  }

  template <typename INDEX_T>
  static inline void BlockInfoForceSize(INDEX_T cnt, INDEX_T min_cnt_per_block,
                                        int* out_nblock, INDEX_T* block_size) {
    int num_threads = OMP_NUM_THREADS();
    BlockInfoForceSize<INDEX_T>(num_threads, cnt, min_cnt_per_block, out_nblock,
                                block_size);
  }

  template <typename INDEX_T, typename F>
  static inline int For(
      INDEX_T start, INDEX_T end, INDEX_T min_block_size,
      F&& inner_fun) {
    if (end <= start) {
      return 0;
    }
    int n_block = 1;
    INDEX_T num_inner = end - start;
    BlockInfo<INDEX_T>(num_inner, min_block_size, &n_block, &num_inner);
    if (n_block <= 1) {
      if (n_block == 1) {
        inner_fun(0, start, end);
      }
      return n_block;
    }
    OMP_INIT_EX();
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 1)
    for (int i = 0; i < n_block; ++i) {
      OMP_LOOP_EX_BEGIN();
      INDEX_T inner_start = start + num_inner * i;
      INDEX_T inner_end = std::min(end, inner_start + num_inner);
      if (inner_start < inner_end) {
        inner_fun(i, inner_start, inner_end);
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    return n_block;
  }
};

template <typename INDEX_T, bool TWO_BUFFER>
class ParallelPartitionRunner {
 public:
  ParallelPartitionRunner(INDEX_T num_data, INDEX_T min_block_size)
      : min_block_size_(min_block_size) {
    num_threads_ = OMP_NUM_THREADS();
    left_.resize(num_data);
    if (TWO_BUFFER) {
      right_.resize(num_data);
    }
    offsets_.resize(num_threads_);
    left_cnts_.resize(num_threads_);
    right_cnts_.resize(num_threads_);
  }

  ~ParallelPartitionRunner() {}

  void ReSize(INDEX_T num_data) {
    left_.resize(num_data);
    if (TWO_BUFFER) {
      right_.resize(num_data);
    }
  }

  // Note: when TWO_BUFFER is true and nblock == 1, `left_ptr` is passed as
  // `out` in-place so left indices need not be copied back. Callers of
  // TWO_BUFFER=true (DataPartition::Split) must read inputs sequentially with
  // left_count <= i (so writing left_ptr[left_count] never overwrites unread
  // elements when left_ptr aliases input) and must not throw partway through
  // (as `out` is mutated in-place).
  template <bool FORCE_SIZE, typename F>
  INDEX_T Run(INDEX_T cnt, F&& func, INDEX_T* out) {
    if (cnt <= 0) {
      // BlockInfo yields zero blocks for an empty range, and the prefix sums
      // below would then read index -1: nothing goes left
      return 0;
    }
    int nblock = 1;
    INDEX_T inner_size = cnt;
    if constexpr (FORCE_SIZE) {
      Threading::BlockInfoForceSize<INDEX_T>(num_threads_, cnt, min_block_size_,
                                             &nblock, &inner_size);
    } else {
      Threading::BlockInfo<INDEX_T>(num_threads_, cnt, min_block_size_, &nblock,
                                    &inner_size);
    }

    if (nblock == 1) {
      if constexpr (TWO_BUFFER) {
        const INDEX_T left_cnt = func(0, 0, cnt, out, right_.data());
        const INDEX_T right_cnt = cnt - left_cnt;
        if (right_cnt > 0) {
          std::copy_n(right_.data(), right_cnt, out + left_cnt);
        }
        return left_cnt;
      } else {
        auto left_ptr = left_.data();
        const INDEX_T left_cnt = func(0, 0, cnt, left_ptr, nullptr);
        std::reverse(left_ptr + left_cnt, left_ptr + cnt);
        std::copy_n(left_ptr, cnt, out);
        return left_cnt;
      }
    }

    INDEX_T left_cnt = 0;
    std::atomic<bool> failed(false);
    OMP_INIT_EX();
#pragma omp parallel num_threads(num_threads_)
    {
#pragma omp for schedule(static, 1)
      for (int i = 0; i < nblock; ++i) {
        bool ok = false;
        OMP_LOOP_EX_BEGIN();
        const size_t cur_start_sz =
            static_cast<size_t>(i) * static_cast<size_t>(inner_size);
        if (cur_start_sz >= static_cast<size_t>(cnt)) {
          offsets_[i] = 0;
          left_cnts_[i] = 0;
          right_cnts_[i] = 0;
        } else {
          const INDEX_T cur_start = static_cast<INDEX_T>(cur_start_sz);
          const INDEX_T cur_cnt = std::min(inner_size, cnt - cur_start);
          offsets_[i] = cur_start;
          auto left_ptr = left_.data() + cur_start;
          INDEX_T* right_ptr = nullptr;
          if constexpr (TWO_BUFFER) {
            right_ptr = right_.data() + cur_start;
          }
          // split data inner, reduce the times of function called
          const INDEX_T cur_left_count =
              func(i, cur_start, cur_cnt, left_ptr, right_ptr);
          if constexpr (!TWO_BUFFER) {
            // reverse for one buffer
            std::reverse(left_ptr + cur_left_count, left_ptr + cur_cnt);
          }
          left_cnts_[i] = cur_left_count;
          right_cnts_[i] = cur_cnt - cur_left_count;
        }
        ok = true;
        OMP_LOOP_EX_END();
        if (!ok) {
          failed.store(true, std::memory_order_relaxed);
        }
      }
      // Implicit barrier at the end of the omp-for above publishes all per-block
      // counts, scratch buffers, and `failed`. Compute prefix sums per block
      // locally to avoid a second OpenMP barrier.
      if (!failed.load(std::memory_order_relaxed)) {
        INDEX_T total_left = 0;
        for (int k = 0; k < nblock; ++k) {
          total_left += left_cnts_[k];
        }
        auto right_start = out + total_left;
#pragma omp for schedule(static, 1) nowait
        for (int i = 0; i < nblock; ++i) {
          if (i == 0) {
            left_cnt = total_left;
          }
          INDEX_T left_pos = 0;
          INDEX_T right_pos = 0;
          for (int k = 0; k < i; ++k) {
            left_pos += left_cnts_[k];
            right_pos += right_cnts_[k];
          }
          if (left_cnts_[i] > 0) {
            std::copy_n(left_.data() + offsets_[i], left_cnts_[i],
                        out + left_pos);
          }
          if (right_cnts_[i] > 0) {
            if constexpr (TWO_BUFFER) {
              std::copy_n(right_.data() + offsets_[i], right_cnts_[i],
                          right_start + right_pos);
            } else {
              std::copy_n(left_.data() + offsets_[i] + left_cnts_[i],
                          right_cnts_[i], right_start + right_pos);
            }
          }
        }
      }
    }
    OMP_THROW_EX();
    return left_cnt;
  }

 private:
  int num_threads_;
  INDEX_T min_block_size_;
  std::vector<INDEX_T> left_;
  std::vector<INDEX_T> right_;
  std::vector<INDEX_T> offsets_;
  std::vector<INDEX_T> left_cnts_;
  std::vector<INDEX_T> right_cnts_;
};

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_UTILS_THREADING_H_
