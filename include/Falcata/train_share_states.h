/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_TRAIN_SHARE_STATES_H_
#define FALCATA_INCLUDE_FALCATA_TRAIN_SHARE_STATES_H_

#include <Falcata/bin.h>
#include <Falcata/feature_group.h>
#include <Falcata/meta.h>
#include <Falcata/utils/threading.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

namespace Falcata {

class MultiValBinWrapper {
 public:
  MultiValBinWrapper(MultiValBin* bin, data_size_t num_data,
    const std::vector<int>& feature_groups_contained, const int num_grad_quant_bins);

  bool IsSparse() const {
    if (multi_val_bin_ != nullptr) {
      return multi_val_bin_->IsSparse();
    }
    return false;
  }

  void InitTrain(const std::vector<int>& group_feature_start,
    const std::vector<std::unique_ptr<FeatureGroup>>& feature_groups,
    const std::vector<int8_t>& is_feature_used,
    const data_size_t* bagging_use_indices,
    data_size_t bagging_indices_cnt);

  template <bool USE_QUANT_GRAD, int HIST_BITS, int INNER_HIST_BITS>
  void HistMove(const std::vector<hist_t, Common::AlignmentAllocator<hist_t, kAlignedSize>>& hist_buf);

  template <bool USE_QUANT_GRAD, int HIST_BITS, int INNER_HIST_BITS>
  void HistMerge(std::vector<hist_t, Common::AlignmentAllocator<hist_t, kAlignedSize>>* hist_buf);

  template <bool USE_QUANT_GRAD, int HIST_BITS, int INNER_HIST_BITS>
  void HistMergeRange(std::vector<hist_t, Common::AlignmentAllocator<hist_t, kAlignedSize>>* hist_buf,
                      int start, int end);

  template <bool USE_QUANT_GRAD, int HIST_BITS, int INNER_HIST_BITS>
  void HistMoveSerial(const std::vector<hist_t, Common::AlignmentAllocator<hist_t, kAlignedSize>>& hist_buf);

  template <bool USE_QUANT_GRAD, int HIST_BITS>
  inline void HistMoveSubcolItem(
      const std::vector<hist_t, Common::AlignmentAllocator<hist_t, kAlignedSize>>& hist_buf,
      int i) {
    if (USE_QUANT_GRAD) {
      if (HIST_BITS == 32) {
        const int64_t* src = reinterpret_cast<const int64_t*>(hist_buf.data()) +
            hist_buf.size() / 2 - static_cast<size_t>(num_bin_aligned_);
        std::copy_n(src + hist_move_src_[i] / 2, hist_move_size_[i] / 2,
                    reinterpret_cast<int64_t*>(origin_hist_data_) + hist_move_dest_[i] / 2);
      } else if (HIST_BITS == 16) {
        const int32_t* src = reinterpret_cast<const int32_t*>(hist_buf.data()) +
            hist_buf.size() / 2 - static_cast<size_t>(num_bin_aligned_);
        std::copy_n(src + hist_move_src_[i] / 2, hist_move_size_[i] / 2,
                    reinterpret_cast<int32_t*>(origin_hist_data_) + hist_move_dest_[i] / 2);
      }
    } else {
      const hist_t* src = hist_buf.data() + hist_buf.size() -
          2 * static_cast<size_t>(num_bin_aligned_);
      std::copy_n(src + hist_move_src_[i], hist_move_size_[i],
                  origin_hist_data_ + hist_move_dest_[i]);
    }
  }

  void ResizeHistBuf(std::vector<hist_t, Common::AlignmentAllocator<hist_t, kAlignedSize>>* hist_buf,
    MultiValBin* sub_multi_val_bin,
    hist_t* origin_hist_data);

  template <bool USE_INDICES, bool ORDERED, bool USE_QUANT_GRAD, int HIST_BITS>
  void ConstructHistograms(const data_size_t* data_indices,
      data_size_t num_data,
      const score_t* gradients,
      const score_t* hessians,
      std::vector<hist_t, Common::AlignmentAllocator<hist_t, kAlignedSize>>* hist_buf,
      hist_t* origin_hist_data) {
    const auto cur_multi_val_bin = (is_use_subcol_ || is_use_subrow_)
          ? multi_val_bin_subset_.get()
          : multi_val_bin_.get();
    if (cur_multi_val_bin != nullptr) {
      global_timer.Start("Dataset::sparse_bin_histogram");
      const int eff_threads = OMP_CLAMP_THREADS(num_threads_);
      n_data_block_ = 1;
      data_block_size_ = num_data;
      Threading::BlockInfo<data_size_t>(eff_threads, num_data, min_block_size_,
                                        &n_data_block_, &data_block_size_);
      if (n_data_block_ > 1 && data_block_size_ > 0) {
        const int64_t needed_blocks =
            (static_cast<int64_t>(num_data) + data_block_size_ - 1) / data_block_size_;
        if (needed_blocks < n_data_block_) {
          n_data_block_ = static_cast<int>(needed_blocks);
        }
      }
      ResizeHistBuf(hist_buf, cur_multi_val_bin, origin_hist_data);
      const int inner_hist_bits = (data_block_size_ * num_grad_quant_bins_ < 256 && HIST_BITS == 16) ? 8 : HIST_BITS;

      // Fast path: single data block needs zero OpenMP regions and skips
      // HistMerge whenever INNER_HIST_BITS != 8.
      if (n_data_block_ <= 1) {
        if (n_data_block_ == 1) {
          if (inner_hist_bits == 8) {
            ConstructHistogramsForBlock<USE_INDICES, ORDERED, USE_QUANT_GRAD, 8>(
              cur_multi_val_bin, 0, num_data, data_indices, gradients, hessians,
              0, hist_buf);
          } else {
            ConstructHistogramsForBlock<USE_INDICES, ORDERED, USE_QUANT_GRAD, HIST_BITS>(
              cur_multi_val_bin, 0, num_data, data_indices, gradients, hessians,
              0, hist_buf);
          }
        }
        global_timer.Stop("Dataset::sparse_bin_histogram");
        if (USE_QUANT_GRAD && HIST_BITS == 16 && inner_hist_bits == 8) {
          global_timer.Start("Dataset::sparse_bin_histogram_merge");
          HistMergeRange<USE_QUANT_GRAD, HIST_BITS, 8>(hist_buf, 0, num_bin_);
          global_timer.Stop("Dataset::sparse_bin_histogram_merge");
          global_timer.Start("Dataset::sparse_bin_histogram_move");
          HistMoveSerial<USE_QUANT_GRAD, HIST_BITS, 8>(*hist_buf);
          global_timer.Stop("Dataset::sparse_bin_histogram_move");
        } else if (is_use_subcol_) {
          global_timer.Start("Dataset::sparse_bin_histogram_move");
          HistMoveSerial<USE_QUANT_GRAD, HIST_BITS, HIST_BITS>(*hist_buf);
          global_timer.Stop("Dataset::sparse_bin_histogram_move");
        }
        return;
      }

      // Multi-block path: fuse histogram build, L1-tiled SIMD merge, and
      // optional move into a single OpenMP parallel region. Always launch the
      // full num_threads_ team so libgomp never tears down and re-creates pool
      // threads between regions (#752); idle threads skip empty work blocks.
      const int64_t merge_passes =
          (USE_QUANT_GRAD && HIST_BITS == 16 && inner_hist_bits == 8)
              ? static_cast<int64_t>(n_data_block_)
              : static_cast<int64_t>(n_data_block_ - 1);
      const int64_t merge_work_threads =
          (static_cast<int64_t>(num_bin_) * merge_passes + 16383) / 16384;
      const int max_merge_threads = static_cast<int>(
          std::min<int64_t>(eff_threads, std::max<int64_t>(n_data_block_, merge_work_threads)));
      int n_bin_block = 1;
      int bin_block_size = num_bin_;
      Threading::BlockInfo<data_size_t>(max_merge_threads, num_bin_, 256, &n_bin_block,
                                        &bin_block_size);
      if (n_bin_block > 1 && bin_block_size > 0) {
        const int64_t needed_bin_blocks =
            (static_cast<int64_t>(num_bin_) + bin_block_size - 1) / bin_block_size;
        if (needed_bin_blocks < n_bin_block) {
          n_bin_block = static_cast<int>(needed_bin_blocks);
        }
      }
      const bool need_move =
          is_use_subcol_ || (USE_QUANT_GRAD && HIST_BITS == 16 && inner_hist_bits == 8);
      const int move_cnt = static_cast<int>(hist_move_src_.size());

      OMP_INIT_EX();
      #pragma omp parallel num_threads(eff_threads)
      {
        #pragma omp for schedule(static, 1)
        for (int block_id = 0; block_id < n_data_block_; ++block_id) {
          OMP_LOOP_EX_BEGIN();
          data_size_t start = block_id * data_block_size_;
          data_size_t end = std::min<data_size_t>(start + data_block_size_, num_data);
          if (inner_hist_bits == 8) {
            ConstructHistogramsForBlock<USE_INDICES, ORDERED, USE_QUANT_GRAD, 8>(
              cur_multi_val_bin, start, end, data_indices, gradients, hessians,
              block_id, hist_buf);
          } else {
            ConstructHistogramsForBlock<USE_INDICES, ORDERED, USE_QUANT_GRAD, HIST_BITS>(
              cur_multi_val_bin, start, end, data_indices, gradients, hessians,
              block_id, hist_buf);
          }
          OMP_LOOP_EX_END();
        }

        if (!need_move) {
          #pragma omp for schedule(static, 1) nowait
          for (int t = 0; t < n_bin_block; ++t) {
            const int start = t * bin_block_size;
            const int end = std::min(start + bin_block_size, num_bin_);
            if (start < end) {
              if (inner_hist_bits == 8) {
                HistMergeRange<USE_QUANT_GRAD, HIST_BITS, 8>(hist_buf, start, end);
              } else {
                HistMergeRange<USE_QUANT_GRAD, HIST_BITS, HIST_BITS>(hist_buf, start, end);
              }
            }
          }
        } else {
          #pragma omp for schedule(static, 1)
          for (int t = 0; t < n_bin_block; ++t) {
            const int start = t * bin_block_size;
            const int end = std::min(start + bin_block_size, num_bin_);
            if (start < end) {
              if (inner_hist_bits == 8) {
                HistMergeRange<USE_QUANT_GRAD, HIST_BITS, 8>(hist_buf, start, end);
              } else {
                HistMergeRange<USE_QUANT_GRAD, HIST_BITS, HIST_BITS>(hist_buf, start, end);
              }
            }
          }

          if (USE_QUANT_GRAD && HIST_BITS == 16 && !is_use_subcol_) {
            const int32_t* src =
                reinterpret_cast<const int32_t*>(hist_buf->data()) + hist_buf->size() / 2;
            int32_t* orig_ptr = reinterpret_cast<int32_t*>(origin_hist_data_);
            #pragma omp for schedule(static) nowait
            for (int i = 0; i < num_bin_; ++i) {
              orig_ptr[i] = src[i];
            }
          } else {
            #pragma omp for schedule(static) nowait
            for (int i = 0; i < move_cnt; ++i) {
              HistMoveSubcolItem<USE_QUANT_GRAD, HIST_BITS>(*hist_buf, i);
            }
          }
        }
      }
      OMP_THROW_EX();
      global_timer.Stop("Dataset::sparse_bin_histogram");
    }
  }

  template <bool USE_INDICES, bool ORDERED, bool USE_QUANT_GRAD, int HIST_BITS>
  void ConstructHistogramsForBlock(const MultiValBin* sub_multi_val_bin,
    data_size_t start, data_size_t end, const data_size_t* data_indices,
    const score_t* gradients, const score_t* hessians, int block_id,
    std::vector<hist_t, Common::AlignmentAllocator<hist_t, kAlignedSize>>* hist_buf) {
    if (USE_QUANT_GRAD) {
      if (HIST_BITS == 8) {
        int8_t* hist_buf_ptr = reinterpret_cast<int8_t*>(hist_buf->data());
        int8_t* data_ptr = hist_buf_ptr +
          static_cast<size_t>(num_bin_aligned_) * block_id * 2;
        std::memset(reinterpret_cast<void*>(data_ptr), 0, num_bin_ * kInt8HistBufferEntrySize);
        if (USE_INDICES) {
          if (ORDERED) {
            sub_multi_val_bin->ConstructHistogramOrderedInt8(data_indices, start, end,
                                                              gradients, hessians,
                                                              reinterpret_cast<hist_t*>(data_ptr));
          } else {
            sub_multi_val_bin->ConstructHistogramInt8(data_indices, start, end, gradients,
                                                       hessians,
                                                       reinterpret_cast<hist_t*>(data_ptr));
          }
        } else {
          sub_multi_val_bin->ConstructHistogramInt8(start, end, gradients, hessians,
                                                     reinterpret_cast<hist_t*>(data_ptr));
        }
      } else if (HIST_BITS == 16) {
        int16_t* data_ptr = reinterpret_cast<int16_t*>(origin_hist_data_);
        int16_t* hist_buf_ptr = reinterpret_cast<int16_t*>(hist_buf->data());
        if (block_id == 0) {
          if (is_use_subcol_) {
            data_ptr = hist_buf_ptr + hist_buf->size() - 2 * static_cast<size_t>(num_bin_aligned_);
          }
        } else {
          data_ptr = hist_buf_ptr +
            static_cast<size_t>(num_bin_aligned_) * (block_id - 1) * 2;
        }
        std::memset(reinterpret_cast<void*>(data_ptr), 0, num_bin_ * kInt16HistBufferEntrySize);
        if (USE_INDICES) {
          if (ORDERED) {
            sub_multi_val_bin->ConstructHistogramOrderedInt16(data_indices, start, end,
                                                              gradients, hessians,
                                                              reinterpret_cast<hist_t*>(data_ptr));
          } else {
            sub_multi_val_bin->ConstructHistogramInt16(data_indices, start, end, gradients,
                                                       hessians,
                                                       reinterpret_cast<hist_t*>(data_ptr));
          }
        } else {
          sub_multi_val_bin->ConstructHistogramInt16(start, end, gradients, hessians,
                                                     reinterpret_cast<hist_t*>(data_ptr));
        }
      } else {
        int32_t* data_ptr = reinterpret_cast<int32_t*>(origin_hist_data_);
        int32_t* hist_buf_ptr = reinterpret_cast<int32_t*>(hist_buf->data());
        if (block_id == 0) {
          if (is_use_subcol_) {
            data_ptr = hist_buf_ptr + hist_buf->size() - 2 * static_cast<size_t>(num_bin_aligned_);
          }
        } else {
          data_ptr = hist_buf_ptr +
            static_cast<size_t>(num_bin_aligned_) * (block_id - 1) * 2;
        }
        std::memset(reinterpret_cast<void*>(data_ptr), 0, num_bin_ * kInt32HistBufferEntrySize);
        if (USE_INDICES) {
          if (ORDERED) {
            sub_multi_val_bin->ConstructHistogramOrderedInt32(data_indices, start, end,
                                                              gradients, hessians,
                                                              reinterpret_cast<hist_t*>(data_ptr));
          } else {
            sub_multi_val_bin->ConstructHistogramInt32(data_indices, start, end, gradients,
                                                       hessians,
                                                       reinterpret_cast<hist_t*>(data_ptr));
          }
        } else {
          sub_multi_val_bin->ConstructHistogramInt32(start, end, gradients, hessians,
                                                     reinterpret_cast<hist_t*>(data_ptr));
        }
      }
    } else {
      hist_t* data_ptr = origin_hist_data_;
      if (block_id == 0) {
        if (is_use_subcol_) {
          data_ptr = hist_buf->data() + hist_buf->size() - 2 * static_cast<size_t>(num_bin_aligned_);
        }
      } else {
        data_ptr = hist_buf->data() +
          static_cast<size_t>(num_bin_aligned_) * (block_id - 1) * 2;
      }
      std::memset(reinterpret_cast<void*>(data_ptr), 0, num_bin_ * kHistBufferEntrySize);
      if (USE_INDICES) {
        if (ORDERED) {
          sub_multi_val_bin->ConstructHistogramOrdered(data_indices, start, end,
                                                  gradients, hessians, data_ptr);
        } else {
          sub_multi_val_bin->ConstructHistogram(data_indices, start, end, gradients,
                                            hessians, data_ptr);
        }
      } else {
        sub_multi_val_bin->ConstructHistogram(start, end, gradients, hessians,
                                          data_ptr);
      }
    }
  }

  void CopyMultiValBinSubset(const std::vector<int>& group_feature_start,
    const std::vector<std::unique_ptr<FeatureGroup>>& feature_groups,
    const std::vector<int8_t>& is_feature_used,
    const data_size_t* bagging_use_indices,
    data_size_t bagging_indices_cnt);

  void SetUseSubrow(bool is_use_subrow) {
    is_use_subrow_ = is_use_subrow;
  }

  void SetSubrowCopied(bool is_subrow_copied) {
    is_subrow_copied_ = is_subrow_copied;
  }


  #ifdef USE_CUDA
  const void* GetRowWiseData(
    uint8_t* bit_type,
    size_t* total_size,
    bool* is_sparse,
    const void** out_data_ptr,
    uint8_t* data_ptr_bit_type) const {
    if (multi_val_bin_ == nullptr) {
      *bit_type = 0;
      *total_size = 0;
      *is_sparse = false;
      return nullptr;
    } else {
      return multi_val_bin_->GetRowWiseData(bit_type, total_size, is_sparse, out_data_ptr, data_ptr_bit_type);
    }
  }
  #endif  // USE_CUDA

 private:
  bool is_use_subcol_ = false;
  bool is_use_subrow_ = false;
  bool is_subrow_copied_ = false;
  std::unique_ptr<MultiValBin> multi_val_bin_;
  std::unique_ptr<MultiValBin> multi_val_bin_subset_;
  std::vector<uint32_t> hist_move_src_;
  std::vector<uint32_t> hist_move_dest_;
  std::vector<uint32_t> hist_move_size_;
  const std::vector<int> feature_groups_contained_;

  int num_threads_;
  int num_bin_;
  int num_bin_aligned_;
  int n_data_block_;
  int data_block_size_;
  int min_block_size_;
  int num_data_;
  int num_grad_quant_bins_;

  hist_t* origin_hist_data_;

  const size_t kHistBufferEntrySize = 2 * sizeof(hist_t);
  const size_t kInt32HistBufferEntrySize = 2 * sizeof(int32_t);
  const size_t kInt16HistBufferEntrySize = 2 * sizeof(int16_t);
  const size_t kInt8HistBufferEntrySize = 2 * sizeof(int8_t);
};

struct TrainingShareStates {
  int num_threads = 0;
  bool is_col_wise = true;
  bool is_constant_hessian = true;
  const data_size_t* bagging_use_indices;
  data_size_t bagging_indices_cnt;

  TrainingShareStates() {
    multi_val_bin_wrapper_.reset(nullptr);
  }

  int num_hist_total_bin() const { return num_hist_total_bin_; }

  const std::vector<uint32_t>& feature_hist_offsets() const { return feature_hist_offsets_; }

  #ifdef USE_CUDA
  const std::vector<uint32_t>& column_hist_offsets() const { return column_hist_offsets_; }
  #endif  // USE_CUDA

  bool IsSparseRowwise() const {
    return (multi_val_bin_wrapper_ != nullptr && multi_val_bin_wrapper_->IsSparse());
  }

  void SetMultiValBin(MultiValBin* bin, data_size_t num_data,
    const std::vector<std::unique_ptr<FeatureGroup>>& feature_groups,
    bool dense_only, bool sparse_only, const int num_grad_quant_bins);

  void CalcBinOffsets(const std::vector<std::unique_ptr<FeatureGroup>>& feature_groups,
    std::vector<uint32_t>* offsets, bool is_col_wise,
    double row_wise_sparse_threshold = MultiValBin::multi_val_bin_sparse_threshold);

  void InitTrain(const std::vector<int>& group_feature_start,
        const std::vector<std::unique_ptr<FeatureGroup>>& feature_groups,
        const std::vector<int8_t>& is_feature_used) {
    if (multi_val_bin_wrapper_ != nullptr) {
      multi_val_bin_wrapper_->InitTrain(group_feature_start,
        feature_groups,
        is_feature_used,
        bagging_use_indices,
        bagging_indices_cnt);
    }
  }

  template <bool USE_INDICES, bool ORDERED, bool USE_QUANT_GRAD, int HIST_BITS>
  void ConstructHistograms(const data_size_t* data_indices,
                          data_size_t num_data,
                          const score_t* gradients,
                          const score_t* hessians,
                          hist_t* hist_data) {
    if (multi_val_bin_wrapper_ != nullptr) {
      multi_val_bin_wrapper_->ConstructHistograms<USE_INDICES, ORDERED, USE_QUANT_GRAD, HIST_BITS>(
        data_indices, num_data, gradients, hessians, &hist_buf_, hist_data);
    }
  }

  void SetUseSubrow(bool is_use_subrow) {
    if (multi_val_bin_wrapper_ != nullptr) {
      multi_val_bin_wrapper_->SetUseSubrow(is_use_subrow);
    }
  }

  void SetSubrowCopied(bool is_subrow_copied) {
    if (multi_val_bin_wrapper_ != nullptr) {
      multi_val_bin_wrapper_->SetSubrowCopied(is_subrow_copied);
    }
  }


  #ifdef USE_CUDA
  const void* GetRowWiseData(uint8_t* bit_type,
    size_t* total_size,
    bool* is_sparse,
    const void** out_data_ptr,
    uint8_t* data_ptr_bit_type) {
    if (multi_val_bin_wrapper_ != nullptr) {
      return multi_val_bin_wrapper_->GetRowWiseData(bit_type, total_size, is_sparse, out_data_ptr, data_ptr_bit_type);
    } else {
      *bit_type = 0;
      *total_size = 0;
      *is_sparse = false;
      return nullptr;
    }
  }
  #endif  // USE_CUDA

  std::vector<int>& used_dense_group_scratch() { return used_dense_group_scratch_; }

 private:
  std::vector<uint32_t> feature_hist_offsets_;
  #ifdef USE_CUDA
  std::vector<uint32_t> column_hist_offsets_;
  #endif  // USE_CUDA
  int num_hist_total_bin_ = 0;
  std::unique_ptr<MultiValBinWrapper> multi_val_bin_wrapper_;
  std::vector<hist_t, Common::AlignmentAllocator<hist_t, kAlignedSize>> hist_buf_;
  std::vector<int> used_dense_group_scratch_;
  int num_total_bin_ = 0;
};

}  // namespace Falcata

#endif   // FALCATA_INCLUDE_FALCATA_TRAIN_SHARE_STATES_H_
