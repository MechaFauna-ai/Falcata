/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#ifndef FALCATA_SRC_TREELEARNER_CUDA_CUDA_GRADIENT_DISCRETIZER_HPP_
#define FALCATA_SRC_TREELEARNER_CUDA_CUDA_GRADIENT_DISCRETIZER_HPP_

#ifdef USE_CUDA

#include <Falcata/bin.h>
#include <Falcata/meta.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/utils/threading.h>

#include <algorithm>
#include <random>
#include <vector>

#include "cuda_leaf_splits.hpp"
#include "../gradient_discretizer.hpp"

namespace Falcata {

#define CUDA_GRADIENT_DISCRETIZER_BLOCK_SIZE (1024)

class CUDAGradientDiscretizer: public GradientDiscretizer, public NCCLInfo {
 public:
  CUDAGradientDiscretizer(int num_grad_quant_bins, int num_trees, int random_seed, bool is_constant_hessian, bool stochastic_roudning):
    GradientDiscretizer(num_grad_quant_bins, num_trees, random_seed, is_constant_hessian, stochastic_roudning) {
  }

  ~CUDAGradientDiscretizer();

  void DiscretizeGradients(
    const data_size_t num_data,
    const score_t* input_gradients,
    const score_t* input_hessians) override;

  /*! \brief cuda_plan key discretize_root_sums: discretize plane 0 and fuse the per-1024-row chunk root sums
   *  (and plane scale snapshot) into DiscretizeGradientsKernel so CUDALeafSplits can skip CUDAInitValuesChunkWarpKernel */
  void DiscretizeGradientsWithRootSums(
    const data_size_t num_data,
    const score_t* input_gradients,
    const score_t* input_hessians,
    double* out_block_sum_grad,
    double* out_block_sum_hess,
    int64_t* out_block_sum_grad_hess);

  /*! \brief cuda_plan key grad_minmax_fuse: supply precomputed 1024-row block min/max partials produced by the
   *  objective's GetGradients kernel for this (gradients, hessians) pair on \p plane (consumed once) */
  void SetPrecomputedBlockMinMax(
    const score_t* grad_min_blocks, const score_t* grad_max_blocks,
    const score_t* hess_min_blocks, const score_t* hess_max_blocks,
    const score_t* for_gradients, const score_t* for_hessians,
    const data_size_t num_data, const int num_blocks, const int plane = 0) {
    if (plane < 0) {
      return;
    }
    if (static_cast<size_t>(plane) >= precomputed_minmax_.size()) {
      precomputed_minmax_.resize(static_cast<size_t>(plane) + 1);
    }
    precomputed_minmax_[static_cast<size_t>(plane)] = PrecomputedBlockMinMax{
      grad_min_blocks, grad_max_blocks, hess_min_blocks, hess_max_blocks,
      for_gradients, for_hessians, num_data, num_blocks};
  }

  int num_reduce_blocks() const { return num_reduce_blocks_; }

  /*! \brief vector-leaf multi-target training: one discretized plane per
   *  target. Plane t holds target t's gradients at their OWN scale (targets
   *  differ in gradient magnitude by orders of magnitude, and one shared scale
   *  would quantize the small-magnitude targets to zero) and, for t > 0, a
   *  bit-identical copy of plane 0's quantized hessians -- the hessian is
   *  target-independent, so re-quantizing it per plane would only add an
   *  independent dither to a stream every consumer reads from plane 0. */
  void SetNumPlanes(const int num_planes) {
    num_planes_ = num_planes > 0 ? num_planes : 1;
  }

  /*! \brief cuda_plan key const_hess_reads: true only when every row's hessian of every following discretization
   *  equals row 0's (the learner sets it from the objective's IsConstantHessian, which excludes GOSS, and the
   *  absence of dataset weights); the min/max and discretize kernels then read row 0's hessian for every row */
  void SetHessiansConstant(const bool hessians_constant) { hessians_constant_ = hessians_constant; }

  /*! \brief discretize target \p plane's gradients into its own plane region.
   *  Plane 0 must run first each tree: planes 1..T-1 copy its quantized
   *  hessians. */
  void DiscretizeGradientsForPlane(
    const int plane,
    const data_size_t num_data,
    const score_t* input_gradients,
    const score_t* input_hessians);

  const int8_t* discretized_gradients_and_hessians() const override { return discretized_gradients_and_hessians_.RawData(); }

  /*! \brief plane \p plane's (int16 gradient, int16 hessian) row pairs */
  const int8_t* discretized_gradients_and_hessians(const int plane) const {
    return discretized_gradients_and_hessians_.RawData() +
      static_cast<size_t>(plane) * static_cast<size_t>(num_data_planes_) * 4;
  }

  double grad_scale() const override {
    Log::Fatal("grad_scale() of CUDAGradientDiscretizer should not be called.");
    return 0.0;
  }

  double hess_scale() const override {
    Log::Fatal("hess_scale() of CUDAGradientDiscretizer should not be called.");
    return 0.0;
  }

  /*! \brief dequantization scales the find kernels multiply integer histogram
   *  sums by. These are SNAPSHOTS taken as each plane is discretized, not the
   *  reduce scratch itself: a multi-plane tree overwrites that scratch once per
   *  plane, so naming it would hand every consumer the last plane's scale. */
  const score_t* grad_scale_ptr() const { return grad_scale_ptr(0); }

  const score_t* hess_scale_ptr() const { return plane_hess_scale_.RawData(); }

  /*! \brief target \p plane's own gradient scale. The hessian is
   *  target-independent, so there is one hess_scale_ptr() for every plane. */
  const score_t* grad_scale_ptr(const int plane) const {
    return plane_grad_scale_.RawData() + plane;
  }

  // Enable the outlier-robust gradient scale (fixed-point mode only). When on,
  // the grad scale is derived from a high percentile of |grad| via a cheap
  // log-magnitude histogram instead of the global max, and the discretize kernel
  // clamps quantized magnitudes to +/-(bins/2) so rare outliers saturate.
  void SetRobustScale(bool robust_scale) { robust_scale_ = robust_scale; }
  void SetStream(cudaStream_t stream) { stream_ = stream; }

  /*! \brief The tree counter (advanced by one per DiscretizeGradients): the Philox stream of the stochastic rounding
   *  noise and, modulo the slot count, the error-feedback slot (cuda_plan key forest_batched sets it per tree) */
  int iteration() const { return iter_; }
  /*! \brief the learner resolved the bin count again (CUDASingleGPUTreeLearner::ResetIsConstantHessian); Init must
   *  follow, as the error-feedback residuals are in units of the old bins */
  void SetNumGradQuantBins(const int num_grad_quant_bins) { num_grad_quant_bins_ = num_grad_quant_bins; }
  void SetIteration(const int iter) { iter_ = iter; }

  /*! \brief Reset quantization iteration counter and error-feedback residuals after a failed first iteration. */
  void ResetState() {
    iter_ = 0;
    if (error_feedback_ && ef_residuals_.Size() > 0) {
      SetCUDAMemory<int8_t>(ef_residuals_.RawData(), 0, ef_residuals_.Size(), __FILE__, __LINE__);
    }
  }
  void SetRandomSeed(const int random_seed) { random_seed_ = random_seed; }

  // Error-feedback accumulation (fixed-point only). num_slots = trees per
  // boosting iteration: iter_ % num_slots addresses this tree's class, so
  // residuals never mix across classes.
  void SetErrorFeedback(bool error_feedback, int num_slots) {
    error_feedback_ = error_feedback;
    ef_num_slots_ = num_slots > 0 ? num_slots : 1;
  }
  /*! \brief cuda_plan key multiclass_concurrent: expose slot 0's error-feedback buffer so secondary slots share
   *  it via a non-owning view (disjoint per-class slices, zero duplicate VRAM, exact parity across mode transitions). */
  int8_t* ef_residuals_data() { return ef_residuals_.RawData(); }
  size_t ef_residuals_size() const { return ef_residuals_.Size(); }
  void SetSharedErrorFeedbackBuffer(int8_t* ptr, const size_t size) {
    shared_ef_residuals_ = ptr;
    shared_ef_residuals_size_ = size;
  }
  /*! \brief Rebind the live error-feedback CUDAVector to a caller-owned per-member buffer (zero-copy view). */
  void BindErrorFeedbackView(int8_t* ptr, const size_t size) {
    if (error_feedback_ && ptr != nullptr && size > 0 && ef_residuals_.Size() == size) {
      shared_ef_residuals_ = ptr;
      shared_ef_residuals_size_ = size;
      ef_residuals_.SetView(ptr, size);
    }
  }

  // Residuals may only move for in-bag rows: the kernel discretizes ALL rows,
  // and an out-of-bag row would accumulate corrections for values nothing
  // read. nullptr = no bagging.
  void SetBagForThisTree(const data_size_t* inbag_indices, data_size_t inbag_count) {
    ef_inbag_indices_ = inbag_indices;
    ef_inbag_count_ = inbag_count;
  }

  void SetNextEfSlot(int slot_id) { next_ef_slot_ = slot_id; }

  /*! \brief Initialize only the host leaf-indexed histogram bit-width metadata
   *  used by the CUDA tree learner. Skips GradientDiscretizer::Init's per-row
   *  host gradient/hessian buffers and std::mt19937 random tables, which CUDA
   *  never reads (CUDA discretizes on device with in-kernel Philox noise). */
  void InitLeafMetadata(const int num_leaves) {
    max_gradient_abs_ = 0.0f;
    max_hessian_abs_ = 0.0f;
    gradient_scale_ = 0.0f;
    hessian_scale_ = 0.0f;
    inverse_gradient_scale_ = 0.0f;
    inverse_hessian_scale_ = 0.0f;
    num_leaves_ = num_leaves;
    leaf_num_bits_in_histogram_bin_.assign(num_leaves_, 0);
    node_num_bits_in_histogram_bin_.assign(num_leaves_, 0);
    global_leaf_num_bits_in_histogram_bin_.assign(num_leaves_, 0);
    global_node_num_bits_in_histogram_bin_.assign(num_leaves_, 0);
  }

  void Init(const data_size_t num_data, const int num_leaves,
    const int /*num_features*/, const Dataset* /*train_data*/) override {
    InitLeafMetadata(num_leaves);
    // Each data point stores an int16 gradient and an int16 hessian (see
    // DiscretizeGradientsKernel, which writes through an int16_t* view). That is
    // 2 * sizeof(int16_t) = 4 bytes per data point. The buffer is int8_t, so it
    // must hold num_data * 4 elements; num_data * 2 (an 8-bit layout) would
    // under-allocate by 2x and let the discretize kernel overrun into the
    // adjacent gradient/hessian scale buffers, corrupting the dequant scales.
    // vector-leaf mode holds num_planes_ such buffers back to back, one per
    // target; scalar training is the num_planes_ == 1 case of the same layout
    num_data_planes_ = num_data;
    discretized_gradients_and_hessians_.Resize(
      static_cast<size_t>(num_data) * 4 * static_cast<size_t>(num_planes_));
    plane_grad_scale_.Resize(num_planes_);
    plane_hess_scale_.Resize(1);
    num_reduce_blocks_ = CUDABlockCount(num_data, CUDA_GRADIENT_DISCRETIZER_BLOCK_SIZE);
    grad_min_block_buffer_.Resize(num_reduce_blocks_);
    grad_max_block_buffer_.Resize(num_reduce_blocks_);
    hess_min_block_buffer_.Resize(num_reduce_blocks_);
    hess_max_block_buffer_.Resize(num_reduce_blocks_);
    // Magnitude histogram for the outlier-robust grad scale (fixed-point mode).
    // kNumMagBuckets log-spaced buckets over |grad| in (0, grad_abs_max] plus 1 trailing
    // slot storing local active row count for NCCL cross-rank robust-scale AllReduce.
    // Allocated unconditionally (a few KB) so toggling the robust flag needs no re-Init.
    grad_mag_hist_buffer_.Resize(kNumMagBuckets + 1);
    SetCUDAMemory<unsigned int>(grad_mag_hist_buffer_.RawData(), 0, kNumMagBuckets + 1, __FILE__, __LINE__);
    mag_hist_zeroed_ = true;
    precomputed_minmax_.clear();
    if (error_feedback_) {
      // one (hess, grad) float pair per row per class slot, zero-initialized:
      // a fresh model starts with no carried residual
      // int8 residuals in 1/128-bin units: 128x finer than the 1/2-bin error
      // being corrected, at 2 bytes/row/class. Mask allocated lazily.
      const size_t ef_size = static_cast<size_t>(num_data) * 2 * ef_num_slots_;
      if (shared_ef_residuals_ != nullptr && shared_ef_residuals_size_ == ef_size) {
        ef_residuals_.SetView(shared_ef_residuals_, ef_size);
      } else {
        ef_residuals_.Resize(ef_size);
        SetCUDAMemory<int8_t>(ef_residuals_.RawData(), 0, ef_size, __FILE__, __LINE__);
      }
    }
    // Stochastic rounding noise is Philox-generated in-kernel from
    // (random_seed_, tree, row) -- no resident tables, no per-tree reads.
    iter_ = 0;
  }

 protected:
  // Number of log-spaced magnitude buckets for the robust-scale gap scan.
  // At 128 buckets/octave (see kMagBucketsPerOctave) this spans 16 octaves of
  // |grad| dynamic range downward from the global max -- fine enough to place the
  // bulk anchor precisely, and small enough (2048*4B = 8KB) to hold a per-block
  // histogram in shared memory (cutting global-atomic contention on large data).
  static const int kNumMagBuckets = 2048;

  mutable CUDAVector<int8_t> discretized_gradients_and_hessians_;
  mutable CUDAVector<score_t> grad_min_block_buffer_;
  mutable CUDAVector<score_t> grad_max_block_buffer_;
  mutable CUDAVector<score_t> hess_min_block_buffer_;
  mutable CUDAVector<score_t> hess_max_block_buffer_;
  mutable CUDAVector<unsigned int> grad_mag_hist_buffer_;
  mutable CUDAVector<score_t> plane_grad_scale_;
  mutable CUDAVector<score_t> plane_hess_scale_;
  mutable CUDAVector<int8_t> ef_residuals_;
  mutable CUDAVector<uint8_t> ef_inbag_mask_;
  void DiscretizeGradientsForPlaneImpl(
    const int plane,
    const data_size_t num_data,
    const score_t* input_gradients,
    const score_t* input_hessians,
    double* out_block_sum_grad,
    double* out_block_sum_hess,
    int64_t* out_block_sum_grad_hess);

  void EnsureNCCLResources();
  CUDAVector<score_t> nccl_minmax_buf_;
  cudaStream_t nccl_stream_ = nullptr;
  cudaEvent_t nccl_ready_event_ = nullptr;
  cudaEvent_t nccl_done_event_ = nullptr;

  int num_reduce_blocks_;
  int num_planes_ = 1;
  bool hessians_constant_ = false;
  data_size_t num_data_planes_ = 0;
  bool robust_scale_ = false;
  bool mag_hist_zeroed_ = false;
  bool error_feedback_ = false;
  int ef_num_slots_ = 1;
  int next_ef_slot_ = -1;
  const data_size_t* ef_inbag_indices_ = nullptr;
  data_size_t ef_inbag_count_ = 0;
  cudaStream_t stream_ = nullptr;
  int8_t* shared_ef_residuals_ = nullptr;
  size_t shared_ef_residuals_size_ = 0;
  struct PrecomputedBlockMinMax {
    const score_t* grad_min = nullptr;
    const score_t* grad_max = nullptr;
    const score_t* hess_min = nullptr;
    const score_t* hess_max = nullptr;
    const score_t* for_gradients = nullptr;
    const score_t* for_hessians = nullptr;
    data_size_t num_data = 0;
    int num_blocks = 0;
  };
  std::vector<PrecomputedBlockMinMax> precomputed_minmax_;
};

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_SRC_TREELEARNER_CUDA_CUDA_GRADIENT_DISCRETIZER_HPP_
