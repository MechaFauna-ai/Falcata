/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_CUDA_CUDA_ROW_MULT_HPP_
#define FALCATA_INCLUDE_FALCATA_CUDA_CUDA_ROW_MULT_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/meta.h>

#include <cstdint>

namespace Falcata {

/*!
 * \brief Compact a device uint8_t row_mult[0..num_data-1] array into [active | inactive] row indices.
 *
 * Uses the same 3-kernel warp-ballot scan architecture as CUDABaggingSample.
 * Active rows are rows with d_row_mult[i] > 0.
 *
 * \param d_row_mult               device buffer of num_data uint8_t multiplicities
 * \param num_data                 number of rows
 * \param scratch                  reusable device scratch (keep_mask bits)
 * \param block_buffer             reusable device scratch (per-block counts / bases)
 * \param d_out_indices            device output buffer of num_data entries: [active | inactive]
 * \param pinned_meta              optional pinned host buffer of 2 data_size_t entries ([0]=active_cnt, [1]=first_active)
 * \param mapped_meta_device       optional mapped device pointer alias of pinned_meta
 * \param out_first_active         optional host output receiving the first active row index (0 if empty)
 * \param stream                   CUDA stream (default 0)
 * \return number of active rows
 */
data_size_t CUDACompactRowMult(const uint8_t* d_row_mult,
                               data_size_t num_data,
                               CUDAVector<data_size_t>* scratch,
                               CUDAVector<data_size_t>* block_buffer,
                               data_size_t* d_out_indices,
                               data_size_t* pinned_meta = nullptr,
                               data_size_t* mapped_meta_device = nullptr,
                               data_size_t* out_first_active = nullptr,
                               cudaStream_t stream = nullptr);

/*!
 * \brief Fused single-pass composition of a base uint8_t row_mult with per-iteration Philox bagging,
 *        producing both d_effective_row_mult and compacted [active | inactive] d_out_indices.
 */
data_size_t CUDACompactRowMultWithBagging(const uint8_t* d_base_row_mult,
                                          data_size_t num_data,
                                          double bagging_fraction,
                                          int iter,
                                          int seed,
                                          uint8_t* d_effective_row_mult,
                                          CUDAVector<data_size_t>* scratch,
                                          CUDAVector<data_size_t>* block_buffer,
                                          data_size_t* d_out_indices,
                                          data_size_t* pinned_meta = nullptr,
                                          data_size_t* mapped_meta_device = nullptr,
                                          data_size_t* out_first_active = nullptr,
                                          cudaStream_t stream = nullptr);

/*!
 * \brief Fused single-pass composition of a base uint8_t row_mult with per-iteration
 *        class-balanced Philox bagging (pos_bagging_fraction / neg_bagging_fraction).
 */
data_size_t CUDACompactRowMultWithBalancedBagging(const uint8_t* d_base_row_mult,
                                                  const label_t* d_labels,
                                                  data_size_t num_data,
                                                  double pos_bagging_fraction,
                                                  double neg_bagging_fraction,
                                                  int iter,
                                                  int seed,
                                                  uint8_t* d_effective_row_mult,
                                                  CUDAVector<data_size_t>* scratch,
                                                  CUDAVector<data_size_t>* block_buffer,
                                                  data_size_t* d_out_indices,
                                                  data_size_t* pinned_meta = nullptr,
                                                  data_size_t* mapped_meta_device = nullptr,
                                                  data_size_t* out_first_active = nullptr,
                                                  cudaStream_t stream = nullptr);

/*!
 * \brief Pre-size scratch buffers for CUDACompactRowMult* so async launches perform zero cudaMalloc.
 */
void CUDAPresizeRowMultScratch(data_size_t num_data,
                               CUDAVector<data_size_t>* scratch,
                               CUDAVector<data_size_t>* block_buffer);

/*!
 * \brief Asynchronous static row_mult compaction writing [active_cnt, first_active] to device memory
 *        \p d_meta_out (2 data_size_t elements) with zero host synchronization.
 */
void CUDACompactRowMultAsync(const uint8_t* d_row_mult,
                             data_size_t num_data,
                             CUDAVector<data_size_t>* scratch,
                             CUDAVector<data_size_t>* block_buffer,
                             data_size_t* d_out_indices,
                             data_size_t* d_meta_out,
                             cudaStream_t stream = nullptr);

/*!
 * \brief Asynchronous launch half of CUDACompactRowMultWithBagging.
 *
 * Enqueues the 3-kernel bagging + compaction pipeline on \p stream, writing
 * [active_cnt, first_active] into \p mapped_meta_device (which must alias \p pinned_meta).
 * Caller must synchronize \p stream (or an event recorded on \p stream after this call)
 * before reading pinned_meta[0] (active_cnt) and pinned_meta[1] (first_active).
 */
void CUDACompactRowMultWithBaggingAsync(const uint8_t* d_base_row_mult,
                                        data_size_t num_data,
                                        double bagging_fraction,
                                        int iter,
                                        int seed,
                                        uint8_t* d_effective_row_mult,
                                        CUDAVector<data_size_t>* scratch,
                                        CUDAVector<data_size_t>* block_buffer,
                                        data_size_t* d_out_indices,
                                        data_size_t* pinned_meta,
                                        data_size_t* mapped_meta_device,
                                        cudaStream_t stream);

/*!
 * \brief Asynchronous fused per-iteration dynamic BalancedRUS (+ optional bagging_fraction) compaction.
 *
 * Minority rows are kept with probability ``bagging_fraction``; majority rows with ``bagging_fraction * p_maj``.
 * Gives every tree (e.g. Balanced Random Forest / ERT) a fresh balanced majority draw from the full training pool.
 */
void CUDACompactRowMultWithDynamicRUSAsync(const uint8_t* d_base_row_mult,
                                           const label_t* d_labels,
                                           data_size_t num_data,
                                           bool pos_is_minority,
                                           float p_maj,
                                           double bagging_fraction,
                                           int iter,
                                           int seed,
                                           uint8_t* d_effective_row_mult,
                                           CUDAVector<data_size_t>* scratch,
                                           CUDAVector<data_size_t>* block_buffer,
                                           data_size_t* d_out_indices,
                                           data_size_t* pinned_meta,
                                           data_size_t* mapped_meta_device,
                                           cudaStream_t stream);

/*!
 * \brief Saturating uint8_t elementwise product: d_out[i] = min(255, d_a[i] * d_b[i]).
 */
void CUDAComposeRowMult(const uint8_t* d_a,
                        const uint8_t* d_b,
                        uint8_t* d_out,
                        data_size_t num_data,
                        cudaStream_t stream = nullptr);

/*!
 * \brief Fused in-place fold holdout masking and optional base_row_mult composition (with optional
 *        CV-clean ``d_base_exempt_fold`` so cross-fold Tomek links never drop training rows via held-out labels).
 */
void CUDAApplyFoldAndBaseRowMultInPlace(uint8_t* d_row_mult,
                                        const uint8_t* d_fold_ids,
                                        int holdout_fold,
                                        const uint8_t* d_base_row_mult,
                                        const uint8_t* d_base_exempt_fold,
                                        data_size_t num_data,
                                        cudaStream_t stream = nullptr);

/*!
 * \brief Apply device uint8_t row_mult in-place to num_classes gradient/hessian planes.
 *
 * Race-free: captures the scaled fill values from first_active into d_fill_scratch (resized to
 * 2 * num_classes if needed) before scaling active rows and filling row_mult[i] == 0 slots so
 * downstream gradient quantization min/max reductions never leak excluded rows.
 */
void CUDAApplyRowMultToGradHess(const uint8_t* d_row_mult,
                                data_size_t num_data,
                                data_size_t first_active,
                                int num_classes,
                                score_t* d_gradients,
                                score_t* d_hessians,
                                CUDAVector<score_t>* d_fill_scratch,
                                cudaStream_t stream = nullptr);

/*!
 * \brief Device-side stateless Philox row_mult generators (bit-identical to CPU row_mult.hpp).
 */
void CUDAGenerateRowMultAll(uint8_t* d_out, data_size_t num_data, cudaStream_t stream = nullptr);

void CUDAGenerateRowMultSubsample(uint8_t* d_out, data_size_t num_data, float fraction,
                                  uint32_t seed, uint32_t stream_id, cudaStream_t stream = nullptr);

void CUDAGenerateRowMultBootstrap(uint8_t* d_out, data_size_t num_data,
                                  uint32_t seed, uint32_t stream_id, cudaStream_t stream = nullptr);

void CUDAGenerateRowMultFoldMask(uint8_t* d_out, const uint8_t* d_fold_ids, data_size_t num_data,
                                 uint8_t holdout_fold, cudaStream_t stream = nullptr);

void CUDAGenerateRowMultBalancedRUS(uint8_t* d_out, const label_t* d_labels, data_size_t num_data,
                                    bool pos_is_minority, float p_maj,
                                    uint32_t seed, uint32_t stream_id, cudaStream_t stream = nullptr);

void CUDAGenerateRowMultBalancedROS(uint8_t* d_out, const label_t* d_labels, data_size_t num_data,
                                    bool pos_is_minority, double target_mult, bool stochastic,
                                    uint32_t seed, uint32_t stream_id, cudaStream_t stream = nullptr);

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_INCLUDE_FALCATA_CUDA_CUDA_ROW_MULT_HPP_
