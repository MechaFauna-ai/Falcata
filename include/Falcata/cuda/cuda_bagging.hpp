/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_CUDA_CUDA_BAGGING_HPP_
#define FALCATA_INCLUDE_FALCATA_CUDA_CUDA_BAGGING_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_exact_sum.hu>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/meta.h>

namespace Falcata {

/*!
 * \brief Draw a bagging sample on the device.
 *
 * Used instead of the host sampler for device_type=cuda: the host version
 * walks every row through a stateful RNG and copies the whole index array over
 * PCIe on each re-bagging iteration -- work proportional to the DATASET rather
 * than to the sample, and the dominant cost of bagged training.
 *
 * \param num_data               rows in the training set
 * \param bagging_fraction       probability a row is kept
 * \param iter                   boosting iteration; part of the Philox counter, so
 *                               each re-bag draws an independent sample
 * \param seed                   bagging seed
 * \param scratch                device scratch, resized as needed (keep bitmask or flags + scan)
 * \param block_buffer           device scratch for the scan's per-block sums
 * \param out_indices            device buffer of at least num_data entries, filled
 *                               as [in-bag | out-of-bag]
 * \param pinned_bag_cnt         optional reusable pinned host buffer (1 element) for
 *                               the 4-byte in-bag count readback
 * \param mapped_bag_cnt_device  optional device alias of pinned_bag_cnt (from
 *                               MappedHostDevicePointer) so the scan kernel writes the
 *                               count directly without a separate D2H copy
 * \return number of in-bag rows
 */
data_size_t CUDABaggingSample(data_size_t num_data,
                              double bagging_fraction,
                              int iter,
                              int seed,
                              CUDAVector<data_size_t>* scratch,
                              CUDAVector<data_size_t>* block_buffer,
                              data_size_t* out_indices,
                              data_size_t* pinned_bag_cnt = nullptr,
                              data_size_t* mapped_bag_cnt_device = nullptr,
                              data_size_t row_offset = 0);

/*!
 * \brief Draw a class-balanced bagging sample on the device using separate positive
 *        and negative keep probabilities (pos_bagging_fraction / neg_bagging_fraction).
 */
data_size_t CUDABalancedBaggingSample(data_size_t num_data,
                                      const label_t* d_labels,
                                      double pos_bagging_fraction,
                                      double neg_bagging_fraction,
                                      int iter,
                                      int seed,
                                      CUDAVector<data_size_t>* scratch,
                                      CUDAVector<data_size_t>* block_buffer,
                                      data_size_t* out_indices,
                                      data_size_t* pinned_bag_cnt = nullptr,
                                      data_size_t* mapped_bag_cnt_device = nullptr,
                                      data_size_t row_offset = 0);

/*!
 * \brief Draw a query-grouped bagging sample on the device (bagging_by_query=true):
 *        keeps or drops whole queries via Philox4x32-10 keyed by (query_id, iter, seed)
 *        and scatters rows into [in-bag | out-of-bag] layout with zero O(num_data) PCIe traffic.
 */
data_size_t CUDABaggingByQuerySample(data_size_t num_data,
                                     data_size_t num_queries,
                                     const data_size_t* d_query_boundaries,
                                     double bagging_fraction,
                                     int iter,
                                     int seed,
                                     CUDAVector<data_size_t>* scratch,
                                     CUDAVector<data_size_t>* block_buffer,
                                     data_size_t* out_indices,
                                     data_size_t* pinned_bag_cnt = nullptr,
                                     data_size_t* mapped_bag_cnt_device = nullptr);

/*!
 * \brief Draw a Minimal Variance Sampling (MVS) sample on the device and apply
 *        unbiased 1 / p_i importance reweighting to in-bag gradients and hessians in place.
 *
 * Computes regularized per-row weights w_i = sqrt(sum_k (g_{k,i}^2 + lambda * h_{k,i}^2)),
 * solves the optimal threshold mu* deterministically via a log-spaced 1024-bin device
 * histogram and scalar bisection with consistent probability floor p_floor = 1e-4 * f,
 * draws rows with Philox4x32-10 probability p_i = max(p_floor, min(1, w_i / mu*)),
 * rescales kept rows by 1 / p_i in double precision, and scatters indices into
 * [in-bag | out-of-bag] layout with zero PCIe gradient traffic.
 */
data_size_t CUDAMVSSample(data_size_t num_data,
                          int num_planes,
                          double bagging_fraction,
                          double mvs_reg,
                          int iter,
                          int seed,
                          score_t* cuda_gradients,
                          score_t* cuda_hessians,
                          CUDAVector<data_size_t>* scratch,
                          CUDAVector<data_size_t>* block_buffer,
                          CUDAVector<double>* mvs_stats,
                          CUDAVector<uint32_t>* mvs_hist_cnt,
                          CUDAVector<double>* mvs_hist_sum,
                          data_size_t* out_indices,
                          data_size_t* pinned_bag_cnt = nullptr,
                          data_size_t* mapped_bag_cnt_device = nullptr,
                          data_size_t global_num_data = -1,
                          data_size_t row_offset = 0,
#ifdef USE_NCCL
                          ncclComm_t nccl_comm = nullptr,
#endif
                          bool deterministic = false,
                          CUDAVector<ExactSumDigit>* mvs_hist_exact_sum = nullptr
);

/*!
 * \brief Draw a Gradient-based One-Side Sampling (GOSS) sample on the device and
 *        rescale kept small-gradient ("other") rows in place.
 *
 * Computes per-row importance a_i = sum_k |g_{k,i} * h_{k,i}|, finds the exact
 * top_k-th threshold via a 3-pass 11-10-10 bit radix selection on non-negative
 * IEEE-754 float keys, keeps all rows with key >= threshold_key unscaled (matching
 * CPU GOSS parity and guaranteeing a non-empty bag), draws strictly-below-threshold
 * rows with 53-bit Philox4x32-10 probability p_other = min(1, other_k / lt_cnt)
 * rescaling kept "other" rows by 1 / p_other in double precision, and scatters
 * indices into [in-bag | out-of-bag] layout with zero PCIe gradient traffic.
 */
data_size_t CUDAGOSSSample(data_size_t num_data,
                           int num_planes,
                           double top_rate,
                           double other_rate,
                           int iter,
                           int seed,
                           score_t* cuda_gradients,
                           score_t* cuda_hessians,
                           CUDAVector<uint32_t>* goss_keys,
                           CUDAVector<uint32_t>* goss_hist,
                           CUDAVector<uint32_t>* goss_meta,
                           CUDAVector<data_size_t>* scratch,
                           CUDAVector<data_size_t>* block_buffer,
                           data_size_t* out_indices,
                           data_size_t* pinned_bag_cnt = nullptr,
                           data_size_t* mapped_bag_cnt_device = nullptr,
                           data_size_t global_num_data = -1,
                           data_size_t row_offset = 0
#ifdef USE_NCCL
                           , ncclComm_t nccl_comm = nullptr
#endif
);

/*!
 * \brief Inject calibrated zero-mean Gaussian Langevin noise directly into
 *        device gradients using Philox4x32-10 + Box-Muller, skipping zero-weight rows.
 */
void CUDALangevinAddNoise(data_size_t num_data,
                          int num_planes,
                          double noise_std,
                          int iter,
                          int seed,
                          const label_t* cuda_weights,
                          score_t* cuda_gradients,
                          data_size_t row_offset = 0);

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_INCLUDE_FALCATA_CUDA_CUDA_BAGGING_HPP_
