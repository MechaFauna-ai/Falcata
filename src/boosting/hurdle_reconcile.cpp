/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "hurdle_reconcile.hpp"

#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cinttypes>

namespace Falcata {
namespace {

constexpr int64_t kMinRowsPerThread = 4096;

template <typename T>
HurdleInvalidCounts CountInvalid(const HurdleInputs& in, int threads) {
  const T* const probs[2] = {static_cast<const T*>(in.p_pos), static_cast<const T*>(in.p_neg)};
  const T* const mags[2] = {static_cast<const T*>(in.mag_pos), static_cast<const T*>(in.mag_neg)};
  const double max_magnitude = HurdleMaxMagnitude(in.num_seeds);
  int64_t prob_non_finite = 0, prob_out_of_range = 0, mag_non_finite = 0, mag_negative = 0;
  int64_t first_row = INT64_MAX;
  #pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1) \
      reduction(+ : prob_non_finite, prob_out_of_range, mag_non_finite, mag_negative) reduction(min : first_row)
  for (int64_t i = 0; i < in.nrow; ++i) {
    bool bad = false;
    for (int32_t s = 0; s < in.num_seeds; ++s) {
      const int64_t at = i * in.row_stride + static_cast<int64_t>(s) * in.seed_stride;
      for (int side = 0; side < 2; ++side) {
        const int p = HurdleClassifyProb(static_cast<double>(probs[side][at]));
        const int m = HurdleClassifyMagnitude(static_cast<double>(mags[side][at]), max_magnitude);
        prob_non_finite += (p == 1);
        prob_out_of_range += (p == 2);
        mag_non_finite += (m == 1);
        mag_negative += (m == 2);
        bad = bad || p != 0 || m != 0;
      }
    }
    if (bad) {
      first_row = std::min(first_row, i);
    }
  }
  HurdleInvalidCounts counts;
  counts.prob_non_finite = prob_non_finite;
  counts.prob_out_of_range = prob_out_of_range;
  counts.mag_non_finite = mag_non_finite;
  counts.mag_negative = mag_negative;
  counts.first_row = first_row;
  return counts;
}

template <typename T>
HurdleExcessStats ReconcileCPU(const HurdleInputs& in, int policy, int threads, const HurdleOutputs& out) {
  HurdleRejectInvalid(CountInvalid<T>(in, threads));
  const T* p_pos = static_cast<const T*>(in.p_pos);
  const T* p_neg = static_cast<const T*>(in.p_neg);
  const T* mag_pos = static_cast<const T*>(in.mag_pos);
  const T* mag_neg = static_cast<const T*>(in.mag_neg);
  int64_t count = 0;
  double max_excess = 0.0;
  #pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1) \
      reduction(+ : count) reduction(max : max_excess)
  for (int64_t i = 0; i < in.nrow; ++i) {
    const HurdleRow r = HurdleReconcileRow(p_pos, p_neg, mag_pos, mag_neg, i * in.row_stride, in.num_seeds,
                                           in.seed_stride, policy);
    HurdleStoreRow(r, i, out);
    count += (r.excess > 0.0);
    max_excess = std::max(max_excess, r.excess);
  }
  HurdleExcessStats stats;
  stats.count = count;
  stats.max = max_excess;
  return stats;
}

}  // namespace

void HurdleRejectInvalid(const HurdleInvalidCounts& bad) {
  if (bad.first_row == INT64_MAX) {
    return;
  }
  Log::Fatal("FLC_HurdleReconcile: invalid inputs, nothing was reconciled: %" PRId64 " probabilities not finite, %" PRId64
             " probabilities outside [0, 1], %" PRId64 " magnitudes not finite (or too large to sum), %" PRId64
             " magnitudes negative; first invalid row %" PRId64,
             bad.prob_non_finite, bad.prob_out_of_range, bad.mag_non_finite, bad.mag_negative, bad.first_row);
}

HurdleExcessStats HurdleReconcile(const HurdleInputs& in, int policy, int is_device, int device_id, void* cuda_stream,
                                  int num_threads, const HurdleOutputs& out) {
  if (in.nrow < 0) {
    Log::Fatal("FLC_HurdleReconcile: nrow (%" PRId64 ") must be non-negative", in.nrow);
  }
  if (in.num_seeds <= 0) {
    Log::Fatal("FLC_HurdleReconcile: num_seeds (%d) must be positive", in.num_seeds);
  }
  if (in.data_type != C_API_DTYPE_FLOAT32 && in.data_type != C_API_DTYPE_FLOAT64) {
    Log::Fatal("FLC_HurdleReconcile: data_type (%d) must be C_API_DTYPE_FLOAT32 or C_API_DTYPE_FLOAT64", in.data_type);
  }
  if (policy < C_API_HURDLE_REPORT_ONLY || policy > C_API_HURDLE_PROPORTIONAL) {
    Log::Fatal("FLC_HurdleReconcile: unknown policy %d (expected 0=report only, 1=mean preserving, 2=proportional)",
               policy);
  }
  if (is_device != 0 && is_device != 1) {
    Log::Fatal("FLC_HurdleReconcile: is_device (%d) must be 0 or 1", is_device);
  }
  if (in.nrow == 0) {
    return HurdleExcessStats();
  }
  if (in.p_pos == nullptr || in.p_neg == nullptr || in.mag_pos == nullptr || in.mag_neg == nullptr) {
    Log::Fatal("FLC_HurdleReconcile: p_pos, p_neg, mag_pos and mag_neg must be non-null");
  }
  if (is_device == 1) {
#ifdef USE_CUDA
    return HurdleReconcileCUDA(in, policy, device_id, cuda_stream, out);
#else
    Log::Fatal("FLC_HurdleReconcile: device inputs require Falcata to be built with CUDA support");
#endif
  }
  int threads = num_threads > 0 ? num_threads : OMP_NUM_THREADS();
  if (FLC_MAX_NUM_THREADS > 0) {
    threads = std::min(threads, FLC_MAX_NUM_THREADS);
  }
  threads = static_cast<int>(std::min<int64_t>(threads, std::max<int64_t>(1, in.nrow / kMinRowsPerThread)));
  return in.data_type == C_API_DTYPE_FLOAT32 ? ReconcileCPU<float>(in, policy, threads, out)
                                             : ReconcileCPU<double>(in, policy, threads, out);
}

}  // namespace Falcata
