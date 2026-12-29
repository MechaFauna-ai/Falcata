/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "hurdle_reconcile.hpp"

#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cinttypes>
#include <vector>

namespace Falcata {
namespace {

constexpr int64_t kMinRowsPerThread = 4096;

/*! \brief Call ``body(begin, end, chunk)`` on ``chunks`` contiguous row ranges in parallel. */
template <typename F>
void ForEachChunk(int64_t nrow, int chunks, const F& body) {
  #pragma omp parallel for num_threads(chunks) schedule(static, 1) if (chunks > 1)
  for (int c = 0; c < chunks; ++c) {
    const int64_t size = nrow / chunks;
    const int64_t extra = nrow % chunks;
    const int64_t begin = c * size + std::min<int64_t>(c, extra);
    body(begin, begin + size + (c < extra ? 1 : 0), c);
  }
}

template <typename T>
HurdleInvalidCounts CountInvalid(const HurdleInputs& in, int64_t begin, int64_t end) {
  const T* const probs[2] = {static_cast<const T*>(in.p_pos), static_cast<const T*>(in.p_neg)};
  const T* const mags[2] = {static_cast<const T*>(in.mag_pos), static_cast<const T*>(in.mag_neg)};
  const double max_magnitude = HurdleMaxMagnitude(in.num_seeds);
  HurdleInvalidCounts counts;
  for (int64_t i = begin; i < end; ++i) {
    for (int32_t s = 0; s < in.num_seeds; ++s) {
      const int64_t at = i * in.row_stride + static_cast<int64_t>(s) * in.seed_stride;
      for (int side = 0; side < 2; ++side) {
        const int p = HurdleClassifyProb(static_cast<double>(probs[side][at]));
        const int m = HurdleClassifyMagnitude(static_cast<double>(mags[side][at]), max_magnitude);
        if (p != 0 || m != 0) {
          counts.prob_non_finite += (p == 1);
          counts.prob_out_of_range += (p == 2);
          counts.mag_non_finite += (m == 1);
          counts.mag_negative += (m == 2);
          counts.first_row = std::min(counts.first_row, i);
        }
      }
    }
  }
  return counts;
}

template <typename T>
HurdleExcessStats ReconcileRows(const HurdleInputs& in, int policy, const HurdleOutputs& out, int64_t begin,
                                int64_t end) {
  const T* p_pos = static_cast<const T*>(in.p_pos);
  const T* p_neg = static_cast<const T*>(in.p_neg);
  const T* mag_pos = static_cast<const T*>(in.mag_pos);
  const T* mag_neg = static_cast<const T*>(in.mag_neg);
  HurdleExcessStats stats;
  for (int64_t i = begin; i < end; ++i) {
    const HurdleRow r = HurdleReconcileRow(p_pos, p_neg, mag_pos, mag_neg, i * in.row_stride, in.num_seeds,
                                           in.seed_stride, policy);
    HurdleStoreRow(r, i, out);
    stats.count += (r.excess > 0.0);
    stats.max = HurdleMax(stats.max, r.excess);
  }
  return stats;
}

template <typename T>
HurdleExcessStats ReconcileCPU(const HurdleInputs& in, int policy, int chunks, const HurdleOutputs& out) {
  std::vector<HurdleInvalidCounts> bad(chunks);
  ForEachChunk(in.nrow, chunks, [&](int64_t begin, int64_t end, int c) { bad[c] = CountInvalid<T>(in, begin, end); });
  HurdleInvalidCounts all_bad;
  for (const HurdleInvalidCounts& b : bad) {
    all_bad.prob_non_finite += b.prob_non_finite;
    all_bad.prob_out_of_range += b.prob_out_of_range;
    all_bad.mag_non_finite += b.mag_non_finite;
    all_bad.mag_negative += b.mag_negative;
    all_bad.first_row = std::min(all_bad.first_row, b.first_row);
  }
  HurdleRejectInvalid(all_bad);

  std::vector<HurdleExcessStats> stats(chunks);
  ForEachChunk(in.nrow, chunks,
               [&](int64_t begin, int64_t end, int c) { stats[c] = ReconcileRows<T>(in, policy, out, begin, end); });
  HurdleExcessStats total;
  for (const HurdleExcessStats& s : stats) {
    total.count += s.count;
    total.max = std::max(total.max, s.max);
  }
  return total;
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
  if (is_device != 0 && is_device != 1 && is_device != 2) {
    Log::Fatal("FLC_HurdleReconcile: device_mode (%d) must be 0 (CPU), 1 (CUDA), or 2 (Metal)", is_device);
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
    (void)device_id;
    (void)cuda_stream;
    Log::Fatal("FLC_HurdleReconcile: device inputs require Falcata to be built with CUDA support");
#endif
  }
  if (is_device == 2) {
#ifdef USE_METAL
    return HurdleReconcileMetal(in, policy, out);
#else
    Log::Fatal("FLC_HurdleReconcileEx: Metal execution requires Falcata to be built with USE_METAL=ON");
#endif
  }
  int threads = num_threads > 0 ? num_threads : OMP_NUM_THREADS();
  const int max_cap = OMP_GET_MAX_NUM_THREADS();
  if (max_cap > 0) {
    threads = std::min(threads, max_cap);
  }
  threads = static_cast<int>(std::min<int64_t>(threads, std::max<int64_t>(1, in.nrow / kMinRowsPerThread)));
  return in.data_type == C_API_DTYPE_FLOAT32 ? ReconcileCPU<float>(in, policy, threads, out)
                                             : ReconcileCPU<double>(in, policy, threads, out);
}

}  // namespace Falcata
