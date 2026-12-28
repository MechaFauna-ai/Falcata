/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_HURDLE_RECONCILE_HPP_
#define FALCATA_SRC_BOOSTING_HURDLE_RECONCILE_HPP_

#include <Falcata/c_api.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define FALCATA_HURDLE_HD __host__ __device__ __forceinline__
#else
#define FALCATA_HURDLE_HD inline
#endif

namespace Falcata {

/*! \brief The four heads of a signed hurdle model; element (row, seed) is at ``row * row_stride + seed * seed_stride``. */
struct HurdleInputs {
  const void* p_pos;
  const void* p_neg;
  const void* mag_pos;
  const void* mag_neg;
  int data_type;
  int64_t nrow;
  int32_t num_seeds;
  int64_t row_stride;
  int64_t seed_stride;
};

/*! \brief Per-row outputs; any pointer may be null. */
struct HurdleOutputs {
  double* masses;       // [nrow, 3]: negative, zero, positive
  double* cond_means;   // [nrow, 2]: magnitude given negative, magnitude given positive
  double* signed_mean;  // [nrow]
};

struct HurdleExcessStats {
  int64_t count = 0;
  double max = 0.0;
};

/*! \brief Number of invalid input values by kind, and the first row that holds one. */
struct HurdleInvalidCounts {
  int64_t prob_non_finite = 0;
  int64_t prob_out_of_range = 0;
  int64_t mag_non_finite = 0;
  int64_t mag_negative = 0;
  int64_t first_row = INT64_MAX;
};

// The row functions below are shared by the CPU loop and the CUDA kernels. Products go through HurdleMul so that nvcc
// cannot contract them into fused multiply-adds, which keeps the two backends bit-identical.

FALCATA_HURDLE_HD double HurdleMul(double a, double b) {
#ifdef __CUDA_ARCH__
  return __dmul_rn(a, b);
#else
  return a * b;
#endif
}

FALCATA_HURDLE_HD double HurdleMax(double a, double b) { return a > b ? a : b; }
FALCATA_HURDLE_HD double HurdleMin(double a, double b) { return a < b ? a : b; }

/*! \brief Largest magnitude whose sum over the seeds, and ratio to a probability sum, cannot overflow. */
FALCATA_HURDLE_HD double HurdleMaxMagnitude(int32_t num_seeds) {
  return DBL_MAX / (2.0 * static_cast<double>(num_seeds));
}

/*! \brief 0 valid, 1 not finite, 2 outside [0, 1]. */
FALCATA_HURDLE_HD int HurdleClassifyProb(double p) {
  if (!(p >= -DBL_MAX && p <= DBL_MAX)) {
    return 1;
  }
  return (p < 0.0 || p > 1.0) ? 2 : 0;
}

/*! \brief 0 valid, 1 not finite (or too large to pool), 2 negative. */
FALCATA_HURDLE_HD int HurdleClassifyMagnitude(double a, double max_magnitude) {
  if (!(a >= -DBL_MAX && a <= max_magnitude)) {
    return 1;
  }
  return a < 0.0 ? 2 : 0;
}

struct HurdleRow {
  double p_neg, p_zero, p_pos;
  double mean_neg, mean_pos;
  double signed_mean;
  double excess;
};

/*!
 * \brief Pool one row over the seeds, then apply the policy once to the pooled row. Inputs must be valid.
 *
 * Sums up to (num_seeds + 2) * DBL_EPSILON above one are rounding of the pooling itself, not excess: heads that are
 * exact complements stay valid in every seed order.
 */
template <typename T>
FALCATA_HURDLE_HD HurdleRow HurdleReconcileRow(const T* p_pos, const T* p_neg, const T* mag_pos, const T* mag_neg,
                                               int64_t row_offset, int32_t num_seeds, int64_t seed_stride,
                                               int policy) {
  double sum_p_pos = 0.0, sum_p_neg = 0.0, sum_m_pos = 0.0, sum_m_neg = 0.0;
  double min_pos = DBL_MAX, max_pos = 0.0, min_neg = DBL_MAX, max_neg = 0.0;
  for (int32_t s = 0; s < num_seeds; ++s) {
    const int64_t at = row_offset + static_cast<int64_t>(s) * seed_stride;
    const double pos = static_cast<double>(p_pos[at]);
    const double neg = static_cast<double>(p_neg[at]);
    const double a = static_cast<double>(mag_pos[at]);
    const double b = static_cast<double>(mag_neg[at]);
    sum_p_pos += pos;
    sum_p_neg += neg;
    sum_m_pos += HurdleMul(pos, a);
    sum_m_neg += HurdleMul(neg, b);
    if (pos > 0.0) {
      min_pos = HurdleMin(min_pos, a);
      max_pos = HurdleMax(max_pos, a);
    }
    if (neg > 0.0) {
      min_neg = HurdleMin(min_neg, b);
      max_neg = HurdleMax(max_neg, b);
    }
  }
  const double seeds = static_cast<double>(num_seeds);
  HurdleRow r;
  r.p_pos = sum_p_pos / seeds;
  r.p_neg = sum_p_neg / seeds;
  // A weighted mean lies within its values. Enforcing it returns a single seed's magnitude exactly and repairs products
  // that underflowed. Without mass the range is empty and the mean is defined as 0.
  r.mean_pos = sum_p_pos > 0.0 ? HurdleMin(HurdleMax(sum_m_pos / sum_p_pos, min_pos), max_pos) : 0.0;
  r.mean_neg = sum_p_neg > 0.0 ? HurdleMin(HurdleMax(sum_m_neg / sum_p_neg, min_neg), max_neg) : 0.0;
  r.signed_mean = sum_m_pos / seeds - sum_m_neg / seeds;

  // Subtracting the larger probability first keeps a zero mass that would vanish if their sum rounded to one.
  const double rest = (1.0 - HurdleMax(r.p_pos, r.p_neg)) - HurdleMin(r.p_pos, r.p_neg);
  const double excess = -rest;
  if (!(excess > (seeds + 2.0) * DBL_EPSILON)) {
    r.excess = 0.0;
    r.p_zero = HurdleMax(rest, 0.0);
    return r;
  }
  r.excess = excess;
  if (policy == C_API_HURDLE_REPORT_ONLY) {
    r.p_zero = rest;  // negative: the caller asked to see the incoherent heads as they are
    return r;
  }
  r.p_zero = 0.0;
  if (policy == C_API_HURDLE_PROPORTIONAL) {
    const double total = r.p_pos + r.p_neg;
    r.p_pos /= total;
    r.p_neg /= total;
    r.signed_mean = HurdleMul(r.p_pos, r.mean_pos) - HurdleMul(r.p_neg, r.mean_neg);
  } else {
    // Taking e * b / (a + b) from the positive and e * a / (a + b) from the negative mass gives
    //   (p_pos * a + (1 - p_neg) * b) / (a + b)  and  (p_neg * b + (1 - p_pos) * a) / (a + b).
    // These sums have no negative term, so small masses keep their precision. Dividing by the larger magnitude keeps
    // a + b finite. The signed mean is preserved, so the pooled value above is returned without new rounding.
    const double hi = HurdleMax(r.mean_pos, r.mean_neg);
    const double a = hi > 0.0 ? r.mean_pos / hi : 1.0;
    const double b = hi > 0.0 ? r.mean_neg / hi : 1.0;
    const double pos = (HurdleMul(r.p_pos, a) + HurdleMul(1.0 - r.p_neg, b)) / (a + b);
    const double neg = (HurdleMul(r.p_neg, b) + HurdleMul(1.0 - r.p_pos, a)) / (a + b);
    r.p_pos = pos;
    r.p_neg = neg;
  }
  return r;
}

FALCATA_HURDLE_HD void HurdleStoreRow(const HurdleRow& r, int64_t i, const HurdleOutputs& out) {
  if (out.masses != nullptr) {
    out.masses[3 * i] = r.p_neg;
    out.masses[3 * i + 1] = r.p_zero;
    out.masses[3 * i + 2] = r.p_pos;
  }
  if (out.cond_means != nullptr) {
    out.cond_means[2 * i] = r.mean_neg;
    out.cond_means[2 * i + 1] = r.mean_pos;
  }
  if (out.signed_mean != nullptr) {
    out.signed_mean[i] = r.signed_mean;
  }
}

/*! \brief Raise an error naming each kind of invalid input, if there is any. */
void HurdleRejectInvalid(const HurdleInvalidCounts& bad);

/*! \brief Pool and reconcile the heads of a signed hurdle model (see FLC_HurdleReconcile). */
HurdleExcessStats HurdleReconcile(const HurdleInputs& in, int policy, int is_device, int device_id, void* cuda_stream,
                                  int num_threads, const HurdleOutputs& out);

#ifdef USE_CUDA
HurdleExcessStats HurdleReconcileCUDA(const HurdleInputs& in, int policy, int device_id, void* cuda_stream,
                                      const HurdleOutputs& out);
#endif
#ifdef USE_METAL
HurdleExcessStats HurdleReconcileMetal(const HurdleInputs& in, int policy, const HurdleOutputs& out);
#endif

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_HURDLE_RECONCILE_HPP_
