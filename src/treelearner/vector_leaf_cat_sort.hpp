/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_VECTOR_LEAF_CAT_SORT_HPP_
#define FALCATA_SRC_TREELEARNER_VECTOR_LEAF_CAT_SORT_HPP_

#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace Falcata {

#ifdef __CUDACC__
#define FALCATA_VEC_CAT_HD __host__ __device__ __forceinline__
#else
#define FALCATA_VEC_CAT_HD inline
#endif

inline constexpr int kVectorCatSortMaxTargets = 16;

FALCATA_VEC_CAT_HD double VecCatMul(double a, double b) {
#ifdef __CUDA_ARCH__
  return __dmul_rn(a, b);
#else
  return a * b;
#endif
}

// Compute a deterministic, scale-invariant, non-canceling unit direction u[0..K-1]
// for projecting K-dimensional per-category regularized mean gradients onto 1D
// before sorting categories for many-vs-many splits.
//
// `cov` is the K x K symmetric covariance/Gram matrix of centered, max-abs-scaled
// category gradient vectors. Power iteration converges to the first principal
// component:
//   - For K == 1: u = [1].
//   - For duplicated targets [y, ..., y]: u = [+1/sqrt(K), ..., +1/sqrt(K)],
//     matching scalar category order exactly.
//   - For softmax multiclass (where sum_k g_k == 0 identically): u lies in the
//     non-zero-energy class-separation subspace instead of canceling to rounding noise.
//   - Scaling all sample weights (or gradients) by a positive constant leaves u
//     and the resulting category order invariant.
//
// Identical code runs on CPU and CUDA for exact parity.
FALCATA_VEC_CAT_HD void ComputeVectorCatSortDirection(const double* cov, int K, double* u_out) {
  if (K <= 1) {
    if (K == 1) {
      u_out[0] = 1.0;
    }
    return;
  }
  double max_diag = cov[0];
  for (int k = 1; k < K; ++k) {
    const double d = cov[k * K + k];
    if (d > max_diag) {
      max_diag = d;
    }
  }
  if (!(max_diag > 0.0)) {
    u_out[0] = 1.0;
    for (int k = 1; k < K; ++k) {
      u_out[k] = 0.0;
    }
    return;
  }
  // Pick the smallest coordinate within 0.1% of max_diag so symmetric/balanced
  // covariance matrices never jump between tied diagonals on 1-ULP rounding.
  int k_max = 0;
  const double diag_thresh = VecCatMul(1.0 - 1e-3, max_diag);
  for (int k = 0; k < K; ++k) {
    if (cov[k * K + k] >= diag_thresh) {
      k_max = k;
      break;
    }
  }

  double u[kVectorCatSortMaxTargets];
  double w[kVectorCatSortMaxTargets];
  double norm2 = 0.0;
  const double zero_tol = VecCatMul(1e-6, max_diag);
  for (int k = 0; k < K; ++k) {
    const double sign = (cov[k * K + k_max] < -zero_tol) ? -1.0 : 1.0;
    const double v = VecCatMul(sign, 1.0 + VecCatMul(1e-3, static_cast<double>(k)));
    u[k] = v;
    norm2 += VecCatMul(v, v);
  }
  double inv_norm = 1.0 / std::sqrt(norm2);
  for (int k = 0; k < K; ++k) {
    u[k] = VecCatMul(u[k], inv_norm);
  }

  constexpr int kPowerIters = 12;
  for (int it = 0; it < kPowerIters; ++it) {
    double w_norm2 = 0.0;
    for (int a = 0; a < K; ++a) {
      double acc = 0.0;
      const double* row = cov + a * K;
      for (int b = 0; b < K; ++b) {
        acc += VecCatMul(row[b], u[b]);
      }
      w[a] = acc;
      w_norm2 += VecCatMul(acc, acc);
    }
    if (!(w_norm2 > 0.0)) {
      break;
    }
    inv_norm = 1.0 / std::sqrt(w_norm2);
    for (int a = 0; a < K; ++a) {
      u[a] = VecCatMul(w[a], inv_norm);
    }
  }

  // Canonical sign fixing: pick the smallest coordinate within 0.1% of max |u[k]|
  // and orient it positive so exact equal-magnitude ties (e.g. [y, y] or [y, -y])
  // never flip sign from 1-ULP rounding.
  double max_abs = 0.0;
  for (int k = 0; k < K; ++k) {
    const double a = std::fabs(u[k]);
    if (a > max_abs) {
      max_abs = a;
    }
  }
  if (max_abs > 0.0) {
    const double thresh = (1.0 - 1e-3) * max_abs;
    for (int k = 0; k < K; ++k) {
      if (std::fabs(u[k]) >= thresh) {
        if (u[k] < 0.0) {
          for (int j = 0; j < K; ++j) {
            u[j] = -u[j];
          }
        }
        break;
      }
    }
  }

  for (int k = 0; k < K; ++k) {
    u_out[k] = u[k];
  }
}

#ifndef __CUDACC__
// Strict weak ordering for (sort_key, bin) pairs: finite (and +/-inf) keys sort
// before NaN keys, with equal or both-NaN keys broken deterministically by bin.
inline bool VectorCatSortKeyLess(const std::pair<double, int>& a, const std::pair<double, int>& b) {
  const bool an = std::isnan(a.first);
  const bool bn = std::isnan(b.first);
  if (an != bn) {
    return !an;
  }
  if (an || a.first == b.first) {
    return a.second < b.second;
  }
  return a.first < b.first;
}

// Compute 1D categorical sort keys for `used_bin` categories with K-dimensional
// regularized mean gradient vectors stored row-major in `vals` (`used_bin * K`).
// Writes each category's sort key into `(*sorted_bins)[i].first`.
inline void ComputeVectorCatSortKeysCPU(const double* vals, int used_bin, int K,
                                        std::vector<std::pair<double, int>>* sorted_bins) {
  if (used_bin <= 0) {
    return;
  }
  if (K <= 1) {
    for (int i = 0; i < used_bin; ++i) {
      (*sorted_bins)[static_cast<size_t>(i)].first = vals[static_cast<size_t>(i)];
    }
    return;
  }
  constexpr int kStackBins = 256;
  uint8_t stack_finite[kStackBins];
  std::vector<uint8_t> heap_finite;
  uint8_t* is_finite = stack_finite;
  if (used_bin > kStackBins) {
    heap_finite.resize(static_cast<size_t>(used_bin));
    is_finite = heap_finite.data();
  }
  int finite_cnt = 0;
  for (int i = 0; i < used_bin; ++i) {
    const double* row = vals + static_cast<size_t>(i) * static_cast<size_t>(K);
    bool ok = true;
    for (int k = 0; k < K; ++k) {
      if (!std::isfinite(row[k])) {
        ok = false;
        break;
      }
    }
    is_finite[i] = ok ? 1u : 0u;
    if (ok) {
      ++finite_cnt;
    }
  }
  const double nan_val = std::numeric_limits<double>::quiet_NaN();
  if (finite_cnt <= 1) {
    for (int i = 0; i < used_bin; ++i) {
      (*sorted_bins)[static_cast<size_t>(i)].first = is_finite[i] ? 0.0 : nan_val;
    }
    return;
  }

  double mean[kVectorCatSortMaxTargets];
  for (int k = 0; k < K; ++k) {
    double sum = 0.0;
    for (int i = 0; i < used_bin; ++i) {
      if (is_finite[i]) {
        sum += vals[static_cast<size_t>(i) * static_cast<size_t>(K) + static_cast<size_t>(k)];
      }
    }
    mean[k] = sum / static_cast<double>(finite_cnt);
  }

  double stack_centered[kStackBins * kVectorCatSortMaxTargets];
  std::vector<double> heap_centered;
  double* centered = stack_centered;
  if (used_bin > kStackBins) {
    heap_centered.resize(static_cast<size_t>(used_bin) * static_cast<size_t>(K), 0.0);
    centered = heap_centered.data();
  }
  double max_abs = 0.0;
  for (int k = 0; k < K; ++k) {
    const double mk = mean[k];
    if (!std::isfinite(mk)) {
      max_abs = std::numeric_limits<double>::infinity();
      break;
    }
    for (int i = 0; i < used_bin; ++i) {
      if (is_finite[i]) {
        const double d = vals[static_cast<size_t>(i) * static_cast<size_t>(K) + static_cast<size_t>(k)] - mk;
        centered[static_cast<size_t>(i) * static_cast<size_t>(K) + static_cast<size_t>(k)] = d;
        if (!std::isfinite(d)) {
          max_abs = std::numeric_limits<double>::infinity();
        } else {
          const double a = std::fabs(d);
          if (a > max_abs) {
            max_abs = a;
          }
        }
      }
    }
  }
  if (!(max_abs > 0.0) || !std::isfinite(max_abs)) {
    for (int i = 0; i < used_bin; ++i) {
      (*sorted_bins)[static_cast<size_t>(i)].first = is_finite[i] ? 0.0 : nan_val;
    }
    return;
  }

  const double inv_max = 1.0 / max_abs;
  double cov[kVectorCatSortMaxTargets * kVectorCatSortMaxTargets];
  for (int a = 0; a < K; ++a) {
    for (int b = a; b < K; ++b) {
      double acc = 0.0;
      for (int i = 0; i < used_bin; ++i) {
        if (is_finite[i]) {
          const double va = centered[static_cast<size_t>(i) * static_cast<size_t>(K) + static_cast<size_t>(a)] * inv_max;
          const double vb = centered[static_cast<size_t>(i) * static_cast<size_t>(K) + static_cast<size_t>(b)] * inv_max;
          acc += va * vb;
        }
      }
      cov[a * K + b] = acc;
      cov[b * K + a] = acc;
    }
  }

  double u[kVectorCatSortMaxTargets];
  ComputeVectorCatSortDirection(cov, K, u);
  for (int i = 0; i < used_bin; ++i) {
    if (!is_finite[i]) {
      (*sorted_bins)[static_cast<size_t>(i)].first = nan_val;
    } else {
      double proj = 0.0;
      const double* row = centered + static_cast<size_t>(i) * static_cast<size_t>(K);
      for (int k = 0; k < K; ++k) {
        proj += row[k] * u[k];
      }
      (*sorted_bins)[static_cast<size_t>(i)].first = proj;
    }
  }
}
#endif  // !__CUDACC__

#undef FALCATA_VEC_CAT_HD

}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_VECTOR_LEAF_CAT_SORT_HPP_
