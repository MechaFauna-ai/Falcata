/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_UTILS_ROW_MULT_HPP_
#define FALCATA_INCLUDE_FALCATA_UTILS_ROW_MULT_HPP_

#include <Falcata/meta.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace Falcata {

/*!
 * \brief Unified 1-byte-per-row sample multiplicity representation.
 *
 * Every row-level sampling primitive in Falcata reduces to a single uint8_t array
 * row_mult[0..num_data-1]:
 *   - 0      : excluded (held-out CV fold, removed Tomek link, RUS dropped majority,
 *              subsampled out, or bootstrap count = 0)
 *   - 1      : active 1x (normal row, active CV training row, retained minority/majority)
 *   - 2..255 : active integer multiplicity (ROS minority replication, bootstrap count >= 2)
 *
 * Independent sampling policies compose via saturating multiplication:
 *   row_mult[i] = min(255, a[i] * b[i]).
 *
 * Static policies (All, Subsample, Bootstrap, FoldMask, BalancedRUS, deterministic BalancedROS)
 * are bit-identical between CPU and CUDA; stochastic BalancedROS and BalancedRUSDynamic use
 * backend-specific per-tree RNG paths.
 */
enum class RowMultPolicy : int32_t {
  kAll = 0,
  kSubsample = 1,
  kBootstrap = 2,
  kFoldMask = 3,
  kBalancedRUS = 4,
  kBalancedROS = 5,
  kBalancedRUSDynamic = 6,
};

struct RowMultU32x4 {
  uint32_t x;
  uint32_t y;
  uint32_t z;
  uint32_t w;
};

inline RowMultU32x4 RowMultPhiloxRoundHost(const RowMultU32x4 ctr, const uint32_t k0, const uint32_t k1) {
  const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * static_cast<uint64_t>(ctr.x);
  const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * static_cast<uint64_t>(ctr.z);
  const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
  const uint32_t lo0 = static_cast<uint32_t>(p0);
  const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
  const uint32_t lo1 = static_cast<uint32_t>(p1);
  return {hi1 ^ ctr.y ^ k0, lo1, hi0 ^ ctr.w ^ k1, lo0};
}

// Stateless Philox4x32-10 bit-identical to BagPhilox10 in cuda_bagging.cu and cuda_row_mult.cu.
inline RowMultU32x4 RowMultPhilox10Host(RowMultU32x4 ctr, uint32_t k0, uint32_t k1) {
  for (int r = 0; r < 10; ++r) {
    ctr = RowMultPhiloxRoundHost(ctr, k0, k1);
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  return ctr;
}

// Top 24 bits -> exact uniform float in [0, 1).
inline float RowMultUniformHost(const uint32_t x) {
  return static_cast<float>(x >> 8) * 5.9604644775390625e-08f;
}

// Knuth Poisson(1) clamped to uint8_t [0, 255]; matches device RowMultPoisson1Device bit-for-bit.
inline uint8_t RowMultPoisson1Host(const uint32_t seed, const uint32_t stream_id, const uint32_t row) {
  constexpr float kExpNeg1 = 0.36787944117144233f;
  float prod = 1.0f;
  uint32_t k = 0;
  for (uint32_t round = 0; round < 64; ++round) {
    const RowMultU32x4 r = RowMultPhilox10Host({row, stream_id, round, 0xB00757A9u}, seed, 0x9E3779B9u);
    const uint32_t words[4] = {r.x, r.y, r.z, r.w};
    for (int j = 0; j < 4; ++j) {
      const float u = RowMultUniformHost(words[j]);
      prod *= (u > 1e-7f) ? u : 1e-7f;
      if (prod <= kExpNeg1) {
        return static_cast<uint8_t>(k > 255u ? 255u : k);
      }
      ++k;
      if (k >= 255u) {
        return 255u;
      }
    }
  }
  return static_cast<uint8_t>(k > 255u ? 255u : k);
}

// Poisson(lambda) clamped to [0, 255].
// For lambda <= 20, passes the host-computed exp(-lambda) threshold so CPU and CUDA Knuth draws
// match bit-for-bit; for lambda > 20, uses Box-Muller normal approximation on the same Philox stream.
inline uint8_t RowMultPoissonLambdaHost(const float lambda, const float exp_neg_lambda,
                                        const uint32_t seed, const uint32_t stream_id,
                                        const uint32_t row) {
  if (lambda <= 0.0f) {
    return 0u;
  }
  if (lambda <= 20.0f) {
    float prod = 1.0f;
    uint32_t k = 0;
    for (uint32_t round = 0; round < 64; ++round) {
      const RowMultU32x4 r = RowMultPhilox10Host({row, stream_id, round, 0xA05A0501u}, seed, 0x9E3779B9u);
      const uint32_t words[4] = {r.x, r.y, r.z, r.w};
      for (int j = 0; j < 4; ++j) {
        const float u = RowMultUniformHost(words[j]);
        prod *= (u > 1e-7f) ? u : 1e-7f;
        if (prod <= exp_neg_lambda) {
          return static_cast<uint8_t>(k > 255u ? 255u : k);
        }
        ++k;
        if (k >= 255u) {
          return 255u;
        }
      }
    }
    return static_cast<uint8_t>(k > 255u ? 255u : k);
  }
  // Box-Muller normal approximation for large lambda > 20, clamped to [0, 255].
  const RowMultU32x4 r = RowMultPhilox10Host({row, stream_id, 0u, 0xA05A0502u}, seed, 0x9E3779B9u);
  const float u1 = std::max(RowMultUniformHost(r.x), 1e-7f);
  const float u2 = RowMultUniformHost(r.y);
  const float z = std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853071795864769f * u2);
  const float val = std::floor(lambda + std::sqrt(lambda) * z + 0.5f);
  if (val <= 0.0f) return 0u;
  if (val >= 255.0f) return 255u;
  return static_cast<uint8_t>(val);
}

inline void FillRowMultAllCPU(uint8_t* out, const data_size_t num_data) {
  if (num_data <= 0) return;
  std::memset(out, 1, static_cast<size_t>(num_data));
}

inline void FillRowMultSubsampleCPU(uint8_t* out, const data_size_t num_data,
                                    const float fraction, const uint32_t seed,
                                    const uint32_t stream_id) {
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (data_size_t i = 0; i < num_data; ++i) {
    // Distinct domain tag (0x53554253u, "SUBS") so Subsample draws remain independent of
    // per-iteration bagging (domain 0u) at iter == 0 even when seeds coincide.
    const RowMultU32x4 r = RowMultPhilox10Host({static_cast<uint32_t>(i), stream_id, 0u, 0x53554253u}, seed, 0x9E3779B9u);
    out[i] = (RowMultUniformHost(r.x) < fraction) ? 1u : 0u;
  }
}

inline void FillRowMultBootstrapCPU(uint8_t* out, const data_size_t num_data,
                                    const uint32_t seed, const uint32_t stream_id) {
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (data_size_t i = 0; i < num_data; ++i) {
    out[i] = RowMultPoisson1Host(seed, stream_id, static_cast<uint32_t>(i));
  }
}

inline void FillRowMultFoldMaskCPU(uint8_t* out, const uint8_t* fold_ids,
                                   const data_size_t num_data, const uint8_t holdout_fold) {
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (data_size_t i = 0; i < num_data; ++i) {
    out[i] = (fold_ids[i] == holdout_fold) ? 0u : 1u;
  }
}

/*! \brief RUS core: keep every minority row, keep each majority row with probability ``p_maj``. */
inline void FillRowMultBalancedRUSRateCPU(uint8_t* out, const label_t* labels, const data_size_t num_data,
                                          const bool pos_is_minority, const float p_maj, const uint32_t seed,
                                          const uint32_t stream_id) {
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (data_size_t i = 0; i < num_data; ++i) {
    const bool is_pos = (labels[i] > 0.5f);
    if (is_pos == pos_is_minority) {
      out[i] = 1u;
    } else {
      const RowMultU32x4 r = RowMultPhilox10Host({static_cast<uint32_t>(i), stream_id, 0u, 0x52555301u}, seed, 0x9E3779B9u);
      out[i] = (RowMultUniformHost(r.x) < p_maj) ? 1u : 0u;
    }
  }
}

/*! \brief ROS core: majority rows 1, minority rows ``target_mult`` on average (Poisson or floor/ceil). */
inline void FillRowMultBalancedROSMultCPU(uint8_t* out, const label_t* labels, const data_size_t num_data,
                                          const bool pos_is_minority, const double target_mult,
                                          const bool stochastic, const uint32_t seed, const uint32_t stream_id) {
  const uint8_t base_m = static_cast<uint8_t>(std::floor(target_mult));
  const float frac_m = static_cast<float>(target_mult - static_cast<double>(base_m));
  const float extra_lambda = static_cast<float>(std::max(0.0, target_mult - 1.0));
  const float exp_neg_lambda = static_cast<float>(std::exp(-static_cast<double>(extra_lambda)));
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (data_size_t i = 0; i < num_data; ++i) {
    const bool is_pos = (labels[i] > 0.5f);
    if (is_pos != pos_is_minority) {
      out[i] = 1u;
    } else if (stochastic) {
      const uint8_t extra = RowMultPoissonLambdaHost(extra_lambda, exp_neg_lambda, seed, stream_id,
                                                     static_cast<uint32_t>(i));
      const uint16_t m = static_cast<uint16_t>(1u) + static_cast<uint16_t>(extra);
      out[i] = static_cast<uint8_t>(m > 255u ? 255u : m);
    } else {
      uint16_t m = static_cast<uint16_t>(base_m);
      if (frac_m > 0.0f) {
        const RowMultU32x4 r = RowMultPhilox10Host({static_cast<uint32_t>(i), stream_id, 0u, 0x524F5301u}, seed, 0x9E3779B9u);
        if (RowMultUniformHost(r.x) < frac_m) {
          ++m;
        }
      }
      out[i] = static_cast<uint8_t>(m > 255u ? 255u : (m < 1u ? 1u : m));
    }
  }
}

/*! \brief Unweighted positive/negative counts over all rows (``label > 0.5``). */
inline void CountBinaryLabelsCPU(const label_t* labels, const data_size_t num_data, data_size_t* n_pos,
                                 data_size_t* n_neg) {
  data_size_t p = 0;
  data_size_t q = 0;
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(+:p, q)
  for (data_size_t i = 0; i < num_data; ++i) {
    if (labels[i] > 0.5f) {
      ++p;
    } else {
      ++q;
    }
  }
  *n_pos = p;
  *n_neg = q;
}

/*! \brief RUS over all rows; ``ratio`` is the target minority:majority ratio (must be > 0). */
inline void FillRowMultBalancedRUSCPU(uint8_t* out, const label_t* labels,
                                      const data_size_t num_data, const double ratio,
                                      const uint32_t seed, const uint32_t stream_id) {
  data_size_t n_pos = 0;
  data_size_t n_neg = 0;
  CountBinaryLabelsCPU(labels, num_data, &n_pos, &n_neg);
  if (n_pos == 0 || n_neg == 0) {
    FillRowMultAllCPU(out, num_data);
    return;
  }
  const bool pos_is_minority = (n_pos <= n_neg);
  const double n_min = static_cast<double>(pos_is_minority ? n_pos : n_neg);
  const double n_maj = static_cast<double>(pos_is_minority ? n_neg : n_pos);
  const float p_maj = static_cast<float>(std::min(1.0, (n_min / ratio) / n_maj));
  FillRowMultBalancedRUSRateCPU(out, labels, num_data, pos_is_minority, p_maj, seed, stream_id);
}

/*! \brief ROS over all rows; ``ratio`` is the target minority:majority ratio (must be > 0). */
inline void FillRowMultBalancedROSCPU(uint8_t* out, const label_t* labels,
                                      const data_size_t num_data, const double ratio,
                                      const bool stochastic, const uint32_t seed,
                                      const uint32_t stream_id) {
  data_size_t n_pos = 0;
  data_size_t n_neg = 0;
  CountBinaryLabelsCPU(labels, num_data, &n_pos, &n_neg);
  if (n_pos == 0 || n_neg == 0) {
    FillRowMultAllCPU(out, num_data);
    return;
  }
  const bool pos_is_minority = (n_pos <= n_neg);
  const double n_min = static_cast<double>(pos_is_minority ? n_pos : n_neg);
  const double n_maj = static_cast<double>(pos_is_minority ? n_neg : n_pos);
  const double target_mult = std::min(255.0, std::max(1.0, (n_maj * ratio) / n_min));
  FillRowMultBalancedROSMultCPU(out, labels, num_data, pos_is_minority, target_mult, stochastic, seed, stream_id);
}

inline void ComposeRowMultCPU(const uint8_t* a, const uint8_t* b, uint8_t* out,
                              const data_size_t num_data) {
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (data_size_t i = 0; i < num_data; ++i) {
    const uint16_t prod = static_cast<uint16_t>(a[i]) * static_cast<uint16_t>(b[i]);
    out[i] = static_cast<uint8_t>(prod > 255u ? 255u : prod);
  }
}

/*!
 * \brief Compose optional fold holdout mask and optional base_row_mult (with optional per-row
 *        exempt fold, e.g. Tomek partner fold so held-out rows never drive training removals)
 *        in-place into ``row_mult``.
 */
inline void ApplyFoldAndBaseRowMultCPU(uint8_t* row_mult,
                                       const uint8_t* fold_ids,
                                       const int holdout_fold,
                                       const uint8_t* base_row_mult,
                                       const uint8_t* base_exempt_fold,
                                       const data_size_t num_data) {
  const bool apply_fold = (fold_ids != nullptr && holdout_fold >= 0);
  const bool apply_base = (base_row_mult != nullptr);
  if (!apply_fold && !apply_base) {
    return;
  }
  // Exemption check is decoupled from apply_fold (kFoldMask / kBalancedRUSDynamic bake the fold
  // mask into row_mult before calling this) and skips sentinel 255 ("no exemption").
  const bool apply_exempt = (holdout_fold >= 0 && holdout_fold < 255 && base_exempt_fold != nullptr);
  const uint8_t hf = static_cast<uint8_t>(holdout_fold >= 0 ? holdout_fold : 0);
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (data_size_t i = 0; i < num_data; ++i) {
    if (apply_fold && fold_ids[i] == hf) {
      row_mult[i] = 0u;
      continue;
    }
    if (apply_base) {
      uint8_t bm = base_row_mult[i];
      if (bm == 0u && apply_exempt && base_exempt_fold[i] == hf) {
        bm = 1u;
      }
      const uint16_t prod = static_cast<uint16_t>(row_mult[i]) * static_cast<uint16_t>(bm);
      row_mult[i] = static_cast<uint8_t>(prod > 255u ? 255u : prod);
    }
  }
}

inline void InspectRowMultCPU(const uint8_t* row_mult, const data_size_t num_data,
                              data_size_t* out_active_cnt, data_size_t* out_first_active,
                              bool* out_has_gt1) {
  data_size_t active_cnt = 0;
  data_size_t first_active = -1;
  bool has_gt1 = false;
  for (data_size_t i = 0; i < num_data; ++i) {
    const uint8_t m = row_mult[i];
    if (m > 0u) {
      if (first_active < 0) {
        first_active = i;
      }
      ++active_cnt;
      if (m > 1u) {
        has_gt1 = true;
      }
    }
  }
  if (out_active_cnt != nullptr) *out_active_cnt = active_cnt;
  if (out_first_active != nullptr) *out_first_active = (first_active >= 0) ? first_active : 0;
  if (out_has_gt1 != nullptr) *out_has_gt1 = has_gt1;
}

// Compact row_mult into [active | inactive] indices in ascending order of active rows.
inline data_size_t CompactRowMultCPU(const uint8_t* row_mult, const data_size_t num_data,
                                     data_size_t* out_indices, data_size_t* out_first_active) {
  data_size_t left = 0;
  data_size_t right = num_data;
  for (data_size_t i = 0; i < num_data; ++i) {
    if (row_mult[i] > 0u) {
      out_indices[left++] = i;
    } else {
      out_indices[--right] = i;
    }
  }
  // Keep inactive tail in ascending order as well (mirrors ParallelPartitionRunner).
  if (left < num_data) {
    std::reverse(out_indices + left, out_indices + num_data);
  }
  if (out_first_active != nullptr) {
    *out_first_active = (left > 0) ? out_indices[0] : 0;
  }
  return left;
}

// Apply uint8_t row_mult[0..num_data-1] in-place to num_classes gradient/hessian planes.
// Inactive rows (row_mult[i] == 0) are filled with the scaled value of first_active so
// downstream quantization min/max reductions never leak held-out or excluded rows.
inline void ApplyRowMultToGradHessCPU(const uint8_t* row_mult, const data_size_t num_data,
                                      const data_size_t first_active, const int num_classes,
                                      score_t* gradients, score_t* hessians) {
  if (num_data <= 0 || num_classes <= 0) {
    return;
  }
  const float m_first = static_cast<float>(row_mult[first_active]);
  for (int c = 0; c < num_classes; ++c) {
    const size_t offset = static_cast<size_t>(c) * static_cast<size_t>(num_data);
    score_t* g = gradients + offset;
    score_t* h = hessians + offset;
    const score_t g_fill = static_cast<score_t>(g[first_active] * m_first);
    const score_t h_fill = static_cast<score_t>(h[first_active] * m_first);
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (data_size_t i = 0; i < num_data; ++i) {
      const uint8_t m = row_mult[i];
      if (m == 0u) {
        g[i] = g_fill;
        h[i] = h_fill;
      } else if (m > 1u) {
        const float mf = static_cast<float>(m);
        g[i] = static_cast<score_t>(g[i] * mf);
        h[i] = static_cast<score_t>(h[i] * mf);
      }
    }
  }
}

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_UTILS_ROW_MULT_HPP_
