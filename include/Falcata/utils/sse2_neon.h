/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_UTILS_SSE2_NEON_H_
#define FALCATA_INCLUDE_FALCATA_UTILS_SSE2_NEON_H_

/*!
 * \brief The few SSE2 intrinsics of the CPU histogram loops, for ARM64: each is one NEON instruction (a pair for
 * _mm_set_pd) with the same IEEE result, so those loops have one source for both architectures and the histograms do
 * not depend on it. FALCATA_SSE2_NEON is 1 where they are defined.
 */
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__ARM_BIG_ENDIAN)

#include <arm_neon.h>

#define FALCATA_SSE2_NEON 1

namespace Falcata {

using __m128d = float64x2_t;
using __m128 = float32x4_t;

inline __m128d _mm_set1_pd(double v) { return vdupq_n_f64(v); }
inline __m128d _mm_set_pd(double high, double low) { return vsetq_lane_f64(high, vdupq_n_f64(low), 1); }
inline __m128d _mm_loadu_pd(const double* p) { return vld1q_f64(p); }
inline void _mm_storeu_pd(double* p, __m128d v) { vst1q_f64(p, v); }
inline __m128d _mm_add_pd(__m128d a, __m128d b) { return vaddq_f64(a, b); }
inline __m128d _mm_sub_pd(__m128d a, __m128d b) { return vsubq_f64(a, b); }
inline __m128d _mm_unpacklo_pd(__m128d a, __m128d b) { return vzip1q_f64(a, b); }
inline __m128d _mm_unpackhi_pd(__m128d a, __m128d b) { return vzip2q_f64(a, b); }

inline __m128 _mm_loadu_ps(const float* p) { return vld1q_f32(p); }
inline __m128 _mm_unpacklo_ps(__m128 a, __m128 b) { return vzip1q_f32(a, b); }
inline __m128 _mm_unpackhi_ps(__m128 a, __m128 b) { return vzip2q_f32(a, b); }
/*! \brief (b[2], b[3], a[2], a[3]) */
inline __m128 _mm_movehl_ps(__m128 a, __m128 b) {
  return vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(b), vreinterpretq_f64_f32(a)));
}
inline __m128d _mm_cvtps_pd(__m128 v) { return vcvt_f64_f32(vget_low_f32(v)); }

}  // namespace Falcata

#else

#define FALCATA_SSE2_NEON 0

#endif

#endif  // FALCATA_INCLUDE_FALCATA_UTILS_SSE2_NEON_H_
