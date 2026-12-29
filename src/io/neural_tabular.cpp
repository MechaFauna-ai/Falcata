/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "neural_tabular.hpp"

#include <Falcata/utils/deadline_clock.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#ifdef USE_CUDA
#include "cuda/cuda_neural_tabular.hpp"
#endif
#ifdef USE_METAL
#include "metal/metal_neural_tabular.hpp"
#endif

namespace Falcata {

namespace {

constexpr float kTwoPiF = 6.28318530717958647692f;
constexpr float kRmsEps = 1e-5f;
constexpr float kGradClipNorm = 1.0f;
constexpr int32_t kMaxCatVocab = 128;

inline uint64_t SplitMix64NT(uint64_t* state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

inline float RandUniform01NT(uint64_t* state) {
  const uint64_t u = SplitMix64NT(state) >> 11;
  return static_cast<float>((static_cast<double>(u) + 0.5) * (1.0 / 9007199254740992.0));
}

inline float RandNormalNT(uint64_t* state) {
  const float u1 = std::max(1e-7f, RandUniform01NT(state));
  const float u2 = RandUniform01NT(state);
  return std::sqrt(-2.0f * std::log(u1)) * std::cos(kTwoPiF * u2);
}

inline float FastInvNormCDF(double p) {
  // Acklam's rational approximation clamped to [-3.0, 3.0].
  if (p <= 0.0013499) return -3.0f;
  if (p >= 0.9986501) return 3.0f;
  static constexpr double a[6] = {
      -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
      1.383577518672690e+02,  -3.066479806614716e+01, 2.506628277459239e+00};
  static constexpr double b[5] = {
      -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
      6.680131188771972e+01,  -1.328068155288572e+01};
  static constexpr double c[6] = {
      -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
      -2.549732539343734e+00, 4.374664141464968e+00,  2.938163982698783e+00};
  static constexpr double d[4] = {
      7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00};
  constexpr double p_low = 0.02425;
  constexpr double p_high = 1.0 - p_low;
  double x = 0.0;
  if (p < p_low) {
    const double q = std::sqrt(-2.0 * std::log(p));
    x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
  } else if (p <= p_high) {
    const double q = p - 0.5;
    const double r = q * q;
    x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
  } else {
    const double q = std::sqrt(-2.0 * std::log(1.0 - p));
    x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
  }
  if (x < -3.0) x = -3.0;
  if (x > 3.0) x = 3.0;
  return static_cast<float>(x);
}

inline float ApplyRankGaussScalar(const NeuralTabularFoldModel& fold, int32_t j, float x) {
  if (!std::isfinite(x)) return 0.0f;
  const int32_t lo = fold.rg_offsets[static_cast<size_t>(j)];
  const int32_t hi = fold.rg_offsets[static_cast<size_t>(j + 1)];
  const int32_t nk = hi - lo;
  if (nk <= 0) return 0.0f;
  if (nk == 1) return 0.0f;
  const float* kx = fold.rg_knots.data() + lo;
  const float* kz = fold.rg_zvals.data() + lo;
  if (x <= kx[0]) return kz[0];
  if (x >= kx[nk - 1]) return kz[nk - 1];
  int32_t l = 0, r = nk - 1;
  while (l + 1 < r) {
    const int32_t mid = l + ((r - l) >> 1);
    if (kx[mid] <= x) {
      l = mid;
    } else {
      r = mid;
    }
  }
  const double dx = static_cast<double>(kx[r]) - static_cast<double>(kx[l]);
  const double t = (dx > 0.0 && std::isfinite(dx))
                       ? ((static_cast<double>(x) - static_cast<double>(kx[l])) / dx)
                       : 0.0;
  const double z = static_cast<double>(kz[l]) + t * (static_cast<double>(kz[r]) - static_cast<double>(kz[l]));
  return std::isfinite(z) ? static_cast<float>(z) : 0.0f;
}

inline int32_t LookupCatVocabIdx(const NeuralTabularFoldModel& fold, int32_t c, int32_t raw_code) {
  if (raw_code < 0) return 0;
  const int32_t lo = fold.cat_vocab_offsets[static_cast<size_t>(c)];
  const int32_t hi = fold.cat_vocab_offsets[static_cast<size_t>(c + 1)];
  int32_t l = lo, r = hi;
  while (l < r) {
    const int32_t mid = l + ((r - l) >> 1);
    if (fold.cat_vocab_keys[static_cast<size_t>(mid)] < raw_code) {
      l = mid + 1;
    } else {
      r = mid;
    }
  }
  return (l < hi && fold.cat_vocab_keys[static_cast<size_t>(l)] == raw_code) ? (1 + (l - lo)) : 0;
}

void FitFoldPreproc(const float* X_num,
                    int32_t n_num,
                    const int32_t* X_cat,
                    int32_t n_cat,
                    const std::vector<int64_t>& tr_rows,
                    NeuralTabularFoldModel* fold) {
  const int64_t n_tr = static_cast<int64_t>(tr_rows.size());
  fold->n_num = n_num;
  fold->rg_offsets.assign(1, 0);
  fold->rg_knots.clear();
  fold->rg_zvals.clear();
  fold->na_cols.clear();

  constexpr int64_t kMaxQuantSample = 50000;
  const int64_t step = (n_tr > kMaxQuantSample) ? (n_tr / kMaxQuantSample) : 1;
  std::vector<float> vals;
  vals.reserve(static_cast<size_t>(std::min<int64_t>(n_tr, kMaxQuantSample + 1)));

  for (int32_t j = 0; j < n_num; ++j) {
    vals.clear();
    int64_t na_cnt = 0;
    int64_t tot_cnt = 0;
    for (int64_t si = 0; si < n_tr; si += step) {
      const int64_t r = tr_rows[static_cast<size_t>(si)];
      const float v = X_num[static_cast<size_t>(r) * static_cast<size_t>(n_num) + static_cast<size_t>(j)];
      ++tot_cnt;
      if (!std::isfinite(v)) {
        ++na_cnt;
      } else {
        vals.push_back(v);
      }
    }
    const double na_rate = (tot_cnt > 0) ? (static_cast<double>(na_cnt) / static_cast<double>(tot_cnt)) : 0.0;
    if (na_rate >= 0.01 && na_rate <= 0.99) {
      fold->na_cols.push_back(j);
    }
    if (vals.size() >= 2) {
      std::sort(vals.begin(), vals.end());
      if (vals.front() < vals.back()) {
        const size_t nv = vals.size();
        const int32_t nk = std::min<int32_t>(NeuralTabularFoldModel::kMaxKnots, static_cast<int32_t>(nv));
        float prev_x = -std::numeric_limits<float>::infinity();
        for (int32_t q = 0; q < nk; ++q) {
          const double u = (nk > 1) ? (static_cast<double>(q) / static_cast<double>(nk - 1)) : 0.5;
          const size_t idx = std::min<size_t>(nv - 1, static_cast<size_t>(std::llround(u * static_cast<double>(nv - 1))));
          const float kx = vals[idx];
          if (kx > prev_x) {
            const double p_mid = (static_cast<double>(idx) + 0.5) / static_cast<double>(nv);
            fold->rg_knots.push_back(kx);
            fold->rg_zvals.push_back(FastInvNormCDF(p_mid));
            prev_x = kx;
          }
        }
      }
    }
    fold->rg_offsets.push_back(static_cast<int32_t>(fold->rg_knots.size()));
  }

  // Fit categorical vocabularies (top <= 128 levels with count >= 3; code 0 reserved for missing/rare/OOV).
  fold->n_cat = n_cat;
  fold->cat_vocab_offsets.assign(1, 0);
  fold->cat_vocab_keys.clear();
  fold->cat_emb_dims.assign(static_cast<size_t>(n_cat), 0);
  fold->cat_emb_offsets.assign(1, 0);
  fold->total_cat_emb_dim = 0;

  std::vector<int32_t> codes;
  codes.reserve(static_cast<size_t>(n_tr));
  for (int32_t c = 0; c < n_cat; ++c) {
    codes.clear();
    for (int64_t r : tr_rows) {
      const int32_t v = X_cat[static_cast<size_t>(r) * static_cast<size_t>(n_cat) + static_cast<size_t>(c)];
      if (v >= 0) codes.push_back(v);
    }
    std::sort(codes.begin(), codes.end());
    std::vector<std::pair<int32_t, int64_t>> freqs;
    for (size_t i = 0; i < codes.size();) {
      const int32_t key = codes[i];
      size_t j = i + 1;
      while (j < codes.size() && codes[j] == key) ++j;
      const int64_t cnt = static_cast<int64_t>(j - i);
      if (cnt >= 3) freqs.emplace_back(key, cnt);
      i = j;
    }
    std::sort(freqs.begin(), freqs.end(),
              [](const std::pair<int32_t, int64_t>& a, const std::pair<int32_t, int64_t>& b) {
                return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
              });
    if (static_cast<int32_t>(freqs.size()) > kMaxCatVocab) {
      freqs.resize(static_cast<size_t>(kMaxCatVocab));
    }
    std::vector<int32_t> keys;
    keys.reserve(freqs.size());
    for (const auto& kv : freqs) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    for (int32_t k : keys) fold->cat_vocab_keys.push_back(k);
    fold->cat_vocab_offsets.push_back(static_cast<int32_t>(fold->cat_vocab_keys.size()));

    const int32_t V = static_cast<int32_t>(keys.size());
    const int32_t d_c = (V > 0) ? std::min<int32_t>(8, std::max<int32_t>(2, static_cast<int32_t>(std::lround(1.6 * std::sqrt(static_cast<double>(V)))))) : 0;
    fold->cat_emb_dims[static_cast<size_t>(c)] = d_c;
    fold->total_cat_emb_dim += d_c;
    const int64_t prev_off = static_cast<int64_t>(fold->cat_emb_offsets.back());
    const int64_t next_off = prev_off + static_cast<int64_t>(V + 1) * static_cast<int64_t>(d_c);
    if (next_off > static_cast<int64_t>(NeuralTabularModelData::kMaxVecElems)) {
      Log::Fatal("FLC_NeuralTabularFitCV: categorical embedding table exceeds maximum capacity");
    }
    fold->cat_emb_offsets.push_back(static_cast<int32_t>(next_off));
  }
  // Guarantee d_in >= 1 even when n_num == 0 and every categorical level is missing/rare (< 3 occurrences):
  // allocate a 2-dim embedding for bucket 0 (missing/rare/OOV) on categorical column 0.
  if (n_num == 0 && fold->total_cat_emb_dim == 0 && n_cat > 0) {
    fold->cat_emb_dims[0] = 2;
    fold->total_cat_emb_dim = 2;
    int64_t cur = 0;
    fold->cat_emb_offsets[0] = 0;
    for (int32_t c = 0; c < n_cat; ++c) {
      const int32_t V = fold->cat_vocab_offsets[static_cast<size_t>(c + 1)] - fold->cat_vocab_offsets[static_cast<size_t>(c)];
      cur += static_cast<int64_t>(V + 1) * static_cast<int64_t>(fold->cat_emb_dims[static_cast<size_t>(c)]);
      fold->cat_emb_offsets[static_cast<size_t>(c + 1)] = static_cast<int32_t>(cur);
    }
  }
}

void PreprocessRowsForFold(const NeuralTabularFoldModel& fold,
                           const float* X_num,
                           int32_t n_num,
                           const int32_t* X_cat,
                           int32_t n_cat,
                           const std::vector<int64_t>* row_indices,
                           int64_t n_out,
                           int nthreads,
                           std::vector<float>* x_rg,
                           std::vector<float>* x_na,
                           std::vector<int32_t>* x_cat_mapped) {
  (void)nthreads;
  const int32_t n_na = static_cast<int32_t>(fold.na_cols.size());
  x_rg->assign(static_cast<size_t>(n_out) * static_cast<size_t>(n_num), 0.0f);
  x_na->assign(static_cast<size_t>(n_out) * static_cast<size_t>(n_na), 0.0f);
  x_cat_mapped->assign(static_cast<size_t>(n_out) * static_cast<size_t>(n_cat), 0);

  const int nt = (n_out >= 512) ? std::max(1, nthreads) : 1;
  (void)nt;
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t i = 0; i < n_out; ++i) {
    OMP_LOOP_EX_BEGIN();
    const int64_t r = (row_indices != nullptr) ? (*row_indices)[static_cast<size_t>(i)] : i;
    if (n_num > 0) {
      const float* src = X_num + static_cast<size_t>(r) * static_cast<size_t>(n_num);
      float* dst = x_rg->data() + static_cast<size_t>(i) * static_cast<size_t>(n_num);
      for (int32_t j = 0; j < n_num; ++j) {
        dst[j] = ApplyRankGaussScalar(fold, j, src[j]);
      }
      if (n_na > 0) {
        float* na_dst = x_na->data() + static_cast<size_t>(i) * static_cast<size_t>(n_na);
        for (int32_t q = 0; q < n_na; ++q) {
          na_dst[q] = std::isfinite(src[fold.na_cols[static_cast<size_t>(q)]]) ? 0.0f : 1.0f;
        }
      }
    }
    if (n_cat > 0) {
      const int32_t* csrc = X_cat + static_cast<size_t>(r) * static_cast<size_t>(n_cat);
      int32_t* cdst = x_cat_mapped->data() + static_cast<size_t>(i) * static_cast<size_t>(n_cat);
      for (int32_t c = 0; c < n_cat; ++c) {
        cdst[c] = LookupCatVocabIdx(fold, c, csrc[c]);
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

void InitFoldWeights(const NeuralTabularTrainConfig& cfg,
                     const std::vector<float>& y_tr_raw,
                     uint64_t seed,
                     NeuralTabularFoldModel* fold) {
  const int32_t n_num = fold->n_num;
  const int32_t n_na = static_cast<int32_t>(fold->na_cols.size());
  const int32_t m_freq = (n_num == 0) ? 0 : ((n_num <= 64) ? 4 : ((n_num <= 128) ? 2 : 0));
  const int64_t d_in64 = static_cast<int64_t>(n_num)
                         + static_cast<int64_t>(n_num) * 2LL * static_cast<int64_t>(m_freq)
                         + static_cast<int64_t>(n_na)
                         + static_cast<int64_t>(fold->total_cat_emb_dim);
  if (d_in64 < 1 || d_in64 > static_cast<int64_t>(NeuralTabularModelData::kMaxDIn)) {
    Log::Fatal("FLC_NeuralTabularFitCV: effective neural input width %" PRId64 " must lie in [1, %d]",
               d_in64, NeuralTabularModelData::kMaxDIn);
  }
  const int32_t d_in = static_cast<int32_t>(d_in64);
  const int32_t H = fold->hidden_dim;
  const int32_t K = fold->k_members;
  const int32_t C = fold->c_out;
  if (static_cast<size_t>(d_in) * static_cast<size_t>(H) > NeuralTabularModelData::kMaxVecElems ||
      static_cast<size_t>(K) * static_cast<size_t>(d_in) > NeuralTabularModelData::kMaxVecElems) {
    Log::Fatal("FLC_NeuralTabularFitCV: layer 0 tensor size exceeds serialization limit");
  }

  fold->m_freq = m_freq;
  fold->d_in = d_in;

  uint64_t rng = seed ^ 0x9e3779b97f4a7c15ULL;
  fold->plr_freq.resize(static_cast<size_t>(n_num) * static_cast<size_t>(m_freq));
  for (float& v : fold->plr_freq) v = 0.1f * RandNormalNT(&rng);

  fold->cat_emb_weights.resize(static_cast<size_t>(fold->cat_emb_offsets.back()));
  for (float& v : fold->cat_emb_weights) v = 0.1f * RandNormalNT(&rng);

  auto init_mat = [&](std::vector<float>* W, int32_t fan_in, int32_t fan_out, float gain) {
    W->resize(static_cast<size_t>(fan_in) * static_cast<size_t>(fan_out));
    const float bound = gain * std::sqrt(3.0f / static_cast<float>(std::max<int32_t>(1, fan_in)));
    for (float& v : *W) v = (2.0f * RandUniform01NT(&rng) - 1.0f) * bound;
  };
  init_mat(&fold->W0, d_in, H, 1.0f);
  init_mat(&fold->W1, H, H, 0.7f);
  init_mat(&fold->W2, H, H, 0.7f);

  fold->R0.resize(static_cast<size_t>(K) * static_cast<size_t>(d_in));
  for (float& v : fold->R0) v = 1.0f + 0.5f * RandNormalNT(&rng);
  fold->R1.resize(static_cast<size_t>(K) * static_cast<size_t>(H));
  for (float& v : fold->R1) v = 1.0f + 0.1f * RandNormalNT(&rng);
  fold->R2.resize(static_cast<size_t>(K) * static_cast<size_t>(H));
  for (float& v : fold->R2) v = 1.0f + 0.1f * RandNormalNT(&rng);

  fold->b0.assign(static_cast<size_t>(K) * static_cast<size_t>(H), 0.0f);
  fold->b1.assign(static_cast<size_t>(K) * static_cast<size_t>(H), 0.0f);
  fold->b2.assign(static_cast<size_t>(K) * static_cast<size_t>(H), 0.0f);
  fold->gamma0.assign(static_cast<size_t>(H), 1.0f);
  fold->gamma1.assign(static_cast<size_t>(H), 1.0f);
  fold->gamma2.assign(static_cast<size_t>(H), 1.0f);

  fold->W_out.resize(static_cast<size_t>(K) * static_cast<size_t>(H) * static_cast<size_t>(C));
  const float sd_out = 0.02f / std::sqrt(static_cast<float>(std::max<int32_t>(1, H)));
  for (float& v : fold->W_out) v = sd_out * RandNormalNT(&rng);

  fold->b_out.assign(static_cast<size_t>(K) * static_cast<size_t>(C), 0.0f);
  if (cfg.task == 1 && !y_tr_raw.empty()) {
    double pos = 0.0;
    for (float yv : y_tr_raw) pos += (yv > 0.5f) ? 1.0 : 0.0;
    const double p = std::max(1e-5, std::min(1.0 - 1e-5, pos / static_cast<double>(y_tr_raw.size())));
    const float logit_p = static_cast<float>(std::log(p / (1.0 - p)));
    for (int32_t k = 0; k < K; ++k) fold->b_out[static_cast<size_t>(k)] = logit_p;
  } else if (cfg.task == 2 && !y_tr_raw.empty()) {
    std::vector<double> cnt(static_cast<size_t>(C), 1.0);
    double tot = static_cast<double>(C);
    for (float yv : y_tr_raw) {
      const int32_t ci = static_cast<int32_t>(yv);
      if (ci >= 0 && ci < C) {
        cnt[static_cast<size_t>(ci)] += 1.0;
        tot += 1.0;
      }
    }
    double mean_lp = 0.0;
    std::vector<double> lp(static_cast<size_t>(C), 0.0);
    for (int32_t c = 0; c < C; ++c) {
      lp[static_cast<size_t>(c)] = std::log(cnt[static_cast<size_t>(c)] / tot);
      mean_lp += lp[static_cast<size_t>(c)];
    }
    mean_lp /= static_cast<double>(C);
    for (int32_t k = 0; k < K; ++k) {
      for (int32_t c = 0; c < C; ++c) {
        fold->b_out[static_cast<size_t>(k) * static_cast<size_t>(C) + static_cast<size_t>(c)] =
            static_cast<float>(lp[static_cast<size_t>(c)] - mean_lp);
      }
    }
  }
}

// CPU GEMM helpers (row-major FP32, OpenMP parallel over outer dimension).
void CpuGemmNN(const float* A, const float* B, float* C, int M, int N, int K, int nt) {
  (void)nt;
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(nt) schedule(static)
  for (int i = 0; i < M; ++i) {
    OMP_LOOP_EX_BEGIN();
    float* ci = C + static_cast<size_t>(i) * static_cast<size_t>(N);
    std::fill(ci, ci + N, 0.0f);
    const float* ai = A + static_cast<size_t>(i) * static_cast<size_t>(K);
    for (int k = 0; k < K; ++k) {
      const float a = ai[k];
      const float* bk = B + static_cast<size_t>(k) * static_cast<size_t>(N);
      for (int j = 0; j < N; ++j) {
        ci[j] += a * bk[j];
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

void CpuGemmTN(const float* A, const float* B, float* C, int M, int N, int K, int nt) {
  // C[M, N] = A^T[M, K] @ B[K, N], where A is [K, M]
  (void)nt;
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(nt) schedule(static)
  for (int i = 0; i < M; ++i) {
    OMP_LOOP_EX_BEGIN();
    float* ci = C + static_cast<size_t>(i) * static_cast<size_t>(N);
    std::fill(ci, ci + N, 0.0f);
    for (int k = 0; k < K; ++k) {
      const float a = A[static_cast<size_t>(k) * static_cast<size_t>(M) + static_cast<size_t>(i)];
      const float* bk = B + static_cast<size_t>(k) * static_cast<size_t>(N);
      for (int j = 0; j < N; ++j) {
        ci[j] += a * bk[j];
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

void CpuGemmNT(const float* A, const float* B, float* C, int M, int N, int K, int nt) {
  // C[M, N] = A[M, K] @ B^T[K, N], where B is [N, K]
  (void)nt;
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(nt) schedule(static)
  for (int i = 0; i < M; ++i) {
    OMP_LOOP_EX_BEGIN();
    const float* ai = A + static_cast<size_t>(i) * static_cast<size_t>(K);
    float* ci = C + static_cast<size_t>(i) * static_cast<size_t>(N);
    for (int j = 0; j < N; ++j) {
      const float* bj = B + static_cast<size_t>(j) * static_cast<size_t>(K);
      float s = 0.0f;
      for (int k = 0; k < K; ++k) s += ai[k] * bj[k];
      ci[j] = s;
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

struct CpuTrainBufs {
  std::vector<float> x_in, xs0, pre0, irms0, norm0, mask0, h0;
  std::vector<float> xs1, pre1, irms1, norm1, mask1, h1;
  std::vector<float> xs2, pre2, irms2, norm2, mask2, h2;
  std::vector<float> logits;
  std::vector<float> dlogits, dh2, dnorm2, dpre2, dxs2, dh1, dnorm1, dpre1, dxs1, dh0, dnorm0, dpre0, dxs0, dx_in;

  // Gradients & AdamW moments
  std::vector<float> g_plr, g_emb, g_R0, g_W0, g_b0, g_g0, g_R1, g_W1, g_b1, g_g1, g_R2, g_W2, g_b2, g_g2, g_Wo, g_bo;
  std::vector<float> m_plr, m_emb, m_R0, m_W0, m_b0, m_g0, m_R1, m_W1, m_b1, m_g1, m_R2, m_W2, m_b2, m_g2, m_Wo, m_bo;
  std::vector<float> v_plr, v_emb, v_R0, v_W0, v_b0, v_g0, v_R1, v_W1, v_b1, v_g1, v_R2, v_W2, v_b2, v_g2, v_Wo, v_bo;
};

void PredictFoldCPU(const NeuralTabularFoldModel& fold,
                    const float* x_rg,
                    const float* x_na,
                    const int32_t* x_cat,
                    int64_t n_rows,
                    int32_t task,
                    int nthreads,
                    std::vector<double>* out_pred) {
  const int32_t n_num = fold.n_num;
  const int32_t n_na = static_cast<int32_t>(fold.na_cols.size());
  const int32_t n_cat = fold.n_cat;
  const int32_t m_freq = fold.m_freq;
  const int32_t d_in = fold.d_in;
  const int32_t H = fold.hidden_dim;
  const int32_t K = fold.k_members;
  const int32_t C = fold.c_out;
  const float scale_num = 1.0f / std::sqrt(1.0f + 2.0f * static_cast<float>(m_freq));
  const int32_t na_off = n_num + n_num * 2 * m_freq;
  const int32_t cat_base_off = na_off + n_na;
  std::vector<int32_t> cat_in_off(static_cast<size_t>(n_cat), 0);
  {
    int32_t cur = cat_base_off;
    for (int32_t c = 0; c < n_cat; ++c) {
      cat_in_off[static_cast<size_t>(c)] = cur;
      cur += fold.cat_emb_dims[static_cast<size_t>(c)];
    }
  }

  out_pred->assign(static_cast<size_t>(n_rows) * static_cast<size_t>(C), 0.0);
  if (n_rows == 0) return;

  const int64_t chunk = 256;
  const int nt = std::max(1, nthreads);
  std::vector<float> x_in, xs0, pre0, h0, xs1, pre1, h1, xs2, pre2, h2;

  for (int64_t r0 = 0; r0 < n_rows; r0 += chunk) {
    const int B = static_cast<int>(std::min<int64_t>(chunk, n_rows - r0));
    const int KB = K * B;
    x_in.assign(static_cast<size_t>(B) * static_cast<size_t>(d_in), 0.0f);
    for (int b = 0; b < B; ++b) {
      const int64_t r = r0 + b;
      float* xi = x_in.data() + static_cast<size_t>(b) * static_cast<size_t>(d_in);
      if (n_num > 0) {
        const float* rg = x_rg + static_cast<size_t>(r) * static_cast<size_t>(n_num);
        for (int32_t j = 0; j < n_num; ++j) {
          const float xv = rg[j];
          xi[j] = xv * scale_num;
          for (int32_t f = 0; f < m_freq; ++f) {
            const float th = kTwoPiF * fold.plr_freq[static_cast<size_t>(j) * static_cast<size_t>(m_freq) + static_cast<size_t>(f)] * xv;
            const int32_t col = n_num + (j * m_freq + f) * 2;
            xi[col] = std::sin(th) * scale_num;
            xi[col + 1] = std::cos(th) * scale_num;
          }
        }
      }
      if (n_na > 0) {
        const float* na = x_na + static_cast<size_t>(r) * static_cast<size_t>(n_na);
        for (int32_t q = 0; q < n_na; ++q) xi[na_off + q] = na[q];
      }
      for (int32_t c = 0; c < n_cat; ++c) {
        const int32_t dc = fold.cat_emb_dims[static_cast<size_t>(c)];
        if (dc <= 0) continue;
        const int32_t idx = x_cat[static_cast<size_t>(r) * static_cast<size_t>(n_cat) + static_cast<size_t>(c)];
        const float* e = fold.cat_emb_weights.data() + fold.cat_emb_offsets[static_cast<size_t>(c)] + idx * dc;
        std::memcpy(xi + cat_in_off[static_cast<size_t>(c)], e, static_cast<size_t>(dc) * sizeof(float));
      }
    }

    auto apply_rms_silu = [&](const std::vector<float>& pre, const std::vector<float>& bias,
                              const std::vector<float>& gamma, const std::vector<float>* residual,
                              std::vector<float>* out) {
      out->resize(static_cast<size_t>(KB) * static_cast<size_t>(H));
      for (int kb = 0; kb < KB; ++kb) {
        const int k = kb / B;
        const float* p = pre.data() + static_cast<size_t>(kb) * static_cast<size_t>(H);
        const float* bk = bias.data() + static_cast<size_t>(k) * static_cast<size_t>(H);
        float* o = out->data() + static_cast<size_t>(kb) * static_cast<size_t>(H);
        float msq = 0.0f;
        for (int h = 0; h < H; ++h) {
          const float v = p[h] + bk[h];
          o[h] = v;
          msq += v * v;
        }
        const float irms = 1.0f / std::sqrt(msq / static_cast<float>(H) + kRmsEps);
        const float* res = (residual != nullptr) ? (residual->data() + static_cast<size_t>(kb) * static_cast<size_t>(H)) : nullptr;
        for (int h = 0; h < H; ++h) {
          const float z = o[h] * irms * gamma[static_cast<size_t>(h)];
          const float s = 1.0f / (1.0f + std::exp(-z));
          const float act = z * s;
          o[h] = (res != nullptr) ? (res[h] + act) : act;
        }
      }
    };

    // Layer 0
    xs0.resize(static_cast<size_t>(KB) * static_cast<size_t>(d_in));
    for (int k = 0; k < K; ++k) {
      const float* Rk = fold.R0.data() + static_cast<size_t>(k) * static_cast<size_t>(d_in);
      for (int b = 0; b < B; ++b) {
        const float* xi = x_in.data() + static_cast<size_t>(b) * static_cast<size_t>(d_in);
        float* dst = xs0.data() + static_cast<size_t>(k * B + b) * static_cast<size_t>(d_in);
        for (int j = 0; j < d_in; ++j) dst[j] = xi[j] * Rk[j];
      }
    }
    pre0.resize(static_cast<size_t>(KB) * static_cast<size_t>(H));
    CpuGemmNN(xs0.data(), fold.W0.data(), pre0.data(), KB, H, d_in, nt);
    apply_rms_silu(pre0, fold.b0, fold.gamma0, nullptr, &h0);

    // Layer 1 (residual)
    xs1.resize(static_cast<size_t>(KB) * static_cast<size_t>(H));
    for (int k = 0; k < K; ++k) {
      const float* Rk = fold.R1.data() + static_cast<size_t>(k) * static_cast<size_t>(H);
      for (int b = 0; b < B; ++b) {
        const float* hi = h0.data() + static_cast<size_t>(k * B + b) * static_cast<size_t>(H);
        float* dst = xs1.data() + static_cast<size_t>(k * B + b) * static_cast<size_t>(H);
        for (int h = 0; h < H; ++h) dst[h] = hi[h] * Rk[h];
      }
    }
    pre1.resize(static_cast<size_t>(KB) * static_cast<size_t>(H));
    CpuGemmNN(xs1.data(), fold.W1.data(), pre1.data(), KB, H, H, nt);
    apply_rms_silu(pre1, fold.b1, fold.gamma1, &h0, &h1);

    // Layer 2 (residual)
    xs2.resize(static_cast<size_t>(KB) * static_cast<size_t>(H));
    for (int k = 0; k < K; ++k) {
      const float* Rk = fold.R2.data() + static_cast<size_t>(k) * static_cast<size_t>(H);
      for (int b = 0; b < B; ++b) {
        const float* hi = h1.data() + static_cast<size_t>(k * B + b) * static_cast<size_t>(H);
        float* dst = xs2.data() + static_cast<size_t>(k * B + b) * static_cast<size_t>(H);
        for (int h = 0; h < H; ++h) dst[h] = hi[h] * Rk[h];
      }
    }
    pre2.resize(static_cast<size_t>(KB) * static_cast<size_t>(H));
    CpuGemmNN(xs2.data(), fold.W2.data(), pre2.data(), KB, H, H, nt);
    apply_rms_silu(pre2, fold.b2, fold.gamma2, &h1, &h2);

    // Per-member output head & ensemble averaging across K members
    const double inv_K = 1.0 / static_cast<double>(K);
    std::vector<double> tmp_c(static_cast<size_t>(C), 0.0);
    for (int b = 0; b < B; ++b) {
      double* out_r = out_pred->data() + static_cast<size_t>(r0 + b) * static_cast<size_t>(C);
      if (task == 0) {
        double sum = 0.0;
        for (int k = 0; k < K; ++k) {
          const float* hk = h2.data() + static_cast<size_t>(k * B + b) * static_cast<size_t>(H);
          const float* wk = fold.W_out.data() + static_cast<size_t>(k) * static_cast<size_t>(H);
          double z = static_cast<double>(fold.b_out[static_cast<size_t>(k)]);
          for (int h = 0; h < H; ++h) z += static_cast<double>(hk[h]) * static_cast<double>(wk[h]);
          sum += z * static_cast<double>(fold.y_std) + static_cast<double>(fold.y_mean);
        }
        out_r[0] = sum * inv_K;
      } else if (task == 1) {
        double p_sum = 0.0;
        for (int k = 0; k < K; ++k) {
          const float* hk = h2.data() + static_cast<size_t>(k * B + b) * static_cast<size_t>(H);
          const float* wk = fold.W_out.data() + static_cast<size_t>(k) * static_cast<size_t>(H);
          double z = static_cast<double>(fold.b_out[static_cast<size_t>(k)]);
          for (int h = 0; h < H; ++h) z += static_cast<double>(hk[h]) * static_cast<double>(wk[h]);
          const double p = (z >= 0.0) ? (1.0 / (1.0 + std::exp(-z))) : (std::exp(z) / (1.0 + std::exp(z)));
          p_sum += p;
        }
        out_r[0] = p_sum * inv_K;  // averaged probability in (0, 1)
      } else {
        std::fill(out_r, out_r + C, 0.0);
        for (int k = 0; k < K; ++k) {
          const float* hk = h2.data() + static_cast<size_t>(k * B + b) * static_cast<size_t>(H);
          const float* wk = fold.W_out.data() + static_cast<size_t>(k) * static_cast<size_t>(H) * static_cast<size_t>(C);
          const float* bk = fold.b_out.data() + static_cast<size_t>(k) * static_cast<size_t>(C);
          double mx = -std::numeric_limits<double>::infinity();
          for (int c = 0; c < C; ++c) {
            double z = static_cast<double>(bk[c]);
            for (int h = 0; h < H; ++h) z += static_cast<double>(hk[h]) * static_cast<double>(wk[static_cast<size_t>(h) * static_cast<size_t>(C) + static_cast<size_t>(c)]);
            tmp_c[static_cast<size_t>(c)] = z;
            if (z > mx) mx = z;
          }
          double esum = 0.0;
          for (int c = 0; c < C; ++c) {
            tmp_c[static_cast<size_t>(c)] = std::exp(tmp_c[static_cast<size_t>(c)] - mx);
            esum += tmp_c[static_cast<size_t>(c)];
          }
          const double inv_e = inv_K / esum;
          for (int c = 0; c < C; ++c) out_r[c] += tmp_c[static_cast<size_t>(c)] * inv_e;
        }
      }
    }
  }
}

inline float HashDropoutMaskHost(uint64_t seed, uint64_t idx, float drop_p, float keep_scale) {
  if (drop_p <= 0.0f) return 1.0f;
  uint64_t z = (seed ^ (idx * 0x9e3779b97f4a7c15ULL)) + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z ^= (z >> 31);
  const float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
  return (u < drop_p) ? 0.0f : keep_scale;
}

double ComputeEvalLossFromProbOrReg(const std::vector<double>& preds,
                                    const double* y_va,
                                    int64_t n_va,
                                    int32_t task,
                                    int32_t C) {
  if (n_va <= 0) return 0.0;
  double loss = 0.0;
  if (task == 0) {
    for (int64_t i = 0; i < n_va; ++i) {
      const double pv = preds[static_cast<size_t>(i)];
      if (!std::isfinite(pv)) return std::numeric_limits<double>::quiet_NaN();
      const double d = pv - y_va[i];
      if (!std::isfinite(d)) return std::numeric_limits<double>::quiet_NaN();
      loss += d * d;
    }
    const double rmse = std::sqrt(loss / static_cast<double>(n_va));
    return std::isfinite(rmse) ? rmse : std::numeric_limits<double>::quiet_NaN();
  } else if (task == 1) {
    for (int64_t i = 0; i < n_va; ++i) {
      const double raw_p = preds[static_cast<size_t>(i)];
      if (!std::isfinite(raw_p)) return std::numeric_limits<double>::quiet_NaN();
      const double p = std::max(1e-7, std::min(1.0 - 1e-7, raw_p));
      const double yv = (y_va[i] > 0.0) ? 1.0 : 0.0;
      loss += -(yv * std::log(p) + (1.0 - yv) * std::log(1.0 - p));
    }
    return std::isfinite(loss) ? (loss / static_cast<double>(n_va)) : std::numeric_limits<double>::quiet_NaN();
  } else {
    for (int64_t i = 0; i < n_va; ++i) {
      const double* pr = preds.data() + static_cast<size_t>(i) * static_cast<size_t>(C);
      double row_sum = 0.0;
      for (int32_t c = 0; c < C; ++c) {
        if (!std::isfinite(pr[c]) || pr[c] < 0.0) return std::numeric_limits<double>::quiet_NaN();
        row_sum += pr[c];
      }
      if (!std::isfinite(row_sum) || !(row_sum > 0.0)) return std::numeric_limits<double>::quiet_NaN();
      const int32_t cls = static_cast<int32_t>(y_va[i]);
      const double p = std::max(1e-7, std::min(1.0 - 1e-7, pr[cls]));
      loss += -std::log(p);
    }
    return std::isfinite(loss) ? (loss / static_cast<double>(n_va)) : std::numeric_limits<double>::quiet_NaN();
  }
}

void ProbToRawMargins(const std::vector<double>& prob_or_reg,
                      int64_t n_rows,
                      int32_t task,
                      int32_t C,
                      double* out_raw) {
  if (task == 0) {
    for (int64_t i = 0; i < n_rows; ++i) {
      const double v = prob_or_reg[static_cast<size_t>(i)];
      if (!std::isfinite(v)) Log::Fatal("NeuralTabular: non-finite regression prediction encountered");
      out_raw[i] = v;
    }
  } else if (task == 1) {
    for (int64_t i = 0; i < n_rows; ++i) {
      const double raw_p = prob_or_reg[static_cast<size_t>(i)];
      if (!std::isfinite(raw_p)) Log::Fatal("NeuralTabular: non-finite binary probability encountered");
      const double p = std::max(1e-7, std::min(1.0 - 1e-7, raw_p));
      out_raw[i] = std::log(p / (1.0 - p));
    }
  } else {
    for (int64_t i = 0; i < n_rows; ++i) {
      const double* pr = prob_or_reg.data() + static_cast<size_t>(i) * static_cast<size_t>(C);
      double* dst = out_raw + static_cast<size_t>(i) * static_cast<size_t>(C);
      double mean_lp = 0.0;
      for (int32_t c = 0; c < C; ++c) {
        if (!std::isfinite(pr[c])) Log::Fatal("NeuralTabular: non-finite multiclass probability encountered");
        const double p = std::max(1e-7, std::min(1.0 - 1e-7, pr[c]));
        dst[c] = std::log(p);
        mean_lp += dst[c];
      }
      mean_lp /= static_cast<double>(C);
      for (int32_t c = 0; c < C; ++c) dst[c] -= mean_lp;
    }
  }
}

void FitFoldCPU(const float* x_rg_tr,
                const float* x_na_tr,
                const int32_t* x_cat_tr,
                const float* y_tr_scaled,
                int64_t n_tr,
                const float* x_rg_va,
                const float* x_na_va,
                const int32_t* x_cat_va,
                const double* y_va_raw,
                int64_t n_va,
                const NeuralTabularTrainConfig& cfg,
                uint64_t fold_seed,
                int nthreads,
                NeuralTabularFoldModel* fold,
                std::vector<double>* out_va_prob,
                bool* out_time_limit_reached = nullptr) {
  const bool has_deadline = (cfg.time_limit_sec > 0.0);
  const auto fold_deadline =
      DeadlineNow() +
      std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::duration<double>(std::min(std::max(0.0, cfg.time_limit_sec), 1e9)));
  const int32_t n_num = fold->n_num;
  const int32_t n_na = static_cast<int32_t>(fold->na_cols.size());
  const int32_t n_cat = fold->n_cat;
  const int32_t m_freq = fold->m_freq;
  const int32_t d_in = fold->d_in;
  const int32_t H = fold->hidden_dim;
  const int32_t K = fold->k_members;
  const int32_t C = fold->c_out;
  const float scale_num = 1.0f / std::sqrt(1.0f + 2.0f * static_cast<float>(m_freq));
  const int32_t na_off = n_num + n_num * 2 * m_freq;
  const int32_t cat_base_off = na_off + n_na;
  std::vector<int32_t> cat_in_off(static_cast<size_t>(n_cat), 0);
  {
    int32_t cur = cat_base_off;
    for (int32_t c = 0; c < n_cat; ++c) {
      cat_in_off[static_cast<size_t>(c)] = cur;
      cur += fold->cat_emb_dims[static_cast<size_t>(c)];
    }
  }

  const int32_t batch_size = (n_tr < 1000) ? 64 : ((n_tr < 8000) ? 128 : ((n_tr < 40000) ? 256 : 512));
  const int nt = std::max(1, nthreads);
  const float drop_p = std::max(0.0f, std::min(0.5f, cfg.dropout));
  const float keep_scale = (drop_p > 0.0f) ? (1.0f / (1.0f - drop_p)) : 1.0f;

  CpuTrainBufs b;
  auto init_opt = [](const std::vector<float>& w, std::vector<float>* g, std::vector<float>* m, std::vector<float>* v) {
    g->assign(w.size(), 0.0f);
    m->assign(w.size(), 0.0f);
    v->assign(w.size(), 0.0f);
  };
  init_opt(fold->plr_freq, &b.g_plr, &b.m_plr, &b.v_plr);
  init_opt(fold->cat_emb_weights, &b.g_emb, &b.m_emb, &b.v_emb);
  init_opt(fold->R0, &b.g_R0, &b.m_R0, &b.v_R0);
  init_opt(fold->W0, &b.g_W0, &b.m_W0, &b.v_W0);
  init_opt(fold->b0, &b.g_b0, &b.m_b0, &b.v_b0);
  init_opt(fold->gamma0, &b.g_g0, &b.m_g0, &b.v_g0);
  init_opt(fold->R1, &b.g_R1, &b.m_R1, &b.v_R1);
  init_opt(fold->W1, &b.g_W1, &b.m_W1, &b.v_W1);
  init_opt(fold->b1, &b.g_b1, &b.m_b1, &b.v_b1);
  init_opt(fold->gamma1, &b.g_g1, &b.m_g1, &b.v_g1);
  init_opt(fold->R2, &b.g_R2, &b.m_R2, &b.v_R2);
  init_opt(fold->W2, &b.g_W2, &b.m_W2, &b.v_W2);
  init_opt(fold->b2, &b.g_b2, &b.m_b2, &b.v_b2);
  init_opt(fold->gamma2, &b.g_g2, &b.m_g2, &b.v_g2);
  init_opt(fold->W_out, &b.g_Wo, &b.m_Wo, &b.v_Wo);
  init_opt(fold->b_out, &b.g_bo, &b.m_bo, &b.v_bo);

  // Best-epoch snapshot
  NeuralTabularFoldModel best_snap = *fold;
  std::vector<double> cur_va_pred;
  PredictFoldCPU(*fold, x_rg_va, x_na_va, x_cat_va, n_va, cfg.task, nt, &cur_va_pred);
  double best_loss = ComputeEvalLossFromProbOrReg(cur_va_pred, y_va_raw, n_va, cfg.task, C);
  if (!std::isfinite(best_loss)) {
    Log::Fatal("FLC_NeuralTabularFitCV: initial validation evaluation produced non-finite loss");
  }
  *out_va_prob = cur_va_pred;
  int32_t best_ep = 0;
  int32_t no_improve = 0;

  std::vector<int64_t> perm(static_cast<size_t>(n_tr));
  std::iota(perm.begin(), perm.end(), 0);
  // Separate RNG streams for epoch shuffling and dropout masks (aligned with CUDA backend).
  uint64_t shuffle_rng = fold_seed ^ 0x517cc1b727220a95ULL;
  uint64_t drop_rng = fold_seed ^ 0x243f6a8885a308d3ULL;
  int64_t adam_step = 0;

  const int32_t warmup = std::min<int32_t>(5, std::max<int32_t>(1, cfg.max_epochs / 10));
  bool tl_hit_mid_epoch = false;

  for (int32_t ep = 0; ep < cfg.max_epochs; ++ep) {
    if (has_deadline && DeadlineNow() >= fold_deadline) {
      if (out_time_limit_reached != nullptr) *out_time_limit_reached = true;
      break;
    }
    // Fisher-Yates deterministic shuffle
    for (int64_t i = n_tr - 1; i > 0; --i) {
      const int64_t j = static_cast<int64_t>(SplitMix64NT(&shuffle_rng) % static_cast<uint64_t>(i + 1));
      std::swap(perm[static_cast<size_t>(i)], perm[static_cast<size_t>(j)]);
    }

    float lr = cfg.learning_rate;
    if (ep < warmup) {
      lr *= static_cast<float>(ep + 1) / static_cast<float>(warmup);
    } else {
      const float prog = static_cast<float>(ep - warmup) / static_cast<float>(std::max<int32_t>(1, cfg.max_epochs - warmup));
      lr *= 0.05f + 0.95f * 0.5f * (1.0f + std::cos(3.14159265358979323846f * prog));
    }

    int64_t batch_idx = 0;
    for (int64_t b0_idx = 0; b0_idx < n_tr; b0_idx += batch_size, ++batch_idx) {
      if (has_deadline && (batch_idx & 15) == 0 && DeadlineNow() >= fold_deadline) {
        if (out_time_limit_reached != nullptr) *out_time_limit_reached = true;
        tl_hit_mid_epoch = true;
        break;
      }
      const int B = static_cast<int>(std::min<int64_t>(batch_size, n_tr - b0_idx));
      if (B < 2 && b0_idx > 0) break;  // skip 1-sample trailing batch
      const int KB = K * B;
      ++adam_step;

      // 1) Build x_in [B, d_in]
      b.x_in.assign(static_cast<size_t>(B) * static_cast<size_t>(d_in), 0.0f);
      for (int i = 0; i < B; ++i) {
        const int64_t r = perm[static_cast<size_t>(b0_idx + i)];
        float* xi = b.x_in.data() + static_cast<size_t>(i) * static_cast<size_t>(d_in);
        if (n_num > 0) {
          const float* rg = x_rg_tr + static_cast<size_t>(r) * static_cast<size_t>(n_num);
          for (int32_t j = 0; j < n_num; ++j) {
            const float xv = rg[j];
            xi[j] = xv * scale_num;
            for (int32_t f = 0; f < m_freq; ++f) {
              const float th = kTwoPiF * fold->plr_freq[static_cast<size_t>(j) * static_cast<size_t>(m_freq) + static_cast<size_t>(f)] * xv;
              const int32_t col = n_num + (j * m_freq + f) * 2;
              xi[col] = std::sin(th) * scale_num;
              xi[col + 1] = std::cos(th) * scale_num;
            }
          }
        }
        if (n_na > 0) {
          const float* na = x_na_tr + static_cast<size_t>(r) * static_cast<size_t>(n_na);
          for (int32_t q = 0; q < n_na; ++q) xi[na_off + q] = na[q];
        }
        for (int32_t c = 0; c < n_cat; ++c) {
          const int32_t dc = fold->cat_emb_dims[static_cast<size_t>(c)];
          if (dc <= 0) continue;
          const int32_t idx = x_cat_tr[static_cast<size_t>(r) * static_cast<size_t>(n_cat) + static_cast<size_t>(c)];
          const float* e = fold->cat_emb_weights.data() + fold->cat_emb_offsets[static_cast<size_t>(c)] + idx * dc;
          std::memcpy(xi + cat_in_off[static_cast<size_t>(c)], e, static_cast<size_t>(dc) * sizeof(float));
        }
      }

      const uint64_t dseed0 = SplitMix64NT(&drop_rng);
      const uint64_t dseed1 = SplitMix64NT(&drop_rng);
      const uint64_t dseed2 = SplitMix64NT(&drop_rng);

      auto fwd_act = [&](std::vector<float>& pre, const std::vector<float>& bias, const std::vector<float>& gamma,
                         const std::vector<float>* res, std::vector<float>& irms, std::vector<float>& norm,
                         std::vector<float>& mask, std::vector<float>& out, uint64_t dseed) {
        irms.resize(static_cast<size_t>(KB));
        norm.resize(static_cast<size_t>(KB) * static_cast<size_t>(H));
        mask.resize(static_cast<size_t>(KB) * static_cast<size_t>(H));
        out.resize(static_cast<size_t>(KB) * static_cast<size_t>(H));
        for (int kb = 0; kb < KB; ++kb) {
          const int k = kb / B;
          float* p = pre.data() + static_cast<size_t>(kb) * static_cast<size_t>(H);
          const float* bk = bias.data() + static_cast<size_t>(k) * static_cast<size_t>(H);
          float msq = 0.0f;
          for (int h = 0; h < H; ++h) {
            p[h] += bk[h];
            msq += p[h] * p[h];
          }
          const float ir = 1.0f / std::sqrt(msq / static_cast<float>(H) + kRmsEps);
          irms[static_cast<size_t>(kb)] = ir;
          float* nm = norm.data() + static_cast<size_t>(kb) * static_cast<size_t>(H);
          float* mk = mask.data() + static_cast<size_t>(kb) * static_cast<size_t>(H);
          float* o = out.data() + static_cast<size_t>(kb) * static_cast<size_t>(H);
          const float* rs = (res != nullptr) ? (res->data() + static_cast<size_t>(kb) * static_cast<size_t>(H)) : nullptr;
          for (int h = 0; h < H; ++h) {
            const float z = p[h] * ir * gamma[static_cast<size_t>(h)];
            nm[h] = z;
            const float s = 1.0f / (1.0f + std::exp(-z));
            const float act = z * s;
            const uint64_t flat_idx = static_cast<uint64_t>(kb) * static_cast<uint64_t>(H) + static_cast<uint64_t>(h);
            const float m = HashDropoutMaskHost(dseed, flat_idx, drop_p, keep_scale);
            mk[h] = m;
            o[h] = (rs != nullptr) ? (rs[h] + act * m) : (act * m);
          }
        }
      };

      // Forward Layer 0
      b.xs0.resize(static_cast<size_t>(KB) * static_cast<size_t>(d_in));
      for (int k = 0; k < K; ++k) {
        const float* Rk = fold->R0.data() + static_cast<size_t>(k) * static_cast<size_t>(d_in);
        for (int i = 0; i < B; ++i) {
          const float* xi = b.x_in.data() + static_cast<size_t>(i) * static_cast<size_t>(d_in);
          float* dst = b.xs0.data() + static_cast<size_t>(k * B + i) * static_cast<size_t>(d_in);
          for (int j = 0; j < d_in; ++j) dst[j] = xi[j] * Rk[j];
        }
      }
      b.pre0.resize(static_cast<size_t>(KB) * static_cast<size_t>(H));
      CpuGemmNN(b.xs0.data(), fold->W0.data(), b.pre0.data(), KB, H, d_in, nt);
      fwd_act(b.pre0, fold->b0, fold->gamma0, nullptr, b.irms0, b.norm0, b.mask0, b.h0, dseed0);

      // Forward Layer 1
      b.xs1.resize(static_cast<size_t>(KB) * static_cast<size_t>(H));
      for (int k = 0; k < K; ++k) {
        const float* Rk = fold->R1.data() + static_cast<size_t>(k) * static_cast<size_t>(H);
        for (int i = 0; i < B; ++i) {
          const float* hi = b.h0.data() + static_cast<size_t>(k * B + i) * static_cast<size_t>(H);
          float* dst = b.xs1.data() + static_cast<size_t>(k * B + i) * static_cast<size_t>(H);
          for (int h = 0; h < H; ++h) dst[h] = hi[h] * Rk[h];
        }
      }
      b.pre1.resize(static_cast<size_t>(KB) * static_cast<size_t>(H));
      CpuGemmNN(b.xs1.data(), fold->W1.data(), b.pre1.data(), KB, H, H, nt);
      fwd_act(b.pre1, fold->b1, fold->gamma1, &b.h0, b.irms1, b.norm1, b.mask1, b.h1, dseed1);

      // Forward Layer 2
      b.xs2.resize(static_cast<size_t>(KB) * static_cast<size_t>(H));
      for (int k = 0; k < K; ++k) {
        const float* Rk = fold->R2.data() + static_cast<size_t>(k) * static_cast<size_t>(H);
        for (int i = 0; i < B; ++i) {
          const float* hi = b.h1.data() + static_cast<size_t>(k * B + i) * static_cast<size_t>(H);
          float* dst = b.xs2.data() + static_cast<size_t>(k * B + i) * static_cast<size_t>(H);
          for (int h = 0; h < H; ++h) dst[h] = hi[h] * Rk[h];
        }
      }
      b.pre2.resize(static_cast<size_t>(KB) * static_cast<size_t>(H));
      CpuGemmNN(b.xs2.data(), fold->W2.data(), b.pre2.data(), KB, H, H, nt);
      fwd_act(b.pre2, fold->b2, fold->gamma2, &b.h1, b.irms2, b.norm2, b.mask2, b.h2, dseed2);

      // Output head + independent per-member TabM loss gradient
      b.dlogits.assign(static_cast<size_t>(KB) * static_cast<size_t>(C), 0.0f);
      std::fill(b.g_Wo.begin(), b.g_Wo.end(), 0.0f);
      std::fill(b.g_bo.begin(), b.g_bo.end(), 0.0f);
      b.dh2.assign(static_cast<size_t>(KB) * static_cast<size_t>(H), 0.0f);
      const float inv_KB = 1.0f / static_cast<float>(KB);
      std::vector<float> tmp_c(static_cast<size_t>(C), 0.0f);

      for (int k = 0; k < K; ++k) {
        const float* Wk = fold->W_out.data() + static_cast<size_t>(k) * static_cast<size_t>(H) * static_cast<size_t>(C);
        const float* bk = fold->b_out.data() + static_cast<size_t>(k) * static_cast<size_t>(C);
        float* gWk = b.g_Wo.data() + static_cast<size_t>(k) * static_cast<size_t>(H) * static_cast<size_t>(C);
        float* gbk = b.g_bo.data() + static_cast<size_t>(k) * static_cast<size_t>(C);
        for (int i = 0; i < B; ++i) {
          const int kb = k * B + i;
          const int64_t r = perm[static_cast<size_t>(b0_idx + i)];
          const float* hk = b.h2.data() + static_cast<size_t>(kb) * static_cast<size_t>(H);
          float* dhk = b.dh2.data() + static_cast<size_t>(kb) * static_cast<size_t>(H);
          if (cfg.task == 0) {
            float z = bk[0];
            for (int h = 0; h < H; ++h) z += hk[h] * Wk[h];
            const float y_s = y_tr_scaled[r];
            const float dl = (z - y_s) * inv_KB;
            gbk[0] += dl;
            for (int h = 0; h < H; ++h) {
              gWk[h] += hk[h] * dl;
              dhk[h] = dl * Wk[h];
            }
          } else if (cfg.task == 1) {
            float z = bk[0];
            for (int h = 0; h < H; ++h) z += hk[h] * Wk[h];
            const float p = (z >= 0.0f) ? (1.0f / (1.0f + std::exp(-z))) : (std::exp(z) / (1.0f + std::exp(z)));
            const float yv = (y_tr_scaled[r] > 0.5f) ? 1.0f : 0.0f;
            const float dl = (p - yv) * inv_KB;
            gbk[0] += dl;
            for (int h = 0; h < H; ++h) {
              gWk[h] += hk[h] * dl;
              dhk[h] = dl * Wk[h];
            }
          } else {
            float mx = -std::numeric_limits<float>::infinity();
            for (int c = 0; c < C; ++c) {
              float z = bk[c];
              for (int h = 0; h < H; ++h) z += hk[h] * Wk[static_cast<size_t>(h) * static_cast<size_t>(C) + static_cast<size_t>(c)];
              tmp_c[static_cast<size_t>(c)] = z;
              if (z > mx) mx = z;
            }
            float esum = 0.0f;
            for (int c = 0; c < C; ++c) {
              tmp_c[static_cast<size_t>(c)] = std::exp(tmp_c[static_cast<size_t>(c)] - mx);
              esum += tmp_c[static_cast<size_t>(c)];
            }
            const float inv_e = 1.0f / esum;
            const int32_t cls = static_cast<int32_t>(y_tr_scaled[r]);
            for (int c = 0; c < C; ++c) {
              const float dl = (tmp_c[static_cast<size_t>(c)] * inv_e - ((c == cls) ? 1.0f : 0.0f)) * inv_KB;
              gbk[c] += dl;
              for (int h = 0; h < H; ++h) {
                gWk[static_cast<size_t>(h) * static_cast<size_t>(C) + static_cast<size_t>(c)] += hk[h] * dl;
                dhk[h] += dl * Wk[static_cast<size_t>(h) * static_cast<size_t>(C) + static_cast<size_t>(c)];
              }
            }
          }
        }
      }

      auto bwd_act = [&](const std::vector<float>& dh, const std::vector<float>& mask, const std::vector<float>& norm,
                         const std::vector<float>& pre, const std::vector<float>& irms, const std::vector<float>& gamma,
                         std::vector<float>& g_gamma, std::vector<float>& g_bias, std::vector<float>& dpre) {
        std::fill(g_gamma.begin(), g_gamma.end(), 0.0f);
        std::fill(g_bias.begin(), g_bias.end(), 0.0f);
        dpre.resize(static_cast<size_t>(KB) * static_cast<size_t>(H));
        for (int kb = 0; kb < KB; ++kb) {
          const int k = kb / B;
          const float* dhi = dh.data() + static_cast<size_t>(kb) * static_cast<size_t>(H);
          const float* mki = mask.data() + static_cast<size_t>(kb) * static_cast<size_t>(H);
          const float* nmi = norm.data() + static_cast<size_t>(kb) * static_cast<size_t>(H);
          const float* pri = pre.data() + static_cast<size_t>(kb) * static_cast<size_t>(H);
          float* dpri = dpre.data() + static_cast<size_t>(kb) * static_cast<size_t>(H);
          float* gbk = g_bias.data() + static_cast<size_t>(k) * static_cast<size_t>(H);
          const float ir = irms[static_cast<size_t>(kb)];
          float dot = 0.0f;
          for (int h = 0; h < H; ++h) {
            const float z = nmi[h];
            const float s = 1.0f / (1.0f + std::exp(-z));
            const float dact = s * (1.0f + z * (1.0f - s));
            const float dnm = dhi[h] * mki[h] * dact;
            g_gamma[static_cast<size_t>(h)] += dnm * pri[h] * ir;
            const float ag = dnm * gamma[static_cast<size_t>(h)];
            dpri[h] = ag;
            dot += ag * pri[h];
          }
          const float coeff = (dot / static_cast<float>(H)) * ir * ir;
          for (int h = 0; h < H; ++h) {
            const float dp = (dpri[h] - pri[h] * coeff) * ir;
            dpri[h] = dp;
            gbk[h] += dp;
          }
        }
      };

      // Backward Layer 2
      bwd_act(b.dh2, b.mask2, b.norm2, b.pre2, b.irms2, fold->gamma2, b.g_g2, b.g_b2, b.dpre2);
      CpuGemmTN(b.xs2.data(), b.dpre2.data(), b.g_W2.data(), H, H, KB, nt);
      b.dxs2.resize(static_cast<size_t>(KB) * static_cast<size_t>(H));
      CpuGemmNT(b.dpre2.data(), fold->W2.data(), b.dxs2.data(), KB, H, H, nt);
      std::fill(b.g_R2.begin(), b.g_R2.end(), 0.0f);
      b.dh1.resize(static_cast<size_t>(KB) * static_cast<size_t>(H));
      for (int k = 0; k < K; ++k) {
        const float* Rk = fold->R2.data() + static_cast<size_t>(k) * static_cast<size_t>(H);
        float* gRk = b.g_R2.data() + static_cast<size_t>(k) * static_cast<size_t>(H);
        for (int i = 0; i < B; ++i) {
          const int kb = k * B + i;
          const float* dx = b.dxs2.data() + static_cast<size_t>(kb) * static_cast<size_t>(H);
          const float* h1i = b.h1.data() + static_cast<size_t>(kb) * static_cast<size_t>(H);
          const float* dh2i = b.dh2.data() + static_cast<size_t>(kb) * static_cast<size_t>(H);
          float* dh1i = b.dh1.data() + static_cast<size_t>(kb) * static_cast<size_t>(H);
          for (int h = 0; h < H; ++h) {
            gRk[h] += dx[h] * h1i[h];
            dh1i[h] = dh2i[h] + dx[h] * Rk[h];
          }
        }
      }

      // Backward Layer 1
      bwd_act(b.dh1, b.mask1, b.norm1, b.pre1, b.irms1, fold->gamma1, b.g_g1, b.g_b1, b.dpre1);
      CpuGemmTN(b.xs1.data(), b.dpre1.data(), b.g_W1.data(), H, H, KB, nt);
      b.dxs1.resize(static_cast<size_t>(KB) * static_cast<size_t>(H));
      CpuGemmNT(b.dpre1.data(), fold->W1.data(), b.dxs1.data(), KB, H, H, nt);
      std::fill(b.g_R1.begin(), b.g_R1.end(), 0.0f);
      b.dh0.resize(static_cast<size_t>(KB) * static_cast<size_t>(H));
      for (int k = 0; k < K; ++k) {
        const float* Rk = fold->R1.data() + static_cast<size_t>(k) * static_cast<size_t>(H);
        float* gRk = b.g_R1.data() + static_cast<size_t>(k) * static_cast<size_t>(H);
        for (int i = 0; i < B; ++i) {
          const int kb = k * B + i;
          const float* dx = b.dxs1.data() + static_cast<size_t>(kb) * static_cast<size_t>(H);
          const float* h0i = b.h0.data() + static_cast<size_t>(kb) * static_cast<size_t>(H);
          const float* dh1i = b.dh1.data() + static_cast<size_t>(kb) * static_cast<size_t>(H);
          float* dh0i = b.dh0.data() + static_cast<size_t>(kb) * static_cast<size_t>(H);
          for (int h = 0; h < H; ++h) {
            gRk[h] += dx[h] * h0i[h];
            dh0i[h] = dh1i[h] + dx[h] * Rk[h];
          }
        }
      }

      // Backward Layer 0
      bwd_act(b.dh0, b.mask0, b.norm0, b.pre0, b.irms0, fold->gamma0, b.g_g0, b.g_b0, b.dpre0);
      CpuGemmTN(b.xs0.data(), b.dpre0.data(), b.g_W0.data(), d_in, H, KB, nt);
      b.dxs0.resize(static_cast<size_t>(KB) * static_cast<size_t>(d_in));
      CpuGemmNT(b.dpre0.data(), fold->W0.data(), b.dxs0.data(), KB, d_in, H, nt);
      std::fill(b.g_R0.begin(), b.g_R0.end(), 0.0f);
      b.dx_in.assign(static_cast<size_t>(B) * static_cast<size_t>(d_in), 0.0f);
      for (int k = 0; k < K; ++k) {
        const float* Rk = fold->R0.data() + static_cast<size_t>(k) * static_cast<size_t>(d_in);
        float* gRk = b.g_R0.data() + static_cast<size_t>(k) * static_cast<size_t>(d_in);
        for (int i = 0; i < B; ++i) {
          const float* dx = b.dxs0.data() + static_cast<size_t>(k * B + i) * static_cast<size_t>(d_in);
          const float* xi = b.x_in.data() + static_cast<size_t>(i) * static_cast<size_t>(d_in);
          float* dxi = b.dx_in.data() + static_cast<size_t>(i) * static_cast<size_t>(d_in);
          for (int j = 0; j < d_in; ++j) {
            gRk[j] += dx[j] * xi[j];
            dxi[j] += dx[j] * Rk[j];
          }
        }
      }

      // Backward into PLR frequencies and categorical embeddings
      std::fill(b.g_plr.begin(), b.g_plr.end(), 0.0f);
      std::fill(b.g_emb.begin(), b.g_emb.end(), 0.0f);
      for (int i = 0; i < B; ++i) {
        const int64_t r = perm[static_cast<size_t>(b0_idx + i)];
        const float* dxi = b.dx_in.data() + static_cast<size_t>(i) * static_cast<size_t>(d_in);
        if (n_num > 0 && m_freq > 0) {
          const float* rg = x_rg_tr + static_cast<size_t>(r) * static_cast<size_t>(n_num);
          for (int32_t j = 0; j < n_num; ++j) {
            const float xv = rg[j];
            const float coeff = kTwoPiF * xv * scale_num;
            for (int32_t f = 0; f < m_freq; ++f) {
              const size_t pf = static_cast<size_t>(j) * static_cast<size_t>(m_freq) + static_cast<size_t>(f);
              const float th = kTwoPiF * fold->plr_freq[pf] * xv;
              const int32_t col = n_num + (j * m_freq + f) * 2;
              b.g_plr[pf] += (dxi[col] * std::cos(th) - dxi[col + 1] * std::sin(th)) * coeff;
            }
          }
        }
        for (int32_t c = 0; c < n_cat; ++c) {
          const int32_t dc = fold->cat_emb_dims[static_cast<size_t>(c)];
          if (dc <= 0) continue;
          const int32_t idx = x_cat_tr[static_cast<size_t>(r) * static_cast<size_t>(n_cat) + static_cast<size_t>(c)];
          float* ge = b.g_emb.data() + fold->cat_emb_offsets[static_cast<size_t>(c)] + idx * dc;
          const float* dsrc = dxi + cat_in_off[static_cast<size_t>(c)];
          for (int32_t d = 0; d < dc; ++d) ge[d] += dsrc[d];
        }
      }

      // Global L2 gradient clip + AdamW update (skip entire step on any non-finite gradient)
      double g_nsq = 0.0;
      bool grad_finite = true;
      auto accum_nsq = [&](const std::vector<float>& g) {
        for (float v : g) {
          if (!std::isfinite(v)) {
            grad_finite = false;
            return;
          }
          g_nsq += static_cast<double>(v) * static_cast<double>(v);
        }
      };
      accum_nsq(b.g_plr); accum_nsq(b.g_emb);
      accum_nsq(b.g_R0); accum_nsq(b.g_W0); accum_nsq(b.g_b0); accum_nsq(b.g_g0);
      accum_nsq(b.g_R1); accum_nsq(b.g_W1); accum_nsq(b.g_b1); accum_nsq(b.g_g1);
      accum_nsq(b.g_R2); accum_nsq(b.g_W2); accum_nsq(b.g_b2); accum_nsq(b.g_g2);
      accum_nsq(b.g_Wo); accum_nsq(b.g_bo);
      const double g_norm_d = std::sqrt(g_nsq);
      if (grad_finite && std::isfinite(g_norm_d)) {
        const float g_norm = static_cast<float>(g_norm_d);
        const float g_scale = (g_norm > kGradClipNorm) ? (kGradClipNorm / g_norm) : 1.0f;

        const float bc1 = 1.0f - std::pow(0.9f, static_cast<float>(adam_step));
        const float bc2 = 1.0f - std::pow(0.999f, static_cast<float>(adam_step));
        auto adamw = [&](std::vector<float>& w, const std::vector<float>& g, std::vector<float>& m,
                         std::vector<float>& v, float wd) {
          const float wd_fac = 1.0f - lr * wd;
          for (size_t i = 0; i < w.size(); ++i) {
            const float gi = g[i] * g_scale;
            m[i] = 0.9f * m[i] + 0.1f * gi;
            v[i] = 0.999f * v[i] + 0.001f * gi * gi;
            const float mh = m[i] / bc1;
            const float vh = v[i] / bc2;
            w[i] = w[i] * wd_fac - lr * mh / (std::sqrt(vh) + 1e-8f);
          }
        };
        adamw(fold->plr_freq, b.g_plr, b.m_plr, b.v_plr, 0.0f);
        adamw(fold->cat_emb_weights, b.g_emb, b.m_emb, b.v_emb, cfg.weight_decay);
        adamw(fold->R0, b.g_R0, b.m_R0, b.v_R0, 0.0f);
        adamw(fold->W0, b.g_W0, b.m_W0, b.v_W0, cfg.weight_decay);
        adamw(fold->b0, b.g_b0, b.m_b0, b.v_b0, 0.0f);
        adamw(fold->gamma0, b.g_g0, b.m_g0, b.v_g0, 0.0f);
        adamw(fold->R1, b.g_R1, b.m_R1, b.v_R1, 0.0f);
        adamw(fold->W1, b.g_W1, b.m_W1, b.v_W1, cfg.weight_decay);
        adamw(fold->b1, b.g_b1, b.m_b1, b.v_b1, 0.0f);
        adamw(fold->gamma1, b.g_g1, b.m_g1, b.v_g1, 0.0f);
        adamw(fold->R2, b.g_R2, b.m_R2, b.v_R2, 0.0f);
        adamw(fold->W2, b.g_W2, b.m_W2, b.v_W2, cfg.weight_decay);
        adamw(fold->b2, b.g_b2, b.m_b2, b.v_b2, 0.0f);
        adamw(fold->gamma2, b.g_g2, b.m_g2, b.v_g2, 0.0f);
        adamw(fold->W_out, b.g_Wo, b.m_Wo, b.v_Wo, cfg.weight_decay);
        adamw(fold->b_out, b.g_bo, b.m_bo, b.v_bo, 0.0f);
      }
    }
    if (tl_hit_mid_epoch) break;

    // Held-out fold validation evaluation & early stopping
    PredictFoldCPU(*fold, x_rg_va, x_na_va, x_cat_va, n_va, cfg.task, nt, &cur_va_pred);
    const double va_loss = ComputeEvalLossFromProbOrReg(cur_va_pred, y_va_raw, n_va, cfg.task, C);
    if (std::isfinite(va_loss) && va_loss + 1e-7 < best_loss) {
      best_loss = va_loss;
      best_ep = ep + 1;
      best_snap = *fold;
      *out_va_prob = cur_va_pred;
      no_improve = 0;
    } else {
      ++no_improve;
      if (no_improve >= cfg.patience) break;
    }
  }

  *fold = std::move(best_snap);
  fold->best_epoch = best_ep;
  fold->best_val_loss = best_loss;
}

template <typename T>
inline void WritePOD(std::vector<uint8_t>* buf, T v) {
  const size_t pos = buf->size();
  if (sizeof(T) > std::numeric_limits<size_t>::max() - pos) {
    Log::Fatal("NeuralTabularModelData::ToBytes: serialization buffer overflow");
  }
  buf->resize(pos + sizeof(T));
  std::memcpy(buf->data() + pos, &v, sizeof(T));
}

template <typename T>
inline void WriteVec(std::vector<uint8_t>* buf, const std::vector<T>& vec) {
  if (vec.size() > NeuralTabularModelData::kMaxVecElems) {
    Log::Fatal("NeuralTabularModelData::ToBytes: vector size %zu exceeds limit", vec.size());
  }
  WritePOD<int64_t>(buf, static_cast<int64_t>(vec.size()));
  if (!vec.empty()) {
    const size_t nbytes = vec.size() * sizeof(T);
    const size_t pos = buf->size();
    if (nbytes / sizeof(T) != vec.size() || nbytes > std::numeric_limits<size_t>::max() - pos) {
      Log::Fatal("NeuralTabularModelData::ToBytes: serialization buffer overflow");
    }
    buf->resize(pos + nbytes);
    std::memcpy(buf->data() + pos, vec.data(), nbytes);
  }
}

struct ByteReader {
  const uint8_t* ptr;
  size_t len;
  size_t pos = 0;

  template <typename T>
  T ReadPOD() {
    if (pos > len || sizeof(T) > len - pos) {
      Log::Fatal("NeuralTabularModelData::FromBytes: truncated buffer");
    }
    T v;
    std::memcpy(&v, ptr + pos, sizeof(T));
    pos += sizeof(T);
    return v;
  }

  template <typename T>
  std::vector<T> ReadVec(size_t max_elems) {
    const int64_t n = ReadPOD<int64_t>();
    if (n < 0 || static_cast<size_t>(n) > max_elems) {
      Log::Fatal("NeuralTabularModelData::FromBytes: invalid vector length %" PRId64, n);
    }
    const size_t nu = static_cast<size_t>(n);
    const size_t nbytes = nu * sizeof(T);
    if (nbytes / sizeof(T) != nu || pos > len || nbytes > len - pos) {
      Log::Fatal("NeuralTabularModelData::FromBytes: truncated vector payload");
    }
    std::vector<T> out(nu);
    if (nbytes > 0) {
      std::memcpy(out.data(), ptr + pos, nbytes);
      pos += nbytes;
    }
    return out;
  }
};

inline void CheckAllFiniteF(const std::vector<float>& vec, const char* name, size_t fi) {
  for (float v : vec) {
    if (!std::isfinite(v)) {
      Log::Fatal("NeuralTabularModelData: fold %zu non-finite value in %s", fi, name);
    }
  }
}

}  // namespace

void NeuralTabularModelData::Validate() const {
  if (task < 0 || task > 2) Log::Fatal("NeuralTabularModelData: invalid task %d", task);
  if (task == 2) {
    if (num_classes < 2 || num_classes > kMaxClasses) {
      Log::Fatal("NeuralTabularModelData: invalid num_classes %d", num_classes);
    }
  } else if (num_classes != 1) {
    Log::Fatal("NeuralTabularModelData: num_classes must be 1 for scalar task");
  }
  const int64_t total_in_cols = static_cast<int64_t>(n_num) + static_cast<int64_t>(n_cat);
  if (n_num < 0 || n_cat < 0 || total_in_cols < 1 || total_in_cols > kMaxDIn) {
    Log::Fatal("NeuralTabularModelData: invalid input counts n_num=%d, n_cat=%d", n_num, n_cat);
  }
  if (k_members < 1 || k_members > kMaxK || hidden_dim < 16 || hidden_dim > kMaxHidden) {
    Log::Fatal("NeuralTabularModelData: invalid k_members=%d or hidden_dim=%d", k_members, hidden_dim);
  }
  if (!std::isfinite(cv_loss)) Log::Fatal("NeuralTabularModelData: non-finite cv_loss");
  if (folds.empty() || folds.size() > 256) Log::Fatal("NeuralTabularModelData: invalid fold count");
  for (size_t fi = 0; fi < folds.size(); ++fi) {
    const auto& f = folds[fi];
    if (f.n_num != n_num || f.n_cat != n_cat || f.hidden_dim != hidden_dim ||
        f.k_members != k_members || f.c_out != num_classes) {
      Log::Fatal("NeuralTabularModelData: fold %zu dimension mismatch", fi);
    }
    if (f.m_freq < 0 || f.m_freq > 16) {
      Log::Fatal("NeuralTabularModelData: fold %zu invalid m_freq=%d", fi, f.m_freq);
    }
    if (!std::isfinite(f.best_val_loss)) {
      Log::Fatal("NeuralTabularModelData: fold %zu non-finite best_val_loss", fi);
    }
    if (f.rg_offsets.size() != static_cast<size_t>(n_num) + 1 || f.rg_offsets[0] != 0 ||
        f.rg_offsets.back() < 0 || static_cast<size_t>(f.rg_offsets.back()) != f.rg_knots.size() ||
        f.rg_knots.size() != f.rg_zvals.size() || f.rg_knots.size() > kMaxVecElems) {
      Log::Fatal("NeuralTabularModelData: fold %zu invalid RankGauss tables", fi);
    }
    for (int32_t j = 0; j < n_num; ++j) {
      const int32_t lo = f.rg_offsets[static_cast<size_t>(j)];
      const int32_t hi = f.rg_offsets[static_cast<size_t>(j + 1)];
      if (hi < lo) Log::Fatal("NeuralTabularModelData: fold %zu non-monotonic rg_offsets", fi);
      for (int32_t idx = lo; idx < hi; ++idx) {
        const float kx = f.rg_knots[static_cast<size_t>(idx)];
        const float kz = f.rg_zvals[static_cast<size_t>(idx)];
        if (!std::isfinite(kx) || !std::isfinite(kz)) {
          Log::Fatal("NeuralTabularModelData: fold %zu non-finite RankGauss knot/zval", fi);
        }
        if (idx > lo && !(kx > f.rg_knots[static_cast<size_t>(idx - 1)])) {
          Log::Fatal("NeuralTabularModelData: fold %zu unsorted RankGauss knots", fi);
        }
      }
    }
    for (int32_t c : f.na_cols) {
      if (c < 0 || c >= n_num) Log::Fatal("NeuralTabularModelData: fold %zu na_cols out of range", fi);
    }
    if (f.cat_vocab_offsets.size() != static_cast<size_t>(n_cat) + 1 || f.cat_vocab_offsets[0] != 0 ||
        f.cat_vocab_offsets.back() < 0 || static_cast<size_t>(f.cat_vocab_offsets.back()) != f.cat_vocab_keys.size() ||
        f.cat_emb_dims.size() != static_cast<size_t>(n_cat) ||
        f.cat_emb_offsets.size() != static_cast<size_t>(n_cat) + 1 || f.cat_emb_offsets[0] != 0 ||
        f.cat_emb_offsets.back() < 0 || static_cast<size_t>(f.cat_emb_offsets.back()) != f.cat_emb_weights.size()) {
      Log::Fatal("NeuralTabularModelData: fold %zu invalid categorical embedding tables", fi);
    }
    int64_t tot_emb64 = 0;
    for (int32_t c = 0; c < n_cat; ++c) {
      const int32_t lo = f.cat_vocab_offsets[static_cast<size_t>(c)];
      const int32_t hi = f.cat_vocab_offsets[static_cast<size_t>(c + 1)];
      if (hi < lo) Log::Fatal("NeuralTabularModelData: fold %zu non-monotonic cat_vocab_offsets", fi);
      const int64_t V = static_cast<int64_t>(hi) - static_cast<int64_t>(lo);
      if (V > kMaxCatVocab) Log::Fatal("NeuralTabularModelData: fold %zu cat vocab exceeds limit", fi);
      for (int32_t idx = lo; idx < hi; ++idx) {
        const int32_t key = f.cat_vocab_keys[static_cast<size_t>(idx)];
        if (key < 0) Log::Fatal("NeuralTabularModelData: fold %zu negative cat_vocab_key", fi);
        if (idx > lo && !(key > f.cat_vocab_keys[static_cast<size_t>(idx - 1)])) {
          Log::Fatal("NeuralTabularModelData: fold %zu unsorted/duplicate cat_vocab_keys", fi);
        }
      }
      const int32_t dc = f.cat_emb_dims[static_cast<size_t>(c)];
      if (dc < 0 || dc > 32) Log::Fatal("NeuralTabularModelData: fold %zu invalid cat_emb_dim", fi);
      tot_emb64 += static_cast<int64_t>(dc);
      const int64_t off_lo = static_cast<int64_t>(f.cat_emb_offsets[static_cast<size_t>(c)]);
      const int64_t off_hi = static_cast<int64_t>(f.cat_emb_offsets[static_cast<size_t>(c + 1)]);
      if (off_hi < off_lo || (off_hi - off_lo) != (V + 1LL) * static_cast<int64_t>(dc)) {
        Log::Fatal("NeuralTabularModelData: fold %zu cat_emb_offsets mismatch", fi);
      }
    }
    const int64_t exp_din64 = static_cast<int64_t>(n_num)
                              + static_cast<int64_t>(n_num) * 2LL * static_cast<int64_t>(f.m_freq)
                              + static_cast<int64_t>(f.na_cols.size())
                              + tot_emb64;
    if (tot_emb64 != static_cast<int64_t>(f.total_cat_emb_dim) ||
        exp_din64 < 1 || exp_din64 > kMaxDIn ||
        static_cast<int64_t>(f.d_in) != exp_din64) {
      Log::Fatal("NeuralTabularModelData: fold %zu invalid d_in", fi);
    }
    const size_t Ku = static_cast<size_t>(k_members);
    const size_t Hu = static_cast<size_t>(hidden_dim);
    const size_t Du = static_cast<size_t>(f.d_in);
    const size_t Cu = static_cast<size_t>(num_classes);
    if (Du * Hu > kMaxVecElems || Ku * Du > kMaxVecElems) {
      Log::Fatal("NeuralTabularModelData: fold %zu tensor exceeds max capacity", fi);
    }
    if (f.plr_freq.size() != static_cast<size_t>(n_num) * static_cast<size_t>(f.m_freq) ||
        f.R0.size() != Ku * Du || f.W0.size() != Du * Hu || f.b0.size() != Ku * Hu || f.gamma0.size() != Hu ||
        f.R1.size() != Ku * Hu || f.W1.size() != Hu * Hu || f.b1.size() != Ku * Hu || f.gamma1.size() != Hu ||
        f.R2.size() != Ku * Hu || f.W2.size() != Hu * Hu || f.b2.size() != Ku * Hu || f.gamma2.size() != Hu ||
        f.W_out.size() != Ku * Hu * Cu || f.b_out.size() != Ku * Cu) {
      Log::Fatal("NeuralTabularModelData: fold %zu weight tensor size mismatch", fi);
    }
    if (!std::isfinite(f.y_mean) || !std::isfinite(f.y_std) || !(f.y_std > 0.0)) {
      Log::Fatal("NeuralTabularModelData: fold %zu invalid target scaling", fi);
    }
    CheckAllFiniteF(f.plr_freq, "plr_freq", fi);
    CheckAllFiniteF(f.cat_emb_weights, "cat_emb_weights", fi);
    CheckAllFiniteF(f.R0, "R0", fi); CheckAllFiniteF(f.W0, "W0", fi); CheckAllFiniteF(f.b0, "b0", fi); CheckAllFiniteF(f.gamma0, "gamma0", fi);
    CheckAllFiniteF(f.R1, "R1", fi); CheckAllFiniteF(f.W1, "W1", fi); CheckAllFiniteF(f.b1, "b1", fi); CheckAllFiniteF(f.gamma1, "gamma1", fi);
    CheckAllFiniteF(f.R2, "R2", fi); CheckAllFiniteF(f.W2, "W2", fi); CheckAllFiniteF(f.b2, "b2", fi); CheckAllFiniteF(f.gamma2, "gamma2", fi);
    CheckAllFiniteF(f.W_out, "W_out", fi); CheckAllFiniteF(f.b_out, "b_out", fi);
  }
}

std::vector<uint8_t> NeuralTabularModelData::ToBytes() const {
  Validate();
  std::vector<uint8_t> buf;
  buf.reserve(4096);
  WritePOD<uint32_t>(&buf, kMagic);
  WritePOD<int32_t>(&buf, kFormatVersion);
  WritePOD<int32_t>(&buf, task);
  WritePOD<int32_t>(&buf, num_classes);
  WritePOD<int32_t>(&buf, n_num);
  WritePOD<int32_t>(&buf, n_cat);
  WritePOD<int32_t>(&buf, hidden_dim);
  WritePOD<int32_t>(&buf, k_members);
  WritePOD<double>(&buf, cv_loss);
  WritePOD<int32_t>(&buf, static_cast<int32_t>(folds.size()));
  for (const auto& f : folds) {
    WritePOD<int32_t>(&buf, f.m_freq);
    WritePOD<int32_t>(&buf, f.d_in);
    WritePOD<int32_t>(&buf, f.total_cat_emb_dim);
    WritePOD<double>(&buf, f.y_mean);
    WritePOD<double>(&buf, f.y_std);
    WritePOD<int32_t>(&buf, f.best_epoch);
    WritePOD<double>(&buf, f.best_val_loss);
    WriteVec(&buf, f.rg_offsets);
    WriteVec(&buf, f.rg_knots);
    WriteVec(&buf, f.rg_zvals);
    WriteVec(&buf, f.na_cols);
    WriteVec(&buf, f.cat_vocab_offsets);
    WriteVec(&buf, f.cat_vocab_keys);
    WriteVec(&buf, f.cat_emb_dims);
    WriteVec(&buf, f.cat_emb_offsets);
    WriteVec(&buf, f.plr_freq);
    WriteVec(&buf, f.cat_emb_weights);
    WriteVec(&buf, f.R0);
    WriteVec(&buf, f.W0);
    WriteVec(&buf, f.b0);
    WriteVec(&buf, f.gamma0);
    WriteVec(&buf, f.R1);
    WriteVec(&buf, f.W1);
    WriteVec(&buf, f.b1);
    WriteVec(&buf, f.gamma1);
    WriteVec(&buf, f.R2);
    WriteVec(&buf, f.W2);
    WriteVec(&buf, f.b2);
    WriteVec(&buf, f.gamma2);
    WriteVec(&buf, f.W_out);
    WriteVec(&buf, f.b_out);
  }
  return buf;
}

std::unique_ptr<NeuralTabularModelData> NeuralTabularModelData::FromBytes(const uint8_t* data, int64_t len) {
  CHECK_NOTNULL(data);
  if (len < 32) Log::Fatal("NeuralTabularModelData::FromBytes: buffer too small");
  ByteReader r{data, static_cast<size_t>(len), 0};
  const uint32_t magic = r.ReadPOD<uint32_t>();
  if (magic != kMagic) Log::Fatal("NeuralTabularModelData::FromBytes: invalid magic header");
  const int32_t ver = r.ReadPOD<int32_t>();
  if (ver != kFormatVersion) Log::Fatal("NeuralTabularModelData::FromBytes: unsupported version %d", ver);

  auto m = std::make_unique<NeuralTabularModelData>();
  m->task = r.ReadPOD<int32_t>();
  m->num_classes = r.ReadPOD<int32_t>();
  m->n_num = r.ReadPOD<int32_t>();
  m->n_cat = r.ReadPOD<int32_t>();
  m->hidden_dim = r.ReadPOD<int32_t>();
  m->k_members = r.ReadPOD<int32_t>();
  m->cv_loss = r.ReadPOD<double>();
  const int32_t n_folds = r.ReadPOD<int32_t>();
  if (n_folds < 1 || n_folds > 256) Log::Fatal("NeuralTabularModelData::FromBytes: invalid fold count %d", n_folds);
  m->folds.resize(static_cast<size_t>(n_folds));
  for (int32_t fi = 0; fi < n_folds; ++fi) {
    auto& f = m->folds[static_cast<size_t>(fi)];
    f.n_num = m->n_num;
    f.n_cat = m->n_cat;
    f.hidden_dim = m->hidden_dim;
    f.k_members = m->k_members;
    f.c_out = m->num_classes;
    f.m_freq = r.ReadPOD<int32_t>();
    f.d_in = r.ReadPOD<int32_t>();
    f.total_cat_emb_dim = r.ReadPOD<int32_t>();
    f.y_mean = r.ReadPOD<double>();
    f.y_std = r.ReadPOD<double>();
    f.best_epoch = r.ReadPOD<int32_t>();
    f.best_val_loss = r.ReadPOD<double>();
    f.rg_offsets = r.ReadVec<int32_t>(kMaxVecElems);
    f.rg_knots = r.ReadVec<float>(kMaxVecElems);
    f.rg_zvals = r.ReadVec<float>(kMaxVecElems);
    f.na_cols = r.ReadVec<int32_t>(kMaxVecElems);
    f.cat_vocab_offsets = r.ReadVec<int32_t>(kMaxVecElems);
    f.cat_vocab_keys = r.ReadVec<int32_t>(kMaxVecElems);
    f.cat_emb_dims = r.ReadVec<int32_t>(kMaxVecElems);
    f.cat_emb_offsets = r.ReadVec<int32_t>(kMaxVecElems);
    f.plr_freq = r.ReadVec<float>(kMaxVecElems);
    f.cat_emb_weights = r.ReadVec<float>(kMaxVecElems);
    f.R0 = r.ReadVec<float>(kMaxVecElems);
    f.W0 = r.ReadVec<float>(kMaxVecElems);
    f.b0 = r.ReadVec<float>(kMaxVecElems);
    f.gamma0 = r.ReadVec<float>(kMaxVecElems);
    f.R1 = r.ReadVec<float>(kMaxVecElems);
    f.W1 = r.ReadVec<float>(kMaxVecElems);
    f.b1 = r.ReadVec<float>(kMaxVecElems);
    f.gamma1 = r.ReadVec<float>(kMaxVecElems);
    f.R2 = r.ReadVec<float>(kMaxVecElems);
    f.W2 = r.ReadVec<float>(kMaxVecElems);
    f.b2 = r.ReadVec<float>(kMaxVecElems);
    f.gamma2 = r.ReadVec<float>(kMaxVecElems);
    f.W_out = r.ReadVec<float>(kMaxVecElems);
    f.b_out = r.ReadVec<float>(kMaxVecElems);
  }
  if (r.pos != r.len) Log::Fatal("NeuralTabularModelData::FromBytes: unexpected trailing bytes");
  m->Validate();
  return m;
}

void FitNeuralTabularCV(const float* X_num,
                        int64_t n_rows,
                        int32_t n_num,
                        const int32_t* X_cat,
                        int32_t n_cat,
                        const double* y,
                        const int32_t* fold_ids,
                        const NeuralTabularTrainConfig& cfg,
                        double* out_oof,
                        double* out_cv_loss,
                        std::unique_ptr<NeuralTabularModelData>* out_model,
                        bool* out_time_limit_reached) {
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(fold_ids);
  CHECK_NOTNULL(out_oof);
  CHECK_NOTNULL(out_model);
  if (out_time_limit_reached != nullptr) *out_time_limit_reached = false;
  if (!std::isfinite(cfg.time_limit_sec) || cfg.time_limit_sec < 0.0) {
    Log::Fatal("FLC_NeuralTabularFitCV: time_limit_sec must be finite and >= 0, got %g", cfg.time_limit_sec);
  }
  const auto t_cv_start = DeadlineNow();
  const bool has_cv_deadline = (cfg.time_limit_sec > 0.0);
  const double clamped_cv_limit = std::min(cfg.time_limit_sec, 1e9);
  const auto cv_deadline =
      t_cv_start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                       std::chrono::duration<double>(clamped_cv_limit));
  bool any_tl_hit = false;
  const int32_t dm = cfg.device_mode;
  if (dm != -2) {
    if (dm < -1 || dm > 2) {
      Log::Fatal("FLC_NeuralTabularFitCVEx2: invalid device_mode %d (expected -1=auto, 0=CPU, 1=CUDA, 2=Metal)", dm);
    }
    if (dm == 2) {
#ifdef USE_METAL
      if (!HasMetalNeuralTabularDevice()) {
        Log::Fatal("FLC_NeuralTabularFitCVEx2: Metal execution requested, but no Apple Silicon Metal GPU device is available");
      }
#else
      Log::Fatal("FLC_NeuralTabularFitCVEx2: Metal execution requested in a non-Metal build");
#endif
    } else if (dm == 1) {
#ifdef USE_CUDA
      if (const char* reason = CUDANeuralTabularUnavailableReason()) {
        Log::Fatal("[CUDA] FLC_NeuralTabularFitCVEx2: CUDA execution requested, but %s.", reason);
      }
#else
      Log::Fatal("[CUDA] FLC_NeuralTabularFitCVEx2: CUDA execution requested in a non-CUDA build.");
#endif
    }
  } else if (cfg.use_cuda != 0) {
#ifdef USE_CUDA
    if (const char* reason = CUDANeuralTabularUnavailableReason()) {
      Log::Warning("[CUDA] FLC_NeuralTabularFitCV: CUDA execution requested, but %s; falling back to CPU.", reason);
    }
#else
    Log::Warning("[CUDA] FLC_NeuralTabularFitCV: CUDA execution requested in a non-CUDA build; falling back to CPU.");
#endif
  }
  if (n_rows < 4) Log::Fatal("FLC_NeuralTabularFitCV: n_rows (%" PRId64 ") must be >= 4", n_rows);
  const int64_t total_in_cols = static_cast<int64_t>(n_num) + static_cast<int64_t>(n_cat);
  if (n_num < 0 || n_cat < 0 || total_in_cols < 1 || total_in_cols > NeuralTabularModelData::kMaxDIn) {
    Log::Fatal("FLC_NeuralTabularFitCV: require n_num >= 0, n_cat >= 0, 1 <= n_num + n_cat <= %d",
               NeuralTabularModelData::kMaxDIn);
  }
  if (n_num > 0) CHECK_NOTNULL(X_num);
  if (n_cat > 0) CHECK_NOTNULL(X_cat);
  if (cfg.task < 0 || cfg.task > 2) Log::Fatal("FLC_NeuralTabularFitCV: invalid task=%d", cfg.task);
  const int32_t c_out = (cfg.task == 2) ? cfg.num_classes : 1;
  if (cfg.task == 2 && (c_out < 2 || c_out > NeuralTabularModelData::kMaxClasses)) {
    Log::Fatal("FLC_NeuralTabularFitCV: num_classes=%d must lie in [2, %d]", c_out, NeuralTabularModelData::kMaxClasses);
  }
  if (cfg.k_members < 1 || cfg.k_members > NeuralTabularModelData::kMaxK) {
    Log::Fatal("FLC_NeuralTabularFitCV: k_members=%d must lie in [1, %d]", cfg.k_members, NeuralTabularModelData::kMaxK);
  }
  const int32_t eff_hidden = (cfg.hidden_dim == 0) ? ((n_rows < 1500) ? 128 : 192) : cfg.hidden_dim;
  if (eff_hidden < 16 || eff_hidden > NeuralTabularModelData::kMaxHidden) {
    Log::Fatal("FLC_NeuralTabularFitCV: hidden_dim=%d must lie in [16, %d]", eff_hidden, NeuralTabularModelData::kMaxHidden);
  }
  if (cfg.max_epochs < 1 || cfg.max_epochs > 1000) {
    Log::Fatal("FLC_NeuralTabularFitCV: max_epochs=%d must lie in [1, 1000]", cfg.max_epochs);
  }
  if (cfg.patience < 1 || cfg.patience > 500) {
    Log::Fatal("FLC_NeuralTabularFitCV: patience=%d must lie in [1, 500]", cfg.patience);
  }
  if (!std::isfinite(cfg.learning_rate) || !(cfg.learning_rate > 0.0f) ||
      !std::isfinite(cfg.weight_decay) || cfg.weight_decay < 0.0f ||
      !std::isfinite(cfg.dropout) || cfg.dropout < 0.0f || cfg.dropout > 0.5f) {
    Log::Fatal("FLC_NeuralTabularFitCV: invalid optimizer/dropout hyperparameter (require dropout in [0.0, 0.5])");
  }

  // Validate y in double precision and partition fold_ids.
  std::vector<double> y_d(static_cast<size_t>(n_rows), 0.0);
  std::vector<int32_t> uniq_folds(static_cast<size_t>(n_rows));
  for (int64_t i = 0; i < n_rows; ++i) {
    const double yv = y[i];
    if (!std::isfinite(yv)) Log::Fatal("FLC_NeuralTabularFitCV: non-finite y[%" PRId64 "]", i);
    if (cfg.task == 1) {
      y_d[static_cast<size_t>(i)] = (yv > 0.0) ? 1.0 : 0.0;
    } else if (cfg.task == 2) {
      if (yv < 0.0 || yv >= static_cast<double>(c_out) || std::floor(yv) != yv) {
        Log::Fatal("FLC_NeuralTabularFitCV: invalid multiclass label y[%" PRId64 "]=%g", i, yv);
      }
      y_d[static_cast<size_t>(i)] = yv;
    } else {
      y_d[static_cast<size_t>(i)] = yv;
    }
    uniq_folds[static_cast<size_t>(i)] = fold_ids[i];
  }
  std::sort(uniq_folds.begin(), uniq_folds.end());
  uniq_folds.erase(std::unique(uniq_folds.begin(), uniq_folds.end()), uniq_folds.end());
  const size_t F = uniq_folds.size();
  if (F < 2 || F > 256) {
    Log::Fatal("FLC_NeuralTabularFitCV: fold_ids must contain 2..256 distinct folds, got %zu", F);
  }
  std::vector<std::vector<int64_t>> fold_rows(F);
  for (int64_t i = 0; i < n_rows; ++i) {
    const auto it = std::lower_bound(uniq_folds.begin(), uniq_folds.end(), fold_ids[i]);
    fold_rows[static_cast<size_t>(it - uniq_folds.begin())].push_back(i);
  }
  for (size_t f = 0; f < F; ++f) {
    if (fold_rows[f].empty() || static_cast<int64_t>(fold_rows[f].size()) >= n_rows - 1) {
      Log::Fatal("FLC_NeuralTabularFitCV: fold %zu has invalid row count %zu", f, fold_rows[f].size());
    }
  }

  const int nthreads = (cfg.num_threads > 0) ? cfg.num_threads : std::max(1, OMP_NUM_THREADS());
  auto model = std::make_unique<NeuralTabularModelData>();
  model->task = cfg.task;
  model->num_classes = c_out;
  model->n_num = n_num;
  model->n_cat = n_cat;
  model->hidden_dim = eff_hidden;
  model->k_members = cfg.k_members;
  model->folds.resize(F);

  std::vector<double> oof_prob(static_cast<size_t>(n_rows) * static_cast<size_t>(c_out), 0.0);

  for (size_t f = 0; f < F; ++f) {
    std::vector<int64_t> tr_rows;
    tr_rows.reserve(static_cast<size_t>(n_rows) - fold_rows[f].size());
    for (size_t g = 0; g < F; ++g) {
      if (g == f) continue;
      tr_rows.insert(tr_rows.end(), fold_rows[g].begin(), fold_rows[g].end());
    }
    const auto& va_rows = fold_rows[f];
    const int64_t n_tr = static_cast<int64_t>(tr_rows.size());
    const int64_t n_va = static_cast<int64_t>(va_rows.size());

    NeuralTabularFoldModel& fm = model->folds[f];
    fm.hidden_dim = eff_hidden;
    fm.k_members = cfg.k_members;
    fm.c_out = c_out;

    std::vector<double> y_tr_raw(static_cast<size_t>(n_tr));
    std::vector<double> y_va_raw(static_cast<size_t>(n_va));
    for (int64_t i = 0; i < n_tr; ++i) y_tr_raw[static_cast<size_t>(i)] = y_d[static_cast<size_t>(tr_rows[static_cast<size_t>(i)])];
    for (int64_t i = 0; i < n_va; ++i) y_va_raw[static_cast<size_t>(i)] = y_d[static_cast<size_t>(va_rows[static_cast<size_t>(i)])];

    // Regression target standardization strictly in float64 on training fold (prevents 1e40 overflow / 1e10 precision loss)
    std::vector<float> y_tr_scaled(static_cast<size_t>(n_tr), 0.0f);
    if (cfg.task == 0) {
      // Two-pass Welford-safe mean and variance in double
      double mu = 0.0;
      for (int64_t i = 0; i < n_tr; ++i) {
        mu += (y_tr_raw[static_cast<size_t>(i)] - mu) / static_cast<double>(i + 1);
      }
      double m2 = 0.0;
      for (double yv : y_tr_raw) {
        const double d = yv - mu;
        m2 += d * d;
      }
      const double sd = std::sqrt(m2 / static_cast<double>(n_tr));
      fm.y_mean = std::isfinite(mu) ? mu : 0.0;
      fm.y_std = (sd > 1e-12 && std::isfinite(sd)) ? sd : 1.0;
      const double inv_sd = 1.0 / fm.y_std;
      for (int64_t i = 0; i < n_tr; ++i) {
        const double zs = (y_tr_raw[static_cast<size_t>(i)] - fm.y_mean) * inv_sd;
        y_tr_scaled[static_cast<size_t>(i)] = std::isfinite(zs) ? static_cast<float>(zs) : 0.0f;
      }
    } else {
      fm.y_mean = 0.0;
      fm.y_std = 1.0;
      for (int64_t i = 0; i < n_tr; ++i) {
        y_tr_scaled[static_cast<size_t>(i)] = static_cast<float>(y_tr_raw[static_cast<size_t>(i)]);
      }
    }

    FitFoldPreproc(X_num, n_num, X_cat, n_cat, tr_rows, &fm);
    const uint64_t fseed = cfg.seed + static_cast<uint64_t>(f + 1) * 1000003ULL;
    InitFoldWeights(cfg, y_tr_scaled, fseed, &fm);

    std::vector<float> x_rg_tr, x_na_tr, x_rg_va, x_na_va;
    std::vector<int32_t> x_cat_tr, x_cat_va;
    PreprocessRowsForFold(fm, X_num, n_num, X_cat, n_cat, &tr_rows, n_tr, nthreads, &x_rg_tr, &x_na_tr, &x_cat_tr);
    PreprocessRowsForFold(fm, X_num, n_num, X_cat, n_cat, &va_rows, n_va, nthreads, &x_rg_va, &x_na_va, &x_cat_va);

    NeuralTabularTrainConfig fold_cfg = cfg;
    bool fold_already_expired = false;
    if (has_cv_deadline) {
      const auto now = DeadlineNow();
      const double rem_s = std::chrono::duration<double>(cv_deadline - now).count();
      if (rem_s <= 0.0) {
        fold_already_expired = true;
        any_tl_hit = true;
      } else {
        fold_cfg.time_limit_sec = rem_s / static_cast<double>(F - f);
      }
    }

    std::vector<double> va_prob;
    bool fold_tl_hit = false;
    bool ran_gpu = false;
    const bool try_cuda = (dm == -2) ? (fold_cfg.use_cuda != 0) : (dm == 1 || dm == -1);
    const bool try_metal = (dm == 2 || dm == -1);
    (void)try_cuda;
    (void)try_metal;
    if (fold_already_expired) {
      PredictFoldCPU(fm, x_rg_va.data(), x_na_va.data(), x_cat_va.data(), n_va, fold_cfg.task, nthreads, &va_prob);
    } else {
#ifdef USE_CUDA
      if (try_cuda) {
        ran_gpu = FitNeuralTabularFoldCUDA(
            x_rg_tr.data(), x_na_tr.data(), x_cat_tr.data(), y_tr_scaled.data(), n_tr,
            x_rg_va.data(), x_na_va.data(), x_cat_va.data(), y_va_raw.data(), n_va,
            fold_cfg.task, c_out, fold_cfg, fseed, &fm, &va_prob, &fold_tl_hit);
        if (!ran_gpu && (dm == 1 || (dm == -1 && HasCUDANeuralTabularDevice()) ||
                         (dm == -2 && fold_cfg.use_cuda != 0 && HasCUDANeuralTabularDevice()))) {
          Log::Warning("FLC_NeuralTabularFitCV%s: CUDA fold fit unavailable (d_in=%d, n_tr=%" PRId64
                       "); falling back to CPU.",
                       (dm != -2) ? "Ex2" : "", fm.d_in, n_tr);
        }
      }
#endif
#ifdef USE_METAL
      if (!ran_gpu && try_metal) {
        ran_gpu = FitNeuralTabularFoldMetal(
            x_rg_tr.data(), x_na_tr.data(), x_cat_tr.data(), y_tr_scaled.data(), n_tr,
            x_rg_va.data(), x_na_va.data(), x_cat_va.data(), y_va_raw.data(), n_va,
            fold_cfg.task, c_out, fold_cfg, fseed, &fm, &va_prob, &fold_tl_hit);
        if (!ran_gpu && (dm == 2 || (dm == -1 && HasMetalNeuralTabularDevice()))) {
          Log::Warning("FLC_NeuralTabularFitCVEx2: Metal fold fit unavailable (d_in=%d, n_tr=%" PRId64
                       "); falling back to CPU.",
                       fm.d_in, n_tr);
        }
      }
#endif
      if (!ran_gpu) {
        if (has_cv_deadline) {
          const double rem_cpu = std::chrono::duration<double>(cv_deadline - DeadlineNow()).count();
          if (rem_cpu <= 0.0) {
            any_tl_hit = true;
            PredictFoldCPU(fm, x_rg_va.data(), x_na_va.data(), x_cat_va.data(), n_va, fold_cfg.task, nthreads, &va_prob);
          } else {
            fold_cfg.time_limit_sec = rem_cpu / static_cast<double>(F - f);
            FitFoldCPU(
                x_rg_tr.data(), x_na_tr.data(), x_cat_tr.data(), y_tr_scaled.data(), n_tr,
                x_rg_va.data(), x_na_va.data(), x_cat_va.data(), y_va_raw.data(), n_va,
                fold_cfg, fseed, nthreads, &fm, &va_prob, &fold_tl_hit);
          }
        } else {
          FitFoldCPU(
              x_rg_tr.data(), x_na_tr.data(), x_cat_tr.data(), y_tr_scaled.data(), n_tr,
              x_rg_va.data(), x_na_va.data(), x_cat_va.data(), y_va_raw.data(), n_va,
              fold_cfg, fseed, nthreads, &fm, &va_prob, &fold_tl_hit);
        }
      }
    }
    if (fold_tl_hit) any_tl_hit = true;
    for (int64_t i = 0; i < n_va; ++i) {
      const int64_t r = va_rows[static_cast<size_t>(i)];
      for (int32_t c = 0; c < c_out; ++c) {
        oof_prob[static_cast<size_t>(r) * static_cast<size_t>(c_out) + static_cast<size_t>(c)] =
            va_prob[static_cast<size_t>(i) * static_cast<size_t>(c_out) + static_cast<size_t>(c)];
      }
    }
  }

  model->cv_loss = ComputeEvalLossFromProbOrReg(oof_prob, y_d.data(), n_rows, cfg.task, c_out);
  if (!std::isfinite(model->cv_loss)) {
    Log::Fatal("FLC_NeuralTabularFitCV: numerical failure produced non-finite CV loss");
  }
  model->Validate();
  ProbToRawMargins(oof_prob, n_rows, cfg.task, c_out, out_oof);
  if (out_cv_loss != nullptr) *out_cv_loss = model->cv_loss;
  if (out_time_limit_reached != nullptr) *out_time_limit_reached = any_tl_hit;
  *out_model = std::move(model);
}

void PredictNeuralTabular(const NeuralTabularModelData& model,
                          const float* X_num,
                          int64_t n_rows,
                          int32_t n_num,
                          const int32_t* X_cat,
                          int32_t n_cat,
                          int32_t use_cuda,
                          int32_t num_threads,
                          int64_t out_preds_len,
                          double* out_preds,
                          int32_t device_mode) {
  model.Validate();
  (void)use_cuda;
  if (device_mode != -2) {
    if (device_mode < -1 || device_mode > 2) {
      Log::Fatal("FLC_NeuralTabularPredictEx2: invalid device_mode %d (expected -1=auto, 0=CPU, 1=CUDA, 2=Metal)",
                 device_mode);
    }
    if (device_mode == 2) {
#ifdef USE_METAL
      if (!HasMetalNeuralTabularDevice()) {
        Log::Fatal("FLC_NeuralTabularPredictEx2: Metal execution requested, but no Apple Silicon Metal GPU device is available");
      }
#else
      Log::Fatal("FLC_NeuralTabularPredictEx2: Metal execution requested in a non-Metal build");
#endif
    } else if (device_mode == 1) {
#ifdef USE_CUDA
      if (const char* reason = CUDANeuralTabularUnavailableReason()) {
        Log::Fatal("[CUDA] FLC_NeuralTabularPredictEx2: CUDA execution requested, but %s.", reason);
      }
#else
      Log::Fatal("[CUDA] FLC_NeuralTabularPredictEx2: CUDA execution requested in a non-CUDA build.");
#endif
    }
  } else if (use_cuda == 2) {
#ifdef USE_CUDA
    if (const char* reason = CUDANeuralTabularUnavailableReason()) {
      Log::Fatal("[CUDA] FLC_NeuralTabularPredict: CUDA execution forced, but %s.", reason);
    }
#else
    Log::Fatal("[CUDA] FLC_NeuralTabularPredict: CUDA execution forced in a non-CUDA build.");
#endif
  } else if (use_cuda != 0) {
#ifdef USE_CUDA
    if (const char* reason = CUDANeuralTabularUnavailableReason()) {
      Log::Warning("[CUDA] FLC_NeuralTabularPredict: CUDA execution requested, but %s; falling back to CPU.", reason);
    }
#else
    Log::Warning("[CUDA] FLC_NeuralTabularPredict: CUDA execution requested in a non-CUDA build; falling back to CPU.");
#endif
  }
  if (n_rows < 0) Log::Fatal("FLC_NeuralTabularPredict: n_rows must be >= 0");
  if (n_num != model.n_num || n_cat != model.n_cat) {
    Log::Fatal("FLC_NeuralTabularPredict: input shape mismatch (got n_num=%d, n_cat=%d; expected %d, %d)",
               n_num, n_cat, model.n_num, model.n_cat);
  }
  const int32_t c_out = model.num_classes;
  if (n_rows > 0 && static_cast<int64_t>(c_out) > std::numeric_limits<int64_t>::max() / n_rows) {
    Log::Fatal("FLC_NeuralTabularPredict: output size overflow");
  }
  const int64_t required_len = n_rows * static_cast<int64_t>(c_out);
  if (out_preds_len >= 0 && out_preds_len < required_len) {
    Log::Fatal("FLC_NeuralTabularPredict: out_preds buffer too small (got %" PRId64 ", required %" PRId64 ")",
               out_preds_len, required_len);
  }
  if (n_rows == 0) return;
  if (n_num > 0) CHECK_NOTNULL(X_num);
  if (n_cat > 0) CHECK_NOTNULL(X_cat);
  CHECK_NOTNULL(out_preds);

  const int nthreads = (num_threads > 0) ? num_threads : std::max(1, OMP_NUM_THREADS());
  const size_t F = model.folds.size();
  const double inv_F = 1.0 / static_cast<double>(F);
  std::vector<double> avg_prob(static_cast<size_t>(required_len), 0.0);
  // Legacy use_cuda contract (device_mode == -2): 0=CPU, 2=force CUDA, other nonzero=CUDA for n_rows>=256.
  // Extended device_mode (-1..2): -1=auto (GPU for n_rows>=256), 0=CPU, 1=force CUDA, 2=force Metal.
  const bool want_cuda_pred = (device_mode == -2)
                                  ? ((use_cuda == 2) || ((use_cuda != 0) && (n_rows >= 256)))
                                  : ((device_mode == 1) || ((device_mode == -1) && (n_rows >= 256)));
  const bool want_metal_pred = (device_mode == 2) || ((device_mode == -1) && (n_rows >= 256));
  (void)want_cuda_pred;
  (void)want_metal_pred;

  for (size_t f = 0; f < F; ++f) {
    const auto& fm = model.folds[f];
    std::vector<float> x_rg, x_na;
    std::vector<int32_t> x_cat_m;
    PreprocessRowsForFold(fm, X_num, n_num, X_cat, n_cat, nullptr, n_rows, nthreads, &x_rg, &x_na, &x_cat_m);
    std::vector<double> fpred;
    bool ran_gpu = false;
#ifdef USE_CUDA
    if (want_cuda_pred) {
      ran_gpu = PredictNeuralTabularFoldCUDA(fm, x_rg.data(), x_na.data(), x_cat_m.data(), n_rows, model.task, &fpred);
      if (!ran_gpu && (device_mode == 1 || (device_mode == -1 && HasCUDANeuralTabularDevice()) ||
                       (device_mode == -2 && use_cuda != 0 && HasCUDANeuralTabularDevice()))) {
        Log::Warning("PredictNeuralTabular: CUDA fold forward pass unavailable (d_in=%d, n_rows=%" PRId64
                     "); falling back to CPU.",
                     fm.d_in, n_rows);
      }
    }
#endif
#ifdef USE_METAL
    if (!ran_gpu && want_metal_pred) {
      ran_gpu = PredictNeuralTabularFoldMetal(fm, x_rg.data(), x_na.data(), x_cat_m.data(), n_rows, model.task, &fpred);
      if (!ran_gpu && (device_mode == 2 || (device_mode == -1 && HasMetalNeuralTabularDevice()))) {
        Log::Warning("PredictNeuralTabular: Metal fold forward pass unavailable (d_in=%d, n_rows=%" PRId64
                     "); falling back to CPU.",
                     fm.d_in, n_rows);
      }
    }
#endif
    if (!ran_gpu) {
      PredictFoldCPU(fm, x_rg.data(), x_na.data(), x_cat_m.data(), n_rows, model.task, nthreads, &fpred);
    }
    for (size_t i = 0; i < avg_prob.size(); ++i) {
      avg_prob[i] += fpred[i] * inv_F;
    }
  }
  ProbToRawMargins(avg_prob, n_rows, model.task, c_out, out_preds);
}

}  // namespace Falcata
