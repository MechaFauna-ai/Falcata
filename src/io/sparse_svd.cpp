/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "sparse_svd.hpp"

#include <Falcata/c_api.h>
#include <Falcata/cat_ctr_pool.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace Falcata {

namespace {

inline double ReadValSVD(const void* data,
                         int data_type,
                         int64_t nrow,
                         int32_t ncol,
                         int is_row_major,
                         int64_t r,
                         int32_t c) {
  const size_t idx = (is_row_major != 0)
                         ? (static_cast<size_t>(r) * static_cast<size_t>(ncol) + static_cast<size_t>(c))
                         : (static_cast<size_t>(c) * static_cast<size_t>(nrow) + static_cast<size_t>(r));
  if (data_type == C_API_DTYPE_FLOAT32) {
    return static_cast<double>(reinterpret_cast<const float*>(data)[idx]);
  }
  return reinterpret_cast<const double*>(data)[idx];
}

inline uint64_t SplitMix64SVD(uint64_t* state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

inline double RandUniform01SVD(uint64_t* state) {
  // Map to (0, 1) strictly avoiding 0 for Box-Muller log().
  const uint64_t u = SplitMix64SVD(state) >> 11;
  return (static_cast<double>(u) + 0.5) * (1.0 / 9007199254740992.0);
}

inline int32_t LookupCatTermSVD(const std::vector<int64_t>& svd_cat_offsets,
                                const std::vector<uint32_t>& svd_cat_keys,
                                const std::vector<int32_t>& svd_cat_term_ids,
                                int32_t ci,
                                uint32_t key) {
  const int64_t lo = svd_cat_offsets[static_cast<size_t>(ci)];
  const int64_t hi = svd_cat_offsets[static_cast<size_t>(ci + 1)];
  int64_t l = lo, r = hi;
  while (l < r) {
    const int64_t mid = l + ((r - l) >> 1);
    if (svd_cat_keys[static_cast<size_t>(mid)] < key) {
      l = mid + 1;
    } else {
      r = mid;
    }
  }
  return (l < hi && svd_cat_keys[static_cast<size_t>(l)] == key) ? svd_cat_term_ids[static_cast<size_t>(l)] : -1;
}

}  // namespace

int32_t OrthonormalizeRowMajor(std::vector<double>* mat, int64_t rows, int32_t cols) {
  double* a = mat->data();
  const size_t stride = static_cast<size_t>(cols);
  const size_t n = static_cast<size_t>(rows);
  // Work on contiguous columns: striding through the row-major matrix misses the cache on almost every read.
  // The operations and their order are those of the row-major loops, so the result has the same bits.
  std::vector<double> columns(n * stride);
  for (size_t i = 0; i < n; ++i) {
    for (size_t c = 0; c < stride; ++c) {
      columns[c * n + i] = a[i * stride + c];
    }
  }
  for (size_t j = 0; j < stride; ++j) {
    double* col_j = columns.data() + j * n;
    for (int pass = 0; pass < 2; ++pass) {
      for (size_t k = 0; k < j; ++k) {
        const double* col_k = columns.data() + k * n;
        double dot = 0.0;
        for (size_t i = 0; i < n; ++i) {
          dot += col_k[i] * col_j[i];
        }
        for (size_t i = 0; i < n; ++i) {
          col_j[i] -= dot * col_k[i];
        }
      }
    }
    double norm_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
      norm_sq += col_j[i] * col_j[i];
    }
    if (norm_sq > 1e-24 && std::isfinite(norm_sq)) {
      const double inv_n = 1.0 / std::sqrt(norm_sq);
      for (size_t i = 0; i < n; ++i) {
        col_j[i] *= inv_n;
      }
    } else {
      std::fill(col_j, col_j + n, 0.0);
    }
  }
  for (size_t i = 0; i < n; ++i) {
    for (size_t c = 0; c < stride; ++c) {
      a[i * stride + c] = columns[c * n + i];
    }
  }
  return cols;
}

namespace {

// Cyclic Jacobi symmetric eigendecomposition for small symmetric s x s matrix G (s <= 40).
// Outputs eigenvalues in descending order and eigenvectors as columns of U (row-major s x s).
void JacobiSymmetricEigen(const std::vector<double>& G_in,
                          int32_t s,
                          std::vector<double>* eigvals,
                          std::vector<double>* eigvecs) {
  std::vector<double> A = G_in;
  std::vector<double> V(static_cast<size_t>(s) * static_cast<size_t>(s), 0.0);
  for (int32_t i = 0; i < s; ++i) {
    V[static_cast<size_t>(i) * static_cast<size_t>(s) + static_cast<size_t>(i)] = 1.0;
  }
  const size_t ss = static_cast<size_t>(s);
  double max_diag = 0.0;
  for (int32_t i = 0; i < s; ++i) {
    const double d = std::fabs(A[static_cast<size_t>(i) * ss + static_cast<size_t>(i)]);
    if (d > max_diag) max_diag = d;
  }
  const double stop_tol = std::max(1e-15, max_diag * 1e-13);
  constexpr int kMaxSweeps = 50;
  for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
    double max_off = 0.0;
    for (int32_t p = 0; p < s; ++p) {
      for (int32_t q = p + 1; q < s; ++q) {
        const double apq = A[static_cast<size_t>(p) * ss + static_cast<size_t>(q)];
        const double abs_apq = std::fabs(apq);
        if (abs_apq > max_off) max_off = abs_apq;
        if (abs_apq <= stop_tol * 1e-2) continue;
        const double app = A[static_cast<size_t>(p) * ss + static_cast<size_t>(p)];
        const double aqq = A[static_cast<size_t>(q) * ss + static_cast<size_t>(q)];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                      : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double sn = t * c;
        A[static_cast<size_t>(p) * ss + static_cast<size_t>(p)] = app - t * apq;
        A[static_cast<size_t>(q) * ss + static_cast<size_t>(q)] = aqq + t * apq;
        A[static_cast<size_t>(p) * ss + static_cast<size_t>(q)] = 0.0;
        A[static_cast<size_t>(q) * ss + static_cast<size_t>(p)] = 0.0;
        for (int32_t r = 0; r < s; ++r) {
          if (r == p || r == q) continue;
          const double arp = A[static_cast<size_t>(r) * ss + static_cast<size_t>(p)];
          const double arq = A[static_cast<size_t>(r) * ss + static_cast<size_t>(q)];
          const double nrp = c * arp - sn * arq;
          const double nrq = sn * arp + c * arq;
          A[static_cast<size_t>(r) * ss + static_cast<size_t>(p)] = nrp;
          A[static_cast<size_t>(p) * ss + static_cast<size_t>(r)] = nrp;
          A[static_cast<size_t>(r) * ss + static_cast<size_t>(q)] = nrq;
          A[static_cast<size_t>(q) * ss + static_cast<size_t>(r)] = nrq;
        }
        for (int32_t r = 0; r < s; ++r) {
          const double vrp = V[static_cast<size_t>(r) * ss + static_cast<size_t>(p)];
          const double vrq = V[static_cast<size_t>(r) * ss + static_cast<size_t>(q)];
          V[static_cast<size_t>(r) * ss + static_cast<size_t>(p)] = c * vrp - sn * vrq;
          V[static_cast<size_t>(r) * ss + static_cast<size_t>(q)] = sn * vrp + c * vrq;
        }
      }
    }
    if (max_off <= stop_tol) break;
  }

  std::vector<int32_t> order(static_cast<size_t>(s));
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int32_t i, int32_t j) {
    const double li = A[static_cast<size_t>(i) * ss + static_cast<size_t>(i)];
    const double lj = A[static_cast<size_t>(j) * ss + static_cast<size_t>(j)];
    return (li != lj) ? (li > lj) : (i < j);
  });
  eigvals->resize(static_cast<size_t>(s));
  eigvecs->resize(static_cast<size_t>(s) * static_cast<size_t>(s));
  for (int32_t j = 0; j < s; ++j) {
    const int32_t src = order[static_cast<size_t>(j)];
    (*eigvals)[static_cast<size_t>(j)] = std::max(0.0, A[static_cast<size_t>(src) * ss + static_cast<size_t>(src)]);
    for (int32_t r = 0; r < s; ++r) {
      (*eigvecs)[static_cast<size_t>(r) * ss + static_cast<size_t>(j)] =
          V[static_cast<size_t>(r) * ss + static_cast<size_t>(src)];
    }
  }
}

// Y = A * Z (nrow x sketch_s), deterministic row-parallel sparse-dense product.
void SparseSVDMulAZ(const std::vector<int64_t>& row_ptr,
                    const std::vector<int32_t>& csr_terms,
                    const std::vector<double>& term_weights,
                    const std::vector<double>& row_inv_norm,
                    const std::vector<double>& Z,
                    int64_t nrow,
                    size_t ss,
                    int row_t,
                    std::vector<double>* Y) {
  (void)row_t;
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(row_t) schedule(static)
  for (int64_t r = 0; r < nrow; ++r) {
    OMP_LOOP_EX_BEGIN();
    double* y_row = Y->data() + static_cast<size_t>(r) * ss;
    std::fill(y_row, y_row + ss, 0.0);
    const double inv_n = row_inv_norm[static_cast<size_t>(r)];
    if (inv_n > 0.0) {
      const int64_t lo = row_ptr[static_cast<size_t>(r)];
      const int64_t hi = row_ptr[static_cast<size_t>(r + 1)];
      for (int64_t p = lo; p < hi; ++p) {
        const int32_t tid = csr_terms[static_cast<size_t>(p)];
        const double w = term_weights[static_cast<size_t>(tid)] * inv_n;
        const double* z_row = Z.data() + static_cast<size_t>(tid) * ss;
        for (size_t c = 0; c < ss; ++c) {
          y_row[c] += w * z_row[c];
        }
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

// Z = A^T * Y (M x sketch_s), bit-exact deterministic across thread counts via fixed chunk partitioning.
void SparseSVDMulATY(const std::vector<int64_t>& row_ptr,
                     const std::vector<int32_t>& csr_terms,
                     const std::vector<double>& term_weights,
                     const std::vector<double>& row_inv_norm,
                     const std::vector<double>& Y,
                     int64_t nrow,
                     int32_t M,
                     size_t ss,
                     int nthreads,
                     std::vector<double>* Z) {
  constexpr int kFixedChunks = 16;
  const int n_chunks = (nrow >= 1024) ? kFixedChunks : 1;
  const int nt = std::min<int>(std::max<int>(1, nthreads), n_chunks);
  (void)nt;
  std::vector<std::vector<double>> locals(static_cast<size_t>(n_chunks),
                                          std::vector<double>(static_cast<size_t>(M) * ss, 0.0));
  const int64_t chunk = (nrow + n_chunks - 1) / n_chunks;
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(nt) schedule(static, 1)
  for (int t = 0; t < n_chunks; ++t) {
    OMP_LOOP_EX_BEGIN();
    const int64_t r0 = static_cast<int64_t>(t) * chunk;
    const int64_t r1 = std::min<int64_t>(nrow, r0 + chunk);
    double* loc = locals[static_cast<size_t>(t)].data();
    for (int64_t r = r0; r < r1; ++r) {
      const double inv_n = row_inv_norm[static_cast<size_t>(r)];
      if (!(inv_n > 0.0)) continue;
      const double* y_row = Y.data() + static_cast<size_t>(r) * ss;
      const int64_t lo = row_ptr[static_cast<size_t>(r)];
      const int64_t hi = row_ptr[static_cast<size_t>(r + 1)];
      for (int64_t p = lo; p < hi; ++p) {
        const int32_t tid = csr_terms[static_cast<size_t>(p)];
        const double w = term_weights[static_cast<size_t>(tid)] * inv_n;
        double* dst = loc + static_cast<size_t>(tid) * ss;
        for (size_t c = 0; c < ss; ++c) {
          dst[c] += w * y_row[c];
        }
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
  std::fill(Z->begin(), Z->end(), 0.0);
  for (int t = 0; t < n_chunks; ++t) {
    const double* loc = locals[static_cast<size_t>(t)].data();
    for (size_t idx = 0; idx < Z->size(); ++idx) {
      (*Z)[idx] += loc[idx];
    }
  }
}

}  // namespace

void FitSparseSVDIntoFeaturePool(const void* data,
                                 int data_type,
                                 int64_t nrow,
                                 int32_t ncol,
                                 int is_row_major,
                                 const std::vector<int32_t>& num_cols,
                                 const std::vector<int32_t>& cat_cols,
                                 int32_t svd_rank,
                                 int32_t max_terms,
                                 uint64_t seed,
                                 int num_threads,
                                 EmbeddedFeaturePool* pool) {
  CHECK_NOTNULL(pool);
  pool->svd_rank = 0;
  pool->svd_num_terms = 0;
  pool->svd_na_cols.clear();
  pool->svd_bin_cols.clear();
  pool->svd_cat_cols.clear();
  pool->svd_cat_offsets.clear();
  pool->svd_cat_keys.clear();
  pool->svd_cat_term_ids.clear();
  pool->svd_weights.clear();
  pool->svd_V.clear();

  if (svd_rank <= 0 || nrow < 30 || ncol <= 0) {
    return;
  }
  const int32_t target_rank = std::min<int32_t>(svd_rank, EmbeddedFeaturePool::kMaxSVDRank);
  const int32_t cap_terms = std::max<int32_t>(16, std::min<int32_t>(max_terms, EmbeddedFeaturePool::kMaxSVDTerms));
  const int nthreads = std::max(1, num_threads);

  // Cap SVD fitting rows at 200,000 via deterministic stride subsampling so memory and runtime stay bounded.
  constexpr int64_t kMaxSVDFitRows = 200000;
  const int64_t fit_step = (nrow > kMaxSVDFitRows) ? (nrow / kMaxSVDFitRows) : 1;
  const int64_t n_fit = 1 + (nrow - 1) / fit_step;

  // 1) Profile numeric columns for missingness indicators and binary 0/1 indicators.
  const int32_t n_num = static_cast<int32_t>(num_cols.size());
  std::vector<int64_t> num_na_cnt(static_cast<size_t>(n_num), 0);
  std::vector<int64_t> num_bin_pos_cnt(static_cast<size_t>(n_num), 0);
  std::vector<uint8_t> num_is_bin(static_cast<size_t>(n_num), 0u);
  if (n_num > 0) {
    const int t = std::min<int>(nthreads, n_num);
    (void)t;
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(t) schedule(static)
    for (int32_t j = 0; j < n_num; ++j) {
      OMP_LOOP_EX_BEGIN();
      const int32_t col = num_cols[static_cast<size_t>(j)];
      int64_t na_c = 0;
      int64_t pos_c = 0;
      int64_t fin_c = 0;
      bool all_01 = true;
      for (int64_t si = 0; si < n_fit; ++si) {
        const int64_t r = si * fit_step;
        const double v = ReadValSVD(data, data_type, nrow, ncol, is_row_major, r, col);
        if (!std::isfinite(v)) {
          ++na_c;
        } else {
          ++fin_c;
          if (v == 1.0) {
            ++pos_c;
          } else if (v != 0.0) {
            all_01 = false;
          }
        }
      }
      num_na_cnt[static_cast<size_t>(j)] = na_c;
      num_bin_pos_cnt[static_cast<size_t>(j)] = pos_c;
      if (all_01 && fin_c > 0 && pos_c > 0 && pos_c < fin_c) {
        num_is_bin[static_cast<size_t>(j)] = 1u;
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }

  std::vector<int32_t> svd_na_cols;
  std::vector<int64_t> na_df;
  std::vector<int32_t> svd_bin_cols;
  std::vector<int64_t> bin_df;
  const double d_nfit = static_cast<double>(n_fit);
  for (int32_t j = 0; j < n_num; ++j) {
    const double na_rate = static_cast<double>(num_na_cnt[static_cast<size_t>(j)]) / d_nfit;
    if (na_rate >= 0.02 && na_rate <= 0.98) {
      svd_na_cols.push_back(num_cols[static_cast<size_t>(j)]);
      na_df.push_back(num_na_cnt[static_cast<size_t>(j)]);
    }
    if (num_is_bin[static_cast<size_t>(j)] != 0u) {
      const double pr = static_cast<double>(num_bin_pos_cnt[static_cast<size_t>(j)]) / d_nfit;
      if (pr >= 0.01 && pr <= 0.99) {
        svd_bin_cols.push_back(num_cols[static_cast<size_t>(j)]);
        bin_df.push_back(num_bin_pos_cnt[static_cast<size_t>(j)]);
      }
    }
  }
  // Allocate NA + binary budget cleanly: reserve half for categoricals only when categoricals exist.
  const int32_t n_cat = static_cast<int32_t>(cat_cols.size());
  const int32_t max_na_bin = (n_cat > 0) ? std::max<int32_t>(16, cap_terms / 2) : cap_terms;
  const int32_t total_na_bin = static_cast<int32_t>(svd_na_cols.size() + svd_bin_cols.size());
  if (total_na_bin > max_na_bin) {
    const int32_t half = max_na_bin / 2;
    int32_t na_cap = std::min<int32_t>(static_cast<int32_t>(svd_na_cols.size()), half);
    int32_t bin_cap = std::min<int32_t>(static_cast<int32_t>(svd_bin_cols.size()), max_na_bin - na_cap);
    na_cap = std::min<int32_t>(static_cast<int32_t>(svd_na_cols.size()), max_na_bin - bin_cap);
    svd_na_cols.resize(static_cast<size_t>(na_cap));
    na_df.resize(svd_na_cols.size());
    svd_bin_cols.resize(static_cast<size_t>(bin_cap));
    bin_df.resize(svd_bin_cols.size());
  }

  // 2) Profile categorical columns for top-frequency one-hot levels (including missing code 0 if 2..98%).
  const int32_t rem_budget = std::max<int32_t>(0, cap_terms - static_cast<int32_t>(svd_na_cols.size() + svd_bin_cols.size()));
  const int32_t max_per_cat =
      (n_cat > 0) ? std::max<int32_t>(4, std::min<int32_t>(64, rem_budget / n_cat)) : 0;
  const int64_t min_cat_cnt = std::max<int64_t>(5, std::min<int64_t>(20, n_fit / 500));

  std::vector<std::vector<std::pair<uint32_t, int64_t>>> cat_top_levels(static_cast<size_t>(n_cat));
  if (n_cat > 0 && rem_budget > 0) {
    const int t = std::min<int>(nthreads, n_cat);
    (void)t;
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(t) schedule(dynamic, 1)
    for (int32_t c = 0; c < n_cat; ++c) {
      OMP_LOOP_EX_BEGIN();
      const int32_t col = cat_cols[static_cast<size_t>(c)];
      std::vector<uint32_t> codes(static_cast<size_t>(n_fit));
      for (int64_t si = 0; si < n_fit; ++si) {
        const int64_t r = si * fit_step;
        codes[static_cast<size_t>(si)] =
            EmbeddedCatCTRPool::EncodeCatCode(ReadValSVD(data, data_type, nrow, ncol, is_row_major, r, col));
      }
      std::sort(codes.begin(), codes.end());
      std::vector<std::pair<uint32_t, int64_t>> freqs;
      for (size_t i = 0; i < codes.size();) {
        const uint32_t key = codes[i];
        size_t j = i + 1;
        while (j < codes.size() && codes[j] == key) ++j;
        const int64_t cnt = static_cast<int64_t>(j - i);
        const double rate = static_cast<double>(cnt) / d_nfit;
        if (cnt >= min_cat_cnt && rate <= 0.98) {
          if (key != 0u || rate >= 0.02) {
            freqs.emplace_back(key, cnt);
          }
        }
        i = j;
      }
      if (freqs.size() >= 2) {
        std::sort(freqs.begin(), freqs.end(),
                  [](const std::pair<uint32_t, int64_t>& a, const std::pair<uint32_t, int64_t>& b) {
                    return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
                  });
        if (static_cast<int32_t>(freqs.size()) > max_per_cat) {
          freqs.resize(static_cast<size_t>(max_per_cat));
        }
        cat_top_levels[static_cast<size_t>(c)] = std::move(freqs);
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }

  // Assign contiguous term IDs [0 .. M) and build sorted CSR categorical lookup tables.
  std::vector<double> term_weights;
  term_weights.reserve(static_cast<size_t>(cap_terms));
  int32_t next_term = 0;
  for (size_t j = 0; j < svd_na_cols.size(); ++j) {
    term_weights.push_back(std::log((d_nfit + 1.0) / (static_cast<double>(na_df[j]) + 1.0)) + 1.0);
    ++next_term;
  }
  for (size_t j = 0; j < svd_bin_cols.size(); ++j) {
    term_weights.push_back(std::log((d_nfit + 1.0) / (static_cast<double>(bin_df[j]) + 1.0)) + 1.0);
    ++next_term;
  }

  std::vector<int32_t> svd_cat_cols;
  std::vector<int64_t> svd_cat_offsets;
  std::vector<uint32_t> svd_cat_keys;
  std::vector<int32_t> svd_cat_term_ids;
  svd_cat_offsets.push_back(0);
  for (int32_t c = 0; c < n_cat && next_term < cap_terms; ++c) {
    auto& lvls = cat_top_levels[static_cast<size_t>(c)];
    if (lvls.empty()) continue;
    const int32_t avail = cap_terms - next_term;
    if (static_cast<int32_t>(lvls.size()) > avail) {
      lvls.resize(static_cast<size_t>(avail));
    }
    // Assign term IDs, then sort pairs by key ascending for O(log L) binary search at inference.
    std::vector<std::pair<uint32_t, int32_t>> key_tid;
    key_tid.reserve(lvls.size());
    for (const auto& kv : lvls) {
      const int32_t tid = next_term++;
      term_weights.push_back(std::log((d_nfit + 1.0) / (static_cast<double>(kv.second) + 1.0)) + 1.0);
      key_tid.emplace_back(kv.first, tid);
    }
    std::sort(key_tid.begin(), key_tid.end(),
              [](const std::pair<uint32_t, int32_t>& a, const std::pair<uint32_t, int32_t>& b) {
                return a.first < b.first;
              });
    svd_cat_cols.push_back(cat_cols[static_cast<size_t>(c)]);
    for (const auto& kt : key_tid) {
      svd_cat_keys.push_back(kt.first);
      svd_cat_term_ids.push_back(kt.second);
    }
    svd_cat_offsets.push_back(static_cast<int64_t>(svd_cat_keys.size()));
  }

  const int32_t M = next_term;
  if (M < std::max<int32_t>(target_rank + 2, 12)) {
    return;
  }

  // 3) Materialize sparse CSR matrix A (n_fit x M) with row L2 normalization of TF-IDF weights.
  const int32_t n_na = static_cast<int32_t>(svd_na_cols.size());
  const int32_t n_bin = static_cast<int32_t>(svd_bin_cols.size());
  const int32_t n_sc = static_cast<int32_t>(svd_cat_cols.size());

  std::vector<int64_t> row_counts(static_cast<size_t>(n_fit), 0);
  std::vector<double> row_inv_norm(static_cast<size_t>(n_fit), 0.0);
  const int row_t = (n_fit >= 512) ? nthreads : 1;
  (void)row_t;

  {
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(row_t) schedule(static)
    for (int64_t si = 0; si < n_fit; ++si) {
      OMP_LOOP_EX_BEGIN();
      const int64_t r = si * fit_step;
      int64_t cnt = 0;
      double nsq = 0.0;
      for (int32_t j = 0; j < n_na; ++j) {
        const double x = ReadValSVD(data, data_type, nrow, ncol, is_row_major, r, svd_na_cols[static_cast<size_t>(j)]);
        if (!std::isfinite(x)) {
          const double w = term_weights[static_cast<size_t>(j)];
          nsq += w * w;
          ++cnt;
        }
      }
      for (int32_t j = 0; j < n_bin; ++j) {
        const double x = ReadValSVD(data, data_type, nrow, ncol, is_row_major, r, svd_bin_cols[static_cast<size_t>(j)]);
        if (std::isfinite(x) && x > 0.5) {
          const double w = term_weights[static_cast<size_t>(n_na + j)];
          nsq += w * w;
          ++cnt;
        }
      }
      for (int32_t ci = 0; ci < n_sc; ++ci) {
        const double x = ReadValSVD(data, data_type, nrow, ncol, is_row_major, r, svd_cat_cols[static_cast<size_t>(ci)]);
        const uint32_t key = EmbeddedCatCTRPool::EncodeCatCode(x);
        const int32_t tid = LookupCatTermSVD(svd_cat_offsets, svd_cat_keys, svd_cat_term_ids, ci, key);
        if (tid >= 0) {
          const double w = term_weights[static_cast<size_t>(tid)];
          nsq += w * w;
          ++cnt;
        }
      }
      row_counts[static_cast<size_t>(si)] = cnt;
      row_inv_norm[static_cast<size_t>(si)] = (nsq > 0.0) ? (1.0 / std::sqrt(nsq)) : 0.0;
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }

  std::vector<int64_t> row_ptr(static_cast<size_t>(n_fit + 1), 0);
  for (int64_t si = 0; si < n_fit; ++si) {
    row_ptr[static_cast<size_t>(si + 1)] = row_ptr[static_cast<size_t>(si)] + row_counts[static_cast<size_t>(si)];
  }
  const int64_t nnz = row_ptr[static_cast<size_t>(n_fit)];
  if (nnz <= 0) {
    return;
  }
  std::vector<int32_t> csr_terms(static_cast<size_t>(nnz));
  {
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(row_t) schedule(static)
    for (int64_t si = 0; si < n_fit; ++si) {
      OMP_LOOP_EX_BEGIN();
      const int64_t r = si * fit_step;
      int64_t pos = row_ptr[static_cast<size_t>(si)];
      for (int32_t j = 0; j < n_na; ++j) {
        const double x = ReadValSVD(data, data_type, nrow, ncol, is_row_major, r, svd_na_cols[static_cast<size_t>(j)]);
        if (!std::isfinite(x)) csr_terms[static_cast<size_t>(pos++)] = j;
      }
      for (int32_t j = 0; j < n_bin; ++j) {
        const double x = ReadValSVD(data, data_type, nrow, ncol, is_row_major, r, svd_bin_cols[static_cast<size_t>(j)]);
        if (std::isfinite(x) && x > 0.5) csr_terms[static_cast<size_t>(pos++)] = n_na + j;
      }
      for (int32_t ci = 0; ci < n_sc; ++ci) {
        const double x = ReadValSVD(data, data_type, nrow, ncol, is_row_major, r, svd_cat_cols[static_cast<size_t>(ci)]);
        const uint32_t key = EmbeddedCatCTRPool::EncodeCatCode(x);
        const int32_t tid = LookupCatTermSVD(svd_cat_offsets, svd_cat_keys, svd_cat_term_ids, ci, key);
        if (tid >= 0) csr_terms[static_cast<size_t>(pos++)] = tid;
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }

  // 4) Halko-Martinsson-Tropp Randomized SVD (oversampling p=8, q=2 power iterations).
  const int32_t eff_rank = static_cast<int32_t>(std::min<int64_t>(target_rank, std::min<int64_t>(M, n_fit)));
  const int32_t sketch_s = static_cast<int32_t>(std::min<int64_t>(eff_rank + 8, std::min<int64_t>(M, n_fit)));
  const size_t ss = static_cast<size_t>(sketch_s);

  std::vector<double> Z(static_cast<size_t>(M) * ss, 0.0);
  uint64_t rng_state = seed ^ 0x9e3779b97f4a7c15ULL;
  constexpr double kTwoPi = 6.28318530717958647692;
  for (size_t idx = 0; idx < Z.size(); idx += 2) {
    const double u1 = RandUniform01SVD(&rng_state);
    const double u2 = RandUniform01SVD(&rng_state);
    const double rad = std::sqrt(-2.0 * std::log(u1));
    Z[idx] = rad * std::cos(kTwoPi * u2);
    if (idx + 1 < Z.size()) {
      Z[idx + 1] = rad * std::sin(kTwoPi * u2);
    }
  }

  std::vector<double> Y(static_cast<size_t>(n_fit) * ss, 0.0);

  // Range finder + q = 2 power iterations.
  SparseSVDMulAZ(row_ptr, csr_terms, term_weights, row_inv_norm, Z, n_fit, ss, row_t, &Y);
  OrthonormalizeRowMajor(&Y, n_fit, sketch_s);
  for (int it = 0; it < 2; ++it) {
    SparseSVDMulATY(row_ptr, csr_terms, term_weights, row_inv_norm, Y, n_fit, M, ss, nthreads, &Z);
    OrthonormalizeRowMajor(&Z, M, sketch_s);
    SparseSVDMulAZ(row_ptr, csr_terms, term_weights, row_inv_norm, Z, n_fit, ss, row_t, &Y);
    OrthonormalizeRowMajor(&Y, n_fit, sketch_s);
  }

  // B^T = A^T * Q  (M x s)
  SparseSVDMulATY(row_ptr, csr_terms, term_weights, row_inv_norm, Y, n_fit, M, ss, nthreads, &Z);

  // Gram matrix G = B * B^T = (B^T)^T * (B^T)  (s x s)
  std::vector<double> G(ss * ss, 0.0);
  for (int32_t m = 0; m < M; ++m) {
    const double* bt = Z.data() + static_cast<size_t>(m) * ss;
    for (int32_t i = 0; i < sketch_s; ++i) {
      const double bi = bt[static_cast<size_t>(i)];
      for (int32_t j = i; j < sketch_s; ++j) {
        G[static_cast<size_t>(i) * ss + static_cast<size_t>(j)] += bi * bt[static_cast<size_t>(j)];
      }
    }
  }
  for (int32_t i = 0; i < sketch_s; ++i) {
    for (int32_t j = 0; j < i; ++j) {
      G[static_cast<size_t>(i) * ss + static_cast<size_t>(j)] =
          G[static_cast<size_t>(j) * ss + static_cast<size_t>(i)];
    }
  }

  std::vector<double> eigvals;
  std::vector<double> eigvecs;
  JacobiSymmetricEigen(G, sketch_s, &eigvals, &eigvecs);

  // Extract top non-degenerate right singular vectors V_k (M x k_out) using relative eigenvalue cutoff.
  const double eig_cutoff = (sketch_s > 0) ? std::max(1e-12, eigvals[0] * 1e-10) : 1e-12;
  int32_t k_out = 0;
  for (int32_t j = 0; j < eff_rank; ++j) {
    if (eigvals[static_cast<size_t>(j)] > eig_cutoff) {
      ++k_out;
    } else {
      break;
    }
  }
  if (k_out <= 0) {
    return;
  }

  std::vector<double> V_out(static_cast<size_t>(M) * static_cast<size_t>(k_out), 0.0);
  for (int32_t j = 0; j < k_out; ++j) {
    const double inv_sig = 1.0 / std::sqrt(eigvals[static_cast<size_t>(j)]);
    double norm_sq = 0.0;
    double max_abs = -1.0;
    double max_val = 1.0;
    for (int32_t m = 0; m < M; ++m) {
      const double* bt = Z.data() + static_cast<size_t>(m) * ss;
      double acc = 0.0;
      for (int32_t r = 0; r < sketch_s; ++r) {
        acc += bt[static_cast<size_t>(r)] * eigvecs[static_cast<size_t>(r) * ss + static_cast<size_t>(j)];
      }
      const double vj = acc * inv_sig;
      V_out[static_cast<size_t>(m) * static_cast<size_t>(k_out) + static_cast<size_t>(j)] = vj;
      norm_sq += vj * vj;
      const double av = std::fabs(vj);
      if (av > max_abs) {
        max_abs = av;
        max_val = vj;
      }
    }
    const double scale = ((norm_sq > 0.0) ? (1.0 / std::sqrt(norm_sq)) : 0.0) * ((max_val < 0.0) ? -1.0 : 1.0);
    for (int32_t m = 0; m < M; ++m) {
      V_out[static_cast<size_t>(m) * static_cast<size_t>(k_out) + static_cast<size_t>(j)] *= scale;
    }
  }

  pool->svd_rank = k_out;
  pool->svd_num_terms = M;
  pool->svd_na_cols = std::move(svd_na_cols);
  pool->svd_bin_cols = std::move(svd_bin_cols);
  pool->svd_cat_cols = std::move(svd_cat_cols);
  pool->svd_cat_offsets = std::move(svd_cat_offsets);
  pool->svd_cat_keys = std::move(svd_cat_keys);
  pool->svd_cat_term_ids = std::move(svd_cat_term_ids);
  pool->svd_weights = std::move(term_weights);
  pool->svd_V = std::move(V_out);
}

}  // namespace Falcata
