/*!
 * Copyright (c) 2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include "linear_leaf_solver.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace Falcata {

namespace LinearLeafSolver {

namespace {

constexpr int kStackMaxDim = 32;

}  // namespace

bool SolveNormalEquations(int n, const double* xthx, const double* xtg,
                          double lambda, double* out_coeffs) {
  if (n <= 0) {
    return false;
  }
  if (!std::isfinite(lambda)) {
    std::fill(out_coeffs, out_coeffs + n, 0.0);
    return false;
  }

  double work_stack[kStackMaxDim * kStackMaxDim + kStackMaxDim];
  int perm_stack[2 * kStackMaxDim];
  std::vector<double> work_heap;
  std::vector<int> perm_heap;

  const size_t dim = static_cast<size_t>(n);
  double* lu = nullptr;
  double* c = nullptr;
  int* row_perm = nullptr;
  int* col_perm = nullptr;

  if (n > kStackMaxDim) {
    work_heap.resize(dim * dim + dim);
    perm_heap.resize(2 * dim);
    lu = work_heap.data();
    c = lu + dim * dim;
    row_perm = perm_heap.data();
    col_perm = row_perm + dim;
  } else {
    lu = work_stack;
    c = work_stack + dim * dim;
    row_perm = perm_stack;
    col_perm = perm_stack + dim;
  }

  // Unpack symmetric upper triangle into a dense column-major matrix
  // lu[col * dim + row] and add ridge penalty lambda to feature diagonals
  // (0 .. n-2; n-1 is the intercept). Validate finiteness of all inputs.
  size_t tri_idx = 0;
  for (int i = 0; i < n; ++i) {
    for (int j = i; j < n; ++j) {
      double val = xthx[tri_idx++];
      if (i == j && i < n - 1) {
        val += lambda;
      }
      if (!std::isfinite(val)) {
        std::fill(out_coeffs, out_coeffs + n, 0.0);
        return false;
      }
      lu[static_cast<size_t>(j) * dim + static_cast<size_t>(i)] = val;
      lu[static_cast<size_t>(i) * dim + static_cast<size_t>(j)] = val;
    }
    if (!std::isfinite(xtg[i])) {
      std::fill(out_coeffs, out_coeffs + n, 0.0);
      return false;
    }
    row_perm[i] = i;
    col_perm[i] = i;
  }

  // Full-pivoting LU factorization: P * A * Q = L * U.
  int nonzero_pivots = n;
  double max_pivot = 0.0;
  for (int k = 0; k < n; ++k) {
    // Column-major scan matches Eigen::FullPivLU tie-break order.
    int piv_r = k;
    int piv_c = k;
    double max_abs = 0.0;
    for (int j = k; j < n; ++j) {
      const double* col_j = lu + static_cast<size_t>(j) * dim;
      for (int i = k; i < n; ++i) {
        const double a = std::abs(col_j[i]);
        if (a > max_abs) {
          max_abs = a;
          piv_r = i;
          piv_c = j;
        }
      }
    }

    if (max_abs == 0.0) {
      nonzero_pivots = k;
      break;
    }
    if (!std::isfinite(max_abs)) {
      std::fill(out_coeffs, out_coeffs + n, 0.0);
      return false;
    }
    if (max_abs > max_pivot) {
      max_pivot = max_abs;
    }

    if (piv_r != k) {
      for (int j = 0; j < n; ++j) {
        double* col_j = lu + static_cast<size_t>(j) * dim;
        std::swap(col_j[k], col_j[piv_r]);
      }
      std::swap(row_perm[k], row_perm[piv_r]);
    }
    if (piv_c != k) {
      double* col_k = lu + static_cast<size_t>(k) * dim;
      double* col_p = lu + static_cast<size_t>(piv_c) * dim;
      for (int i = 0; i < n; ++i) {
        std::swap(col_k[i], col_p[i]);
      }
      std::swap(col_perm[k], col_perm[piv_c]);
    }

    double* col_k = lu + static_cast<size_t>(k) * dim;
    const double pivot = col_k[k];
    for (int i = k + 1; i < n; ++i) {
      col_k[i] /= pivot;
    }
    for (int j = k + 1; j < n; ++j) {
      double* col_j = lu + static_cast<size_t>(j) * dim;
      const double u_kj = col_j[k];
      for (int i = k + 1; i < n; ++i) {
        col_j[i] -= col_k[i] * u_kj;
      }
    }
  }

  // Numerical rank using Higham's threshold (max_pivot * eps * n). Stopping at
  // the first sub-threshold pivot ensures every diagonal used in
  // back-substitution strictly exceeds thresh (and is finite and nonzero).
  const double thresh =
      max_pivot * (std::numeric_limits<double>::epsilon() * static_cast<double>(n));
  int rank = 0;
  while (rank < nonzero_pivots &&
         std::abs(lu[static_cast<size_t>(rank) * dim + static_cast<size_t>(rank)]) > thresh) {
    ++rank;
  }

  if (rank == 0) {
    std::fill(out_coeffs, out_coeffs + n, 0.0);
    return true;
  }

  // Step 1: c = P * (-xtg). Only the top `rank` entries are read below.
  for (int i = 0; i < rank; ++i) {
    c[i] = -xtg[row_perm[i]];
  }

  // Step 2: solve L[0:rank, 0:rank] * y = c (unit lower triangular, col AXPY).
  for (int j = 0; j < rank; ++j) {
    const double* col_j = lu + static_cast<size_t>(j) * dim;
    const double cj = c[j];
    for (int i = j + 1; i < rank; ++i) {
      c[i] -= col_j[i] * cj;
    }
  }

  // Step 3: solve U[0:rank, 0:rank] * z = y (upper triangular, col AXPY).
  for (int j = rank - 1; j >= 0; --j) {
    const double* col_j = lu + static_cast<size_t>(j) * dim;
    const double zj = c[j] / col_j[j];
    if (!std::isfinite(zj)) {
      std::fill(out_coeffs, out_coeffs + n, 0.0);
      return false;
    }
    c[j] = zj;
    for (int i = 0; i < j; ++i) {
      c[i] -= col_j[i] * zj;
    }
  }

  // Step 4: scatter out_coeffs = Q * [z; 0].
  for (int i = 0; i < rank; ++i) {
    out_coeffs[col_perm[i]] = c[i];
  }
  for (int i = rank; i < n; ++i) {
    out_coeffs[col_perm[i]] = 0.0;
  }
  return true;
}

void SolveAndStore(Tree* tree, int leaf, int num_feat,
                   const double* xthx, const double* xtg,
                   const std::vector<int>& features_inner,
                   const Dataset* train_data, double lambda,
                   bool is_refit, double decay_rate, double shrinkage,
                   const std::vector<int>& old_coeff_idx) {
  const int n = num_feat + 1;
  double coeffs_stack[kStackMaxDim];
  std::vector<double> coeffs_heap;
  double* coeffs = coeffs_stack;
  if (n > kStackMaxDim) {
    coeffs_heap.resize(static_cast<size_t>(n));
    coeffs = coeffs_heap.data();
  }
  if (!SolveNormalEquations(n, xthx, xtg, lambda, coeffs)) {
    // Non-finite normal equations or overflow: fall back to the constant leaf
    // output (for refit, decay existing feature coefficients toward zero).
    if (is_refit) {
      const double old_const = tree->LeafConst(leaf);
      const std::vector<double> old_coeffs = tree->LeafCoeffs(leaf);
      tree->SetLeafConst(
          leaf, decay_rate * old_const + (1.0 - decay_rate) * tree->LeafOutput(leaf) * shrinkage);
      tree->SetLeafFeaturesInner(leaf, features_inner);
      std::vector<int> features_raw(features_inner.size());
      std::vector<double> decayed_coeffs(features_inner.size(), 0.0);
      for (size_t i = 0; i < features_inner.size(); ++i) {
        features_raw[i] = train_data->RealFeatureIndex(features_inner[i]);
        decayed_coeffs[i] = decay_rate * old_coeffs[old_coeff_idx[i]];
      }
      tree->SetLeafFeatures(leaf, features_raw);
      tree->SetLeafCoeffs(leaf, decayed_coeffs);
    } else {
      tree->SetLeafFeaturesInner(leaf, {});
      tree->SetLeafFeatures(leaf, {});
      tree->SetLeafCoeffs(leaf, {});
      tree->SetLeafConst(leaf, tree->LeafOutput(leaf));
    }
    return;
  }

  std::vector<double> coeffs_vec;
  std::vector<int> features_new;
  const std::vector<double> old_coeffs = tree->LeafCoeffs(leaf);
  for (int i = 0; i < num_feat; ++i) {
    if (is_refit) {
      features_new.push_back(features_inner[i]);
      // old_coeff_idx maps position i back to the original coefficient, since
      // some features may have been skipped (absent from the refit dataset).
      const int old_i = old_coeff_idx[i];
      coeffs_vec.push_back(decay_rate * old_coeffs[old_i] + (1.0 - decay_rate) * coeffs[i] * shrinkage);
    } else {
      if (coeffs[i] < -kZeroThreshold || coeffs[i] > kZeroThreshold) {
        coeffs_vec.push_back(coeffs[i]);
        features_new.push_back(features_inner[i]);
      }
    }
  }
  tree->SetLeafFeaturesInner(leaf, features_new);
  std::vector<int> features_raw(features_new.size());
  for (size_t i = 0; i < features_new.size(); ++i) {
    features_raw[i] = train_data->RealFeatureIndex(features_new[i]);
  }
  tree->SetLeafFeatures(leaf, features_raw);
  tree->SetLeafCoeffs(leaf, coeffs_vec);
  if (is_refit) {
    const double old_const = tree->LeafConst(leaf);
    tree->SetLeafConst(leaf, decay_rate * old_const + (1.0 - decay_rate) * coeffs[num_feat] * shrinkage);
  } else {
    tree->SetLeafConst(leaf, coeffs[num_feat]);
  }
}

void StoreRefitConstant(Tree* tree, int leaf,
                        const std::vector<int>& features_inner,
                        const Dataset* train_data,
                        double decay_rate, double shrinkage) {
  const double old_const = tree->LeafConst(leaf);
  tree->SetLeafConst(
      leaf, decay_rate * old_const + (1.0 - decay_rate) * tree->LeafOutput(leaf) * shrinkage);
  std::vector<int> features_raw(features_inner.size());
  for (size_t i = 0; i < features_inner.size(); ++i) {
    features_raw[i] = train_data->RealFeatureIndex(features_inner[i]);
  }
  tree->SetLeafFeaturesInner(leaf, features_inner);
  tree->SetLeafFeatures(leaf, features_raw);
  tree->SetLeafCoeffs(leaf, std::vector<double>(features_inner.size(), 0.0));
}

}  // namespace LinearLeafSolver

}  // namespace Falcata
