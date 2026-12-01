/*!
 * Copyright (c) 2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include "linear_leaf_solver.h"

#include <Eigen/Core>
#include <Eigen/LU>

#include <vector>

namespace Falcata {

namespace LinearLeafSolver {

void SolveAndStore(Tree* tree, int leaf, int num_feat,
                   const double* xthx, const double* xtg,
                   const std::vector<int>& features_inner,
                   const Dataset* train_data, double lambda,
                   bool is_refit, double decay_rate, double shrinkage,
                   const std::vector<int>& old_coeff_idx) {
  const int dim = num_feat + 1;
  Eigen::MatrixXd XTHX_mat(dim, dim);
  Eigen::MatrixXd XTg_mat(dim, 1);
  int j = 0;
  for (int feat1 = 0; feat1 < dim; ++feat1) {
    XTHX_mat(feat1, feat1) = (feat1 < num_feat) ? (xthx[j] + lambda) : xthx[j];
    ++j;
    for (int feat2 = feat1 + 1; feat2 < dim; ++feat2) {
      const double v = xthx[j++];
      XTHX_mat(feat1, feat2) = v;
      XTHX_mat(feat2, feat1) = v;
    }
    XTg_mat(feat1) = xtg[feat1];
  }
  Eigen::MatrixXd coeffs = -XTHX_mat.fullPivLu().inverse() * XTg_mat;
  std::vector<double> coeffs_vec;
  std::vector<int> features_new;
  coeffs_vec.reserve(num_feat);
  features_new.reserve(num_feat);
  if (is_refit) {
    const std::vector<double> old_coeffs = tree->LeafCoeffs(leaf);
    for (int i = 0; i < num_feat; ++i) {
      features_new.push_back(features_inner[i]);
      // old_coeff_idx maps position i back to the original coefficient, since
      // some features may have been skipped (absent from the refit dataset).
      const int old_i = old_coeff_idx[i];
      coeffs_vec.push_back(decay_rate * old_coeffs[old_i] + (1.0 - decay_rate) * coeffs(i) * shrinkage);
    }
  } else {
    for (int i = 0; i < num_feat; ++i) {
      if (coeffs(i) < -kZeroThreshold || coeffs(i) > kZeroThreshold) {
        coeffs_vec.push_back(coeffs(i));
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
    tree->SetLeafConst(leaf, decay_rate * old_const + (1.0 - decay_rate) * coeffs(num_feat) * shrinkage);
  } else {
    tree->SetLeafConst(leaf, coeffs(num_feat));
  }
}

}  // namespace LinearLeafSolver

}  // namespace Falcata
