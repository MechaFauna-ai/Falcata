/*!
 * Copyright (c) 2017-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2017-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <Falcata/objective_function.h>
#include <Falcata/prediction_early_stop.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gbdt.h"

namespace Falcata {

namespace {

inline bool IsRowFloatFinite(const double* row, int count) {
  for (int j = 0; j < count; ++j) {
    if (!std::isfinite(static_cast<float>(row[j]))) {
      return false;
    }
  }
  return true;
}

inline bool AreAllRowsFloatFinite(const double* const* rows, int num_rows, int count) {
  for (int r = 0; r < num_rows; ++r) {
    if (!IsRowFloatFinite(rows[r], count)) {
      return false;
    }
  }
  return true;
}

inline void Eval4ScalarTrees(const FlatForest& ff,
                             const std::vector<std::unique_ptr<Tree>>& models,
                             int t0, int t1, int t2, int t3,
                             const double* features,
                             double* v0, double* v1, double* v2, double* v3,
                             bool row_float_finite = false) {
  const FlatNode* nodes = ff.nodes.data();
  const double* leaves = ff.leaf_values.data();
  const FlatTreeMeta* metas = ff.trees.data();
  const FlatTreeMeta& m0 = metas[t0];
  const FlatTreeMeta& m1 = metas[t1];
  const FlatTreeMeta& m2 = metas[t2];
  const FlatTreeMeta& m3 = metas[t3];
  if (m0.kind == kFlatSimple && m1.kind == kFlatSimple &&
      m2.kind == kFlatSimple && m3.kind == kFlatSimple) {
    int l0, l1, l2, l3;
    FlatForestEval::TraverseSimple4Trees(
        nodes + m0.node_offset, nodes + m1.node_offset,
        nodes + m2.node_offset, nodes + m3.node_offset,
        features, &l0, &l1, &l2, &l3);
    *v0 = leaves[m0.leaf_offset + l0];
    *v1 = leaves[m1.leaf_offset + l1];
    *v2 = leaves[m2.leaf_offset + l2];
    *v3 = leaves[m3.leaf_offset + l3];
  } else if (FlatForestEval::IsCatInlineCompatible(m0.kind) &&
             FlatForestEval::IsCatInlineCompatible(m1.kind) &&
             FlatForestEval::IsCatInlineCompatible(m2.kind) &&
             FlatForestEval::IsCatInlineCompatible(m3.kind)) {
    int l0, l1, l2, l3;
    FlatForestEval::TraverseCatInline4Trees(
        nodes + m0.node_offset, nodes + m1.node_offset,
        nodes + m2.node_offset, nodes + m3.node_offset,
        features, &l0, &l1, &l2, &l3);
    *v0 = leaves[m0.leaf_offset + l0];
    *v1 = leaves[m1.leaf_offset + l1];
    *v2 = leaves[m2.leaf_offset + l2];
    *v3 = leaves[m3.leaf_offset + l3];
  } else if (FlatForestEval::IsCatMultiCompatible(m0.kind) &&
             FlatForestEval::IsCatMultiCompatible(m1.kind) &&
             FlatForestEval::IsCatMultiCompatible(m2.kind) &&
             FlatForestEval::IsCatMultiCompatible(m3.kind)) {
    int l0, l1, l2, l3;
    FlatForestEval::TraverseCatMulti4Trees(
        nodes + m0.node_offset, nodes + m1.node_offset,
        nodes + m2.node_offset, nodes + m3.node_offset,
        ff.cat_words.data(), features, &l0, &l1, &l2, &l3);
    *v0 = leaves[m0.leaf_offset + l0];
    *v1 = leaves[m1.leaf_offset + l1];
    *v2 = leaves[m2.leaf_offset + l2];
    *v3 = leaves[m3.leaf_offset + l3];
  } else if (FlatForestEval::IsCatGeneralCompatible(m0.kind) &&
             FlatForestEval::IsCatGeneralCompatible(m1.kind) &&
             FlatForestEval::IsCatGeneralCompatible(m2.kind) &&
             FlatForestEval::IsCatGeneralCompatible(m3.kind)) {
    int l0, l1, l2, l3;
    FlatForestEval::TraverseCatGeneral4Trees(
        nodes + m0.node_offset, nodes + m1.node_offset,
        nodes + m2.node_offset, nodes + m3.node_offset,
        ff.cat_words.data(), features, &l0, &l1, &l2, &l3);
    *v0 = leaves[m0.leaf_offset + l0];
    *v1 = leaves[m1.leaf_offset + l1];
    *v2 = leaves[m2.leaf_offset + l2];
    *v3 = leaves[m3.leaf_offset + l3];
  } else if (m0.kind == kFlatLinearSimple && m1.kind == kFlatLinearSimple &&
             m2.kind == kFlatLinearSimple && m3.kind == kFlatLinearSimple) {
    int l0, l1, l2, l3;
    FlatForestEval::TraverseSimple4Trees(
        nodes + m0.node_offset, nodes + m1.node_offset,
        nodes + m2.node_offset, nodes + m3.node_offset,
        features, &l0, &l1, &l2, &l3);
    const FlatLinearLeaf* lin = ff.linear_leaves.data();
    const uint32_t* lf = ff.linear_feature.data();
    const double* lc = ff.linear_coeff.data();
    if (row_float_finite) {
      *v0 = FlatForestEval::EvalLinearLeafFinite(lin[m0.linear_offset + l0], lf, lc, features);
      *v1 = FlatForestEval::EvalLinearLeafFinite(lin[m1.linear_offset + l1], lf, lc, features);
      *v2 = FlatForestEval::EvalLinearLeafFinite(lin[m2.linear_offset + l2], lf, lc, features);
      *v3 = FlatForestEval::EvalLinearLeafFinite(lin[m3.linear_offset + l3], lf, lc, features);
    } else {
      *v0 = FlatForestEval::EvalLinearLeaf(lin[m0.linear_offset + l0], lf, lc, leaves[m0.leaf_offset + l0], features);
      *v1 = FlatForestEval::EvalLinearLeaf(lin[m1.linear_offset + l1], lf, lc, leaves[m1.leaf_offset + l1], features);
      *v2 = FlatForestEval::EvalLinearLeaf(lin[m2.linear_offset + l2], lf, lc, leaves[m2.leaf_offset + l2], features);
      *v3 = FlatForestEval::EvalLinearLeaf(lin[m3.linear_offset + l3], lf, lc, leaves[m3.leaf_offset + l3], features);
    }
  } else if ((m0.kind == kFlatLinearSimple || m0.kind == kFlatLinearGeneral) &&
             (m1.kind == kFlatLinearSimple || m1.kind == kFlatLinearGeneral) &&
             (m2.kind == kFlatLinearSimple || m2.kind == kFlatLinearGeneral) &&
             (m3.kind == kFlatLinearSimple || m3.kind == kFlatLinearGeneral)) {
    int l0, l1, l2, l3;
    FlatForestEval::TraverseCatGeneral4Trees(
        nodes + m0.node_offset, nodes + m1.node_offset,
        nodes + m2.node_offset, nodes + m3.node_offset,
        ff.cat_words.data(), features, &l0, &l1, &l2, &l3);
    const FlatLinearLeaf* lin = ff.linear_leaves.data();
    const uint32_t* lf = ff.linear_feature.data();
    const double* lc = ff.linear_coeff.data();
    if (row_float_finite) {
      *v0 = FlatForestEval::EvalLinearLeafFinite(lin[m0.linear_offset + l0], lf, lc, features);
      *v1 = FlatForestEval::EvalLinearLeafFinite(lin[m1.linear_offset + l1], lf, lc, features);
      *v2 = FlatForestEval::EvalLinearLeafFinite(lin[m2.linear_offset + l2], lf, lc, features);
      *v3 = FlatForestEval::EvalLinearLeafFinite(lin[m3.linear_offset + l3], lf, lc, features);
    } else {
      *v0 = FlatForestEval::EvalLinearLeaf(lin[m0.linear_offset + l0], lf, lc, leaves[m0.leaf_offset + l0], features);
      *v1 = FlatForestEval::EvalLinearLeaf(lin[m1.linear_offset + l1], lf, lc, leaves[m1.leaf_offset + l1], features);
      *v2 = FlatForestEval::EvalLinearLeaf(lin[m2.linear_offset + l2], lf, lc, leaves[m2.leaf_offset + l2], features);
      *v3 = FlatForestEval::EvalLinearLeaf(lin[m3.linear_offset + l3], lf, lc, leaves[m3.leaf_offset + l3], features);
    }
  } else {
    *v0 = FlatForestEval::EvalScalarTree(ff, models, t0, features);
    *v1 = FlatForestEval::EvalScalarTree(ff, models, t1, features);
    *v2 = FlatForestEval::EvalScalarTree(ff, models, t2, features);
    *v3 = FlatForestEval::EvalScalarTree(ff, models, t3, features);
  }
}

#if defined(__GNUC__) || defined(__clang__)
#define FALCATA_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define FALCATA_NOINLINE __declspec(noinline)
#else
#define FALCATA_NOINLINE
#endif

template <bool UnitStride>
FALCATA_NOINLINE void AccumulateSimple4Rows(const FlatNode* tnodes, const double* tleaves,
                                            const double* const* rows, int num_rows,
                                            double* out_col, size_t stride) {
  auto out_at = [&](int r) -> double& {
    return UnitStride ? out_col[r] : out_col[static_cast<size_t>(r) * stride];
  };
  int r = 0;
  for (; r + 4 <= num_rows; r += 4) {
    int l0, l1, l2, l3;
    FlatForestEval::TraverseSimple4Rows(
        tnodes, rows[r], rows[r + 1], rows[r + 2], rows[r + 3], &l0, &l1, &l2, &l3);
    out_at(r) += tleaves[l0];
    out_at(r + 1) += tleaves[l1];
    out_at(r + 2) += tleaves[l2];
    out_at(r + 3) += tleaves[l3];
  }
  for (; r < num_rows; ++r) {
    out_at(r) += tleaves[FlatForestEval::TraverseSimple(tnodes, rows[r])];
  }
}

template <bool UnitStride>
FALCATA_NOINLINE void AccumulateCatInline4Rows(const FlatNode* tnodes, const double* tleaves,
                                               const double* const* rows, int num_rows,
                                               double* out_col, size_t stride) {
  auto out_at = [&](int r) -> double& {
    return UnitStride ? out_col[r] : out_col[static_cast<size_t>(r) * stride];
  };
  int r = 0;
  for (; r + 4 <= num_rows; r += 4) {
    int l0, l1, l2, l3;
    FlatForestEval::TraverseCatInline4Rows(
        tnodes, rows[r], rows[r + 1], rows[r + 2], rows[r + 3], &l0, &l1, &l2, &l3);
    out_at(r) += tleaves[l0];
    out_at(r + 1) += tleaves[l1];
    out_at(r + 2) += tleaves[l2];
    out_at(r + 3) += tleaves[l3];
  }
  for (; r < num_rows; ++r) {
    out_at(r) += tleaves[FlatForestEval::TraverseCatInline(tnodes, rows[r])];
  }
}

template <bool UnitStride>
FALCATA_NOINLINE void AccumulateCatMulti4Rows(const FlatNode* tnodes, const uint32_t* cat_words, const double* tleaves,
                                              const double* const* rows, int num_rows,
                                              double* out_col, size_t stride) {
  auto out_at = [&](int r) -> double& {
    return UnitStride ? out_col[r] : out_col[static_cast<size_t>(r) * stride];
  };
  int r = 0;
  for (; r + 4 <= num_rows; r += 4) {
    int l0, l1, l2, l3;
    FlatForestEval::TraverseCatMulti4Rows(
        tnodes, cat_words, rows[r], rows[r + 1], rows[r + 2], rows[r + 3], &l0, &l1, &l2, &l3);
    out_at(r) += tleaves[l0];
    out_at(r + 1) += tleaves[l1];
    out_at(r + 2) += tleaves[l2];
    out_at(r + 3) += tleaves[l3];
  }
  for (; r < num_rows; ++r) {
    out_at(r) += tleaves[FlatForestEval::TraverseCatMulti(tnodes, cat_words, rows[r])];
  }
}

template <bool UnitStride>
FALCATA_NOINLINE void AccumulateCatGeneral4Rows(const FlatNode* tnodes, const uint32_t* cat_words, const double* tleaves,
                                                const double* const* rows, int num_rows,
                                                double* out_col, size_t stride) {
  auto out_at = [&](int r) -> double& {
    return UnitStride ? out_col[r] : out_col[static_cast<size_t>(r) * stride];
  };
  int r = 0;
  for (; r + 4 <= num_rows; r += 4) {
    int l0, l1, l2, l3;
    FlatForestEval::TraverseCatGeneral4Rows(
        tnodes, cat_words, rows[r], rows[r + 1], rows[r + 2], rows[r + 3], &l0, &l1, &l2, &l3);
    out_at(r) += tleaves[l0];
    out_at(r + 1) += tleaves[l1];
    out_at(r + 2) += tleaves[l2];
    out_at(r + 3) += tleaves[l3];
  }
  for (; r < num_rows; ++r) {
    out_at(r) += tleaves[FlatForestEval::TraverseCatGeneral(tnodes, cat_words, rows[r])];
  }
}

template <bool UnitStride, bool BlockFinite>
FALCATA_NOINLINE void AccumulateLinearSimple4Rows(const FlatNode* tnodes, const double* tleaves,
                                                  const FlatLinearLeaf* tlin, const uint32_t* lin_feat,
                                                  const double* lin_coeff,
                                                  const double* const* rows, int num_rows,
                                                  double* out_col, size_t stride) {
  auto out_at = [&](int r) -> double& {
    return UnitStride ? out_col[r] : out_col[static_cast<size_t>(r) * stride];
  };
  int r = 0;
  for (; r + 4 <= num_rows; r += 4) {
    int l0, l1, l2, l3;
    FlatForestEval::TraverseSimple4Rows(
        tnodes, rows[r], rows[r + 1], rows[r + 2], rows[r + 3], &l0, &l1, &l2, &l3);
    if constexpr (BlockFinite) {
      out_at(r) += FlatForestEval::EvalLinearLeafFinite(tlin[l0], lin_feat, lin_coeff, rows[r]);
      out_at(r + 1) += FlatForestEval::EvalLinearLeafFinite(tlin[l1], lin_feat, lin_coeff, rows[r + 1]);
      out_at(r + 2) += FlatForestEval::EvalLinearLeafFinite(tlin[l2], lin_feat, lin_coeff, rows[r + 2]);
      out_at(r + 3) += FlatForestEval::EvalLinearLeafFinite(tlin[l3], lin_feat, lin_coeff, rows[r + 3]);
    } else {
      out_at(r) += FlatForestEval::EvalLinearLeaf(tlin[l0], lin_feat, lin_coeff, tleaves[l0], rows[r]);
      out_at(r + 1) += FlatForestEval::EvalLinearLeaf(tlin[l1], lin_feat, lin_coeff, tleaves[l1], rows[r + 1]);
      out_at(r + 2) += FlatForestEval::EvalLinearLeaf(tlin[l2], lin_feat, lin_coeff, tleaves[l2], rows[r + 2]);
      out_at(r + 3) += FlatForestEval::EvalLinearLeaf(tlin[l3], lin_feat, lin_coeff, tleaves[l3], rows[r + 3]);
    }
  }
  for (; r < num_rows; ++r) {
    const int l = FlatForestEval::TraverseSimple(tnodes, rows[r]);
    if constexpr (BlockFinite) {
      out_at(r) += FlatForestEval::EvalLinearLeafFinite(tlin[l], lin_feat, lin_coeff, rows[r]);
    } else {
      out_at(r) += FlatForestEval::EvalLinearLeaf(tlin[l], lin_feat, lin_coeff, tleaves[l], rows[r]);
    }
  }
}

template <bool UnitStride, bool BlockFinite>
FALCATA_NOINLINE void AccumulateLinearGeneral4Rows(const FlatNode* tnodes, const uint32_t* cat_words,
                                                   const double* tleaves,
                                                   const FlatLinearLeaf* tlin, const uint32_t* lin_feat,
                                                   const double* lin_coeff,
                                                   const double* const* rows, int num_rows,
                                                   double* out_col, size_t stride) {
  auto out_at = [&](int r) -> double& {
    return UnitStride ? out_col[r] : out_col[static_cast<size_t>(r) * stride];
  };
  int r = 0;
  for (; r + 4 <= num_rows; r += 4) {
    int l0, l1, l2, l3;
    FlatForestEval::TraverseCatGeneral4Rows(
        tnodes, cat_words, rows[r], rows[r + 1], rows[r + 2], rows[r + 3], &l0, &l1, &l2, &l3);
    if constexpr (BlockFinite) {
      out_at(r) += FlatForestEval::EvalLinearLeafFinite(tlin[l0], lin_feat, lin_coeff, rows[r]);
      out_at(r + 1) += FlatForestEval::EvalLinearLeafFinite(tlin[l1], lin_feat, lin_coeff, rows[r + 1]);
      out_at(r + 2) += FlatForestEval::EvalLinearLeafFinite(tlin[l2], lin_feat, lin_coeff, rows[r + 2]);
      out_at(r + 3) += FlatForestEval::EvalLinearLeafFinite(tlin[l3], lin_feat, lin_coeff, rows[r + 3]);
    } else {
      out_at(r) += FlatForestEval::EvalLinearLeaf(tlin[l0], lin_feat, lin_coeff, tleaves[l0], rows[r]);
      out_at(r + 1) += FlatForestEval::EvalLinearLeaf(tlin[l1], lin_feat, lin_coeff, tleaves[l1], rows[r + 1]);
      out_at(r + 2) += FlatForestEval::EvalLinearLeaf(tlin[l2], lin_feat, lin_coeff, tleaves[l2], rows[r + 2]);
      out_at(r + 3) += FlatForestEval::EvalLinearLeaf(tlin[l3], lin_feat, lin_coeff, tleaves[l3], rows[r + 3]);
    }
  }
  for (; r < num_rows; ++r) {
    const int l = FlatForestEval::TraverseCatGeneral(tnodes, cat_words, rows[r]);
    if constexpr (BlockFinite) {
      out_at(r) += FlatForestEval::EvalLinearLeafFinite(tlin[l], lin_feat, lin_coeff, rows[r]);
    } else {
      out_at(r) += FlatForestEval::EvalLinearLeaf(tlin[l], lin_feat, lin_coeff, tleaves[l], rows[r]);
    }
  }
}

template <bool UnitStride>
inline void AccumulateScalarTree4Rows(const FlatForest& ff,
                                      const std::vector<std::unique_ptr<Tree>>& models,
                                      int t, const double* const* rows, int num_rows,
                                      double* out_col, size_t stride, bool block_float_finite) {
  const FlatTreeMeta& meta = ff.trees[t];
  const FlatNode* nodes = ff.nodes.data();
  const double* leaves = ff.leaf_values.data();

  switch (meta.kind) {
    case kFlatSimple:
      AccumulateSimple4Rows<UnitStride>(nodes + meta.node_offset, leaves + meta.leaf_offset,
                                        rows, num_rows, out_col, stride);
      return;
    case kFlatCatInline:
      AccumulateCatInline4Rows<UnitStride>(nodes + meta.node_offset, leaves + meta.leaf_offset,
                                           rows, num_rows, out_col, stride);
      return;
    case kFlatCatMulti:
      AccumulateCatMulti4Rows<UnitStride>(nodes + meta.node_offset, ff.cat_words.data(),
                                          leaves + meta.leaf_offset, rows, num_rows, out_col, stride);
      return;
    case kFlatCatGeneral:
      AccumulateCatGeneral4Rows<UnitStride>(nodes + meta.node_offset, ff.cat_words.data(),
                                            leaves + meta.leaf_offset, rows, num_rows, out_col, stride);
      return;
    case kFlatLinearSimple:
      if (block_float_finite) {
        AccumulateLinearSimple4Rows<UnitStride, true>(
            nodes + meta.node_offset, leaves + meta.leaf_offset,
            ff.linear_leaves.data() + meta.linear_offset, ff.linear_feature.data(), ff.linear_coeff.data(),
            rows, num_rows, out_col, stride);
      } else {
        AccumulateLinearSimple4Rows<UnitStride, false>(
            nodes + meta.node_offset, leaves + meta.leaf_offset,
            ff.linear_leaves.data() + meta.linear_offset, ff.linear_feature.data(), ff.linear_coeff.data(),
            rows, num_rows, out_col, stride);
      }
      return;
    case kFlatLinearGeneral:
      if (block_float_finite) {
        AccumulateLinearGeneral4Rows<UnitStride, true>(
            nodes + meta.node_offset, ff.cat_words.data(), leaves + meta.leaf_offset,
            ff.linear_leaves.data() + meta.linear_offset, ff.linear_feature.data(), ff.linear_coeff.data(),
            rows, num_rows, out_col, stride);
      } else {
        AccumulateLinearGeneral4Rows<UnitStride, false>(
            nodes + meta.node_offset, ff.cat_words.data(), leaves + meta.leaf_offset,
            ff.linear_leaves.data() + meta.linear_offset, ff.linear_feature.data(), ff.linear_coeff.data(),
            rows, num_rows, out_col, stride);
      }
      return;
    case kFlatGeneral: {
      const FlatNode* tnodes = nodes + meta.node_offset;
      const double* tleaves = leaves + meta.leaf_offset;
      auto out_at = [&](int r) -> double& {
        return UnitStride ? out_col[r] : out_col[static_cast<size_t>(r) * stride];
      };
      int r = 0;
      for (; r + 4 <= num_rows; r += 4) {
        int l0, l1, l2, l3;
        FlatForestEval::TraverseGeneral4Rows(
            tnodes, rows[r], rows[r + 1], rows[r + 2], rows[r + 3], &l0, &l1, &l2, &l3);
        out_at(r) += tleaves[l0];
        out_at(r + 1) += tleaves[l1];
        out_at(r + 2) += tleaves[l2];
        out_at(r + 3) += tleaves[l3];
      }
      for (; r < num_rows; ++r) {
        out_at(r) += tleaves[FlatForestEval::TraverseGeneral(tnodes, rows[r])];
      }
      return;
    }
    case kFlatConst: {
      const double c = leaves[meta.leaf_offset];
      if constexpr (UnitStride) {
        for (int r = 0; r < num_rows; ++r) {
          out_col[r] += c;
        }
      } else {
        for (int r = 0; r < num_rows; ++r) {
          out_col[static_cast<size_t>(r) * stride] += c;
        }
      }
      return;
    }
    default: {
      const Tree* tree = models[t].get();
      if constexpr (UnitStride) {
        for (int r = 0; r < num_rows; ++r) {
          out_col[r] += tree->Predict(rows[r]);
        }
      } else {
        for (int r = 0; r < num_rows; ++r) {
          out_col[static_cast<size_t>(r) * stride] += tree->Predict(rows[r]);
        }
      }
      return;
    }
  }
}

inline void AccumulateVectorLeaf4(const double* tleaves, int num_output,
                                  int l0, int l1, int l2, int l3,
                                  double* output, int r) {
  const double* v0 = tleaves + static_cast<size_t>(l0) * num_output;
  const double* v1 = tleaves + static_cast<size_t>(l1) * num_output;
  const double* v2 = tleaves + static_cast<size_t>(l2) * num_output;
  const double* v3 = tleaves + static_cast<size_t>(l3) * num_output;
  double* o0 = output + static_cast<size_t>(r) * num_output;
  double* o1 = o0 + num_output;
  double* o2 = o1 + num_output;
  double* o3 = o2 + num_output;
  for (int target = 0; target < num_output; ++target) {
    o0[target] += v0[target];
    o1[target] += v1[target];
    o2[target] += v2[target];
    o3[target] += v3[target];
  }
}

}  // namespace

const FlatForest* GBDT::EnsureFlatForest() const {
  FlushLazyShrinkage();
  if (flat_forest_gen_.load(std::memory_order_acquire) == models_gen_) {
    return flat_forest_.get();
  }
  std::lock_guard<std::mutex> lock(instance_mutex_);
  if (flat_forest_gen_.load(std::memory_order_relaxed) != models_gen_) {
    std::unique_ptr<FlatForest> built(new FlatForest());
    TreeFlatPacker::Build(models_, leaf_value_dim_, built.get());
    flat_forest_ = std::move(built);
    flat_forest_gen_.store(models_gen_, std::memory_order_release);
  }
  return flat_forest_.get();
}

const FlatForestF32* GBDT::EnsureFlatForestF32() const {
  FlushLazyShrinkage();
  if (flat_forest_f32_gen_.load(std::memory_order_acquire) == models_gen_) {
    return flat_forest_f32_.get();
  }
  std::lock_guard<std::mutex> lock(instance_mutex_);
  if (flat_forest_f32_gen_.load(std::memory_order_relaxed) != models_gen_) {
    std::unique_ptr<FlatForestF32> built(new FlatForestF32());
    TreeFlatPacker::BuildF32(models_, leaf_value_dim_, built.get());
    flat_forest_f32_ = std::move(built);
    flat_forest_f32_gen_.store(models_gen_, std::memory_order_release);
  }
  return flat_forest_f32_.get();
}

void GBDT::PredictRawInRange(const double* features, double* output, const PredictionEarlyStopInstance* early_stop,
                             const PredictRange& range) const {
  const int num_output = NumOutputPerIteration();
  // set zero
  std::memset(output, 0, sizeof(double) * num_output);
  if (range.num_iteration <= 0) {
    return;
  }
  const FlatForest* ff = EnsureFlatForest();
  const FlatNode* nodes = ff->nodes.data();
  const double* leaves = ff->leaf_values.data();
  const FlatTreeMeta* metas = ff->trees.data();

  const int end_iteration_for_pred = range.start_iteration + range.num_iteration;
  const bool use_early_stop =
      (early_stop != nullptr && early_stop->round_period > 0 && early_stop->round_period <= range.num_iteration);

  if (!use_early_stop) {
    if (vector_leaf_mode_) {
      int i = range.start_iteration;
      for (; i + 4 <= end_iteration_for_pred; i += 4) {
        const FlatTreeMeta& m0 = metas[i];
        const FlatTreeMeta& m1 = metas[i + 1];
        const FlatTreeMeta& m2 = metas[i + 2];
        const FlatTreeMeta& m3 = metas[i + 3];
        int l0, l1, l2, l3;
        bool batched = false;
        if (m0.kind == kFlatSimple && m1.kind == kFlatSimple &&
            m2.kind == kFlatSimple && m3.kind == kFlatSimple) {
          FlatForestEval::TraverseSimple4Trees(
              nodes + m0.node_offset, nodes + m1.node_offset,
              nodes + m2.node_offset, nodes + m3.node_offset,
              features, &l0, &l1, &l2, &l3);
          batched = true;
        } else if (FlatForestEval::IsCatInlineCompatible(m0.kind) &&
                   FlatForestEval::IsCatInlineCompatible(m1.kind) &&
                   FlatForestEval::IsCatInlineCompatible(m2.kind) &&
                   FlatForestEval::IsCatInlineCompatible(m3.kind)) {
          FlatForestEval::TraverseCatInline4Trees(
              nodes + m0.node_offset, nodes + m1.node_offset,
              nodes + m2.node_offset, nodes + m3.node_offset,
              features, &l0, &l1, &l2, &l3);
          batched = true;
        } else if (FlatForestEval::IsCatMultiCompatible(m0.kind) &&
                   FlatForestEval::IsCatMultiCompatible(m1.kind) &&
                   FlatForestEval::IsCatMultiCompatible(m2.kind) &&
                   FlatForestEval::IsCatMultiCompatible(m3.kind)) {
          FlatForestEval::TraverseCatMulti4Trees(
              nodes + m0.node_offset, nodes + m1.node_offset,
              nodes + m2.node_offset, nodes + m3.node_offset,
              ff->cat_words.data(), features, &l0, &l1, &l2, &l3);
          batched = true;
        } else if (FlatForestEval::IsCatGeneralCompatible(m0.kind) &&
                   FlatForestEval::IsCatGeneralCompatible(m1.kind) &&
                   FlatForestEval::IsCatGeneralCompatible(m2.kind) &&
                   FlatForestEval::IsCatGeneralCompatible(m3.kind)) {
          FlatForestEval::TraverseCatGeneral4Trees(
              nodes + m0.node_offset, nodes + m1.node_offset,
              nodes + m2.node_offset, nodes + m3.node_offset,
              ff->cat_words.data(), features, &l0, &l1, &l2, &l3);
          batched = true;
        }
        if (batched) {
          const double* v0 = leaves + m0.leaf_offset + static_cast<size_t>(l0) * num_output;
          const double* v1 = leaves + m1.leaf_offset + static_cast<size_t>(l1) * num_output;
          const double* v2 = leaves + m2.leaf_offset + static_cast<size_t>(l2) * num_output;
          const double* v3 = leaves + m3.leaf_offset + static_cast<size_t>(l3) * num_output;
          // Preserve exact tree addition order for every target.
          for (int target = 0; target < num_output; ++target) {
            double acc = output[target];
            acc += v0[target];
            acc += v1[target];
            acc += v2[target];
            acc += v3[target];
            output[target] = acc;
          }
        } else {
          for (int j = 0; j < 4; ++j) {
            const double* tree_output = FlatForestEval::EvalVectorTree(*ff, models_, i + j, features);
            for (int target = 0; target < num_output; ++target) {
              output[target] += tree_output[target];
            }
          }
        }
      }
      for (; i < end_iteration_for_pred; ++i) {
        const double* tree_output = FlatForestEval::EvalVectorTree(*ff, models_, i, features);
        for (int target = 0; target < num_output; ++target) {
          output[target] += tree_output[target];
        }
      }
      return;
    }

    const int num_feature = max_feature_idx_ + 1;
    // Only pre-scan when the linear feature span is compact (<= 256 cols) so very wide
    // sparse-linear models do not scan O(num_feature) unused columns per row.
    const bool row_float_finite =
        (ff->max_linear_feature >= 0 && ff->max_linear_feature < num_feature &&
         ff->max_linear_feature < 256 && range.num_iteration >= 4) &&
        IsRowFloatFinite(features, ff->max_linear_feature + 1);

    if (num_tree_per_iteration_ == 1) {
      double acc = 0.0;
      int t = range.start_iteration;
      for (; t + 4 <= end_iteration_for_pred; t += 4) {
        double v0, v1, v2, v3;
        Eval4ScalarTrees(*ff, models_, t, t + 1, t + 2, t + 3, features, &v0, &v1, &v2, &v3, row_float_finite);
        acc += v0;
        acc += v1;
        acc += v2;
        acc += v3;
      }
      for (; t < end_iteration_for_pred; ++t) {
        acc += FlatForestEval::EvalScalarTree(*ff, models_, t, features);
      }
      output[0] = acc;
      return;
    }

    // Multiclass without early stopping: 4-tree lockstep ILP preserving exact per-class addition order.
    const int K = num_tree_per_iteration_;
    if (K >= 4) {
      for (int i = range.start_iteration; i < end_iteration_for_pred; ++i) {
        const int base = i * K;
        int k = 0;
        for (; k + 4 <= K; k += 4) {
          double v0, v1, v2, v3;
          Eval4ScalarTrees(*ff, models_, base + k, base + k + 1, base + k + 2, base + k + 3,
                           features, &v0, &v1, &v2, &v3, row_float_finite);
          output[k] += v0;
          output[k + 1] += v1;
          output[k + 2] += v2;
          output[k + 3] += v3;
        }
        for (; k < K; ++k) {
          output[k] += FlatForestEval::EvalScalarTree(*ff, models_, base + k, features);
        }
      }
    } else {
      int i = range.start_iteration;
      for (; i + 4 <= end_iteration_for_pred; i += 4) {
        for (int k = 0; k < K; ++k) {
          double v0, v1, v2, v3;
          Eval4ScalarTrees(*ff, models_, i * K + k, (i + 1) * K + k, (i + 2) * K + k, (i + 3) * K + k,
                           features, &v0, &v1, &v2, &v3, row_float_finite);
          double acc = output[k];
          acc += v0;
          acc += v1;
          acc += v2;
          acc += v3;
          output[k] = acc;
        }
      }
      for (; i < end_iteration_for_pred; ++i) {
        const int base = i * K;
        for (int k = 0; k < K; ++k) {
          output[k] += FlatForestEval::EvalScalarTree(*ff, models_, base + k, features);
        }
      }
    }
    return;
  }

  // Early-stopping path: still benefits from FlatForest layout, preserving exact round checks.
  int early_stop_round_counter = 0;
  for (int i = range.start_iteration; i < end_iteration_for_pred; ++i) {
    if (vector_leaf_mode_) {
      const double* tree_output = FlatForestEval::EvalVectorTree(*ff, models_, i, features);
      for (int target = 0; target < num_output; ++target) {
        output[target] += tree_output[target];
      }
    } else {
      for (int k = 0; k < num_tree_per_iteration_; ++k) {
        output[k] += FlatForestEval::EvalScalarTree(*ff, models_, i * num_tree_per_iteration_ + k, features);
      }
    }
    ++early_stop_round_counter;
    if (early_stop->round_period == early_stop_round_counter) {
      if (early_stop->callback_function(output, num_output)) {
        return;
      }
      early_stop_round_counter = 0;
    }
  }
}

void GBDT::PredictDenseBatchInRange(const double* const* rows, int num_rows, double* output,
                                    bool is_raw_score, const PredictionEarlyStopInstance* early_stop,
                                    const PredictRange& range) const {
  if (num_rows <= 0) {
    return;
  }
  const int num_output = NumOutputPerIteration();
  const bool use_early_stop =
      (early_stop != nullptr && early_stop->round_period > 0 && early_stop->round_period <= range.num_iteration);
  if (use_early_stop || num_rows < 4 || range.num_iteration <= 0) {
    for (int r = 0; r < num_rows; ++r) {
      double* out_row = output + static_cast<size_t>(r) * static_cast<size_t>(num_output);
      if (is_raw_score) {
        PredictRawInRange(rows[r], out_row, early_stop, range);
      } else {
        PredictInRange(rows[r], out_row, early_stop, range);
      }
    }
    return;
  }

  std::memset(output, 0, sizeof(double) * static_cast<size_t>(num_rows) * static_cast<size_t>(num_output));
  const FlatForest* ff = EnsureFlatForest();
  const FlatNode* nodes = ff->nodes.data();
  const double* leaves = ff->leaf_values.data();
  const FlatTreeMeta* metas = ff->trees.data();

  const int end_iteration = range.start_iteration + range.num_iteration;
  const int num_feature = max_feature_idx_ + 1;
  // When row working set fits comfortably in L1/L2 (narrow features), loop trees outer with
  // 4-row lockstep inner so each 1 KB tree stays 100% L1d-resident across the entire row block.
  // For wide rows (>128 features, >1 KB/row), loop tree tiles outer and rows inner with 4-tree
  // lockstep so both the active tree tile (<=32 KB) and the active row stay L1d-resident.
  const bool tree_outer_4row = (num_feature <= 128);
  const bool block_float_finite =
      (!vector_leaf_mode_ && ff->max_linear_feature >= 0 &&
       ff->max_linear_feature < num_feature && ff->max_linear_feature < 256) &&
      AreAllRowsFloatFinite(rows, num_rows, ff->max_linear_feature + 1);

  if (!vector_leaf_mode_ && num_tree_per_iteration_ == 1) {
    const int start_tree = range.start_iteration;
    const int end_tree = end_iteration;
    if (tree_outer_4row) {
      for (int t = start_tree; t < end_tree; ++t) {
        AccumulateScalarTree4Rows<true>(*ff, models_, t, rows, num_rows, output, 1, block_float_finite);
      }
    } else {
      const int tree_blk = ff->tree_block_size;
      for (int t_start = start_tree; t_start < end_tree; t_start += tree_blk) {
        const int t_end = std::min(t_start + tree_blk, end_tree);
        for (int r = 0; r < num_rows; ++r) {
          const double* feat = rows[r];
          double acc = output[r];
          int t = t_start;
          for (; t + 4 <= t_end; t += 4) {
            double v0, v1, v2, v3;
            Eval4ScalarTrees(*ff, models_, t, t + 1, t + 2, t + 3, feat, &v0, &v1, &v2, &v3, block_float_finite);
            acc += v0;
            acc += v1;
            acc += v2;
            acc += v3;
          }
          for (; t < t_end; ++t) {
            acc += FlatForestEval::EvalScalarTree(*ff, models_, t, feat);
          }
          output[r] = acc;
        }
      }
    }
  } else if (!vector_leaf_mode_) {
    // Multiclass batch: tree-outer with 4-row lockstep for narrow features, tiled row-inner for wide.
    const int K = num_tree_per_iteration_;
    if (tree_outer_4row) {
      for (int i = range.start_iteration; i < end_iteration; ++i) {
        const int base = i * K;
        for (int k = 0; k < K; ++k) {
          AccumulateScalarTree4Rows<false>(*ff, models_, base + k, rows, num_rows, output + k,
                                           static_cast<size_t>(K), block_float_finite);
        }
      }
    } else {
      const int iter_blk = std::max(1, ff->tree_block_size / K);
      for (int i_start = range.start_iteration; i_start < end_iteration; i_start += iter_blk) {
        const int i_end = std::min(i_start + iter_blk, end_iteration);
        for (int r = 0; r < num_rows; ++r) {
          const double* feat = rows[r];
          double* out_row = output + static_cast<size_t>(r) * K;
          for (int i = i_start; i < i_end; ++i) {
            const int base = i * K;
            int k = 0;
            for (; k + 4 <= K; k += 4) {
              double v0, v1, v2, v3;
              Eval4ScalarTrees(*ff, models_, base + k, base + k + 1, base + k + 2, base + k + 3,
                               feat, &v0, &v1, &v2, &v3, block_float_finite);
              out_row[k] += v0;
              out_row[k + 1] += v1;
              out_row[k + 2] += v2;
              out_row[k + 3] += v3;
            }
            for (; k < K; ++k) {
              out_row[k] += FlatForestEval::EvalScalarTree(*ff, models_, base + k, feat);
            }
          }
        }
      }
    }
  } else {
    // Vector-leaf batch
    if (tree_outer_4row) {
      const uint32_t* cat_words = ff->cat_words.data();
      for (int i = range.start_iteration; i < end_iteration; ++i) {
        const FlatTreeMeta& meta = metas[i];
        if (meta.kind == kFlatSimple) {
          const FlatNode* tnodes = nodes + meta.node_offset;
          const double* tleaves = leaves + meta.leaf_offset;
          int r = 0;
          for (; r + 4 <= num_rows; r += 4) {
            int l0, l1, l2, l3;
            FlatForestEval::TraverseSimple4Rows(
                tnodes, rows[r], rows[r + 1], rows[r + 2], rows[r + 3], &l0, &l1, &l2, &l3);
            AccumulateVectorLeaf4(tleaves, num_output, l0, l1, l2, l3, output, r);
          }
          for (; r < num_rows; ++r) {
            const int leaf = FlatForestEval::TraverseSimple(tnodes, rows[r]);
            const double* v = tleaves + static_cast<size_t>(leaf) * num_output;
            double* out_row = output + static_cast<size_t>(r) * num_output;
            for (int target = 0; target < num_output; ++target) {
              out_row[target] += v[target];
            }
          }
        } else if (meta.kind == kFlatCatInline) {
          const FlatNode* tnodes = nodes + meta.node_offset;
          const double* tleaves = leaves + meta.leaf_offset;
          int r = 0;
          for (; r + 4 <= num_rows; r += 4) {
            int l0, l1, l2, l3;
            FlatForestEval::TraverseCatInline4Rows(
                tnodes, rows[r], rows[r + 1], rows[r + 2], rows[r + 3], &l0, &l1, &l2, &l3);
            AccumulateVectorLeaf4(tleaves, num_output, l0, l1, l2, l3, output, r);
          }
          for (; r < num_rows; ++r) {
            const int leaf = FlatForestEval::TraverseCatInline(tnodes, rows[r]);
            const double* v = tleaves + static_cast<size_t>(leaf) * num_output;
            double* out_row = output + static_cast<size_t>(r) * num_output;
            for (int target = 0; target < num_output; ++target) {
              out_row[target] += v[target];
            }
          }
        } else if (meta.kind == kFlatCatMulti) {
          const FlatNode* tnodes = nodes + meta.node_offset;
          const double* tleaves = leaves + meta.leaf_offset;
          int r = 0;
          for (; r + 4 <= num_rows; r += 4) {
            int l0, l1, l2, l3;
            FlatForestEval::TraverseCatMulti4Rows(
                tnodes, cat_words, rows[r], rows[r + 1], rows[r + 2], rows[r + 3], &l0, &l1, &l2, &l3);
            AccumulateVectorLeaf4(tleaves, num_output, l0, l1, l2, l3, output, r);
          }
          for (; r < num_rows; ++r) {
            const int leaf = FlatForestEval::TraverseCatMulti(tnodes, cat_words, rows[r]);
            const double* v = tleaves + static_cast<size_t>(leaf) * num_output;
            double* out_row = output + static_cast<size_t>(r) * num_output;
            for (int target = 0; target < num_output; ++target) {
              out_row[target] += v[target];
            }
          }
        } else if (meta.kind == kFlatCatGeneral) {
          const FlatNode* tnodes = nodes + meta.node_offset;
          const double* tleaves = leaves + meta.leaf_offset;
          int r = 0;
          for (; r + 4 <= num_rows; r += 4) {
            int l0, l1, l2, l3;
            FlatForestEval::TraverseCatGeneral4Rows(
                tnodes, cat_words, rows[r], rows[r + 1], rows[r + 2], rows[r + 3], &l0, &l1, &l2, &l3);
            AccumulateVectorLeaf4(tleaves, num_output, l0, l1, l2, l3, output, r);
          }
          for (; r < num_rows; ++r) {
            const int leaf = FlatForestEval::TraverseCatGeneral(tnodes, cat_words, rows[r]);
            const double* v = tleaves + static_cast<size_t>(leaf) * num_output;
            double* out_row = output + static_cast<size_t>(r) * num_output;
            for (int target = 0; target < num_output; ++target) {
              out_row[target] += v[target];
            }
          }
        } else if (meta.kind == kFlatGeneral) {
          const FlatNode* tnodes = nodes + meta.node_offset;
          const double* tleaves = leaves + meta.leaf_offset;
          int r = 0;
          for (; r + 4 <= num_rows; r += 4) {
            int l0, l1, l2, l3;
            FlatForestEval::TraverseGeneral4Rows(
                tnodes, rows[r], rows[r + 1], rows[r + 2], rows[r + 3], &l0, &l1, &l2, &l3);
            AccumulateVectorLeaf4(tleaves, num_output, l0, l1, l2, l3, output, r);
          }
          for (; r < num_rows; ++r) {
            const int leaf = FlatForestEval::TraverseGeneral(tnodes, rows[r]);
            const double* v = tleaves + static_cast<size_t>(leaf) * num_output;
            double* out_row = output + static_cast<size_t>(r) * num_output;
            for (int target = 0; target < num_output; ++target) {
              out_row[target] += v[target];
            }
          }
        } else {
          for (int r = 0; r < num_rows; ++r) {
            const double* v = FlatForestEval::EvalVectorTree(*ff, models_, i, rows[r]);
            double* out_row = output + static_cast<size_t>(r) * num_output;
            for (int target = 0; target < num_output; ++target) {
              out_row[target] += v[target];
            }
          }
        }
      }
    } else {
      const int tree_blk = ff->tree_block_size;
      for (int i_start = range.start_iteration; i_start < end_iteration; i_start += tree_blk) {
        const int i_end = std::min(i_start + tree_blk, end_iteration);
        for (int r = 0; r < num_rows; ++r) {
          const double* feat = rows[r];
          double* out_row = output + static_cast<size_t>(r) * num_output;
          for (int i = i_start; i < i_end; ++i) {
            const double* v = FlatForestEval::EvalVectorTree(*ff, models_, i, feat);
            for (int target = 0; target < num_output; ++target) {
              out_row[target] += v[target];
            }
          }
        }
      }
    }
  }

  if (!is_raw_score) {
    for (int r = 0; r < num_rows; ++r) {
      ConvertRawToPrediction(output + static_cast<size_t>(r) * num_output, range);
    }
  }
}

namespace {

// Templated helpers shared across FlatNodeF32Compact (8B) and FlatNodeF32 (12B) to avoid duplicating
// identical lockstep traversal + exact-order accumulation loops.

template <typename NodeT>
inline void AccumVector4TreesF32(const NodeT* nodes, const double* leaves,
                                 const FlatTreeMeta& m0, const FlatTreeMeta& m1,
                                 const FlatTreeMeta& m2, const FlatTreeMeta& m3,
                                 const float* features, int num_output, double* output) {
  int l0, l1, l2, l3;
  FlatForestEval::TraverseSimpleF32_4Trees(
      nodes + m0.node_offset, nodes + m1.node_offset,
      nodes + m2.node_offset, nodes + m3.node_offset,
      features, &l0, &l1, &l2, &l3);
  const double* v0 = leaves + m0.leaf_offset + static_cast<size_t>(l0) * num_output;
  const double* v1 = leaves + m1.leaf_offset + static_cast<size_t>(l1) * num_output;
  const double* v2 = leaves + m2.leaf_offset + static_cast<size_t>(l2) * num_output;
  const double* v3 = leaves + m3.leaf_offset + static_cast<size_t>(l3) * num_output;
  for (int target = 0; target < num_output; ++target) {
    double acc = output[target];
    acc += v0[target];
    acc += v1[target];
    acc += v2[target];
    acc += v3[target];
    output[target] = acc;
  }
}

template <typename NodeT>
inline double AccumScalar4TreesF32(const NodeT* nodes, const double* leaves,
                                   const FlatTreeMeta& m0, const FlatTreeMeta& m1,
                                   const FlatTreeMeta& m2, const FlatTreeMeta& m3,
                                   const float* features, double acc) {
  int l0, l1, l2, l3;
  FlatForestEval::TraverseSimpleF32_4Trees(
      nodes + m0.node_offset, nodes + m1.node_offset,
      nodes + m2.node_offset, nodes + m3.node_offset,
      features, &l0, &l1, &l2, &l3);
  acc += leaves[m0.leaf_offset + l0];
  acc += leaves[m1.leaf_offset + l1];
  acc += leaves[m2.leaf_offset + l2];
  acc += leaves[m3.leaf_offset + l3];
  return acc;
}

template <typename NodeT>
inline void AccumClasses4TreesF32(const NodeT* nodes, const double* leaves,
                                  const FlatTreeMeta& m0, const FlatTreeMeta& m1,
                                  const FlatTreeMeta& m2, const FlatTreeMeta& m3,
                                  const float* features, double* out_k) {
  int l0, l1, l2, l3;
  FlatForestEval::TraverseSimpleF32_4Trees(
      nodes + m0.node_offset, nodes + m1.node_offset,
      nodes + m2.node_offset, nodes + m3.node_offset,
      features, &l0, &l1, &l2, &l3);
  out_k[0] += leaves[m0.leaf_offset + l0];
  out_k[1] += leaves[m1.leaf_offset + l1];
  out_k[2] += leaves[m2.leaf_offset + l2];
  out_k[3] += leaves[m3.leaf_offset + l3];
}

template <typename NodeT>
inline void AccumScalarTree4RowsF32(const NodeT* tnodes, const double* tleaves,
                                    const float* const* rows, int num_rows, double* output) {
  int r = 0;
  for (; r + 4 <= num_rows; r += 4) {
    int l0, l1, l2, l3;
    FlatForestEval::TraverseSimpleF32_4Rows(
        tnodes, rows[r], rows[r + 1], rows[r + 2], rows[r + 3], &l0, &l1, &l2, &l3);
    output[r] += tleaves[l0];
    output[r + 1] += tleaves[l1];
    output[r + 2] += tleaves[l2];
    output[r + 3] += tleaves[l3];
  }
  for (; r < num_rows; ++r) {
    output[r] += tleaves[FlatForestEval::TraverseSimpleF32(tnodes, rows[r])];
  }
}

template <typename NodeT>
inline void AccumMulticlassTree4RowsF32(const NodeT* tnodes, const double* tleaves,
                                        const float* const* rows, int num_rows,
                                        int K, int k, double* output) {
  int r = 0;
  for (; r + 4 <= num_rows; r += 4) {
    int l0, l1, l2, l3;
    FlatForestEval::TraverseSimpleF32_4Rows(
        tnodes, rows[r], rows[r + 1], rows[r + 2], rows[r + 3], &l0, &l1, &l2, &l3);
    output[static_cast<size_t>(r) * K + k] += tleaves[l0];
    output[static_cast<size_t>(r + 1) * K + k] += tleaves[l1];
    output[static_cast<size_t>(r + 2) * K + k] += tleaves[l2];
    output[static_cast<size_t>(r + 3) * K + k] += tleaves[l3];
  }
  for (; r < num_rows; ++r) {
    output[static_cast<size_t>(r) * K + k] += tleaves[FlatForestEval::TraverseSimpleF32(tnodes, rows[r])];
  }
}

template <typename NodeT>
inline void AccumVectorTree4RowsF32(const NodeT* tnodes, const double* tleaves,
                                    const float* const* rows, int num_rows,
                                    int num_output, double* output) {
  int r = 0;
  for (; r + 4 <= num_rows; r += 4) {
    int l0, l1, l2, l3;
    FlatForestEval::TraverseSimpleF32_4Rows(
        tnodes, rows[r], rows[r + 1], rows[r + 2], rows[r + 3], &l0, &l1, &l2, &l3);
    const double* v0 = tleaves + static_cast<size_t>(l0) * num_output;
    const double* v1 = tleaves + static_cast<size_t>(l1) * num_output;
    const double* v2 = tleaves + static_cast<size_t>(l2) * num_output;
    const double* v3 = tleaves + static_cast<size_t>(l3) * num_output;
    double* o0 = output + static_cast<size_t>(r) * num_output;
    double* o1 = o0 + num_output;
    double* o2 = o1 + num_output;
    double* o3 = o2 + num_output;
    for (int target = 0; target < num_output; ++target) {
      o0[target] += v0[target];
      o1[target] += v1[target];
      o2[target] += v2[target];
      o3[target] += v3[target];
    }
  }
  for (; r < num_rows; ++r) {
    const int leaf = FlatForestEval::TraverseSimpleF32(tnodes, rows[r]);
    const double* v = tleaves + static_cast<size_t>(leaf) * num_output;
    double* out_row = output + static_cast<size_t>(r) * num_output;
    for (int target = 0; target < num_output; ++target) {
      out_row[target] += v[target];
    }
  }
}

}  // namespace

void GBDT::PredictRawFloatInRange(const float* features, double* output, const PredictRange& range) const {
  const int num_output = NumOutputPerIteration();
  std::memset(output, 0, sizeof(double) * num_output);
  if (range.num_iteration <= 0) {
    return;
  }
  const FlatForestF32* ff = EnsureFlatForestF32();
  CHECK(ff->all_trees_flat);
  const FlatNodeF32Compact* cnodes = ff->compact_nodes.data();
  const FlatNodeF32* nodes = ff->nodes.data();
  const double* leaves = ff->leaf_values.data();
  const FlatTreeMeta* metas = ff->trees.data();

  const int end_iteration_for_pred = range.start_iteration + range.num_iteration;

  if (vector_leaf_mode_) {
    int i = range.start_iteration;
    for (; i + 4 <= end_iteration_for_pred; i += 4) {
      const FlatTreeMeta& m0 = metas[i];
      const FlatTreeMeta& m1 = metas[i + 1];
      const FlatTreeMeta& m2 = metas[i + 2];
      const FlatTreeMeta& m3 = metas[i + 3];
      if (m0.kind == kFlatF32Compact && m1.kind == kFlatF32Compact &&
          m2.kind == kFlatF32Compact && m3.kind == kFlatF32Compact) {
        AccumVector4TreesF32(cnodes, leaves, m0, m1, m2, m3, features, num_output, output);
      } else if (m0.kind == kFlatF32Simple && m1.kind == kFlatF32Simple &&
                 m2.kind == kFlatF32Simple && m3.kind == kFlatF32Simple) {
        AccumVector4TreesF32(nodes, leaves, m0, m1, m2, m3, features, num_output, output);
      } else {
        for (int j = 0; j < 4; ++j) {
          const double* tree_output = FlatForestEval::EvalVectorTreeF32(*ff, i + j, features);
          for (int target = 0; target < num_output; ++target) {
            output[target] += tree_output[target];
          }
        }
      }
    }
    for (; i < end_iteration_for_pred; ++i) {
      const double* tree_output = FlatForestEval::EvalVectorTreeF32(*ff, i, features);
      for (int target = 0; target < num_output; ++target) {
        output[target] += tree_output[target];
      }
    }
    return;
  }

  if (num_tree_per_iteration_ == 1) {
    double acc = 0.0;
    int t = range.start_iteration;
    for (; t + 4 <= end_iteration_for_pred; t += 4) {
      const FlatTreeMeta& m0 = metas[t];
      const FlatTreeMeta& m1 = metas[t + 1];
      const FlatTreeMeta& m2 = metas[t + 2];
      const FlatTreeMeta& m3 = metas[t + 3];
      if (m0.kind == kFlatF32Compact && m1.kind == kFlatF32Compact &&
          m2.kind == kFlatF32Compact && m3.kind == kFlatF32Compact) {
        acc = AccumScalar4TreesF32(cnodes, leaves, m0, m1, m2, m3, features, acc);
      } else if (m0.kind == kFlatF32Simple && m1.kind == kFlatF32Simple &&
                 m2.kind == kFlatF32Simple && m3.kind == kFlatF32Simple) {
        acc = AccumScalar4TreesF32(nodes, leaves, m0, m1, m2, m3, features, acc);
      } else {
        acc += FlatForestEval::EvalScalarTreeF32(*ff, t, features);
        acc += FlatForestEval::EvalScalarTreeF32(*ff, t + 1, features);
        acc += FlatForestEval::EvalScalarTreeF32(*ff, t + 2, features);
        acc += FlatForestEval::EvalScalarTreeF32(*ff, t + 3, features);
      }
    }
    for (; t < end_iteration_for_pred; ++t) {
      acc += FlatForestEval::EvalScalarTreeF32(*ff, t, features);
    }
    output[0] = acc;
    return;
  }

  // Multiclass: 4-tree lockstep ILP preserving exact per-class ascending addition order.
  const int K = num_tree_per_iteration_;
  if (K >= 4) {
    for (int i = range.start_iteration; i < end_iteration_for_pred; ++i) {
      const int base = i * K;
      int k = 0;
      for (; k + 4 <= K; k += 4) {
        const FlatTreeMeta& m0 = metas[base + k];
        const FlatTreeMeta& m1 = metas[base + k + 1];
        const FlatTreeMeta& m2 = metas[base + k + 2];
        const FlatTreeMeta& m3 = metas[base + k + 3];
        if (m0.kind == kFlatF32Compact && m1.kind == kFlatF32Compact &&
            m2.kind == kFlatF32Compact && m3.kind == kFlatF32Compact) {
          AccumClasses4TreesF32(cnodes, leaves, m0, m1, m2, m3, features, output + k);
        } else if (m0.kind == kFlatF32Simple && m1.kind == kFlatF32Simple &&
                   m2.kind == kFlatF32Simple && m3.kind == kFlatF32Simple) {
          AccumClasses4TreesF32(nodes, leaves, m0, m1, m2, m3, features, output + k);
        } else {
          output[k] += FlatForestEval::EvalScalarTreeF32(*ff, base + k, features);
          output[k + 1] += FlatForestEval::EvalScalarTreeF32(*ff, base + k + 1, features);
          output[k + 2] += FlatForestEval::EvalScalarTreeF32(*ff, base + k + 2, features);
          output[k + 3] += FlatForestEval::EvalScalarTreeF32(*ff, base + k + 3, features);
        }
      }
      for (; k < K; ++k) {
        output[k] += FlatForestEval::EvalScalarTreeF32(*ff, base + k, features);
      }
    }
  } else {
    int i = range.start_iteration;
    for (; i + 4 <= end_iteration_for_pred; i += 4) {
      for (int k = 0; k < K; ++k) {
        const int t0 = i * K + k;
        const int t1 = (i + 1) * K + k;
        const int t2 = (i + 2) * K + k;
        const int t3 = (i + 3) * K + k;
        const FlatTreeMeta& m0 = metas[t0];
        const FlatTreeMeta& m1 = metas[t1];
        const FlatTreeMeta& m2 = metas[t2];
        const FlatTreeMeta& m3 = metas[t3];
        double acc = output[k];
        if (m0.kind == kFlatF32Compact && m1.kind == kFlatF32Compact &&
            m2.kind == kFlatF32Compact && m3.kind == kFlatF32Compact) {
          acc = AccumScalar4TreesF32(cnodes, leaves, m0, m1, m2, m3, features, acc);
        } else if (m0.kind == kFlatF32Simple && m1.kind == kFlatF32Simple &&
                   m2.kind == kFlatF32Simple && m3.kind == kFlatF32Simple) {
          acc = AccumScalar4TreesF32(nodes, leaves, m0, m1, m2, m3, features, acc);
        } else {
          acc += FlatForestEval::EvalScalarTreeF32(*ff, t0, features);
          acc += FlatForestEval::EvalScalarTreeF32(*ff, t1, features);
          acc += FlatForestEval::EvalScalarTreeF32(*ff, t2, features);
          acc += FlatForestEval::EvalScalarTreeF32(*ff, t3, features);
        }
        output[k] = acc;
      }
    }
    for (; i < end_iteration_for_pred; ++i) {
      const int base = i * K;
      for (int k = 0; k < K; ++k) {
        output[k] += FlatForestEval::EvalScalarTreeF32(*ff, base + k, features);
      }
    }
  }
}

void GBDT::PredictFloatInRange(const float* features, double* output, const PredictRange& range) const {
  PredictRawFloatInRange(features, output, range);
  ConvertRawToPrediction(output, range);
}

void GBDT::PredictDenseBatchFloatInRange(const float* const* rows, int num_rows, double* output,
                                         bool is_raw_score, const PredictRange& range) const {
  if (num_rows <= 0) {
    return;
  }
  const int num_output = NumOutputPerIteration();
  if (num_rows < 4 || range.num_iteration <= 0) {
    for (int r = 0; r < num_rows; ++r) {
      double* out_row = output + static_cast<size_t>(r) * static_cast<size_t>(num_output);
      if (is_raw_score) {
        PredictRawFloatInRange(rows[r], out_row, range);
      } else {
        PredictFloatInRange(rows[r], out_row, range);
      }
    }
    return;
  }

  std::memset(output, 0, sizeof(double) * static_cast<size_t>(num_rows) * static_cast<size_t>(num_output));
  const FlatForestF32* ff = EnsureFlatForestF32();
  CHECK(ff->all_trees_flat);
  const FlatNodeF32Compact* cnodes = ff->compact_nodes.data();
  const FlatNodeF32* nodes = ff->nodes.data();
  const double* leaves = ff->leaf_values.data();
  const FlatTreeMeta* metas = ff->trees.data();

  const int end_iteration = range.start_iteration + range.num_iteration;
  const int num_feature = max_feature_idx_ + 1;
  // Float32 rows are half the byte width of float64: <=256 features = <=1 KB/row matches
  // the 128-feature (1 KB/row) threshold used in PredictDenseBatchInRange.
  const bool tree_outer_4row = (num_feature <= 256);

  if (!vector_leaf_mode_ && num_tree_per_iteration_ == 1) {
    const int start_tree = range.start_iteration;
    const int end_tree = end_iteration;
    if (tree_outer_4row) {
      for (int t = start_tree; t < end_tree; ++t) {
        const FlatTreeMeta& meta = metas[t];
        if (meta.kind == kFlatF32Compact) {
          AccumScalarTree4RowsF32(cnodes + meta.node_offset, leaves + meta.leaf_offset, rows, num_rows, output);
        } else if (meta.kind == kFlatF32Simple) {
          AccumScalarTree4RowsF32(nodes + meta.node_offset, leaves + meta.leaf_offset, rows, num_rows, output);
        } else if (meta.kind == kFlatF32Const) {
          const double c = leaves[meta.leaf_offset];
          for (int r = 0; r < num_rows; ++r) {
            output[r] += c;
          }
        } else {
          const FlatNodeF32* tnodes = nodes + meta.node_offset;
          const double* tleaves = leaves + meta.leaf_offset;
          for (int r = 0; r < num_rows; ++r) {
            output[r] += tleaves[FlatForestEval::TraverseGeneralF32(tnodes, rows[r])];
          }
        }
      }
    } else {
      const int tree_blk = ff->tree_block_size;
      for (int t_start = start_tree; t_start < end_tree; t_start += tree_blk) {
        const int t_end = std::min(t_start + tree_blk, end_tree);
        for (int r = 0; r < num_rows; ++r) {
          const float* feat = rows[r];
          double acc = output[r];
          int t = t_start;
          for (; t + 4 <= t_end; t += 4) {
            const FlatTreeMeta& m0 = metas[t];
            const FlatTreeMeta& m1 = metas[t + 1];
            const FlatTreeMeta& m2 = metas[t + 2];
            const FlatTreeMeta& m3 = metas[t + 3];
            if (m0.kind == kFlatF32Compact && m1.kind == kFlatF32Compact &&
                m2.kind == kFlatF32Compact && m3.kind == kFlatF32Compact) {
              acc = AccumScalar4TreesF32(cnodes, leaves, m0, m1, m2, m3, feat, acc);
            } else if (m0.kind == kFlatF32Simple && m1.kind == kFlatF32Simple &&
                       m2.kind == kFlatF32Simple && m3.kind == kFlatF32Simple) {
              acc = AccumScalar4TreesF32(nodes, leaves, m0, m1, m2, m3, feat, acc);
            } else {
              acc += FlatForestEval::EvalScalarTreeF32(*ff, t, feat);
              acc += FlatForestEval::EvalScalarTreeF32(*ff, t + 1, feat);
              acc += FlatForestEval::EvalScalarTreeF32(*ff, t + 2, feat);
              acc += FlatForestEval::EvalScalarTreeF32(*ff, t + 3, feat);
            }
          }
          for (; t < t_end; ++t) {
            acc += FlatForestEval::EvalScalarTreeF32(*ff, t, feat);
          }
          output[r] = acc;
        }
      }
    }
  } else if (!vector_leaf_mode_) {
    const int K = num_tree_per_iteration_;
    if (tree_outer_4row) {
      for (int i = range.start_iteration; i < end_iteration; ++i) {
        const int base = i * K;
        for (int k = 0; k < K; ++k) {
          const int t = base + k;
          const FlatTreeMeta& meta = metas[t];
          if (meta.kind == kFlatF32Compact) {
            AccumMulticlassTree4RowsF32(cnodes + meta.node_offset, leaves + meta.leaf_offset, rows, num_rows, K, k,
                                        output);
          } else if (meta.kind == kFlatF32Simple) {
            AccumMulticlassTree4RowsF32(nodes + meta.node_offset, leaves + meta.leaf_offset, rows, num_rows, K, k,
                                        output);
          } else if (meta.kind == kFlatF32Const) {
            const double c = leaves[meta.leaf_offset];
            for (int r = 0; r < num_rows; ++r) {
              output[static_cast<size_t>(r) * K + k] += c;
            }
          } else {
            const FlatNodeF32* tnodes = nodes + meta.node_offset;
            const double* tleaves = leaves + meta.leaf_offset;
            for (int r = 0; r < num_rows; ++r) {
              output[static_cast<size_t>(r) * K + k] += tleaves[FlatForestEval::TraverseGeneralF32(tnodes, rows[r])];
            }
          }
        }
      }
    } else {
      const int iter_blk = std::max(1, ff->tree_block_size / K);
      for (int i_start = range.start_iteration; i_start < end_iteration; i_start += iter_blk) {
        const int i_end = std::min(i_start + iter_blk, end_iteration);
        for (int r = 0; r < num_rows; ++r) {
          const float* feat = rows[r];
          double* out_row = output + static_cast<size_t>(r) * K;
          for (int i = i_start; i < i_end; ++i) {
            const int base = i * K;
            int k = 0;
            for (; k + 4 <= K; k += 4) {
              const FlatTreeMeta& m0 = metas[base + k];
              const FlatTreeMeta& m1 = metas[base + k + 1];
              const FlatTreeMeta& m2 = metas[base + k + 2];
              const FlatTreeMeta& m3 = metas[base + k + 3];
              if (m0.kind == kFlatF32Compact && m1.kind == kFlatF32Compact &&
                  m2.kind == kFlatF32Compact && m3.kind == kFlatF32Compact) {
                AccumClasses4TreesF32(cnodes, leaves, m0, m1, m2, m3, feat, out_row + k);
              } else if (m0.kind == kFlatF32Simple && m1.kind == kFlatF32Simple &&
                         m2.kind == kFlatF32Simple && m3.kind == kFlatF32Simple) {
                AccumClasses4TreesF32(nodes, leaves, m0, m1, m2, m3, feat, out_row + k);
              } else {
                out_row[k] += FlatForestEval::EvalScalarTreeF32(*ff, base + k, feat);
                out_row[k + 1] += FlatForestEval::EvalScalarTreeF32(*ff, base + k + 1, feat);
                out_row[k + 2] += FlatForestEval::EvalScalarTreeF32(*ff, base + k + 2, feat);
                out_row[k + 3] += FlatForestEval::EvalScalarTreeF32(*ff, base + k + 3, feat);
              }
            }
            for (; k < K; ++k) {
              out_row[k] += FlatForestEval::EvalScalarTreeF32(*ff, base + k, feat);
            }
          }
        }
      }
    }
  } else {
    // Vector-leaf batch
    if (tree_outer_4row) {
      for (int i = range.start_iteration; i < end_iteration; ++i) {
        const FlatTreeMeta& meta = metas[i];
        if (meta.kind == kFlatF32Compact) {
          AccumVectorTree4RowsF32(cnodes + meta.node_offset, leaves + meta.leaf_offset, rows, num_rows, num_output,
                                  output);
        } else if (meta.kind == kFlatF32Simple) {
          AccumVectorTree4RowsF32(nodes + meta.node_offset, leaves + meta.leaf_offset, rows, num_rows, num_output,
                                  output);
        } else {
          for (int r = 0; r < num_rows; ++r) {
            const double* v = FlatForestEval::EvalVectorTreeF32(*ff, i, rows[r]);
            double* out_row = output + static_cast<size_t>(r) * num_output;
            for (int target = 0; target < num_output; ++target) {
              out_row[target] += v[target];
            }
          }
        }
      }
    } else {
      const int tree_blk = ff->tree_block_size;
      for (int i_start = range.start_iteration; i_start < end_iteration; i_start += tree_blk) {
        const int i_end = std::min(i_start + tree_blk, end_iteration);
        for (int r = 0; r < num_rows; ++r) {
          const float* feat = rows[r];
          double* out_row = output + static_cast<size_t>(r) * num_output;
          for (int i = i_start; i < i_end; ++i) {
            const double* v = FlatForestEval::EvalVectorTreeF32(*ff, i, feat);
            for (int target = 0; target < num_output; ++target) {
              out_row[target] += v[target];
            }
          }
        }
      }
    }
  }

  if (!is_raw_score) {
    for (int r = 0; r < num_rows; ++r) {
      ConvertRawToPrediction(output + static_cast<size_t>(r) * num_output, range);
    }
  }
}

void GBDT::PredictRawByMapInRange(const std::unordered_map<int, double>& features, double* output,
                                  const PredictionEarlyStopInstance* early_stop, const PredictRange& range) const {
  FlushLazyShrinkage();
  int early_stop_round_counter = 0;
  const int num_output = NumOutputPerIteration();
  // set zero
  std::memset(output, 0, sizeof(double) * num_output);
  const int end_iteration_for_pred = range.start_iteration + range.num_iteration;
  for (int i = range.start_iteration; i < end_iteration_for_pred; ++i) {
    if (vector_leaf_mode_) {
      const double* tree_output = models_[i]->PredictVectorByMap(features);
      for (int target = 0; target < num_output; ++target) {
        output[target] += tree_output[target];
      }
    } else {
      // predict all the trees for one iteration
      for (int k = 0; k < num_tree_per_iteration_; ++k) {
        output[k] += models_[i * num_tree_per_iteration_ + k]->PredictByMap(features);
      }
    }
    // check early stopping
    ++early_stop_round_counter;
    if (early_stop->round_period == early_stop_round_counter) {
      if (early_stop->callback_function(output, num_output)) {
        return;
      }
      early_stop_round_counter = 0;
    }
  }
}

namespace {

Boosting::OutputConversion OutputConversionFromObjective(const ObjectiveFunction* objective, int average_divisor) {
  Boosting::OutputConversion conv;
  conv.average_divisor = average_divisor;
  if (objective == nullptr) {
    conv.kind = Boosting::OutputConversion::kNone;
    return conv;
  }
  const ObjectiveFunction::OutputTransform t = objective->DescribeOutputTransform();
  switch (t.kind) {
    case ObjectiveFunction::OutputTransformKind::kNone:
      conv.kind = Boosting::OutputConversion::kNone;
      break;
    case ObjectiveFunction::OutputTransformKind::kSigmoid:
      conv.kind = Boosting::OutputConversion::kSigmoid;
      conv.param = t.param;
      break;
    case ObjectiveFunction::OutputTransformKind::kSoftmax:
      conv.kind = Boosting::OutputConversion::kSoftmax;
      break;
    case ObjectiveFunction::OutputTransformKind::kExp:
      conv.kind = Boosting::OutputConversion::kExp;
      break;
    case ObjectiveFunction::OutputTransformKind::kRegSqrt:
      conv.kind = Boosting::OutputConversion::kRegSqrt;
      break;
    case ObjectiveFunction::OutputTransformKind::kSoftplus:
      conv.kind = Boosting::OutputConversion::kSoftplus;
      break;
    case ObjectiveFunction::OutputTransformKind::kNormalize:
      conv.kind = Boosting::OutputConversion::kNormalize;
      break;
    case ObjectiveFunction::OutputTransformKind::kMeanVariance:
      conv.kind = Boosting::OutputConversion::kMeanVariance;
      break;
    case ObjectiveFunction::OutputTransformKind::kSortQuantiles:
      conv.kind = Boosting::OutputConversion::kSortQuantiles;
      break;
    case ObjectiveFunction::OutputTransformKind::kDistributional:
      conv.kind = Boosting::OutputConversion::kDistributional;
      conv.param = t.param;
      break;
    case ObjectiveFunction::OutputTransformKind::kOrdinalCDF:
      conv.kind = Boosting::OutputConversion::kOrdinalCDF;
      conv.param = t.param;
      break;
    default:
      conv.kind = Boosting::OutputConversion::kHostOnly;
      break;
  }
  return conv;
}

}  // namespace

Boosting::OutputConversion Boosting::DescribeObjectiveOutputConversion(const PredictRange& range) const {
  OutputConversion conv = DescribeOutputConversion(range);
  if (conv.kind == OutputConversion::kHostOnly && OutputTemperature() != 1.0) {
    return OutputConversionFromObjective(GetObjectiveFunction(), conv.average_divisor);
  }
  return conv;
}

void Boosting::ApplyOffsetOnHost(const PredictRange& range, int num_output, const OffsetRequest& request) const {
  const auto link_offset = [&request](int64_t i) {
    return request.is_exposure ? std::log(request.offset[i]) : request.offset[i];
  };
  bool valid = true;
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(&& : valid) if (request.num_offset >= 4096)
  for (int64_t i = 0; i < request.num_offset; ++i) {
    valid = valid && std::isfinite(request.offset[i]) && (!request.is_exposure || request.offset[i] > 0.0);
  }
  if (!valid) {
    Log::Fatal("%s", OffsetRequest::InvalidMessage(request.is_exposure));
  }
  const OutputConversion conv = DescribeObjectiveOutputConversion(range);
  if (request.from_prediction && (num_output != 1 || !OutputToMargin::Supports(conv))) {
    Log::Fatal("An offset cannot be added to predictions of this objective: their margin cannot be recovered");
  }
  // the steps of ConvertRawToPrediction, with the offset added right before the objective converts the margin
  const double divisor = request.raw_score ? 1.0 : std::max(1, conv.average_divisor);
  const bool convert = !request.raw_score && HasOutputConversion();
  // an offset common to all classes cancels in a softmax; adding a large one would round the scores
  const ObjectiveFunction* objective = GetObjectiveFunction();
  const bool cancels = convert && objective != nullptr &&
                       objective->DescribeOutputTransform().kind == ObjectiveFunction::OutputTransformKind::kSoftmax;
  const double temperature = convert ? OutputTemperature() : 1.0;
  const double common_offset = request.num_offset == 1 ? link_offset(0) : 0.0;
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) if (request.num_rows >= 1024)
  for (int64_t i = 0; i < request.num_rows; ++i) {
    OMP_LOOP_EX_BEGIN();
    const double add = cancels ? 0.0 : (request.num_offset == 1 ? common_offset : link_offset(i));
    const double* in = request.scores + i * num_output;
    double* out = request.out + i * num_output;
    if (request.from_prediction) {
      for (int k = 0; k < num_output; ++k) {
        if (add == 0.0 && !request.raw_score) {
          out[k] = in[k];
          continue;
        }
        const bool negate = OutputToMargin::Negate(conv.kind, in[k]);
        double value = OutputToMargin::Convert(conv.kind, conv.param, negate ? -in[k] : in[k]) + add;
        if (!request.raw_score) {
          if (objective != nullptr) {
            objective->ConvertOutput(&value, &value);
          }
          value = negate ? -value : value;
        }
        out[k] = value;
      }
    } else {
      for (int k = 0; k < num_output; ++k) {
        out[k] = in[k] / divisor / temperature + add;
      }
      if (convert && objective != nullptr) {
        objective->ConvertOutput(out, out);
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

void GBDT::ConvertRawToPrediction(double* output, const PredictRange& range) const {
  if (average_output_ && range.num_iteration > 0) {
    for (int k = 0; k < NumOutputPerIteration(); ++k) {
      output[k] /= range.num_iteration;
    }
  }
  if (objective_function_ != nullptr) {
    objective_function_->ConvertOutput(output, output);
  }
}

Boosting::OutputConversion GBDT::DescribeOutputConversion(const PredictRange& range) const {
  const int average_divisor = (average_output_ && range.num_iteration > 1) ? range.num_iteration : 0;
  return OutputConversionFromObjective(objective_function_, average_divisor);
}

Boosting::TreeRangeView GBDT::RangeShape(const PredictRange& range) const {
  TreeRangeView view;
  view.num_tree_per_iteration = num_tree_per_iteration_;
  view.num_output = NumOutputPerIteration();
  view.vector_leaf = vector_leaf_mode_;
  view.num_feature = max_feature_idx_ + 1;
  const size_t end = (static_cast<size_t>(range.start_iteration) + static_cast<size_t>(range.num_iteration)) *
                     num_tree_per_iteration_;
  CHECK_LE(end, models_.size());
  return view;
}

Boosting::TreeRangeView GBDT::TreesInRange(const PredictRange& range) const {
  FlushLazyShrinkage();
  TreeRangeView view = RangeShape(range);
  const size_t begin = static_cast<size_t>(range.start_iteration) * num_tree_per_iteration_;
  const size_t end = begin + static_cast<size_t>(range.num_iteration) * num_tree_per_iteration_;
  CHECK_LE(end, models_.size());
  view.trees.reserve(end - begin);
  for (size_t i = begin; i < end; ++i) {
    view.trees.push_back(models_[i].get());
  }
  return view;
}

void GBDT::PredictInRange(const double* features, double* output, const PredictionEarlyStopInstance* early_stop,
                          const PredictRange& range) const {
  PredictRawInRange(features, output, early_stop, range);
  ConvertRawToPrediction(output, range);
}

void GBDT::PredictByMapInRange(const std::unordered_map<int, double>& features, double* output,
                               const PredictionEarlyStopInstance* early_stop, const PredictRange& range) const {
  PredictRawByMapInRange(features, output, early_stop, range);
  ConvertRawToPrediction(output, range);
}

void GBDT::PredictLeafIndexInRange(const double* features, double* output, const PredictRange& range) const {
  const int start_tree = range.start_iteration * num_tree_per_iteration_;
  const int num_trees = range.num_iteration * num_tree_per_iteration_;
  if (num_trees <= 0) {
    return;
  }
  const FlatForest* ff = EnsureFlatForest();
  const FlatNode* nodes = ff->nodes.data();
  const FlatTreeMeta* metas = ff->trees.data();
  int i = 0;
  for (; i + 4 <= num_trees; i += 4) {
    const int t = start_tree + i;
    const FlatTreeMeta& m0 = metas[t];
    const FlatTreeMeta& m1 = metas[t + 1];
    const FlatTreeMeta& m2 = metas[t + 2];
    const FlatTreeMeta& m3 = metas[t + 3];
    if (FlatForestEval::IsSimpleTraverseKind(m0.kind) &&
        FlatForestEval::IsSimpleTraverseKind(m1.kind) &&
        FlatForestEval::IsSimpleTraverseKind(m2.kind) &&
        FlatForestEval::IsSimpleTraverseKind(m3.kind)) {
      int l0, l1, l2, l3;
      FlatForestEval::TraverseSimple4Trees(
          nodes + m0.node_offset, nodes + m1.node_offset,
          nodes + m2.node_offset, nodes + m3.node_offset,
          features, &l0, &l1, &l2, &l3);
      output[i] = l0;
      output[i + 1] = l1;
      output[i + 2] = l2;
      output[i + 3] = l3;
    } else if (FlatForestEval::IsCatInlineTraverseKind(m0.kind) &&
               FlatForestEval::IsCatInlineTraverseKind(m1.kind) &&
               FlatForestEval::IsCatInlineTraverseKind(m2.kind) &&
               FlatForestEval::IsCatInlineTraverseKind(m3.kind)) {
      int l0, l1, l2, l3;
      FlatForestEval::TraverseCatInline4Trees(
          nodes + m0.node_offset, nodes + m1.node_offset,
          nodes + m2.node_offset, nodes + m3.node_offset,
          features, &l0, &l1, &l2, &l3);
      output[i] = l0;
      output[i + 1] = l1;
      output[i + 2] = l2;
      output[i + 3] = l3;
    } else if (FlatForestEval::IsCatMultiTraverseKind(m0.kind) &&
               FlatForestEval::IsCatMultiTraverseKind(m1.kind) &&
               FlatForestEval::IsCatMultiTraverseKind(m2.kind) &&
               FlatForestEval::IsCatMultiTraverseKind(m3.kind)) {
      int l0, l1, l2, l3;
      FlatForestEval::TraverseCatMulti4Trees(
          nodes + m0.node_offset, nodes + m1.node_offset,
          nodes + m2.node_offset, nodes + m3.node_offset,
          ff->cat_words.data(), features, &l0, &l1, &l2, &l3);
      output[i] = l0;
      output[i + 1] = l1;
      output[i + 2] = l2;
      output[i + 3] = l3;
    } else if (FlatForestEval::IsCatGeneralTraverseKind(m0.kind) &&
               FlatForestEval::IsCatGeneralTraverseKind(m1.kind) &&
               FlatForestEval::IsCatGeneralTraverseKind(m2.kind) &&
               FlatForestEval::IsCatGeneralTraverseKind(m3.kind)) {
      int l0, l1, l2, l3;
      FlatForestEval::TraverseCatGeneral4Trees(
          nodes + m0.node_offset, nodes + m1.node_offset,
          nodes + m2.node_offset, nodes + m3.node_offset,
          ff->cat_words.data(), features, &l0, &l1, &l2, &l3);
      output[i] = l0;
      output[i + 1] = l1;
      output[i + 2] = l2;
      output[i + 3] = l3;
    } else {
      output[i] = FlatForestEval::EvalLeafIndex(*ff, models_, t, features);
      output[i + 1] = FlatForestEval::EvalLeafIndex(*ff, models_, t + 1, features);
      output[i + 2] = FlatForestEval::EvalLeafIndex(*ff, models_, t + 2, features);
      output[i + 3] = FlatForestEval::EvalLeafIndex(*ff, models_, t + 3, features);
    }
  }
  for (; i < num_trees; ++i) {
    output[i] = FlatForestEval::EvalLeafIndex(*ff, models_, start_tree + i, features);
  }
}

void GBDT::PredictLeafIndexBatchInRange(const double* const* rows, int num_rows, double* output,
                                        const PredictRange& range) const {
  if (num_rows <= 0 || range.num_iteration <= 0) {
    return;
  }
  const int start_tree = range.start_iteration * num_tree_per_iteration_;
  const int num_trees = range.num_iteration * num_tree_per_iteration_;
  if (num_trees <= 0) {
    return;
  }
  if (num_rows < 4) {
    for (int r = 0; r < num_rows; ++r) {
      PredictLeafIndexInRange(rows[r], output + static_cast<size_t>(r) * static_cast<size_t>(num_trees), range);
    }
    return;
  }

  const FlatForest* ff = EnsureFlatForest();
  const FlatNode* nodes = ff->nodes.data();
  const FlatTreeMeta* metas = ff->trees.data();

  const int num_feature = max_feature_idx_ + 1;
  // For <= 512 features (<= 256 KB for a 64-row block, comfortably L2-resident), loop trees outer
  // with 4-row lockstep inner so each ~1 KB tree stays 100% L1d-resident across the row block.
  // For very wide rows (> 512 features), loop tree tiles outer and rows inner with 4-tree lockstep
  // so both the active tree tile (<= 32 KB) and the active row stay L1d-resident.
  const bool tree_outer_4row = (num_feature <= 512);

  if (tree_outer_4row) {
    constexpr int kMaxTileRows = 64;
    constexpr int kTreeTile = 32;
    // Stack-allocated L1-resident tile buffer (64 * 32 * 4 = 8 KB) with 64-byte cache-line aligned
    // rows. Filled tree-outer with 4-row lockstep traversal, then flushed sequentially per row
    // so writes into output[r * num_trees + t] are contiguous cache-line bursts.
    alignas(64) int tile[kMaxTileRows][kTreeTile];
    for (int r_start = 0; r_start < num_rows; r_start += kMaxTileRows) {
      const int block_rows = std::min(kMaxTileRows, num_rows - r_start);
      const double* const* block_row_ptrs = rows + r_start;
      for (int t_start = 0; t_start < num_trees; t_start += kTreeTile) {
        const int tile_len = std::min(kTreeTile, num_trees - t_start);
        for (int lt = 0; lt < tile_len; ++lt) {
          const int t = start_tree + t_start + lt;
          const FlatTreeMeta& meta = metas[t];
          if (meta.kind == kFlatSimple) {
            const FlatNode* tnodes = nodes + meta.node_offset;
            int r = 0;
            for (; r + 4 <= block_rows; r += 4) {
              int l0, l1, l2, l3;
              FlatForestEval::TraverseSimple4Rows(
                  tnodes,
                  block_row_ptrs[r], block_row_ptrs[r + 1],
                  block_row_ptrs[r + 2], block_row_ptrs[r + 3],
                  &l0, &l1, &l2, &l3);
              tile[r][lt] = l0;
              tile[r + 1][lt] = l1;
              tile[r + 2][lt] = l2;
              tile[r + 3][lt] = l3;
            }
            for (; r < block_rows; ++r) {
              tile[r][lt] = FlatForestEval::TraverseSimple(tnodes, block_row_ptrs[r]);
            }
          } else if (meta.kind == kFlatConst) {
            for (int r = 0; r < block_rows; ++r) {
              tile[r][lt] = 0;
            }
          } else if (meta.kind == kFlatGeneral) {
            const FlatNode* tnodes = nodes + meta.node_offset;
            for (int r = 0; r < block_rows; ++r) {
              tile[r][lt] = FlatForestEval::TraverseGeneral(tnodes, block_row_ptrs[r]);
            }
          } else {
            const Tree* tree = models_[t].get();
            for (int r = 0; r < block_rows; ++r) {
              tile[r][lt] = tree->PredictLeafIndex(block_row_ptrs[r]);
            }
          }
        }
        for (int r = 0; r < block_rows; ++r) {
          const int* src = tile[r];
          double* dst = output + static_cast<size_t>(r_start + r) * static_cast<size_t>(num_trees) +
                        static_cast<size_t>(t_start);
          for (int lt = 0; lt < tile_len; ++lt) {
            dst[lt] = static_cast<double>(src[lt]);
          }
        }
      }
    }
  } else {
    const int tree_blk = ff->tree_block_size;
    for (int t_start = 0; t_start < num_trees; t_start += tree_blk) {
      const int t_end = std::min(t_start + tree_blk, num_trees);
      for (int r = 0; r < num_rows; ++r) {
        const double* feat = rows[r];
        double* out_row = output + static_cast<size_t>(r) * static_cast<size_t>(num_trees);
        int i = t_start;
        for (; i + 4 <= t_end; i += 4) {
          const int t = start_tree + i;
          const FlatTreeMeta& m0 = metas[t];
          const FlatTreeMeta& m1 = metas[t + 1];
          const FlatTreeMeta& m2 = metas[t + 2];
          const FlatTreeMeta& m3 = metas[t + 3];
          if (m0.kind == kFlatSimple && m1.kind == kFlatSimple &&
              m2.kind == kFlatSimple && m3.kind == kFlatSimple) {
            int l0, l1, l2, l3;
            FlatForestEval::TraverseSimple4Trees(
                nodes + m0.node_offset, nodes + m1.node_offset,
                nodes + m2.node_offset, nodes + m3.node_offset,
                feat, &l0, &l1, &l2, &l3);
            out_row[i] = l0;
            out_row[i + 1] = l1;
            out_row[i + 2] = l2;
            out_row[i + 3] = l3;
          } else {
            out_row[i] = FlatForestEval::EvalLeafIndex(*ff, models_, t, feat);
            out_row[i + 1] = FlatForestEval::EvalLeafIndex(*ff, models_, t + 1, feat);
            out_row[i + 2] = FlatForestEval::EvalLeafIndex(*ff, models_, t + 2, feat);
            out_row[i + 3] = FlatForestEval::EvalLeafIndex(*ff, models_, t + 3, feat);
          }
        }
        for (; i < t_end; ++i) {
          out_row[i] = FlatForestEval::EvalLeafIndex(*ff, models_, start_tree + i, feat);
        }
      }
    }
  }
}

void GBDT::PredictLeafIndexByMapInRange(const std::unordered_map<int, double>& features, double* output,
                                        const PredictRange& range) const {
  int start_tree = range.start_iteration * num_tree_per_iteration_;
  int num_trees = range.num_iteration * num_tree_per_iteration_;
  const auto* models_ptr = models_.data() + start_tree;
  for (int i = 0; i < num_trees; ++i) {
    output[i] = models_ptr[i]->PredictLeafIndexByMap(features);
  }
}


// the legacy entry points predict over the range set by the last InitPredict
void GBDT::PredictRaw(const double* features, double* output, const PredictionEarlyStopInstance* early_stop) const {
  PredictRawInRange(features, output, early_stop, InitializedPredictRange());
}

void GBDT::PredictRawByMap(const std::unordered_map<int, double>& features, double* output,
                           const PredictionEarlyStopInstance* early_stop) const {
  PredictRawByMapInRange(features, output, early_stop, InitializedPredictRange());
}

void GBDT::PartialDependenceRecursion(const int32_t* target_features,
                                      int num_target_features,
                                      const double* grid_values,
                                      int num_grid_points,
                                      const PredictRange& range,
                                      double* out) const {
  FlushLazyShrinkage();
  const int num_output = NumOutputPerIteration();
  const size_t total_elems = static_cast<size_t>(num_grid_points) * static_cast<size_t>(num_output);
  std::memset(out, 0, sizeof(double) * total_elems);
  if (num_grid_points <= 0 || range.num_iteration <= 0) {
    return;
  }
  if (linear_tree_) {
    Log::Fatal("Partial dependence (method='recursion') is not supported for linear trees; use method='brute'.");
  }
  const int end_iter = range.start_iteration + range.num_iteration;
  for (int i = range.start_iteration; i < end_iter; ++i) {
    for (int k = 0; k < num_tree_per_iteration_; ++k) {
      if (models_[i * num_tree_per_iteration_ + k]->num_oblique() > 0) {
        Log::Fatal("Partial dependence (method='recursion') is not supported for sparse oblique trees; "
                   "use method='brute'.");
      }
    }
  }
  const double avg_div = (average_output_ && range.num_iteration > 1) ? static_cast<double>(range.num_iteration) : 1.0;

  OMP_INIT_EX();
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int g = 0; g < num_grid_points; ++g) {
    OMP_LOOP_EX_BEGIN();
    const double* gp = grid_values + static_cast<size_t>(g) * static_cast<size_t>(num_target_features);
    double* dst = out + static_cast<size_t>(g) * static_cast<size_t>(num_output);
    for (int i = range.start_iteration; i < end_iter; ++i) {
      if (leaf_value_dim_ > 1) {
        models_[i]->PartialDependenceRecursion(target_features, gp, num_target_features, dst);
      } else {
        for (int k = 0; k < num_tree_per_iteration_; ++k) {
          models_[i * num_tree_per_iteration_ + k]->PartialDependenceRecursion(
              target_features, gp, num_target_features, dst + k);
        }
      }
    }
    if (avg_div > 1.0) {
      for (int k = 0; k < num_output; ++k) {
        dst[k] /= avg_div;
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

void GBDT::PartialDependenceBrute(const int32_t* target_features,
                                  int num_target_features,
                                  const double* grid_values,
                                  int num_grid_points,
                                  const void* data,
                                  int data_type,
                                  int64_t nrow,
                                  int32_t ncol,
                                  int64_t row_stride,
                                  int64_t col_stride,
                                  const double* sample_weight,
                                  bool raw_score,
                                  const PredictRange& range,
                                  double* out) const {
  FlushLazyShrinkage();
  const int num_output = NumOutputPerIteration();
  const size_t total_elems = static_cast<size_t>(num_grid_points) * static_cast<size_t>(num_output);
  std::memset(out, 0, sizeof(double) * total_elems);
  if (num_grid_points <= 0 || nrow <= 0) {
    return;
  }
  const int num_feature = max_feature_idx_ + 1;
  const int copy_cols = std::min<int>(ncol, num_feature);
  const bool is_double = (data_type == C_API_DTYPE_FLOAT64);
  const float* f32 = is_double ? nullptr : reinterpret_cast<const float*>(data);
  const double* f64 = is_double ? reinterpret_cast<const double*>(data) : nullptr;
  const PredictionEarlyStopInstance early_stop = CreatePredictionEarlyStopInstance("none", PredictionEarlyStopConfig());

  double total_weight = 0.0;
  if (sample_weight != nullptr) {
    for (int64_t r = 0; r < nrow; ++r) {
      const double w = sample_weight[r];
      if (!std::isfinite(w) || w < 0.0) {
        Log::Fatal("Partial dependence: sample_weight must be finite and non-negative.");
      }
      total_weight += w;
    }
    if (!(total_weight > 0.0)) {
      Log::Fatal("Partial dependence: sum of sample_weight must be positive.");
    }
  } else {
    total_weight = static_cast<double>(nrow);
  }

  const int nthreads = std::max(1, std::min<int>(OMP_NUM_THREADS(), static_cast<int>(nrow)));
  std::vector<std::vector<double>> thread_acc(static_cast<size_t>(nthreads));

  OMP_INIT_EX();
  #pragma omp parallel num_threads(nthreads)
  {
    const int tid = omp_get_thread_num();
    std::vector<double>& acc = thread_acc[static_cast<size_t>(tid)];
    acc.assign(total_elems, 0.0);
    std::vector<double> row_buf(static_cast<size_t>(num_feature), 0.0);
    std::vector<double> pred_buf(static_cast<size_t>(num_output), 0.0);

    #pragma omp for schedule(static)
    for (int64_t r = 0; r < nrow; ++r) {
      OMP_LOOP_EX_BEGIN();
      const double w = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
      if (w == 0.0) {
        continue;
      }
      if (is_double) {
        for (int c = 0; c < copy_cols; ++c) {
          row_buf[static_cast<size_t>(c)] = f64[r * row_stride + static_cast<int64_t>(c) * col_stride];
        }
      } else {
        for (int c = 0; c < copy_cols; ++c) {
          row_buf[static_cast<size_t>(c)] = static_cast<double>(f32[r * row_stride + static_cast<int64_t>(c) * col_stride]);
        }
      }
      for (int g = 0; g < num_grid_points; ++g) {
        const double* gp = grid_values + static_cast<size_t>(g) * static_cast<size_t>(num_target_features);
        for (int t = 0; t < num_target_features; ++t) {
          row_buf[static_cast<size_t>(target_features[t])] = gp[t];
        }
        if (raw_score) {
          PredictRawInRange(row_buf.data(), pred_buf.data(), &early_stop, range);
        } else {
          PredictInRange(row_buf.data(), pred_buf.data(), &early_stop, range);
        }
        double* dst = acc.data() + static_cast<size_t>(g) * static_cast<size_t>(num_output);
        for (int k = 0; k < num_output; ++k) {
          dst[k] += w * pred_buf[static_cast<size_t>(k)];
        }
      }
      OMP_LOOP_EX_END();
    }
  }
  OMP_THROW_EX();

  for (int tid = 0; tid < nthreads; ++tid) {
    const auto& acc = thread_acc[static_cast<size_t>(tid)];
    for (size_t idx = 0; idx < total_elems; ++idx) {
      out[idx] += acc[idx];
    }
  }
  for (size_t idx = 0; idx < total_elems; ++idx) {
    out[idx] /= total_weight;
  }
}

void GBDT::Predict(const double* features, double* output, const PredictionEarlyStopInstance* early_stop) const {
  PredictInRange(features, output, early_stop, InitializedPredictRange());
}

void GBDT::PredictByMap(const std::unordered_map<int, double>& features, double* output,
                        const PredictionEarlyStopInstance* early_stop) const {
  PredictByMapInRange(features, output, early_stop, InitializedPredictRange());
}

void GBDT::PredictLeafIndex(const double* features, double* output) const {
  PredictLeafIndexInRange(features, output, InitializedPredictRange());
}

void GBDT::PredictLeafIndexByMap(const std::unordered_map<int, double>& features, double* output) const {
  PredictLeafIndexByMapInRange(features, output, InitializedPredictRange());
}

bool GBDT::HasPGBMLeafVariance(int start_iteration, int num_iteration) const {
  FlushLazyShrinkage();
  if (num_tree_per_iteration_ != 1 || num_class_ != 1 || vector_leaf_mode_) {
    return false;
  }
  const PredictRange range = ResolvePredictRange(start_iteration, num_iteration, false);
  if (range.num_iteration <= 0) {
    return false;
  }
  const int end_iter = range.start_iteration + range.num_iteration;
  for (int t = range.start_iteration; t < end_iter; ++t) {
    if (models_[static_cast<size_t>(t)] == nullptr || !models_[static_cast<size_t>(t)]->has_leaf_var()) {
      return false;
    }
  }
  return true;
}

void GBDT::PackPGBMLeafTables(int start_iteration,
                              int num_iteration,
                              std::vector<int64_t>* out_leaf_offsets,
                              std::vector<double>* out_leaf_values,
                              std::vector<double>* out_leaf_vars) const {
  FlushLazyShrinkage();
  CHECK_NOTNULL(out_leaf_offsets);
  CHECK_NOTNULL(out_leaf_values);
  CHECK_NOTNULL(out_leaf_vars);
  if (num_tree_per_iteration_ != 1 || num_class_ != 1 || vector_leaf_mode_) {
    Log::Fatal("PGBM leaf variance prediction is only supported for single-output scalar-leaf models.");
  }
  const PredictRange range = ResolvePredictRange(start_iteration, num_iteration, false);
  const int n_trees = range.num_iteration;
  out_leaf_offsets->assign(static_cast<size_t>(n_trees) + 1, 0);
  size_t total_leaves = 0;
  for (int i = 0; i < n_trees; ++i) {
    const Tree* tree = models_[static_cast<size_t>(range.start_iteration + i)].get();
    if (tree == nullptr || !tree->has_leaf_var()) {
      Log::Fatal("Tree %d does not contain PGBM leaf variance metadata; train with pgbm_leaf_variance=true.",
                 range.start_iteration + i);
    }
    total_leaves += static_cast<size_t>(tree->num_leaves());
    (*out_leaf_offsets)[static_cast<size_t>(i) + 1] = static_cast<int64_t>(total_leaves);
  }
  out_leaf_values->resize(total_leaves);
  out_leaf_vars->resize(total_leaves);
  size_t off = 0;
  for (int i = 0; i < n_trees; ++i) {
    const Tree* tree = models_[static_cast<size_t>(range.start_iteration + i)].get();
    const int nl = tree->num_leaves();
    for (int l = 0; l < nl; ++l) {
      (*out_leaf_values)[off + static_cast<size_t>(l)] = tree->LeafOutput(l);
      (*out_leaf_vars)[off + static_cast<size_t>(l)] = tree->LeafVar(l);
    }
    off += static_cast<size_t>(nl);
  }
}

void GBDT::PredictPGBMRowUnchecked(const double* features,
                                   const PredictRange& range,
                                   double tree_correlation,
                                   double init_var,
                                   bool raw_score,
                                   double* out_mean,
                                   double* out_var) const {
  const int end_iter = range.start_iteration + range.num_iteration;
  double mu = 0.0;
  double var = (init_var >= 0.0) ? init_var : ((range.start_iteration == 0) ? pgbm_init_var_ : 0.0);
  for (int t = range.start_iteration; t < end_iter; ++t) {
    const Tree* tree = models_[static_cast<size_t>(t)].get();
    const int leaf = tree->PredictLeafIndex(features);
    mu += tree->LeafOutput(leaf);
    var = PropagatePGBMVarianceStep(var, tree->LeafVar(leaf), tree_correlation);
  }
  if (!raw_score && objective_function_ != nullptr) {
    const OutputConversion conv = DescribeOutputConversion(range);
    if (conv.kind == OutputConversion::kHostOnly) {
      Log::Fatal("PGBM prediction with raw_score=false is not supported for custom or host-only output transforms; "
                 "pass raw_score=true.");
    }
    ApplyPGBMOutputConversion(conv, &mu, &var);
  }
  *out_mean = mu;
  *out_var = var;
}

void GBDT::PredictPGBMRow(const double* features,
                          int start_iteration,
                          int num_iteration,
                          double tree_correlation,
                          double init_var,
                          bool raw_score,
                          double* out_mean,
                          double* out_var) const {
  FlushLazyShrinkage();
  const PredictRange range = ResolvePredictRange(start_iteration, num_iteration, false);
  if (num_tree_per_iteration_ != 1 || num_class_ != 1 || vector_leaf_mode_) {
    Log::Fatal("PGBM leaf variance prediction is only supported for single-output scalar-leaf models.");
  }
  if (!HasPGBMLeafVariance(range.start_iteration, range.num_iteration)) {
    Log::Fatal("Model trees in [%d, %d) do not carry PGBM leaf variances; train with pgbm_leaf_variance=true.",
               range.start_iteration, range.start_iteration + range.num_iteration);
  }
  if (!std::isfinite(tree_correlation) || tree_correlation < -1.0 || tree_correlation > 0.5) {
    Log::Fatal("PredictPGBMRow: tree_correlation must be finite and in [-1.0, 0.5] (got %g).", tree_correlation);
  }
  if (std::isnan(init_var) || (init_var >= 0.0 && !std::isfinite(init_var))) {
    Log::Fatal("PredictPGBMRow: init_var must be finite (got %g).", init_var);
  }
  PredictPGBMRowUnchecked(features, range, tree_correlation, init_var, raw_score, out_mean, out_var);
}

}  // namespace Falcata
