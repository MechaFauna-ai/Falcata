/*!
 * Copyright (c) 2017-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2017-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/objective_function.h>
#include <Falcata/prediction_early_stop.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <utility>

#include "gbdt.h"

namespace Falcata {

const FlatForest* GBDT::EnsureFlatForest() const {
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
        if (m0.kind == kFlatSimple && m1.kind == kFlatSimple &&
            m2.kind == kFlatSimple && m3.kind == kFlatSimple) {
          int l0, l1, l2, l3;
          FlatForestEval::TraverseSimple4Trees(
              nodes + m0.node_offset, nodes + m1.node_offset,
              nodes + m2.node_offset, nodes + m3.node_offset,
              features, &l0, &l1, &l2, &l3);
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

    if (num_tree_per_iteration_ == 1) {
      double acc = 0.0;
      int t = range.start_iteration;
      for (; t + 4 <= end_iteration_for_pred; t += 4) {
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
              features, &l0, &l1, &l2, &l3);
          acc += leaves[m0.leaf_offset + l0];
          acc += leaves[m1.leaf_offset + l1];
          acc += leaves[m2.leaf_offset + l2];
          acc += leaves[m3.leaf_offset + l3];
        } else {
          acc += FlatForestEval::EvalScalarTree(*ff, models_, t, features);
          acc += FlatForestEval::EvalScalarTree(*ff, models_, t + 1, features);
          acc += FlatForestEval::EvalScalarTree(*ff, models_, t + 2, features);
          acc += FlatForestEval::EvalScalarTree(*ff, models_, t + 3, features);
        }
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
          const FlatTreeMeta& m0 = metas[base + k];
          const FlatTreeMeta& m1 = metas[base + k + 1];
          const FlatTreeMeta& m2 = metas[base + k + 2];
          const FlatTreeMeta& m3 = metas[base + k + 3];
          if (m0.kind == kFlatSimple && m1.kind == kFlatSimple &&
              m2.kind == kFlatSimple && m3.kind == kFlatSimple) {
            int l0, l1, l2, l3;
            FlatForestEval::TraverseSimple4Trees(
                nodes + m0.node_offset, nodes + m1.node_offset,
                nodes + m2.node_offset, nodes + m3.node_offset,
                features, &l0, &l1, &l2, &l3);
            output[k] += leaves[m0.leaf_offset + l0];
            output[k + 1] += leaves[m1.leaf_offset + l1];
            output[k + 2] += leaves[m2.leaf_offset + l2];
            output[k + 3] += leaves[m3.leaf_offset + l3];
          } else {
            output[k] += FlatForestEval::EvalScalarTree(*ff, models_, base + k, features);
            output[k + 1] += FlatForestEval::EvalScalarTree(*ff, models_, base + k + 1, features);
            output[k + 2] += FlatForestEval::EvalScalarTree(*ff, models_, base + k + 2, features);
            output[k + 3] += FlatForestEval::EvalScalarTree(*ff, models_, base + k + 3, features);
          }
        }
        for (; k < K; ++k) {
          output[k] += FlatForestEval::EvalScalarTree(*ff, models_, base + k, features);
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
          if (m0.kind == kFlatSimple && m1.kind == kFlatSimple &&
              m2.kind == kFlatSimple && m3.kind == kFlatSimple) {
            int l0, l1, l2, l3;
            FlatForestEval::TraverseSimple4Trees(
                nodes + m0.node_offset, nodes + m1.node_offset,
                nodes + m2.node_offset, nodes + m3.node_offset,
                features, &l0, &l1, &l2, &l3);
            acc += leaves[m0.leaf_offset + l0];
            acc += leaves[m1.leaf_offset + l1];
            acc += leaves[m2.leaf_offset + l2];
            acc += leaves[m3.leaf_offset + l3];
          } else {
            acc += FlatForestEval::EvalScalarTree(*ff, models_, t0, features);
            acc += FlatForestEval::EvalScalarTree(*ff, models_, t1, features);
            acc += FlatForestEval::EvalScalarTree(*ff, models_, t2, features);
            acc += FlatForestEval::EvalScalarTree(*ff, models_, t3, features);
          }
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

  if (!vector_leaf_mode_ && num_tree_per_iteration_ == 1) {
    const int start_tree = range.start_iteration;
    const int end_tree = end_iteration;
    if (tree_outer_4row) {
      for (int t = start_tree; t < end_tree; ++t) {
        const FlatTreeMeta& meta = metas[t];
        if (meta.kind == kFlatSimple) {
          const FlatNode* tnodes = nodes + meta.node_offset;
          const double* tleaves = leaves + meta.leaf_offset;
          int r = 0;
          for (; r + 4 <= num_rows; r += 4) {
            int l0, l1, l2, l3;
            FlatForestEval::TraverseSimple4Rows(
                tnodes, rows[r], rows[r + 1], rows[r + 2], rows[r + 3], &l0, &l1, &l2, &l3);
            output[r] += tleaves[l0];
            output[r + 1] += tleaves[l1];
            output[r + 2] += tleaves[l2];
            output[r + 3] += tleaves[l3];
          }
          for (; r < num_rows; ++r) {
            output[r] += tleaves[FlatForestEval::TraverseSimple(tnodes, rows[r])];
          }
        } else if (meta.kind == kFlatConst) {
          const double c = leaves[meta.leaf_offset];
          for (int r = 0; r < num_rows; ++r) {
            output[r] += c;
          }
        } else {
          for (int r = 0; r < num_rows; ++r) {
            output[r] += FlatForestEval::EvalScalarTree(*ff, models_, t, rows[r]);
          }
        }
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
              acc += leaves[m0.leaf_offset + l0];
              acc += leaves[m1.leaf_offset + l1];
              acc += leaves[m2.leaf_offset + l2];
              acc += leaves[m3.leaf_offset + l3];
            } else {
              acc += FlatForestEval::EvalScalarTree(*ff, models_, t, feat);
              acc += FlatForestEval::EvalScalarTree(*ff, models_, t + 1, feat);
              acc += FlatForestEval::EvalScalarTree(*ff, models_, t + 2, feat);
              acc += FlatForestEval::EvalScalarTree(*ff, models_, t + 3, feat);
            }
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
          const int t = base + k;
          const FlatTreeMeta& meta = metas[t];
          if (meta.kind == kFlatSimple) {
            const FlatNode* tnodes = nodes + meta.node_offset;
            const double* tleaves = leaves + meta.leaf_offset;
            int r = 0;
            for (; r + 4 <= num_rows; r += 4) {
              int l0, l1, l2, l3;
              FlatForestEval::TraverseSimple4Rows(
                  tnodes, rows[r], rows[r + 1], rows[r + 2], rows[r + 3], &l0, &l1, &l2, &l3);
              output[static_cast<size_t>(r) * K + k] += tleaves[l0];
              output[static_cast<size_t>(r + 1) * K + k] += tleaves[l1];
              output[static_cast<size_t>(r + 2) * K + k] += tleaves[l2];
              output[static_cast<size_t>(r + 3) * K + k] += tleaves[l3];
            }
            for (; r < num_rows; ++r) {
              output[static_cast<size_t>(r) * K + k] += tleaves[FlatForestEval::TraverseSimple(tnodes, rows[r])];
            }
          } else if (meta.kind == kFlatConst) {
            const double c = leaves[meta.leaf_offset];
            for (int r = 0; r < num_rows; ++r) {
              output[static_cast<size_t>(r) * K + k] += c;
            }
          } else {
            for (int r = 0; r < num_rows; ++r) {
              output[static_cast<size_t>(r) * K + k] += FlatForestEval::EvalScalarTree(*ff, models_, t, rows[r]);
            }
          }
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
              const FlatTreeMeta& m0 = metas[base + k];
              const FlatTreeMeta& m1 = metas[base + k + 1];
              const FlatTreeMeta& m2 = metas[base + k + 2];
              const FlatTreeMeta& m3 = metas[base + k + 3];
              if (m0.kind == kFlatSimple && m1.kind == kFlatSimple &&
                  m2.kind == kFlatSimple && m3.kind == kFlatSimple) {
                int l0, l1, l2, l3;
                FlatForestEval::TraverseSimple4Trees(
                    nodes + m0.node_offset, nodes + m1.node_offset,
                    nodes + m2.node_offset, nodes + m3.node_offset,
                    feat, &l0, &l1, &l2, &l3);
                out_row[k] += leaves[m0.leaf_offset + l0];
                out_row[k + 1] += leaves[m1.leaf_offset + l1];
                out_row[k + 2] += leaves[m2.leaf_offset + l2];
                out_row[k + 3] += leaves[m3.leaf_offset + l3];
              } else {
                out_row[k] += FlatForestEval::EvalScalarTree(*ff, models_, base + k, feat);
                out_row[k + 1] += FlatForestEval::EvalScalarTree(*ff, models_, base + k + 1, feat);
                out_row[k + 2] += FlatForestEval::EvalScalarTree(*ff, models_, base + k + 2, feat);
                out_row[k + 3] += FlatForestEval::EvalScalarTree(*ff, models_, base + k + 3, feat);
              }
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
            const int leaf = FlatForestEval::TraverseSimple(tnodes, rows[r]);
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
        int l0, l1, l2, l3;
        FlatForestEval::TraverseSimpleF32_4Trees(
            cnodes + m0.node_offset, cnodes + m1.node_offset,
            cnodes + m2.node_offset, cnodes + m3.node_offset,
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
      } else if (m0.kind == kFlatF32Simple && m1.kind == kFlatF32Simple &&
                 m2.kind == kFlatF32Simple && m3.kind == kFlatF32Simple) {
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
        int l0, l1, l2, l3;
        FlatForestEval::TraverseSimpleF32_4Trees(
            cnodes + m0.node_offset, cnodes + m1.node_offset,
            cnodes + m2.node_offset, cnodes + m3.node_offset,
            features, &l0, &l1, &l2, &l3);
        acc += leaves[m0.leaf_offset + l0];
        acc += leaves[m1.leaf_offset + l1];
        acc += leaves[m2.leaf_offset + l2];
        acc += leaves[m3.leaf_offset + l3];
      } else if (m0.kind == kFlatF32Simple && m1.kind == kFlatF32Simple &&
                 m2.kind == kFlatF32Simple && m3.kind == kFlatF32Simple) {
        int l0, l1, l2, l3;
        FlatForestEval::TraverseSimpleF32_4Trees(
            nodes + m0.node_offset, nodes + m1.node_offset,
            nodes + m2.node_offset, nodes + m3.node_offset,
            features, &l0, &l1, &l2, &l3);
        acc += leaves[m0.leaf_offset + l0];
        acc += leaves[m1.leaf_offset + l1];
        acc += leaves[m2.leaf_offset + l2];
        acc += leaves[m3.leaf_offset + l3];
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
          int l0, l1, l2, l3;
          FlatForestEval::TraverseSimpleF32_4Trees(
              cnodes + m0.node_offset, cnodes + m1.node_offset,
              cnodes + m2.node_offset, cnodes + m3.node_offset,
              features, &l0, &l1, &l2, &l3);
          output[k] += leaves[m0.leaf_offset + l0];
          output[k + 1] += leaves[m1.leaf_offset + l1];
          output[k + 2] += leaves[m2.leaf_offset + l2];
          output[k + 3] += leaves[m3.leaf_offset + l3];
        } else if (m0.kind == kFlatF32Simple && m1.kind == kFlatF32Simple &&
                   m2.kind == kFlatF32Simple && m3.kind == kFlatF32Simple) {
          int l0, l1, l2, l3;
          FlatForestEval::TraverseSimpleF32_4Trees(
              nodes + m0.node_offset, nodes + m1.node_offset,
              nodes + m2.node_offset, nodes + m3.node_offset,
              features, &l0, &l1, &l2, &l3);
          output[k] += leaves[m0.leaf_offset + l0];
          output[k + 1] += leaves[m1.leaf_offset + l1];
          output[k + 2] += leaves[m2.leaf_offset + l2];
          output[k + 3] += leaves[m3.leaf_offset + l3];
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
          int l0, l1, l2, l3;
          FlatForestEval::TraverseSimpleF32_4Trees(
              cnodes + m0.node_offset, cnodes + m1.node_offset,
              cnodes + m2.node_offset, cnodes + m3.node_offset,
              features, &l0, &l1, &l2, &l3);
          acc += leaves[m0.leaf_offset + l0];
          acc += leaves[m1.leaf_offset + l1];
          acc += leaves[m2.leaf_offset + l2];
          acc += leaves[m3.leaf_offset + l3];
        } else if (m0.kind == kFlatF32Simple && m1.kind == kFlatF32Simple &&
                   m2.kind == kFlatF32Simple && m3.kind == kFlatF32Simple) {
          int l0, l1, l2, l3;
          FlatForestEval::TraverseSimpleF32_4Trees(
              nodes + m0.node_offset, nodes + m1.node_offset,
              nodes + m2.node_offset, nodes + m3.node_offset,
              features, &l0, &l1, &l2, &l3);
          acc += leaves[m0.leaf_offset + l0];
          acc += leaves[m1.leaf_offset + l1];
          acc += leaves[m2.leaf_offset + l2];
          acc += leaves[m3.leaf_offset + l3];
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
          const FlatNodeF32Compact* tnodes = cnodes + meta.node_offset;
          const double* tleaves = leaves + meta.leaf_offset;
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
        } else if (meta.kind == kFlatF32Simple) {
          const FlatNodeF32* tnodes = nodes + meta.node_offset;
          const double* tleaves = leaves + meta.leaf_offset;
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
              int l0, l1, l2, l3;
              FlatForestEval::TraverseSimpleF32_4Trees(
                  cnodes + m0.node_offset, cnodes + m1.node_offset,
                  cnodes + m2.node_offset, cnodes + m3.node_offset,
                  feat, &l0, &l1, &l2, &l3);
              acc += leaves[m0.leaf_offset + l0];
              acc += leaves[m1.leaf_offset + l1];
              acc += leaves[m2.leaf_offset + l2];
              acc += leaves[m3.leaf_offset + l3];
            } else if (m0.kind == kFlatF32Simple && m1.kind == kFlatF32Simple &&
                       m2.kind == kFlatF32Simple && m3.kind == kFlatF32Simple) {
              int l0, l1, l2, l3;
              FlatForestEval::TraverseSimpleF32_4Trees(
                  nodes + m0.node_offset, nodes + m1.node_offset,
                  nodes + m2.node_offset, nodes + m3.node_offset,
                  feat, &l0, &l1, &l2, &l3);
              acc += leaves[m0.leaf_offset + l0];
              acc += leaves[m1.leaf_offset + l1];
              acc += leaves[m2.leaf_offset + l2];
              acc += leaves[m3.leaf_offset + l3];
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
            const FlatNodeF32Compact* tnodes = cnodes + meta.node_offset;
            const double* tleaves = leaves + meta.leaf_offset;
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
          } else if (meta.kind == kFlatF32Simple) {
            const FlatNodeF32* tnodes = nodes + meta.node_offset;
            const double* tleaves = leaves + meta.leaf_offset;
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
                int l0, l1, l2, l3;
                FlatForestEval::TraverseSimpleF32_4Trees(
                    cnodes + m0.node_offset, cnodes + m1.node_offset,
                    cnodes + m2.node_offset, cnodes + m3.node_offset,
                    feat, &l0, &l1, &l2, &l3);
                out_row[k] += leaves[m0.leaf_offset + l0];
                out_row[k + 1] += leaves[m1.leaf_offset + l1];
                out_row[k + 2] += leaves[m2.leaf_offset + l2];
                out_row[k + 3] += leaves[m3.leaf_offset + l3];
              } else if (m0.kind == kFlatF32Simple && m1.kind == kFlatF32Simple &&
                         m2.kind == kFlatF32Simple && m3.kind == kFlatF32Simple) {
                int l0, l1, l2, l3;
                FlatForestEval::TraverseSimpleF32_4Trees(
                    nodes + m0.node_offset, nodes + m1.node_offset,
                    nodes + m2.node_offset, nodes + m3.node_offset,
                    feat, &l0, &l1, &l2, &l3);
                out_row[k] += leaves[m0.leaf_offset + l0];
                out_row[k + 1] += leaves[m1.leaf_offset + l1];
                out_row[k + 2] += leaves[m2.leaf_offset + l2];
                out_row[k + 3] += leaves[m3.leaf_offset + l3];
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
          const FlatNodeF32Compact* tnodes = cnodes + meta.node_offset;
          const double* tleaves = leaves + meta.leaf_offset;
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
        } else if (meta.kind == kFlatF32Simple) {
          const FlatNodeF32* tnodes = nodes + meta.node_offset;
          const double* tleaves = leaves + meta.leaf_offset;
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
  OutputConversion conv;
  conv.average_divisor = (average_output_ && range.num_iteration > 1) ? range.num_iteration : 0;
  if (objective_function_ == nullptr) {
    conv.kind = OutputConversion::kNone;
    return conv;
  }
  const ObjectiveFunction::OutputTransform t = objective_function_->DescribeOutputTransform();
  switch (t.kind) {
    case ObjectiveFunction::OutputTransformKind::kNone:
      conv.kind = OutputConversion::kNone;
      break;
    case ObjectiveFunction::OutputTransformKind::kSigmoid:
      conv.kind = OutputConversion::kSigmoid;
      conv.param = t.param;
      break;
    case ObjectiveFunction::OutputTransformKind::kSoftmax:
      conv.kind = OutputConversion::kSoftmax;
      break;
    case ObjectiveFunction::OutputTransformKind::kExp:
      conv.kind = OutputConversion::kExp;
      break;
    case ObjectiveFunction::OutputTransformKind::kRegSqrt:
      conv.kind = OutputConversion::kRegSqrt;
      break;
    case ObjectiveFunction::OutputTransformKind::kSoftplus:
      conv.kind = OutputConversion::kSoftplus;
      break;
    default:
      conv.kind = OutputConversion::kHostOnly;
      break;
  }
  return conv;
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
    if (m0.kind == kFlatSimple && m1.kind == kFlatSimple &&
        m2.kind == kFlatSimple && m3.kind == kFlatSimple) {
      int l0, l1, l2, l3;
      FlatForestEval::TraverseSimple4Trees(
          nodes + m0.node_offset, nodes + m1.node_offset,
          nodes + m2.node_offset, nodes + m3.node_offset,
          features, &l0, &l1, &l2, &l3);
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

}  // namespace Falcata
