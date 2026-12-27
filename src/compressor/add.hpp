/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Algebraic Decision Diagrams (Gossen & Steffen, ADD-Lib):
 * Aggregates a tree ensemble into a reduced ordered DAG with isomorphic subgraph
 * sharing, infeasible-path elimination, optional early-decision sign collapse,
 * and a cache-aligned branchless native C++ evaluator.
 */
#ifndef FALCATA_SRC_COMPRESSOR_ADD_HPP_
#define FALCATA_SRC_COMPRESSOR_ADD_HPP_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace Falcata {

class GBDT;
class ObjectiveFunction;

namespace Compressor {

enum class AddMode : int {
  kExact = 0,  // Exact algebraic sum of leaf values (lossless for regression & binary margins)
  kSign = 1,   // Binary decision aggregation with early-decision collapse when sign is fixed
};

enum class AddVarOrder : int {
  kFrequency = 0,  // Most frequently split features first; thresholds ascending per feature
  kTopDown = 1,    // Shallowest average-depth features first; thresholds ascending per feature
  kIndex = 2,      // Feature index ascending; thresholds ascending per feature
};

struct AddConfig {
  AddMode mode = AddMode::kExact;
  AddVarOrder var_order = AddVarOrder::kFrequency;
  double decision_threshold = 0.0;  // Raw-score boundary for kSign (0.0 == prob 0.5)
  double leaf_precision = 0.0;      // Optional leaf quantization step (0.0 = exact lossless)
  int64_t max_nodes = 500000;       // Max live nodes per ADD block before starting a new block
  bool eliminate_infeasible = true;
};

struct AddStats {
  int original_num_trees = 0;
  int original_num_nodes = 0;
  int original_num_leaves = 0;
  int original_max_depth = 0;
  int num_dags = 0;
  int dag_internal_nodes = 0;
  int dag_terminal_nodes = 0;
  int dag_max_depth = 0;
  int active_features = 0;
  int total_unique_predicates = 0;
  int64_t isomorphic_shares = 0;
  int64_t redundant_eliminated = 0;
  int64_t infeasible_eliminated = 0;
  int64_t early_sign_collapses = 0;
  int64_t memory_bytes = 0;
  double compress_time_s = 0.0;
};

// 16-byte branchless node for float32 inference (4 nodes per 64-byte cache line).
struct alignas(16) EvalAddNodeF32 {
  float threshold;       // Exact FloatThresholdBelow(double threshold)
  uint32_t feat_and_dl;  // (feature << 1) | default_left; 0xFFFFFFFFu => terminal leaf
  int32_t child[2];      // child[0] = hi (false), child[1] = lo (true); terminal: child[0] = leaf_idx
};
static_assert(sizeof(EvalAddNodeF32) == 16, "EvalAddNodeF32 must be 16 bytes");

// Exact float64 node for float64 inference.
struct EvalAddNodeF64 {
  double threshold;
  uint32_t feat_and_dl;
  int32_t child[2];
};

class AddModel {
 public:
  AddModel() = default;
  ~AddModel() = default;

  void PredictFloat32(const float* data,
                      int64_t num_rows,
                      int num_cols,
                      bool raw_score,
                      int num_threads,
                      double* out) const;

  void PredictFloat64(const double* data,
                      int64_t num_rows,
                      int num_cols,
                      bool raw_score,
                      int num_threads,
                      double* out) const;

  std::string Serialize() const;
  static std::unique_ptr<AddModel> Deserialize(const std::string& bytes);

  const AddStats& stats() const { return stats_; }
  int num_features() const { return num_features_; }
  int num_dags() const { return static_cast<int>(dag_roots_.size()); }
  int64_t MemoryBytes() const;

 private:
  friend std::unique_ptr<AddModel> CompressAdd(const GBDT& gbdt,
                                               const AddConfig& config,
                                               AddStats* out_stats);

  int num_features_ = 0;
  double average_divisor_ = 1.0;
  std::string objective_str_;
  std::unique_ptr<ObjectiveFunction> objective_;
  std::vector<int32_t> dag_roots_;
  std::vector<EvalAddNodeF32> nodes_f32_;
  std::vector<EvalAddNodeF64> nodes_f64_;
  std::vector<double> leaf_values_;
  AddStats stats_;
};

std::unique_ptr<AddModel> CompressAdd(
    const GBDT& gbdt,
    const AddConfig& config,
    AddStats* out_stats = nullptr);

}  // namespace Compressor
}  // namespace Falcata

#endif  // FALCATA_SRC_COMPRESSOR_ADD_HPP_
