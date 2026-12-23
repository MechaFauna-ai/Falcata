/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_FPGA_FPGA_IR_HPP_
#define FALCATA_SRC_FPGA_FPGA_IR_HPP_

#include <cstdint>
#include <string>
#include <vector>

#include "fpga_export.hpp"

namespace Falcata {

class GBDT;

namespace FpgaExport {

// Exact IEEE-754 float32 threshold conversion matching Falcata's FlatForestF32 & CUDA float predictor:
// Largest float32 <= t, with -0.0f normalized to +0.0f.
float FloatThresholdBelow(double t);

// Order-preserving bijection from IEEE-754 float32 bits (for non-NaN) to uint32_t:
// flip sign bit for non-negatives, invert all bits for negatives.
inline uint32_t FloatBitsToOrderKey(uint32_t u) {
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

uint32_t FloatToBits(float f);
float BitsToFloat(uint32_t u);

inline bool IsFloatBitsNaN(uint32_t u) {
  return ((u & 0x7F800000u) == 0x7F800000u) && ((u & 0x007FFFFFu) != 0u);
}

// Minimum 2's complement signed bit width (>= 2) holding every value in [lo, hi].
int SignedBitsNeeded(int64_t lo, int64_t hi);

// Minimum unsigned bit width (>= 1) holding values in [0, max_val].
int UnsignedBitsNeeded(uint64_t max_val);

enum class DecisionOverride : uint8_t {
  kNanRight = 0,          // NaN -> right (0), no zero override
  kNanLeft = 1,           // NaN -> left  (1), no zero override
  kNanRightZeroRight = 2,  // NaN -> right, |x|<=kZeroThreshold -> right
  kNanLeftZeroLeft = 3,   // NaN -> left,  |x|<=kZeroThreshold -> left
};

struct NumericComparatorIR {
  int id = 0;
  int feature = 0;
  float threshold_f32 = 0.0f;
  uint32_t threshold_bits = 0;
  uint32_t order_key = 0;
  int bin_threshold = 0;  // used in binned mode: bin <= bin_threshold
  bool zero_le_threshold = false;
  int fanout = 0;
};

struct CategoricalTableIR {
  int id = 0;
  int feature = 0;
  std::vector<uint32_t> words;  // trimmed trailing zeros
  int max_bit = -1;             // highest set bit index (-1 if empty)
  int fanout = 0;
};

struct DecisionWireIR {
  int id = 0;
  bool is_categorical = false;
  int source_id = 0;  // index into numeric_comparators or cat_tables
  int feature = 0;
  DecisionOverride override_mode = DecisionOverride::kNanRight;
  int fanout = 0;
};

struct PathTermIR {
  int decision_id = 0;
  bool go_left = true;
};

struct TreeIR {
  int tree_index = 0;
  int class_id = 0;
  int num_leaves = 1;
  int depth = 0;
  int output_width = 2;  // exact signed width of this tree's fixed-point leaf outputs
  int64_t min_q = 0;
  int64_t max_q = 0;
  int leaf_addr_base = 0;  // base address in reload="leaves" mode
  std::vector<double> leaf_values_scaled;
  std::vector<int64_t> leaf_values_q;
  std::vector<std::vector<PathTermIR>> leaf_paths;  // size == num_leaves
};

struct FeatureMetaIR {
  int feature_id = 0;
  std::string name;
  bool used_numeric = false;
  bool used_categorical = false;
  bool needs_zero_detect = false;
  int max_cat_id = -1;
  int cat_id_bits = 1;
  std::vector<float> bin_edges;  // sorted distinct numeric thresholds (float32)
};

struct AdderNodeIR {
  int level = 0;       // 0-based adder level
  int index = 0;       // index within level
  int in_a = -1;       // index in previous level (or tree index at level 0)
  int in_b = -1;       // -1 if pass-through register (odd tail)
  int width_a = 2;
  int width_b = 2;
  int out_width = 2;
  int64_t min_val = 0;
  int64_t max_val = 0;
  bool is_registered = true;
};

struct ClassAdderTreeIR {
  int class_id = 0;
  std::vector<int> tree_indices;
  std::vector<std::vector<AdderNodeIR>> levels;
  int num_adders = 0;
  int num_reg_stages = 0;
  int out_width = 2;
  int64_t min_sum = 0;
  int64_t max_sum = 0;
};

struct FpgaModelIR {
  FpgaExportOptions opts;
  int num_features = 0;
  int num_used_features = 0;
  int num_classes = 1;
  int num_trees = 0;
  int num_trees_per_class = 0;
  int resolved_start_iteration = 0;
  int resolved_num_iteration = 0;
  int tree_begin = 0;
  bool can_bin_features = true;
  int num_internal_nodes = 0;
  int num_numeric_nodes = 0;
  int num_categorical_nodes = 0;
  int num_leaves = 0;
  int max_tree_depth = 0;
  int max_leaves_per_tree = 1;
  int dbg_leaf_bits = 1;
  bool average_output = false;
  int average_divisor = 1;
  std::string objective_name;

  int input_width = 32;  // 32 for float32, 8 for binned
  int frac_bits = 16;
  int score_width = 32;
  int leaf_reg_width = 16;
  int cfg_addr_bits = 1;
  int adder_tree_depth = 0;     // number of adder levels
  int adder_reg_stages = 0;     // number of registered stages in adder tree
  int pipeline_depth = 3;       // 3 + adder_reg_stages
  double theoretical_error_bound = 0.0;
  double exact_max_error_bound = 0.0;

  std::vector<FeatureMetaIR> features;
  std::vector<NumericComparatorIR> numeric_comparators;
  std::vector<CategoricalTableIR> cat_tables;
  std::vector<DecisionWireIR> decisions;
  std::vector<TreeIR> trees;
  std::vector<ClassAdderTreeIR> adder_trees;
};

struct TestVector {
  std::vector<uint32_t> raw_inputs;  // length num_features (IEEE-754 bits in float32 mode, bin/cat in binned mode)
  std::vector<float> float_inputs;   // length num_features (for GBDT predictor cross-check)
  std::vector<int64_t> expected_fixed;  // length num_classes
  std::vector<int> expected_leaves;     // length num_trees
};

/*! \brief Extract and validate IR from a trained GBDT/RF model. */
FpgaModelIR ExtractFpgaModelIR(const GBDT& gbdt, const FpgaExportOptions& opts);

/*! \brief Bin one float32 feature value into an 8-bit unsigned bin index matching IR. */
uint8_t BinFeatureValue(const FeatureMetaIR& fmeta, float x);

/*! \brief Evaluate the IR bit-exactly in fixed-point integer arithmetic. */
void EvalIRFixed(const FpgaModelIR& ir,
                 const uint32_t* raw_inputs,
                 int64_t* out_fixed,
                 int* out_leaves);

/*!
 * \brief Generate exhaustive edge-case + calibration + synthetic test vectors,
 *        evaluate them via EvalIRFixed, and cross-check every tree's leaf index
 *        and score bound against GBDT.
 */
std::vector<TestVector> GenerateAndVerifyTestVectors(const GBDT& gbdt,
                                                     const FpgaModelIR& ir,
                                                     const float* calib_data,
                                                     int32_t calib_nrow,
                                                     int32_t calib_ncol);

}  // namespace FpgaExport
}  // namespace Falcata

#endif  // FALCATA_SRC_FPGA_FPGA_IR_HPP_
