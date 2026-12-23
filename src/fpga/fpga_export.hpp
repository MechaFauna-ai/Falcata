/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_FPGA_FPGA_EXPORT_HPP_
#define FALCATA_SRC_FPGA_FPGA_EXPORT_HPP_

#include <cstdint>
#include <string>
#include <vector>

namespace Falcata {

class GBDT;

namespace FpgaExport {

struct FpgaExportOptions {
  std::string target = "generic";      // "generic", "gw2ar-18", "xc7a100t", "xc7a200t", "xcu55c", "cyclone10", etc.
  double clock_ns = 4.0;               // target clock period in nanoseconds (default 250 MHz)
  std::string input = "float32";       // "float32" or "binned"
  int frac_bits = -1;                  // -1 = "auto" (chosen from tolerance), otherwise explicit [1..48]
  double tolerance = 1e-6;             // target max error bound when frac_bits == -1
  std::string reload = "none";         // "none" | "leaves" ("processor" refused in v1)
  bool share_comparators = true;       // true = shared comparator bank, false = per-node comparators (ablation)
  int start_iteration = 0;             // starting boosting iteration
  int num_iteration = -1;              // <= 0 means all remaining iterations
  int adder_levels_per_stage = 1;      // adder tree levels per pipeline register stage (>= 1)
  bool emit_axi_stream = false;        // emit optional AXI4-Stream wrapper rtl/falcata_model_axis.v
  bool emit_argmax = false;            // emit optional argmax output for multiclass
  int max_calib_rows = 256;            // max calibration rows included in test vectors
  int num_synthetic_rows = 256;        // synthetic rows generated for test vectors
  uint64_t seed = 42;                  // deterministic RNG seed for synthetic test vectors
  bool write_test_vectors = true;      // emit tb/ vectors and expected outputs
};

struct FpgaExportReport {
  int num_features = 0;
  int num_used_features = 0;
  int num_trees = 0;
  int num_classes = 1;
  int num_trees_per_class = 0;
  int start_iteration = 0;
  int num_iteration = 0;
  int num_internal_nodes = 0;
  int num_numeric_nodes = 0;
  int num_categorical_nodes = 0;
  int num_leaves = 0;
  int max_tree_depth = 0;
  int max_leaves_per_tree = 0;
  int num_distinct_comparators = 0;    // distinct numeric comparators emitted
  int num_distinct_cat_tables = 0;     // distinct categorical bitset lookups emitted
  int num_decision_wires = 0;          // registered decision bits feeding stage 3
  double sharing_ratio = 1.0;          // num_numeric_nodes / max(1, num_distinct_comparators)
  int num_adders = 0;
  int adder_tree_depth = 0;
  int pipeline_depth = 0;              // total cycles from in_valid to out_valid
  double clock_ns = 4.0;
  double estimated_latency_ns = 0.0;
  int input_width = 32;
  int frac_bits = 0;
  int score_width = 0;
  int leaf_reg_width = 0;              // used in reload="leaves" mode
  double theoretical_error_bound = 0.0;
  double exact_max_error_bound = 0.0;
  bool average_output = false;
  int average_divisor = 1;
  std::string input_mode;
  std::string reload_mode;
  std::string target;
  bool share_comparators = true;
  int num_test_vectors = 0;
  // Pre-synthesis resource footprint estimates (LUT6-equivalent and FF count).
  int64_t est_lut6 = 0;
  int64_t est_lut4 = 0;
  int64_t est_ff = 0;
  int64_t est_bram = 0;
  int64_t est_dsp = 0;
  double export_time_ms = 0.0;
  std::string report_json;
};

/*!
 * \brief Parse JSON options string into FpgaExportOptions.
 *        Empty or null string leaves all defaults intact.
 */
FpgaExportOptions ParseFpgaExportOptions(const char* options_json);

/*!
 * \brief Export a trained GBDT/RF model to synthesisable Verilog-2001, a bit-exact
 *        C++ reference header, testbench + edge-case vectors, and synthesis scripts.
 *
 * \param gbdt Trained model
 * \param opts Export configuration
 * \param out_dir Output directory (created if needed)
 * \param calib_data Optional row-major float32 calibration matrix (calib_nrow * calib_ncol)
 * \param calib_nrow Number of calibration rows (0 if none)
 * \param calib_ncol Number of columns in calib_data
 * \param out_report Optional output report struct
 */
void ExportBoosterToFpga(const GBDT& gbdt,
                         const FpgaExportOptions& opts,
                         const std::string& out_dir,
                         const float* calib_data,
                         int32_t calib_nrow,
                         int32_t calib_ncol,
                         FpgaExportReport* out_report);

}  // namespace FpgaExport
}  // namespace Falcata

#endif  // FALCATA_SRC_FPGA_FPGA_EXPORT_HPP_
