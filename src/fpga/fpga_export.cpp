/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "fpga_export.hpp"
#include "fpga_ir.hpp"

#include <Falcata/utils/json11.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <iomanip>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Falcata {
namespace FpgaExport {

namespace {

namespace fs = std::filesystem;

struct ManifestCollector {
  fs::path root;
  std::vector<std::string> files;
};

thread_local ManifestCollector* g_active_manifest = nullptr;

struct ManifestScope {
  ManifestCollector* prev;
  explicit ManifestScope(ManifestCollector* cur) : prev(g_active_manifest) {
    g_active_manifest = cur;
  }
  ~ManifestScope() { g_active_manifest = prev; }
};

std::ostringstream MakeClassicStream() {
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  return oss;
}

bool IsSafeRelativeManifestEntry(const std::string& entry) {
  if (entry.empty() || entry[0] == '/' || entry[0] == '\\') {
    return false;
  }
  if (entry.find('\\') != std::string::npos || entry.find(':') != std::string::npos) {
    return false;
  }
  const fs::path p(entry);
  if (!p.is_relative()) {
    return false;
  }
  for (const auto& part : p) {
    if (part == ".." || part == "." || part.empty()) {
      return false;
    }
  }
  return true;
}

void RejectSymlink(const fs::path& path) {
  std::error_code ec;
  const fs::file_status st = fs::symlink_status(path, ec);
  if (!ec && fs::is_symlink(st)) {
    Log::Fatal("FPGA export: refusing to traverse or overwrite symlink '%s'", path.string().c_str());
  }
}

void WriteTextFile(const fs::path& path, const std::string& content) {
  RejectSymlink(path);
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) {
    Log::Fatal("FPGA export: failed to open '%s' for writing", path.string().c_str());
  }
  if (!content.empty()) {
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
  }
  ofs.flush();
  ofs.close();
  if (!ofs) {
    Log::Fatal("FPGA export: failed writing '%s'", path.string().c_str());
  }
  if (g_active_manifest != nullptr) {
    const fs::path rel = path.lexically_relative(g_active_manifest->root);
    const std::string rel_s = rel.generic_string();
    if (IsSafeRelativeManifestEntry(rel_s)) {
      g_active_manifest->files.push_back(rel_s);
    }
  }
}

std::string HexU32(uint32_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%08x", v);
  return std::string(buf);
}

std::string HexU8(uint8_t v) {
  char buf[8];
  std::snprintf(buf, sizeof(buf), "%02x", static_cast<unsigned>(v));
  return std::string(buf);
}

std::string FormatTreeId(int idx) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%04d", idx);
  return std::string(buf);
}

std::vector<std::string> ExplicitRtlFiles(const FpgaModelIR& ir, const std::string& prefix) {
  std::vector<std::string> files;
  files.reserve(static_cast<size_t>(ir.num_trees) + 3);
  files.push_back(prefix + "comparators.v");
  for (const auto& t : ir.trees) {
    files.push_back(prefix + "tree_" + FormatTreeId(t.tree_index) + ".v");
  }
  files.push_back(prefix + "adder_tree.v");
  files.push_back(prefix + "falcata_model.v");
  return files;
}

// Format a signed integer q as an exact Verilog-2001 2's complement literal: "<width>'sh<hex>".
std::string VerilogSignedLit(int width, int64_t q) {
  const uint64_t mask = (width >= 64) ? ~uint64_t{0} : ((uint64_t{1} << width) - 1u);
  const uint64_t u = static_cast<uint64_t>(q) & mask;
  const int hex_digits = (width + 3) / 4;
  std::ostringstream oss;
  oss << width << "'sh" << std::hex << std::setw(hex_digits) << std::setfill('0') << u;
  return oss.str();
}

// Format a bitset of `num_bits` from `words` as Verilog hex "<num_bits>'h<hex>".
std::string VerilogBitsetLit(int num_bits, const std::vector<uint32_t>& words) {
  const int hex_digits = (num_bits + 3) / 4;
  std::string hex(static_cast<size_t>(hex_digits), '0');
  static const char kHex[] = "0123456789abcdef";
  for (int nib = 0; nib < hex_digits; ++nib) {
    uint32_t val = 0;
    for (int b = 0; b < 4; ++b) {
      const int bit = nib * 4 + b;
      if (bit < num_bits) {
        const size_t wi = static_cast<size_t>(bit >> 5);
        const uint32_t bi = static_cast<uint32_t>(bit & 31);
        if (wi < words.size() && ((words[wi] >> bi) & 1u) != 0u) {
          val |= (1u << b);
        }
      }
    }
    hex[static_cast<size_t>(hex_digits - 1 - nib)] = kHex[val];
  }
  return std::to_string(num_bits) + "'h" + hex;
}

// Sign-extend Verilog expression `expr` from `from_w` bits to `to_w` bits without zero replication.
std::string EmitSignExtend(const std::string& expr, int from_w, int to_w) {
  CHECK_GE(from_w, 1);
  CHECK_LE(from_w, to_w);
  if (from_w == to_w) {
    return expr;
  }
  const int diff = to_w - from_w;
  if (diff == 1) {
    return "{" + expr + "[" + std::to_string(from_w - 1) + "], " + expr + "}";
  }
  return "{{" + std::to_string(diff) + "{" + expr + "[" + std::to_string(from_w - 1) + "]}}, " + expr + "}";
}

// Estimate pre-synthesis LUT6, LUT4, FF, BRAM, and DSP footprint.
void ComputeResourceEstimates(const FpgaModelIR& ir, FpgaExportReport* rep) {
  const bool binned = (ir.opts.input == "binned");
  const bool reload_leaves = (ir.opts.reload == "leaves");

  // Stage 1: input registers for used features.
  int64_t ff_s1 = static_cast<int64_t>(ir.num_used_features) * ir.input_width + 1;

  // Stage 2: comparators + float-to-order/NaN/zero + categorical decoders + decision FFs.
  int64_t lut6_s2 = 0;
  int64_t bram_s2 = 0;
  for (const auto& fm : ir.features) {
    if (fm.used_numeric && !binned) {
      lut6_s2 += 12;  // 32-bit sign-fixup + NaN detector
      if (fm.needs_zero_detect) {
        lut6_s2 += 6;
      }
    }
    if (fm.used_categorical && !binned) {
      lut6_s2 += 28;  // float32 -> integer category decoder
    }
  }
  // Constant comparators: ~6 LUT6 for 32-bit constant compare, ~2 LUT6 for 8-bit compare.
  lut6_s2 += static_cast<int64_t>(ir.numeric_comparators.size()) * (binned ? 2 : 6);
  for (const auto& ct : ir.cat_tables) {
    const int k = ct.max_bit + 1;
    if (k <= 64) {
      lut6_s2 += std::max(1, (k + 31) / 32) * 2;
    } else if (k <= 256) {
      lut6_s2 += (k + 31) / 32 * 2;
    } else {
      bram_s2 += 1;
      lut6_s2 += 4;
    }
  }
  int64_t ff_s2 = static_cast<int64_t>(ir.decisions.size()) + 1;

  // Stage 3: leaf select path-AND + constant OR-sum (or leaf registers + mux in reload="leaves").
  int64_t lut6_s3 = 0;
  int64_t ff_s3 = 1;
  for (const auto& t : ir.trees) {
    ff_s3 += t.output_width;
    if (t.num_leaves <= 1) {
      if (reload_leaves) {
        ff_s3 += ir.leaf_reg_width;
      }
      continue;
    }
    // Path-AND LUTs: shared prefix cones reduce ~2*(L-1) 2-input ANDs -> ~0.6 * L LUT6.
    int64_t path_luts = static_cast<int64_t>(std::ceil(t.num_leaves * 0.75));
    // Leaf output OR-sum: each output bit ORs ~L/2 indicators -> ~ceil(L/10) LUT6 per bit.
    int64_t out_luts = 0;
    if (reload_leaves) {
      ff_s3 += static_cast<int64_t>(t.num_leaves) * ir.leaf_reg_width;
      out_luts = static_cast<int64_t>(t.num_leaves) * ir.leaf_reg_width / 2;
    } else {
      out_luts = static_cast<int64_t>(t.output_width) * std::max<int64_t>(1, (t.num_leaves + 7) / 8);
    }
    lut6_s3 += path_luts + out_luts;
  }

  // Stage 4: balanced adder tree.
  int64_t lut6_s4 = 0;
  int64_t ff_s4 = ir.adder_reg_stages;
  for (const auto& at : ir.adder_trees) {
    for (const auto& lvl : at.levels) {
      for (const auto& n : lvl) {
        if (n.in_b >= 0) {
          lut6_s4 += n.out_width;  // 1 LUT6/CARRY per adder bit
        }
        if (n.is_registered) {
          ff_s4 += n.out_width;
        }
      }
    }
  }

  rep->est_lut6 = lut6_s2 + lut6_s3 + lut6_s4;
  rep->est_lut4 = static_cast<int64_t>(std::ceil(static_cast<double>(rep->est_lut6) * 1.55));
  rep->est_ff = ff_s1 + ff_s2 + ff_s3 + ff_s4;
  rep->est_bram = bram_s2;
  rep->est_dsp = 0;
}

// Emit rtl/comparators.v (Stage 1 input reg + Stage 2 shared comparator & cat bank).
void EmitComparatorsVerilog(const FpgaModelIR& ir, const fs::path& rtl_dir) {
  const bool binned = (ir.opts.input == "binned");
  const int F = ir.num_features;
  const int W = ir.input_width;
  const int D = static_cast<int>(ir.decisions.size());

  std::ostringstream os;
  os << "// Generated by Falcata FPGA exporter — do not edit by hand.\n"
     << "// Stage 1: Input register | Stage 2: Shared comparator & categorical bank\n"
     << "`timescale 1ns/1ps\n\n"
     << "module falcata_comparators #(\n"
     << "  parameter F = " << F << ",\n"
     << "  parameter W = " << W << "\n"
     << ") (\n"
     << "  input  wire           clk,\n"
     << "  input  wire           rst,\n"
     << "  input  wire           in_valid,\n"
     << "  input  wire [F*W-1:0] features,\n"
     << "  output reg            s2_valid";
  if (D > 0) {
    os << ",\n  output reg  [" << (D - 1) << ":0] dec_out";
  }
  os << "\n);\n\n";

  // Stage 1: register in_valid and used feature slices.
  os << "  // --- Stage 1: Input register ---\n"
     << "  reg s1_valid;\n";
  for (const auto& fm : ir.features) {
    if (fm.used_numeric || fm.used_categorical) {
      os << "  reg [" << (W - 1) << ":0] s1_f" << fm.feature_id << ";\n";
    }
  }
  os << "\n  always @(posedge clk) begin\n"
     << "    if (rst) begin\n"
     << "      s1_valid <= 1'b0;\n"
     << "    end else begin\n"
     << "      s1_valid <= in_valid;\n"
     << "    end\n";
  for (const auto& fm : ir.features) {
    if (fm.used_numeric || fm.used_categorical) {
      const int hi = (fm.feature_id + 1) * W - 1;
      const int lo = fm.feature_id * W;
      os << "    s1_f" << fm.feature_id << " <= features[" << hi << ":" << lo << "];\n";
    }
  }
  os << "  end\n\n";

  // Stage 2: combinational decoders & comparators.
  os << "  // --- Stage 2: Feature pre-conditioning, comparators, and categorical tables ---\n";
  for (const auto& fm : ir.features) {
    const int f = fm.feature_id;
    if (fm.used_numeric) {
      if (binned) {
        os << "  wire nan_f" << f << " = (s1_f" << f << " == 8'hff);\n";
        if (fm.needs_zero_detect) {
          os << "  wire zero_f" << f << " = (s1_f" << f << " == 8'hfe);\n";
        }
      } else {
        os << "  wire [31:0] ord_f" << f << " = s1_f" << f << "[31] ? ~s1_f" << f
           << " : {1'b1, s1_f" << f << "[30:0]};\n";
        os << "  wire nan_f" << f << " = (s1_f" << f << "[30:23] == 8'hff) && (|s1_f" << f << "[22:0]);\n";
        if (fm.needs_zero_detect) {
          os << "  wire zero_f" << f << " = (s1_f" << f << "[30:0] <= 31'h0554ad2e);\n";
        }
      }
    }
    if (fm.used_categorical) {
      if (binned) {
        os << "  wire cat_valid_f" << f << " = (s1_f" << f << " != 8'hff);\n";
        os << "  wire [7:0] cat_id_f" << f << " = s1_f" << f << ";\n";
      } else {
        const int B = fm.cat_id_bits;
        const int max_exp = 127 + B;
        os << "  wire [7:0] exp_f" << f << " = s1_f" << f << "[30:23];\n";
        os << "  wire [7:0] exp_off_f" << f << " = exp_f" << f << " - 8'd127;\n";
        os << "  wire [4:0] sh_f" << f << " = 5'd23 - exp_off_f" << f << "[4:0];\n";
        os << "  wire [23:0] shifted_f" << f << " = {1'b1, s1_f" << f << "[22:0]} >> sh_f" << f << ";\n";
        os << "  wire cat_valid_f" << f << " = (exp_f" << f << " < 8'd127) ? 1'b1 : (s1_f" << f
           << "[31] ? 1'b0 : (exp_f" << f << " < 8'd" << max_exp << "));\n";
        os << "  wire [" << (B - 1) << ":0] cat_id_f" << f << " = (exp_f" << f << " < 8'd127) ? "
           << B << "'d0 : shifted_f" << f << "[" << (B - 1) << ":0];\n";
      }
    }
  }
  os << "\n";

  // Numeric comparators.
  for (const auto& nc : ir.numeric_comparators) {
    const auto& fm = ir.features[static_cast<size_t>(nc.feature)];
    if (binned) {
      if (fm.needs_zero_detect) {
        os << "  wire cmp_" << nc.id << " = zero_f" << nc.feature << " ? 1'b"
           << (nc.zero_le_threshold ? "1" : "0") << " : (s1_f" << nc.feature
           << " <= 8'd" << nc.bin_threshold << ");\n";
      } else {
        os << "  wire cmp_" << nc.id << " = (s1_f" << nc.feature << " <= 8'd"
           << nc.bin_threshold << ");\n";
      }
    } else {
      os << "  wire cmp_" << nc.id << " = (ord_f" << nc.feature << " <= 32'h"
         << HexU32(nc.order_key) << ");\n";
    }
  }
  os << "\n";

  // Categorical bitset tables.
  for (const auto& ct : ir.cat_tables) {
    const auto& fm = ir.features[static_cast<size_t>(ct.feature)];
    const int id_bits = binned ? 8 : fm.cat_id_bits;
    if (ct.max_bit < 0) {
      os << "  wire cat_hit_" << ct.id << " = 1'b0;\n";
    } else if (ct.max_bit < 256) {
      const int K = ct.max_bit + 1;
      os << "  localparam [" << (K - 1) << ":0] CAT_MASK_" << ct.id << " = "
         << VerilogBitsetLit(K, ct.words) << ";\n";
      os << "  wire cat_hit_" << ct.id << " = cat_valid_f" << ct.feature
         << " && (cat_id_f" << ct.feature << " <= " << id_bits << "'d" << ct.max_bit
         << ") && CAT_MASK_" << ct.id << "[cat_id_f" << ct.feature << "];\n";
    } else {
      os << "  reg cat_hit_" << ct.id << ";\n"
         << "  always @(*) begin\n"
         << "    cat_hit_" << ct.id << " = 1'b0;\n"
         << "    if (cat_valid_f" << ct.feature << ") begin\n"
         << "      case (cat_id_f" << ct.feature << ")\n";
      for (int bit = 0; bit <= ct.max_bit; ++bit) {
        const size_t wi = static_cast<size_t>(bit >> 5);
        const uint32_t bi = static_cast<uint32_t>(bit & 31);
        if (wi < ct.words.size() && ((ct.words[wi] >> bi) & 1u) != 0u) {
          os << "        " << id_bits << "'d" << bit << ": cat_hit_" << ct.id << " = 1'b1;\n";
        }
      }
      os << "        default: cat_hit_" << ct.id << " = 1'b0;\n"
         << "      endcase\n"
         << "    end\n"
         << "  end\n";
    }
  }
  os << "\n";

  // Decision wires registered at end of Stage 2.
  os << "  always @(posedge clk) begin\n"
     << "    if (rst) begin\n"
     << "      s2_valid <= 1'b0;\n"
     << "    end else begin\n"
     << "      s2_valid <= s1_valid;\n"
     << "    end\n";
  for (const auto& dw : ir.decisions) {
    os << "    dec_out[" << dw.id << "] <= ";
    if (dw.is_categorical) {
      os << "cat_hit_" << dw.source_id << ";\n";
    } else {
      const int f = dw.feature;
      const int cid = dw.source_id;
      switch (dw.override_mode) {
        case DecisionOverride::kNanRight:
          os << "(~nan_f" << f << ") & cmp_" << cid << ";\n";
          break;
        case DecisionOverride::kNanLeft:
          os << "nan_f" << f << " | cmp_" << cid << ";\n";
          break;
        case DecisionOverride::kNanRightZeroRight:
          os << "(~nan_f" << f << ") & (~zero_f" << f << ") & cmp_" << cid << ";\n";
          break;
        case DecisionOverride::kNanLeftZeroLeft:
          os << "nan_f" << f << " | zero_f" << f << " | cmp_" << cid << ";\n";
          break;
      }
    }
  }
  os << "  end\n\n"
     << "endmodule\n";

  WriteTextFile(rtl_dir / "comparators.v", os.str());
}

// Per-tree local decision index mapping for clean, compact port lists.
struct TreeDecisionBinding {
  std::vector<int> global_dec_ids;  // local_idx -> global decision_id
};

// Emit rtl/tree_XXXX.v for every tree and return each tree's decision bindings.
std::vector<TreeDecisionBinding> EmitTreesVerilog(const FpgaModelIR& ir, const fs::path& rtl_dir) {
  const bool reload_leaves = (ir.opts.reload == "leaves");
  std::vector<TreeDecisionBinding> bindings(ir.trees.size());

  for (size_t ti = 0; ti < ir.trees.size(); ++ti) {
    const auto& t = ir.trees[ti];
    auto& bind = bindings[ti];
    std::unordered_map<int, int> global_to_local;
    for (const auto& path : t.leaf_paths) {
      for (const auto& term : path) {
        if (global_to_local.find(term.decision_id) == global_to_local.end()) {
          const int local_id = static_cast<int>(bind.global_dec_ids.size());
          global_to_local.emplace(term.decision_id, local_id);
          bind.global_dec_ids.push_back(term.decision_id);
        }
      }
    }

    const int M = static_cast<int>(bind.global_dec_ids.size());
    const int W = t.output_width;
    const std::string tid = FormatTreeId(t.tree_index);

    std::ostringstream os;
    os << "// Generated by Falcata FPGA exporter — Tree " << t.tree_index
       << " (class " << t.class_id << ", leaves=" << t.num_leaves
       << ", depth=" << t.depth << ", width=" << W << ")\n"
       << "`timescale 1ns/1ps\n\n"
       << "module falcata_tree_" << tid << " (\n"
       << "  input  wire clk,\n";
    if (reload_leaves) {
      os << "  input  wire rst,\n";
    }
    if (M > 0) {
      os << "  input  wire [" << (M - 1) << ":0] dec_in,\n";
    }
    if (reload_leaves) {
      os << "  input  wire cfg_we,\n"
         << "  input  wire [" << (ir.cfg_addr_bits - 1) << ":0] cfg_addr,\n"
         << "  input  wire signed [" << (ir.leaf_reg_width - 1) << ":0] cfg_wdata,\n";
    }
    os << "`ifdef FALCATA_SIM_DEBUG\n"
       << "  output reg  [" << (ir.dbg_leaf_bits - 1) << ":0] dbg_leaf_idx,\n"
       << "`endif\n"
       << "  output reg  signed [" << (W - 1) << ":0] tree_val\n"
       << ");\n\n";

    if (t.num_leaves == 1) {
      if (reload_leaves) {
        os << "  reg signed [" << (W - 1) << ":0] leaf_reg_0;\n"
           << "  initial leaf_reg_0 = " << VerilogSignedLit(W, t.leaf_values_q[0]) << ";\n"
           << "  always @(posedge clk) begin\n"
           << "    if (!rst && cfg_we && (cfg_addr == " << ir.cfg_addr_bits << "'d" << t.leaf_addr_base << ")) begin\n"
           << "      leaf_reg_0 <= cfg_wdata;\n"
           << "    end\n"
           << "    tree_val <= leaf_reg_0;\n"
           << "`ifdef FALCATA_SIM_DEBUG\n"
           << "    dbg_leaf_idx <= " << ir.dbg_leaf_bits << "'d0;\n"
           << "`endif\n"
           << "  end\n";
      } else {
        os << "  always @(posedge clk) begin\n"
           << "    tree_val <= " << VerilogSignedLit(W, t.leaf_values_q[0]) << ";\n"
           << "`ifdef FALCATA_SIM_DEBUG\n"
           << "    dbg_leaf_idx <= " << ir.dbg_leaf_bits << "'d0;\n"
           << "`endif\n"
           << "  end\n";
      }
      os << "\nendmodule\n";
      WriteTextFile(rtl_dir / ("tree_" + tid + ".v"), os.str());
      continue;
    }

    // One-hot leaf path indicators (AND of comparator bits or their complements).
    os << "  // One-hot leaf indicators\n";
    for (int l = 0; l < t.num_leaves; ++l) {
      os << "  wire leaf_hit_" << l << " = ";
      const auto& path = t.leaf_paths[static_cast<size_t>(l)];
      if (path.empty()) {
        os << "1'b1;\n";
      } else {
        for (size_t k = 0; k < path.size(); ++k) {
          if (k > 0) os << " & ";
          const int local_id = global_to_local.at(path[k].decision_id);
          os << (path[k].go_left ? "dec_in[" : "(~dec_in[") << local_id
             << (path[k].go_left ? "]" : "])");
        }
        os << ";\n";
      }
    }
    os << "\n";

    if (reload_leaves) {
      // Writable leaf registers initialized to exported leaf constants.
      for (int l = 0; l < t.num_leaves; ++l) {
        os << "  reg signed [" << (W - 1) << ":0] leaf_reg_" << l << ";\n";
      }
      os << "  initial begin\n";
      for (int l = 0; l < t.num_leaves; ++l) {
        os << "    leaf_reg_" << l << " = " << VerilogSignedLit(W, t.leaf_values_q[static_cast<size_t>(l)]) << ";\n";
      }
      os << "  end\n\n";

      // One-hot masked OR selection over leaf registers.
      os << "  wire [" << (W - 1) << ":0] comb_val =\n";
      for (int l = 0; l < t.num_leaves; ++l) {
        os << "    ({" << W << "{leaf_hit_" << l << "}} & leaf_reg_" << l << ")"
           << (l + 1 < t.num_leaves ? " |\n" : ";\n");
      }
      os << "\n";
    } else {
      // Constant leaf values: each output bit is a pure OR over leaves having that bit set.
      os << "  wire [" << (W - 1) << ":0] comb_val;\n";
      for (int b = 0; b < W; ++b) {
        std::vector<int> set_leaves;
        for (int l = 0; l < t.num_leaves; ++l) {
          const uint64_t u = static_cast<uint64_t>(t.leaf_values_q[static_cast<size_t>(l)]);
          if (((u >> b) & 1u) != 0u) {
            set_leaves.push_back(l);
          }
        }
        os << "  assign comb_val[" << b << "] = ";
        if (set_leaves.empty()) {
          os << "1'b0;\n";
        } else if (static_cast<int>(set_leaves.size()) == t.num_leaves) {
          os << "1'b1;\n";
        } else {
          for (size_t k = 0; k < set_leaves.size(); ++k) {
            if (k > 0) os << " | ";
            os << "leaf_hit_" << set_leaves[k];
          }
          os << ";\n";
        }
      }
      os << "\n";
    }

    // Simulation-only debug leaf index.
    os << "`ifdef FALCATA_SIM_DEBUG\n"
       << "  wire [" << (ir.dbg_leaf_bits - 1) << ":0] dbg_leaf_comb;\n";
    for (int b = 0; b < ir.dbg_leaf_bits; ++b) {
      std::vector<int> set_leaves;
      for (int l = 0; l < t.num_leaves; ++l) {
        if (((l >> b) & 1) != 0) {
          set_leaves.push_back(l);
        }
      }
      os << "  assign dbg_leaf_comb[" << b << "] = ";
      if (set_leaves.empty()) {
        os << "1'b0;\n";
      } else if (static_cast<int>(set_leaves.size()) == t.num_leaves) {
        os << "1'b1;\n";
      } else {
        for (size_t k = 0; k < set_leaves.size(); ++k) {
          if (k > 0) os << " | ";
          os << "leaf_hit_" << set_leaves[k];
        }
        os << ";\n";
      }
    }
    os << "`endif\n\n";

    os << "  always @(posedge clk) begin\n";
    if (reload_leaves) {
      os << "    if (!rst && cfg_we) begin\n"
         << "      case (cfg_addr)\n";
      for (int l = 0; l < t.num_leaves; ++l) {
        os << "        " << ir.cfg_addr_bits << "'d" << (t.leaf_addr_base + l)
           << ": leaf_reg_" << l << " <= cfg_wdata;\n";
      }
      os << "        default: ;\n"
         << "      endcase\n"
         << "    end\n";
    }
    os << "    tree_val <= $signed(comb_val);\n"
       << "`ifdef FALCATA_SIM_DEBUG\n"
       << "    dbg_leaf_idx <= dbg_leaf_comb;\n"
       << "`endif\n"
       << "  end\n\n"
       << "endmodule\n";

    WriteTextFile(rtl_dir / ("tree_" + tid + ".v"), os.str());
  }

  return bindings;
}

// Emit rtl/adder_tree.v (Stage 4: balanced binary adder tree per class).
void EmitAdderTreeVerilog(const FpgaModelIR& ir, const fs::path& rtl_dir) {
  const int C = ir.num_classes;
  const int S = ir.score_width;

  std::ostringstream os;
  os << "// Generated by Falcata FPGA exporter — Stage 4: Balanced pipelined adder tree\n"
     << "`timescale 1ns/1ps\n\n"
     << "module falcata_adder_tree #(\n"
     << "  parameter S = " << S << "\n"
     << ") (\n"
     << "  input  wire clk,\n"
     << "  input  wire rst,\n"
     << "  input  wire in_valid,\n";
  for (int t = 0; t < ir.num_trees; ++t) {
    const int tw = ir.trees[static_cast<size_t>(t)].output_width;
    os << "  input  wire signed [" << (tw - 1) << ":0] tree_val_" << FormatTreeId(t) << ",\n";
  }
  os << "  output wire out_valid,\n";
  if (C == 1) {
    os << "  output wire signed [S-1:0] score\n";
  } else {
    os << "  output wire [" << C << "*S-1:0] score\n";
  }
  os << ");\n\n";

  // Valid pipeline across adder register stages.
  const int stages = ir.adder_reg_stages;
  if (stages == 0) {
    os << "  assign out_valid = in_valid;\n\n";
  } else {
    for (int s = 0; s < stages; ++s) {
      os << "  reg v_st_" << s << ";\n";
    }
    os << "  always @(posedge clk) begin\n"
       << "    if (rst) begin\n";
    for (int s = 0; s < stages; ++s) {
      os << "      v_st_" << s << " <= 1'b0;\n";
    }
    os << "    end else begin\n"
       << "      v_st_0 <= in_valid;\n";
    for (int s = 1; s < stages; ++s) {
      os << "      v_st_" << s << " <= v_st_" << (s - 1) << ";\n";
    }
    os << "    end\n"
       << "  end\n"
       << "  assign out_valid = v_st_" << (stages - 1) << ";\n\n";
  }

  // Per-class balanced binary reduction trees.
  for (int c = 0; c < C; ++c) {
    const auto& at = ir.adder_trees[static_cast<size_t>(c)];
    os << "  // --- Class " << c << " (" << at.tree_indices.size() << " trees, "
       << at.levels.size() << " levels, " << at.num_adders << " adders) ---\n";

    if (at.levels.empty()) {
      // Single tree per class -> direct sign-extended assignment.
      const int tidx = at.tree_indices[0];
      const int tw = ir.trees[static_cast<size_t>(tidx)].output_width;
      const std::string expr = EmitSignExtend("tree_val_" + FormatTreeId(tidx), tw, S);
      if (C == 1) {
        os << "  assign score = $signed(" << expr << ");\n\n";
      } else {
        os << "  assign score[" << ((c + 1) * S - 1) << ":" << (c * S) << "] = " << expr << ";\n\n";
      }
      continue;
    }

    auto prev_name = [&](int lvl, int idx) -> std::string {
      if (lvl == 0) {
        return "tree_val_" + FormatTreeId(at.tree_indices[static_cast<size_t>(idx)]);
      }
      return "c" + std::to_string(c) + "_l" + std::to_string(lvl - 1) + "_" + std::to_string(idx);
    };

    for (size_t lvl = 0; lvl < at.levels.size(); ++lvl) {
      const auto& nodes = at.levels[lvl];
      const bool is_reg = nodes[0].is_registered;
      for (const auto& n : nodes) {
        const std::string nm = "c" + std::to_string(c) + "_l" + std::to_string(lvl) + "_" + std::to_string(n.index);
        if (is_reg) {
          os << "  reg signed [" << (n.out_width - 1) << ":0] " << nm << ";\n";
        } else {
          os << "  wire signed [" << (n.out_width - 1) << ":0] " << nm << " = ";
          const std::string ea = EmitSignExtend(prev_name(static_cast<int>(lvl), n.in_a), n.width_a, n.out_width);
          if (n.in_b >= 0) {
            const std::string eb = EmitSignExtend(prev_name(static_cast<int>(lvl), n.in_b), n.width_b, n.out_width);
            os << "$signed(" << ea << ") + $signed(" << eb << ");\n";
          } else {
            os << ea << ";\n";
          }
        }
      }
      if (is_reg) {
        os << "  always @(posedge clk) begin\n";
        for (const auto& n : nodes) {
          const std::string nm = "c" + std::to_string(c) + "_l" + std::to_string(lvl) + "_" + std::to_string(n.index);
          const std::string ea = EmitSignExtend(prev_name(static_cast<int>(lvl), n.in_a), n.width_a, n.out_width);
          if (n.in_b >= 0) {
            const std::string eb = EmitSignExtend(prev_name(static_cast<int>(lvl), n.in_b), n.width_b, n.out_width);
            os << "    " << nm << " <= $signed(" << ea << ") + $signed(" << eb << ");\n";
          } else {
            os << "    " << nm << " <= " << ea << ";\n";
          }
        }
        os << "  end\n";
      }
    }

    const int last_lvl = static_cast<int>(at.levels.size()) - 1;
    const std::string root_nm = "c" + std::to_string(c) + "_l" + std::to_string(last_lvl) + "_0";
    const int root_w = at.levels.back()[0].out_width;
    const std::string root_ext = EmitSignExtend(root_nm, root_w, S);
    if (C == 1) {
      os << "  assign score = $signed(" << root_ext << ");\n\n";
    } else {
      os << "  assign score[" << ((c + 1) * S - 1) << ":" << (c * S) << "] = " << root_ext << ";\n\n";
    }
  }

  os << "endmodule\n";
  WriteTextFile(rtl_dir / "adder_tree.v", os.str());
}

// Emit rtl/falcata_model.v (top-level module) and optional AXI4-Stream wrapper.
void EmitTopVerilog(const FpgaModelIR& ir,
                    const std::vector<TreeDecisionBinding>& bindings,
                    const fs::path& rtl_dir) {
  const int F = ir.num_features;
  const int W = ir.input_width;
  const int S = ir.score_width;
  const int C = ir.num_classes;
  const int D = static_cast<int>(ir.decisions.size());
  const bool reload_leaves = (ir.opts.reload == "leaves");
  const bool emit_argmax = (ir.opts.emit_argmax && C > 1);
  const int argmax_bits = UnsignedBitsNeeded(static_cast<uint64_t>(std::max(1, C - 1)));
  const int dbg_total_bits = ir.num_trees * ir.dbg_leaf_bits;

  std::ostringstream os;
  os << "// Generated by Falcata FPGA exporter\n"
     << "// Pipeline latency: " << ir.pipeline_depth << " clock cycles (II = 1)\n"
     << "// Input mode: " << ir.opts.input << " | Reload mode: " << ir.opts.reload
     << " | Fixed-point frac_bits: " << ir.frac_bits << "\n"
     << "`timescale 1ns/1ps\n\n"
     << "module falcata_model #(\n"
     << "  parameter F = " << F << ",\n"
     << "  parameter W = " << W << ",\n"
     << "  parameter S = " << S << "\n"
     << ") (\n"
     << "  input  wire                clk,\n"
     << "  input  wire                rst,\n"
     << "  input  wire                in_valid,\n"
     << "  input  wire [F*W-1:0]      features,\n";
  if (reload_leaves) {
    os << "  input  wire                cfg_we,\n"
       << "  input  wire [" << (ir.cfg_addr_bits - 1) << ":0] cfg_addr,\n"
       << "  input  wire signed [" << (ir.leaf_reg_width - 1) << ":0] cfg_wdata,\n";
  }
  os << "  output wire                out_valid,\n";
  if (emit_argmax) {
    os << "  output wire [" << (argmax_bits - 1) << ":0] argmax,\n";
  }
  os << "`ifdef FALCATA_SIM_DEBUG\n"
     << "  output wire [" << (dbg_total_bits - 1) << ":0] dbg_leaf_indices,\n"
     << "`endif\n";
  if (C == 1) {
    os << "  output wire signed [S-1:0] score\n";
  } else {
    os << "  output wire [" << C << "*S-1:0] score\n";
  }
  os << ");\n\n";

  // Stage 1 + 2: Comparator bank.
  os << "  wire s2_valid;\n";
  if (D > 0) {
    os << "  wire [" << (D - 1) << ":0] s2_dec;\n";
  }
  os << "  falcata_comparators #(.F(F), .W(W)) u_comparators (\n"
     << "    .clk      (clk),\n"
     << "    .rst      (rst),\n"
     << "    .in_valid (in_valid),\n"
     << "    .features (features),\n"
     << "    .s2_valid (s2_valid)";
  if (D > 0) {
    os << ",\n    .dec_out  (s2_dec)";
  }
  os << "\n  );\n\n";

  // Stage 3: Valid register + per-tree leaf select modules.
  os << "  reg s3_valid;\n"
     << "  always @(posedge clk) begin\n"
     << "    if (rst) s3_valid <= 1'b0;\n"
     << "    else     s3_valid <= s2_valid;\n"
     << "  end\n\n";

  for (int t = 0; t < ir.num_trees; ++t) {
    const auto& tir = ir.trees[static_cast<size_t>(t)];
    const std::string tid = FormatTreeId(t);
    const auto& bind = bindings[static_cast<size_t>(t)];
    os << "  wire signed [" << (tir.output_width - 1) << ":0] s3_tree_" << tid << ";\n";
    os << "`ifdef FALCATA_SIM_DEBUG\n"
       << "  wire [" << (ir.dbg_leaf_bits - 1) << ":0] s3_dbg_leaf_" << tid << ";\n"
       << "`endif\n";
    if (!bind.global_dec_ids.empty()) {
      const int M = static_cast<int>(bind.global_dec_ids.size());
      os << "  wire [" << (M - 1) << ":0] dec_t" << tid << " = {";
      for (int k = M - 1; k >= 0; --k) {
        if (k < M - 1) os << ", ";
        os << "s2_dec[" << bind.global_dec_ids[static_cast<size_t>(k)] << "]";
      }
      os << "};\n";
    }
    os << "  falcata_tree_" << tid << " u_tree_" << tid << " (\n"
       << "    .clk (clk),\n";
    if (reload_leaves) {
      os << "    .rst (rst),\n";
    }
    if (!bind.global_dec_ids.empty()) {
      os << "    .dec_in (dec_t" << tid << "),\n";
    }
    if (reload_leaves) {
      os << "    .cfg_we    (cfg_we),\n"
         << "    .cfg_addr  (cfg_addr),\n"
         << "    .cfg_wdata (cfg_wdata),\n";
    }
    os << "`ifdef FALCATA_SIM_DEBUG\n"
       << "    .dbg_leaf_idx (s3_dbg_leaf_" << tid << "),\n"
       << "`endif\n"
       << "    .tree_val (s3_tree_" << tid << ")\n"
       << "  );\n";
  }
  os << "\n";

  // Simulation-only debug leaf delay line aligned with Stage 4 output.
  os << "`ifdef FALCATA_SIM_DEBUG\n"
     << "  wire [" << (dbg_total_bits - 1) << ":0] s3_dbg_packed = {";
  for (int t = ir.num_trees - 1; t >= 0; --t) {
    if (t < ir.num_trees - 1) os << ", ";
    os << "s3_dbg_leaf_" << FormatTreeId(t);
  }
  os << "};\n";
  if (ir.adder_reg_stages == 0) {
    os << "  assign dbg_leaf_indices = s3_dbg_packed;\n";
  } else {
    for (int s = 0; s < ir.adder_reg_stages; ++s) {
      os << "  reg [" << (dbg_total_bits - 1) << ":0] dbg_pipe_" << s << ";\n";
    }
    os << "  always @(posedge clk) begin\n"
       << "    dbg_pipe_0 <= s3_dbg_packed;\n";
    for (int s = 1; s < ir.adder_reg_stages; ++s) {
      os << "    dbg_pipe_" << s << " <= dbg_pipe_" << (s - 1) << ";\n";
    }
    os << "  end\n"
       << "  assign dbg_leaf_indices = dbg_pipe_" << (ir.adder_reg_stages - 1) << ";\n";
  }
  os << "`endif\n\n";

  // Stage 4: Adder tree.
  os << "  falcata_adder_tree #(.S(S)) u_adder_tree (\n"
     << "    .clk       (clk),\n"
     << "    .rst       (rst),\n"
     << "    .in_valid  (s3_valid),\n";
  for (int t = 0; t < ir.num_trees; ++t) {
    const std::string tid = FormatTreeId(t);
    os << "    .tree_val_" << tid << " (s3_tree_" << tid << "),\n";
  }
  os << "    .out_valid (out_valid),\n"
     << "    .score     (score)\n"
     << "  );\n";

  // Optional combinational argmax for multiclass.
  if (emit_argmax) {
    os << "\n  reg [" << (argmax_bits - 1) << ":0] argmax_comb;\n"
       << "  reg signed [S-1:0] max_score_comb;\n"
       << "  always @(*) begin\n"
       << "    argmax_comb = " << argmax_bits << "'d0;\n"
       << "    max_score_comb = $signed(score[S-1:0]);\n";
    for (int c = 1; c < C; ++c) {
      os << "    if ($signed(score[" << ((c + 1) * S - 1) << ":" << (c * S)
         << "]) > max_score_comb) begin\n"
         << "      max_score_comb = $signed(score[" << ((c + 1) * S - 1) << ":" << (c * S) << "]);\n"
         << "      argmax_comb = " << argmax_bits << "'d" << c << ";\n"
         << "    end\n";
    }
    os << "  end\n"
       << "  assign argmax = argmax_comb;\n";
  }

  os << "\nendmodule\n";
  WriteTextFile(rtl_dir / "falcata_model.v", os.str());

  // Optional AXI4-Stream wrapper (fully AXI4-Stream compliant via credit-controlled output FIFO).
  if (ir.opts.emit_axi_stream) {
    const int in_bytes = (F * W + 7) / 8;
    const int out_bytes = (C * S + 7) / 8;
    int fifo_depth = 4;
    int addr_w = 2;
    while (fifo_depth < ir.pipeline_depth + 2) {
      fifo_depth <<= 1;
      ++addr_w;
    }
    const int payload_w = emit_argmax ? (C * S + argmax_bits) : (C * S);
    std::ostringstream ax;
    ax << "// Generated by Falcata FPGA exporter — AXI4-Stream wrapper with credit-controlled output FIFO\n"
       << "// Guarantees zero dropped predictions and stable TVALID/TDATA under arbitrary m_axis_tready stalls.\n"
       << "`timescale 1ns/1ps\n\n"
       << "module falcata_model_axis #(\n"
       << "  parameter F = " << F << ",\n"
       << "  parameter W = " << W << ",\n"
       << "  parameter S = " << S << "\n"
       << ") (\n"
       << "  input  wire                    aclk,\n"
       << "  input  wire                    aresetn,\n"
       << "  input  wire                    s_axis_tvalid,\n"
       << "  output wire                    s_axis_tready,\n"
       << "  input  wire [" << (in_bytes * 8 - 1) << ":0] s_axis_tdata,\n";
    if (reload_leaves) {
      ax << "  input  wire                    cfg_we,\n"
         << "  input  wire [" << (ir.cfg_addr_bits - 1) << ":0] cfg_addr,\n"
         << "  input  wire signed [" << (ir.leaf_reg_width - 1) << ":0] cfg_wdata,\n";
    }
    ax << "  output wire                    m_axis_tvalid,\n"
       << "  input  wire                    m_axis_tready,\n";
    if (emit_argmax) {
      ax << "  output wire [" << (argmax_bits - 1) << ":0] m_axis_tuser,\n";
    }
    ax << "  output wire [" << (out_bytes * 8 - 1) << ":0] m_axis_tdata\n"
       << ");\n\n"
       << "  localparam FIFO_DEPTH = " << fifo_depth << ";\n"
       << "  localparam ADDR_W = " << addr_w << ";\n\n"
       << "  wire rst = ~aresetn;\n"
       << "  reg  [ADDR_W:0] credits_used;\n"
       << "  assign s_axis_tready = (~rst) && (credits_used < FIFO_DEPTH);\n"
       << "  wire in_fire = s_axis_tvalid && s_axis_tready;\n\n"
       << "  wire core_out_valid;\n"
       << "  wire [" << (C * S - 1) << ":0] core_score;\n";
    if (emit_argmax) {
      ax << "  wire [" << (argmax_bits - 1) << ":0] core_argmax;\n";
    }
    ax << "  falcata_model #(.F(F), .W(W), .S(S)) u_core (\n"
       << "    .clk       (aclk),\n"
       << "    .rst       (rst),\n"
       << "    .in_valid  (in_fire),\n"
       << "    .features  (s_axis_tdata[F*W-1:0]),\n";
    if (reload_leaves) {
      ax << "    .cfg_we    (cfg_we),\n"
         << "    .cfg_addr  (cfg_addr),\n"
         << "    .cfg_wdata (cfg_wdata),\n";
    }
    ax << "    .out_valid (core_out_valid),\n";
    if (emit_argmax) {
      ax << "    .argmax    (core_argmax),\n";
    }
    ax << "    .score     (core_score)\n"
       << "  );\n\n"
       << "  // Output FIFO holds core results while m_axis_tready is low.\n"
       << "  reg [" << (payload_w - 1) << ":0] fifo_mem [0:FIFO_DEPTH-1];\n"
       << "  reg [ADDR_W-1:0] wr_ptr;\n"
       << "  reg [ADDR_W-1:0] rd_ptr;\n"
       << "  reg [ADDR_W:0]   fifo_cnt;\n"
       << "  wire out_fire = m_axis_tvalid && m_axis_tready;\n"
       << "  wire [" << (payload_w - 1) << ":0] fifo_din = "
       << (emit_argmax ? "{core_argmax, core_score}" : "core_score") << ";\n\n"
       << "  always @(posedge aclk) begin\n"
       << "    if (rst) begin\n"
       << "      wr_ptr       <= {ADDR_W{1'b0}};\n"
       << "      rd_ptr       <= {ADDR_W{1'b0}};\n"
       << "      fifo_cnt     <= {(ADDR_W+1){1'b0}};\n"
       << "      credits_used <= {(ADDR_W+1){1'b0}};\n"
       << "    end else begin\n"
       << "      if (core_out_valid) begin\n"
       << "        fifo_mem[wr_ptr] <= fifo_din;\n"
       << "        wr_ptr <= wr_ptr + {{(ADDR_W-1){1'b0}}, 1'b1};\n"
       << "      end\n"
       << "      if (out_fire) begin\n"
       << "        rd_ptr <= rd_ptr + {{(ADDR_W-1){1'b0}}, 1'b1};\n"
       << "      end\n"
       << "      fifo_cnt <= fifo_cnt + (core_out_valid ? {{ADDR_W{1'b0}}, 1'b1} : {(ADDR_W+1){1'b0}})"
       << " - (out_fire ? {{ADDR_W{1'b0}}, 1'b1} : {(ADDR_W+1){1'b0}});\n"
       << "      credits_used <= credits_used + (in_fire ? {{ADDR_W{1'b0}}, 1'b1} : {(ADDR_W+1){1'b0}})"
       << " - (out_fire ? {{ADDR_W{1'b0}}, 1'b1} : {(ADDR_W+1){1'b0}});\n"
       << "    end\n"
       << "  end\n\n"
       << "  wire [" << (payload_w - 1) << ":0] fifo_data_out = fifo_mem[rd_ptr];\n"
       << "  assign m_axis_tvalid = (fifo_cnt != {(ADDR_W+1){1'b0}});\n";
    if (emit_argmax) {
      ax << "  assign m_axis_tuser = fifo_data_out[" << (payload_w - 1) << ":" << (C * S) << "];\n";
    }
    if (out_bytes * 8 == C * S) {
      ax << "  assign m_axis_tdata = fifo_data_out[" << (C * S - 1) << ":0];\n";
    } else {
      ax << "  assign m_axis_tdata = {" << (out_bytes * 8 - C * S) << "'d0, fifo_data_out[" << (C * S - 1) << ":0]};\n";
    }
    ax << "\nendmodule\n";
    WriteTextFile(rtl_dir / "falcata_model_axis.v", ax.str());
  }
}

// Emit ref/falcata_model_ref.h (standalone, zero-dependency, bit-exact C++17 reference header).
void EmitCppReferenceHeader(const FpgaModelIR& ir, const fs::path& ref_dir) {
  const bool binned = (ir.opts.input == "binned");
  std::ostringstream os = MakeClassicStream();
  os << "// Generated by Falcata FPGA exporter — Bit-exact C++17 hardware reference.\n"
     << "// Matches the generated Verilog bit-for-bit on every input.\n"
     << "#ifndef FALCATA_MODEL_REF_H_\n"
     << "#define FALCATA_MODEL_REF_H_\n\n"
     << "#include <algorithm>\n"
     << "#include <cmath>\n"
     << "#include <cstdint>\n"
     << "#include <cstring>\n\n"
     << "namespace falcata_fpga_ref {\n\n"
     << "static constexpr int kNumFeatures = " << ir.num_features << ";\n"
     << "static constexpr int kNumTrees = " << ir.num_trees << ";\n"
     << "static constexpr int kNumClasses = " << ir.num_classes << ";\n"
     << "static constexpr int kInputWidth = " << ir.input_width << ";\n"
     << "static constexpr bool kBinnedInput = " << (binned ? "true" : "false") << ";\n"
     << "static constexpr int kFracBits = " << ir.frac_bits << ";\n"
     << "static constexpr int kScoreWidth = " << ir.score_width << ";\n"
     << "static constexpr int kPipelineLatency = " << ir.pipeline_depth << ";\n"
     << "static constexpr double kTheoreticalErrorBound = "
     << std::setprecision(17) << ir.theoretical_error_bound << ";\n"
     << "static constexpr double kExactMaxErrorBound = "
     << std::setprecision(17) << ir.exact_max_error_bound << ";\n\n"
     << "inline uint32_t float_to_bits(float x) {\n"
     << "  uint32_t u = 0;\n"
     << "  std::memcpy(&u, &x, sizeof(u));\n"
     << "  return u;\n"
     << "}\n\n"
     << "inline uint32_t float_bits_to_order_key(uint32_t u) {\n"
     << "  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);\n"
     << "}\n\n"
     << "inline bool is_nan_bits(uint32_t u) {\n"
     << "  return ((u & 0x7F800000u) == 0x7F800000u) && ((u & 0x007FFFFFu) != 0u);\n"
     << "}\n\n"
     << "inline bool decode_float_to_cat(uint32_t u, int cat_bits, uint32_t* out_id) {\n"
     << "  const uint32_t sign = (u >> 31) & 1u;\n"
     << "  const uint32_t exp = (u >> 23) & 0xFFu;\n"
     << "  const uint32_t mant = u & 0x007FFFFFu;\n"
     << "  if (exp < 127u) { *out_id = 0u; return true; }\n"
     << "  if (sign != 0u) { *out_id = 0u; return false; }\n"
     << "  if (exp >= static_cast<uint32_t>(127 + cat_bits) || exp == 255u) { *out_id = 0u; return false; }\n"
     << "  *out_id = (0x00800000u | mant) >> (23u - (exp - 127u));\n"
     << "  return true;\n"
     << "}\n\n";

  // Emit bin_feature helper only when every feature fits 8-bit pre-binned capacity.
  if (ir.can_bin_features) {
    os << "inline uint8_t bin_feature(int feat, float x) {\n"
       << "  const uint32_t u = float_to_bits(x);\n"
       << "  switch (feat) {\n";
    for (const auto& fm : ir.features) {
      if (!fm.used_numeric && !fm.used_categorical) continue;
      os << "    case " << fm.feature_id << ": {\n";
      if (fm.used_categorical && !fm.used_numeric) {
        os << "      uint32_t cid = 0;\n"
           << "      if (!decode_float_to_cat(u, " << std::min(fm.cat_id_bits, 8)
           << ", &cid) || cid >= 255u) return 255u;\n"
           << "      return static_cast<uint8_t>(cid);\n";
      } else {
        os << "      if (is_nan_bits(u)) return 255u;\n";
        if (fm.needs_zero_detect) {
          os << "      if ((u & 0x7FFFFFFFu) <= 0x0554ad2eu) return 254u;\n";
        }
        if (!fm.bin_edges.empty()) {
          os << "      static constexpr uint32_t kEdgeKeys[" << fm.bin_edges.size() << "] = {";
          for (size_t i = 0; i < fm.bin_edges.size(); ++i) {
            if (i > 0) os << ", ";
            os << "0x" << HexU32(FloatBitsToOrderKey(FloatToBits(fm.bin_edges[i]))) << "u";
          }
          os << "};\n"
             << "      const uint32_t key = float_bits_to_order_key(u);\n"
             << "      return static_cast<uint8_t>(std::lower_bound(kEdgeKeys, kEdgeKeys + "
             << fm.bin_edges.size() << ", key) - kEdgeKeys);\n";
        } else {
          os << "      return 0u;\n";
        }
      }
      os << "    }\n";
    }
    os << "    default: return 0u;\n"
       << "  }\n"
       << "}\n\n";
  }

  // Bit-exact raw-input predictor matching hardware Stage 2 -> 3 -> 4.
  os << "inline void predict_raw_bits(const uint32_t* raw_in, int64_t* out_fixed, int* out_leaves = nullptr) {\n";
  for (const auto& fm : ir.features) {
    const int f = fm.feature_id;
    if (fm.used_numeric) {
      if (binned) {
        os << "  const uint32_t b_" << f << " = raw_in[" << f << "] & 0xFFu;\n"
           << "  const bool nan_" << f << " = (b_" << f << " == 255u);\n";
        if (fm.needs_zero_detect) {
          os << "  const bool zero_" << f << " = (b_" << f << " == 254u);\n";
        }
      } else {
        os << "  const uint32_t u_" << f << " = raw_in[" << f << "];\n"
           << "  const uint32_t ord_" << f << " = float_bits_to_order_key(u_" << f << ");\n"
           << "  const bool nan_" << f << " = is_nan_bits(u_" << f << ");\n";
        if (fm.needs_zero_detect) {
          os << "  const bool zero_" << f << " = ((u_" << f << " & 0x7FFFFFFFu) <= 0x0554ad2eu);\n";
        }
      }
    }
    if (fm.used_categorical) {
      if (binned) {
        os << "  const uint32_t cid_" << f << " = raw_in[" << f << "] & 0xFFu;\n"
           << "  const bool cv_" << f << " = (cid_" << f << " < 255u);\n";
      } else {
        os << "  uint32_t cid_" << f << " = 0u;\n"
           << "  const bool cv_" << f << " = decode_float_to_cat(raw_in[" << f << "], "
           << fm.cat_id_bits << ", &cid_" << f << ");\n";
      }
    }
  }

  for (const auto& nc : ir.numeric_comparators) {
    const auto& fm = ir.features[static_cast<size_t>(nc.feature)];
    if (binned) {
      if (fm.needs_zero_detect) {
        os << "  const bool cmp_" << nc.id << " = zero_" << nc.feature << " ? "
           << (nc.zero_le_threshold ? "true" : "false") << " : (b_" << nc.feature
           << " <= " << nc.bin_threshold << "u);\n";
      } else {
        os << "  const bool cmp_" << nc.id << " = (b_" << nc.feature
           << " <= " << nc.bin_threshold << "u);\n";
      }
    } else {
      os << "  const bool cmp_" << nc.id << " = (ord_" << nc.feature
         << " <= 0x" << HexU32(nc.order_key) << "u);\n";
    }
  }

  for (const auto& ct : ir.cat_tables) {
    if (ct.max_bit < 0) {
      os << "  const bool cat_" << ct.id << " = false;\n";
    } else {
      os << "  static constexpr uint32_t kCatWords_" << ct.id << "[" << ct.words.size() << "] = {";
      for (size_t i = 0; i < ct.words.size(); ++i) {
        if (i > 0) os << ", ";
        os << "0x" << HexU32(ct.words[i]) << "u";
      }
      os << "};\n"
         << "  const bool cat_" << ct.id << " = cv_" << ct.feature
         << " && (cid_" << ct.feature << " <= " << ct.max_bit
         << "u) && (((kCatWords_" << ct.id << "[cid_" << ct.feature
         << " >> 5] >> (cid_" << ct.feature << " & 31u)) & 1u) != 0u);\n";
    }
  }

  for (const auto& dw : ir.decisions) {
    os << "  const bool d_" << dw.id << " = ";
    if (dw.is_categorical) {
      os << "cat_" << dw.source_id << ";\n";
    } else {
      switch (dw.override_mode) {
        case DecisionOverride::kNanRight:
          os << "(!nan_" << dw.feature << ") && cmp_" << dw.source_id << ";\n";
          break;
        case DecisionOverride::kNanLeft:
          os << "nan_" << dw.feature << " || cmp_" << dw.source_id << ";\n";
          break;
        case DecisionOverride::kNanRightZeroRight:
          os << "(!nan_" << dw.feature << ") && (!zero_" << dw.feature << ") && cmp_" << dw.source_id << ";\n";
          break;
        case DecisionOverride::kNanLeftZeroLeft:
          os << "nan_" << dw.feature << " || zero_" << dw.feature << " || cmp_" << dw.source_id << ";\n";
          break;
      }
    }
  }

  for (int c = 0; c < ir.num_classes; ++c) {
    os << "  uint64_t acc_" << c << " = 0u;\n";
  }

  for (const auto& t : ir.trees) {
    if (t.num_leaves == 1) {
      os << "  acc_" << t.class_id << " += static_cast<uint64_t>(" << t.leaf_values_q[0] << "LL);\n"
         << "  if (out_leaves) out_leaves[" << t.tree_index << "] = 0;\n";
      continue;
    }
    os << "  {\n"
       << "    int leaf = 0; int64_t val = 0;\n";
    for (int l = 0; l < t.num_leaves; ++l) {
      os << "    " << (l == 0 ? "if (" : "else if (");
      const auto& path = t.leaf_paths[static_cast<size_t>(l)];
      for (size_t k = 0; k < path.size(); ++k) {
        if (k > 0) os << " && ";
        os << (path[k].go_left ? "d_" : "!d_") << path[k].decision_id;
      }
      os << ") { leaf = " << l << "; val = " << t.leaf_values_q[static_cast<size_t>(l)] << "LL; }\n";
    }
    os << "    acc_" << t.class_id << " += static_cast<uint64_t>(val);\n"
       << "    if (out_leaves) out_leaves[" << t.tree_index << "] = leaf;\n"
       << "  }\n";
  }

  for (int c = 0; c < ir.num_classes; ++c) {
    os << "  out_fixed[" << c << "] = static_cast<int64_t>(acc_" << c << ");\n";
  }
  os << "}\n\n";

  // Convenience float32 (and binned when exported in binned mode) wrappers.
  os << "inline void predict_fixed(const float* features, int64_t* out_fixed, int* out_leaves = nullptr) {\n"
     << "  uint32_t raw[kNumFeatures];\n"
     << "  for (int f = 0; f < kNumFeatures; ++f) {\n";
  if (binned) {
    os << "    raw[f] = static_cast<uint32_t>(bin_feature(f, features[f]));\n";
  } else {
    os << "    raw[f] = float_to_bits(features[f]);\n";
  }
  os << "  }\n"
     << "  predict_raw_bits(raw, out_fixed, out_leaves);\n"
     << "}\n\n";
  if (binned) {
    os << "inline void predict_binned(const uint8_t* bins, int64_t* out_fixed, int* out_leaves = nullptr) {\n"
       << "  uint32_t raw[kNumFeatures];\n"
       << "  for (int f = 0; f < kNumFeatures; ++f) raw[f] = static_cast<uint32_t>(bins[f]);\n"
       << "  predict_raw_bits(raw, out_fixed, out_leaves);\n"
       << "}\n\n";
  }
  os << "inline void predict_double(const float* features, double* out_score, int* out_leaves = nullptr) {\n"
     << "  int64_t fixed[kNumClasses];\n"
     << "  predict_fixed(features, fixed, out_leaves);\n"
     << "  const double inv = std::ldexp(1.0, -kFracBits);\n"
     << "  for (int c = 0; c < kNumClasses; ++c) out_score[c] = static_cast<double>(fixed[c]) * inv;\n"
     << "}\n\n"
     << "}  // namespace falcata_fpga_ref\n"
     << "#endif  // FALCATA_MODEL_REF_H_\n";

  WriteTextFile(ref_dir / "falcata_model_ref.h", os.str());
}

// Emit tb/vectors.hex, tb/expected.hex, tb/expected_leaves.hex, tb/tb_model.sv,
// tb/check_ref.cpp, and sim/Makefile.
void EmitTestbenchAndSim(const FpgaModelIR& ir,
                         const std::vector<TestVector>& vectors,
                         const fs::path& tb_dir,
                         const fs::path& sim_dir) {
  const int F = ir.num_features;
  const int W = ir.input_width;
  const int S = ir.score_width;
  const int C = ir.num_classes;
  const int T = ir.num_trees;
  const int N = static_cast<int>(vectors.size());
  const int dbg_bits = ir.dbg_leaf_bits;
  const int dbg_total_bits = T * dbg_bits;
  const bool reload_leaves = (ir.opts.reload == "leaves");
  const bool emit_argmax = (ir.opts.emit_argmax && C > 1);
  const int argmax_bits = UnsignedBitsNeeded(static_cast<uint64_t>(std::max(1, C - 1)));

  // 1. Write hex vector files (MSB-first per Verilog $readmemh).
  {
    std::ostringstream vf, ef, lf;
    for (const auto& tv : vectors) {
      for (int f = F - 1; f >= 0; --f) {
        if (W == 8) {
          vf << HexU8(static_cast<uint8_t>(tv.raw_inputs[static_cast<size_t>(f)] & 0xFFu));
        } else {
          vf << HexU32(tv.raw_inputs[static_cast<size_t>(f)]);
        }
      }
      vf << "\n";

      // Pack C classes of S bits into one C*S-bit hex line.
      // Build exact bit vector so non-multiple-of-4 S packs cleanly with zero gaps!
      const int score_total_bits = C * S;
      const int score_hex_digits = (score_total_bits + 3) / 4;
      std::string shex(static_cast<size_t>(score_hex_digits), '0');
      static const char kHex[] = "0123456789abcdef";
      for (int nib = 0; nib < score_hex_digits; ++nib) {
        uint32_t val = 0;
        for (int b = 0; b < 4; ++b) {
          const int gbit = nib * 4 + b;
          if (gbit < score_total_bits) {
            const int cls = gbit / S;
            const int cbit = gbit % S;
            const uint64_t u = static_cast<uint64_t>(tv.expected_fixed[static_cast<size_t>(cls)]);
            if (((u >> cbit) & 1u) != 0u) {
              val |= (1u << b);
            }
          }
        }
        shex[static_cast<size_t>(score_hex_digits - 1 - nib)] = kHex[val];
      }
      ef << shex << "\n";

      // Pack T leaf indices of dbg_bits each into one T*dbg_bits-bit hex line.
      const int leaf_hex_digits = (dbg_total_bits + 3) / 4;
      std::string lhex(static_cast<size_t>(leaf_hex_digits), '0');
      for (int nib = 0; nib < leaf_hex_digits; ++nib) {
        uint32_t val = 0;
        for (int b = 0; b < 4; ++b) {
          const int gbit = nib * 4 + b;
          if (gbit < dbg_total_bits) {
            const int ti = gbit / dbg_bits;
            const int tbit = gbit % dbg_bits;
            const uint32_t lv = static_cast<uint32_t>(tv.expected_leaves[static_cast<size_t>(ti)]);
            if (((lv >> tbit) & 1u) != 0u) {
              val |= (1u << b);
            }
          }
        }
        lhex[static_cast<size_t>(leaf_hex_digits - 1 - nib)] = kHex[val];
      }
      lf << lhex << "\n";
    }
    WriteTextFile(tb_dir / "vectors.hex", vf.str());
    WriteTextFile(tb_dir / "expected.hex", ef.str());
    WriteTextFile(tb_dir / "expected_leaves.hex", lf.str());
  }

  // 2. Write standalone C++ check_ref.cpp verifying ref/falcata_model_ref.h vs vectors.hex, expected.hex & expected_leaves.hex.
  {
    const int expected_vec_hex_len = F * (W / 4);
    const int expected_score_hex_len = (C * S + 3) / 4;
    const int expected_leaf_hex_len = (dbg_total_bits + 3) / 4;
    std::ostringstream cr;
    cr << "#include <cstdint>\n"
       << "#include <cstdio>\n"
       << "#include <cstdlib>\n"
       << "#include <fstream>\n"
       << "#include <string>\n"
       << "#include <vector>\n"
       << "#include \"../ref/falcata_model_ref.h\"\n\n"
       << "static constexpr int kExpectedNumVectors = " << N << ";\n"
       << "static constexpr int kDbgLeafBits = " << dbg_bits << ";\n\n"
       << "static uint32_t hex_nibble(char c) {\n"
       << "  if (c >= '0' && c <= '9') return static_cast<uint32_t>(c - '0');\n"
       << "  if (c >= 'a' && c <= 'f') return static_cast<uint32_t>(10 + c - 'a');\n"
       << "  if (c >= 'A' && c <= 'F') return static_cast<uint32_t>(10 + c - 'A');\n"
       << "  std::fprintf(stderr, \"FAIL: invalid hex char '%c'\\n\", c);\n"
       << "  std::exit(1);\n"
       << "}\n\n"
       << "static uint64_t extract_unsigned(const std::string& hex, int bit_lo, int width) {\n"
       << "  uint64_t u = 0;\n"
       << "  const int total_nib = static_cast<int>(hex.size());\n"
       << "  for (int b = 0; b < width; ++b) {\n"
       << "    const int gbit = bit_lo + b;\n"
       << "    const int nib = gbit / 4;\n"
       << "    const int nb = gbit % 4;\n"
       << "    if (nib < total_nib) {\n"
       << "      const uint32_t v = hex_nibble(hex[static_cast<size_t>(total_nib - 1 - nib)]);\n"
       << "      if ((v >> nb) & 1u) u |= (uint64_t{1} << b);\n"
       << "    }\n"
       << "  }\n"
       << "  return u;\n"
       << "}\n\n"
       << "static int64_t extract_signed(const std::string& hex, int bit_lo, int width) {\n"
       << "  uint64_t u = extract_unsigned(hex, bit_lo, width);\n"
       << "  if (width < 64 && ((u >> (width - 1)) & 1u)) {\n"
       << "    u |= (~uint64_t{0} << width);\n"
       << "  }\n"
       << "  return static_cast<int64_t>(u);\n"
       << "}\n\n"
       << "int main() {\n"
       << "  std::ifstream vf(\"../tb/vectors.hex\");\n"
       << "  std::ifstream ef(\"../tb/expected.hex\");\n"
       << "  std::ifstream lf(\"../tb/expected_leaves.hex\");\n"
       << "  if (!vf.is_open() || !ef.is_open() || !lf.is_open()) {\n"
       << "    std::fprintf(stderr, \"FAIL check_ref: could not open vector/expected hex files\\n\");\n"
       << "    return 1;\n"
       << "  }\n"
       << "  std::string vline, eline, lline;\n"
       << "  int idx = 0;\n"
       << "  std::vector<uint32_t> raw(falcata_fpga_ref::kNumFeatures, 0);\n"
       << "  std::vector<int64_t> got(falcata_fpga_ref::kNumClasses, 0);\n"
       << "  std::vector<int> leaves(falcata_fpga_ref::kNumTrees, 0);\n"
       << "  while (std::getline(vf, vline)) {\n"
       << "    if (!std::getline(ef, eline) || !std::getline(lf, lline)) {\n"
       << "      std::fprintf(stderr, \"FAIL check_ref: truncated expected file at vec %d\\n\", idx);\n"
       << "      return 1;\n"
       << "    }\n"
       << "    if (static_cast<int>(vline.size()) != " << expected_vec_hex_len
       << " || static_cast<int>(eline.size()) != " << expected_score_hex_len
       << " || static_cast<int>(lline.size()) != " << expected_leaf_hex_len << ") {\n"
       << "      std::fprintf(stderr, \"FAIL check_ref: unexpected hex line length at vec %d\\n\", idx);\n"
       << "      return 1;\n"
       << "    }\n"
       << "    const int nib_per_f = falcata_fpga_ref::kInputWidth / 4;\n"
       << "    for (int f = 0; f < falcata_fpga_ref::kNumFeatures; ++f) {\n"
       << "      uint32_t v = 0;\n"
       << "      const int start = (falcata_fpga_ref::kNumFeatures - 1 - f) * nib_per_f;\n"
       << "      for (int k = 0; k < nib_per_f; ++k) v = (v << 4) | hex_nibble(vline[static_cast<size_t>(start + k)]);\n"
       << "      raw[static_cast<size_t>(f)] = v;\n"
       << "    }\n"
       << "    falcata_fpga_ref::predict_raw_bits(raw.data(), got.data(), leaves.data());\n"
       << "    for (int c = 0; c < falcata_fpga_ref::kNumClasses; ++c) {\n"
       << "      const int64_t exp = extract_signed(eline, c * falcata_fpga_ref::kScoreWidth, falcata_fpga_ref::kScoreWidth);\n"
       << "      if (got[static_cast<size_t>(c)] != exp) {\n"
       << "        std::fprintf(stderr, \"FAIL ref mismatch at vec %d class %d: got=%lld exp=%lld\\n\",\n"
       << "                     idx, c, static_cast<long long>(got[static_cast<size_t>(c)]), static_cast<long long>(exp));\n"
       << "        return 1;\n"
       << "      }\n"
       << "    }\n"
       << "    for (int t = 0; t < falcata_fpga_ref::kNumTrees; ++t) {\n"
       << "      const int exp_leaf = static_cast<int>(extract_unsigned(lline, t * kDbgLeafBits, kDbgLeafBits));\n"
       << "      if (leaves[static_cast<size_t>(t)] != exp_leaf) {\n"
       << "        std::fprintf(stderr, \"FAIL ref leaf mismatch at vec %d tree %d: got=%d exp=%d\\n\",\n"
       << "                     idx, t, leaves[static_cast<size_t>(t)], exp_leaf);\n"
       << "        return 1;\n"
       << "      }\n"
       << "    }\n"
       << "    ++idx;\n"
       << "  }\n"
       << "  if (idx != kExpectedNumVectors || idx <= 0) {\n"
       << "    std::fprintf(stderr, \"FAIL check_ref: checked %d vectors, expected %d\\n\", idx, kExpectedNumVectors);\n"
       << "    return 1;\n"
       << "  }\n"
       << "  std::printf(\"PASS check_ref: %d vectors bit-exact (scores + leaves)\\n\", idx);\n"
       << "  return 0;\n"
       << "}\n";
    WriteTextFile(tb_dir / "check_ref.cpp", cr.str());
  }

  // 3. Write tb/tb_model.sv implementing all 5 verification checks (+ reload check if reload="leaves").
  {
    const int score_total_bits = C * S;
    std::ostringstream tb;
    tb << "// Generated by Falcata FPGA exporter — Self-checking testbench\n"
       << "// Verifies: (1) bit-exact score, (2) per-tree leaf match, (3) exact cycle latency,\n"
       << "//           (4) back-to-back & random-gap streaming, (5) mid-stream reset cleanliness.\n"
       << "`timescale 1ns/1ps\n\n"
       << "module tb_model;\n"
       << "  localparam int F = " << F << ";\n"
       << "  localparam int W = " << W << ";\n"
       << "  localparam int S = " << S << ";\n"
       << "  localparam int C = " << C << ";\n"
       << "  localparam int T = " << T << ";\n"
       << "  localparam int LATENCY = " << ir.pipeline_depth << ";\n"
       << "  localparam int N_VEC = " << N << ";\n"
       << "  localparam int DBG_W = " << dbg_total_bits << ";\n\n"
       << "  reg clk = 1'b0;\n"
       << "  always #2 clk = ~clk;\n\n"
       << "  reg rst = 1'b1;\n"
       << "  reg in_valid = 1'b0;\n"
       << "  reg [F*W-1:0] features = {(F*W){1'b0}};\n";
    if (reload_leaves) {
      tb << "  reg cfg_we = 1'b0;\n"
         << "  reg [" << (ir.cfg_addr_bits - 1) << ":0] cfg_addr = " << ir.cfg_addr_bits << "'d0;\n"
         << "  reg signed [" << (ir.leaf_reg_width - 1) << ":0] cfg_wdata = " << ir.leaf_reg_width << "'sd0;\n";
    }
    tb << "  wire out_valid;\n";
    if (emit_argmax) {
      tb << "  wire [" << (argmax_bits - 1) << ":0] argmax;\n";
    }
    tb << "  wire [" << (score_total_bits - 1) << ":0] score;\n"
       << "  wire [DBG_W-1:0] dbg_leaf_indices;\n\n"
       << "  falcata_model #(.F(F), .W(W), .S(S)) dut (\n"
       << "    .clk              (clk),\n"
       << "    .rst              (rst),\n"
       << "    .in_valid         (in_valid),\n"
       << "    .features         (features),\n";
    if (reload_leaves) {
      tb << "    .cfg_we           (cfg_we),\n"
         << "    .cfg_addr         (cfg_addr),\n"
         << "    .cfg_wdata        (cfg_wdata),\n";
    }
    tb << "    .out_valid        (out_valid),\n";
    if (emit_argmax) {
      tb << "    .argmax           (argmax),\n";
    }
    tb << "    .dbg_leaf_indices (dbg_leaf_indices),\n"
       << "    .score            (score)\n"
       << "  );\n\n"
       << "  reg [F*W-1:0] vec_mem [0:N_VEC-1];\n"
       << "  reg [" << (score_total_bits - 1) << ":0] exp_mem [0:N_VEC-1];\n"
       << "  reg [DBG_W-1:0] leaf_mem [0:N_VEC-1];\n\n"
       << "  integer cyc;\n"
       << "  integer i, j, rx_cnt, errors, sent;\n"
       << "  integer send_cyc [0:N_VEC-1];\n"
       << "  integer rx_idx;\n"
       << "  reg [31:0] lfsr;\n"
       << "  integer iso_n;\n\n"
       << "  task automatic step_clk;\n"
       << "    begin\n"
       << "      @(posedge clk);\n"
       << "      #1;\n"
       << "      cyc = cyc + 1;\n"
       << "    end\n"
       << "  endtask\n\n"
       << "  initial begin\n"
       << "    $readmemh(\"../tb/vectors.hex\", vec_mem);\n"
       << "    $readmemh(\"../tb/expected.hex\", exp_mem);\n"
       << "    $readmemh(\"../tb/expected_leaves.hex\", leaf_mem);\n"
       << "    errors = 0;\n"
       << "    cyc = 0;\n"
       << "    rst = 1'b1;\n"
       << "    in_valid = 1'b0;\n"
       << "    features = {(F*W){1'b0}};\n"
       << "    for (i = 0; i < 4; i = i + 1) step_clk;\n"
       << "    rst = 1'b0;\n"
       << "    step_clk;\n\n"
       << "    // === CHECK 1, 2, 3: Isolated vectors — exact latency, score, and leaf match ===\n"
       << "    iso_n = (N_VEC < 8) ? N_VEC : 8;\n"
       << "    for (i = 0; i < iso_n; i = i + 1) begin\n"
       << "      in_valid = 1'b1;\n"
       << "      features = vec_mem[i];\n"
       << "      step_clk;\n"
       << "      in_valid = 1'b0;\n"
       << "      for (j = 1; j <= LATENCY + 2; j = j + 1) begin\n"
       << "        if (j < LATENCY) begin\n"
       << "          if (out_valid !== 1'b0) begin\n"
       << "            $display(\"FAIL isolated[%0d]: premature out_valid at delta=%0d (expected %0d)\", i, j, LATENCY);\n"
       << "            errors = errors + 1;\n"
       << "          end\n"
       << "        end else if (j == LATENCY) begin\n"
       << "          if (out_valid !== 1'b1) begin\n"
       << "            $display(\"FAIL isolated[%0d]: missing out_valid at delta=%0d\", i, j);\n"
       << "            errors = errors + 1;\n"
       << "          end else begin\n"
       << "            if (score !== exp_mem[i]) begin\n"
       << "              $display(\"FAIL isolated[%0d]: score mismatch got=%h exp=%h\", i, score, exp_mem[i]);\n"
       << "              errors = errors + 1;\n"
       << "            end\n"
       << "            if (dbg_leaf_indices !== leaf_mem[i]) begin\n"
       << "              $display(\"FAIL isolated[%0d]: leaf mismatch got=%h exp=%h\", i, dbg_leaf_indices, leaf_mem[i]);\n"
       << "              errors = errors + 1;\n"
       << "            end\n"
       << "          end\n"
       << "        end else begin\n"
       << "          if (out_valid !== 1'b0) begin\n"
       << "            $display(\"FAIL isolated[%0d]: extra out_valid at delta=%0d\", i, j);\n"
       << "            errors = errors + 1;\n"
       << "          end\n"
       << "        end\n"
       << "        if (j < LATENCY + 2) step_clk;\n"
       << "      end\n"
       << "      step_clk;\n"
       << "    end\n\n"
       << "    // === CHECK 4a: Back-to-back streaming (II = 1) for ALL N_VEC vectors ===\n"
       << "    rx_cnt = 0;\n"
       << "    for (i = 0; i < N_VEC + LATENCY + 4; i = i + 1) begin\n"
       << "      if (i < N_VEC) begin\n"
       << "        in_valid = 1'b1;\n"
       << "        features = vec_mem[i];\n"
       << "        send_cyc[i] = cyc;\n"
       << "      end else begin\n"
       << "        in_valid = 1'b0;\n"
       << "        features = {(F*W){1'b0}};\n"
       << "      end\n"
       << "      step_clk;\n"
       << "      if (out_valid === 1'b1) begin\n"
       << "        if (rx_cnt >= N_VEC) begin\n"
       << "          $display(\"FAIL stream: unexpected extra output at cyc=%0d\", cyc);\n"
       << "          errors = errors + 1;\n"
       << "        end else begin\n"
       << "          if (cyc - send_cyc[rx_cnt] != LATENCY) begin\n"
       << "            $display(\"FAIL stream[%0d]: latency=%0d expected=%0d\", rx_cnt, cyc - send_cyc[rx_cnt], LATENCY);\n"
       << "            errors = errors + 1;\n"
       << "          end\n"
       << "          if (score !== exp_mem[rx_cnt]) begin\n"
       << "            $display(\"FAIL stream[%0d]: score got=%h exp=%h\", rx_cnt, score, exp_mem[rx_cnt]);\n"
       << "            errors = errors + 1;\n"
       << "          end\n"
       << "          if (dbg_leaf_indices !== leaf_mem[rx_cnt]) begin\n"
       << "            $display(\"FAIL stream[%0d]: leaf got=%h exp=%h\", rx_cnt, dbg_leaf_indices, leaf_mem[rx_cnt]);\n"
       << "            errors = errors + 1;\n"
       << "          end\n"
       << "        end\n"
       << "        rx_cnt = rx_cnt + 1;\n"
       << "      end\n"
       << "    end\n"
       << "    if (rx_cnt != N_VEC) begin\n"
       << "      $display(\"FAIL stream: received %0d outputs, expected %0d\", rx_cnt, N_VEC);\n"
       << "      errors = errors + 1;\n"
       << "    end\n\n"
       << "    // === CHECK 4b: Random-gap streaming (bounded by watchdog) ===\n"
       << "    lfsr = 32'hACE1_BEEF;\n"
       << "    sent = 0;\n"
       << "    rx_idx = 0;\n"
       << "    begin : gap_loop\n"
       << "      integer gap_target;\n"
       << "      integer watchdog;\n"
       << "      gap_target = (N_VEC < 64) ? N_VEC : 64;\n"
       << "      watchdog = 0;\n"
       << "      while (rx_idx < gap_target && watchdog < (gap_target + LATENCY + 16) * 8) begin\n"
       << "        watchdog = watchdog + 1;\n"
       << "        lfsr = {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};\n"
       << "        if (sent < gap_target && lfsr[0]) begin\n"
       << "          in_valid = 1'b1;\n"
       << "          features = vec_mem[sent];\n"
       << "          send_cyc[sent] = cyc;\n"
       << "          sent = sent + 1;\n"
       << "        end else begin\n"
       << "          in_valid = 1'b0;\n"
       << "        end\n"
       << "        step_clk;\n"
       << "        if (out_valid === 1'b1) begin\n"
       << "          if (cyc - send_cyc[rx_idx] != LATENCY) begin\n"
       << "            $display(\"FAIL gaps[%0d]: latency=%0d expected=%0d\", rx_idx, cyc - send_cyc[rx_idx], LATENCY);\n"
       << "            errors = errors + 1;\n"
       << "          end\n"
       << "          if (score !== exp_mem[rx_idx] || dbg_leaf_indices !== leaf_mem[rx_idx]) begin\n"
       << "            $display(\"FAIL gaps[%0d]: mismatch\", rx_idx);\n"
       << "            errors = errors + 1;\n"
       << "          end\n";
    if (emit_argmax) {
      tb << "          begin : argmax_chk\n"
         << "            integer best_c;\n"
         << "            reg signed [S-1:0] best_v;\n"
         << "            best_c = 0;\n"
         << "            best_v = $signed(exp_mem[rx_idx][S-1:0]);\n";
      for (int c = 1; c < C; ++c) {
        tb << "            if ($signed(exp_mem[rx_idx][" << ((c + 1) * S - 1) << ":" << (c * S)
           << "]) > best_v) begin\n"
           << "              best_v = $signed(exp_mem[rx_idx][" << ((c + 1) * S - 1) << ":" << (c * S) << "]);\n"
           << "              best_c = " << c << ";\n"
           << "            end\n";
      }
      tb << "            if (argmax !== best_c[" << (argmax_bits - 1) << ":0]) begin\n"
         << "              $display(\"FAIL gaps[%0d]: argmax got=%0d exp=%0d\", rx_idx, argmax, best_c);\n"
         << "              errors = errors + 1;\n"
         << "            end\n"
         << "          end\n";
    }
    tb << "          rx_idx = rx_idx + 1;\n"
       << "        end\n"
       << "      end\n"
       << "      if (rx_idx != gap_target) begin\n"
       << "        $display(\"FAIL gaps: watchdog expired (received %0d / %0d)\", rx_idx, gap_target);\n"
       << "        errors = errors + 1;\n"
       << "      end\n"
       << "    end\n"
       << "    in_valid = 1'b0;\n"
       << "    for (i = 0; i < LATENCY + 2; i = i + 1) step_clk;\n\n"
       << "    // === CHECK 5: Mid-stream reset leaves zero stale valid bits ===\n"
       << "    for (i = 0; i < ((LATENCY > 2) ? (LATENCY - 1) : 2); i = i + 1) begin\n"
       << "      in_valid = 1'b1;\n"
       << "      features = vec_mem[i % N_VEC];\n"
       << "      step_clk;\n"
       << "    end\n"
       << "    rst = 1'b1;\n"
       << "    in_valid = 1'b0;\n"
       << "    step_clk;\n"
       << "    rst = 1'b0;\n"
       << "    for (i = 0; i < LATENCY + 4; i = i + 1) begin\n"
       << "      step_clk;\n"
       << "      if (out_valid !== 1'b0) begin\n"
       << "        $display(\"FAIL reset: stale out_valid at post-reset cycle %0d\", i);\n"
       << "        errors = errors + 1;\n"
       << "      end\n"
       << "    end\n"
       << "    // Verify clean recovery after mid-stream reset.\n"
       << "    in_valid = 1'b1;\n"
       << "    features = vec_mem[0];\n"
       << "    step_clk;\n"
       << "    in_valid = 1'b0;\n"
       << "    for (j = 1; j < LATENCY; j = j + 1) step_clk;\n"
       << "    if (out_valid !== 1'b1 || score !== exp_mem[0] || dbg_leaf_indices !== leaf_mem[0]) begin\n"
       << "      $display(\"FAIL post-reset recovery: valid=%b score=%h exp=%h\", out_valid, score, exp_mem[0]);\n"
       << "      errors = errors + 1;\n"
       << "    end\n"
       << "    step_clk;\n\n";

    if (reload_leaves) {
      const int v0_leaf0 = vectors[0].expected_leaves[0];
      const int64_t orig_leaf0_q = ir.trees[0].leaf_values_q[static_cast<size_t>(v0_leaf0)];
      const int64_t new_leaf0_q = (orig_leaf0_q == 0) ? 1 : 0;
      const int64_t exp_c0_after = vectors[0].expected_fixed[0] - orig_leaf0_q + new_leaf0_q;
      tb << "    // === CHECK 6: Reload mode 'leaves' — exact score delta assertion ===\n"
         << "    begin : reload_check\n"
         << "      reg signed [S-1:0] new_c0;\n"
         << "      reg signed [S-1:0] exp_c0_after;\n"
         << "      exp_c0_after = " << VerilogSignedLit(S, exp_c0_after) << ";\n"
         << "      cfg_we = 1'b1;\n"
         << "      cfg_addr = " << ir.cfg_addr_bits << "'d" << (ir.trees[0].leaf_addr_base + v0_leaf0) << ";\n"
         << "      cfg_wdata = " << VerilogSignedLit(ir.leaf_reg_width, new_leaf0_q) << ";\n"
         << "      step_clk;\n"
         << "      cfg_we = 1'b0;\n"
         << "      in_valid = 1'b1;\n"
         << "      features = vec_mem[0];\n"
         << "      step_clk;\n"
         << "      in_valid = 1'b0;\n"
         << "      for (j = 1; j < LATENCY; j = j + 1) step_clk;\n"
         << "      new_c0 = $signed(score[S-1:0]);\n"
         << "      if (out_valid !== 1'b1) begin\n"
         << "        $display(\"FAIL reload: out_valid not asserted\");\n"
         << "        errors = errors + 1;\n"
         << "      end else if (new_c0 !== exp_c0_after) begin\n"
         << "        $display(\"FAIL reload: score c0 mismatch got=%0d exp=%0d\", new_c0, exp_c0_after);\n"
         << "        errors = errors + 1;\n"
         << "      end\n"
         << "      // Restore original leaf value.\n"
         << "      cfg_we = 1'b1;\n"
         << "      cfg_addr = " << ir.cfg_addr_bits << "'d" << (ir.trees[0].leaf_addr_base + v0_leaf0) << ";\n"
         << "      cfg_wdata = " << VerilogSignedLit(ir.leaf_reg_width, orig_leaf0_q) << ";\n"
         << "      step_clk;\n"
         << "      cfg_we = 1'b0;\n"
         << "    end\n\n";
    }

    tb << "    if (errors == 0) begin\n"
       << "      $display(\"PASS tb_model: %0d vectors verified (latency=%0d cycles, bit-exact score & leaves, streaming, gaps, reset)\", N_VEC, LATENCY);\n"
       << "      $finish;\n"
       << "    end else begin\n"
       << "      $display(\"FAIL tb_model: %0d errors\", errors);\n"
       << "      $fatal(1);\n"
       << "    end\n"
       << "  end\n"
       << "endmodule\n";
    WriteTextFile(tb_dir / "tb_model.sv", tb.str());
  }

  // 4. Write sim/Makefile (Verilator default, Icarus fallback, plus check_ref).
  {
    std::ostringstream mk = MakeClassicStream();
    mk << "# Generated by Falcata FPGA exporter\n"
       << "RTL_SRCS :=";
    for (const auto& f : ExplicitRtlFiles(ir, "../rtl/")) {
      mk << " " << f;
    }
    mk << "\n"
       << "TB_SRC   := ../tb/tb_model.sv\n\n"
       << ".PHONY: all verilator iverilog check_ref clean\n\n"
       << "all: verilator\n\n"
       << "verilator:\n"
       << "\tverilator --binary --timing -DFALCATA_SIM_DEBUG -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC -Wno-UNUSED --top-module tb_model -Mdir obj_dir $(RTL_SRCS) $(TB_SRC)\n"
       << "\t./obj_dir/Vtb_model\n\n"
       << "iverilog:\n"
       << "\tiverilog -g2012 -DFALCATA_SIM_DEBUG -o tb_model.vvp $(RTL_SRCS) $(TB_SRC)\n"
       << "\tvvp tb_model.vvp\n\n"
       << "check_ref:\n"
       << "\t$(CXX) -std=c++17 -O2 ../tb/check_ref.cpp -o check_ref_bin\n"
       << "\t./check_ref_bin\n\n"
       << "clean:\n"
       << "\trm -rf obj_dir tb_model.vvp check_ref_bin\n";
    WriteTextFile(sim_dir / "Makefile", mk.str());
  }
}

// Emit syn/ scripts (Vivado, Quartus, Yosys+nextpnr, and clock constraints).
void EmitSynScripts(const FpgaModelIR& ir, const fs::path& syn_dir) {
  const double clk_ns = ir.opts.clock_ns;
  const double freq_mhz = 1000.0 / clk_ns;
  auto resolve_vivado_part = [](const std::string& t) -> std::string {
    if (t == "generic" || t == "xc7a100t" || t == "gw2ar-18" || t == "ecp5-85k" || t == "cyclone10" || t.empty()) {
      return "xc7a100tcsg324-1";
    }
    if (t == "xc7a200t") {
      return "xc7a200tfbg484-1";
    }
    if (t == "xcu55c" || t == "alveo_u55c") {
      return "xcu55c-fsvh2892-2L-e";
    }
    return t;
  };
  const std::string part = resolve_vivado_part(ir.opts.target);

  // 1. constraints.xdc (AMD Vivado)
  {
    std::ostringstream xdc = MakeClassicStream();
    xdc << "# Generated by Falcata FPGA exporter\n"
        << "create_clock -name clk -period " << std::fixed << std::setprecision(3) << clk_ns
        << " [get_ports clk]\n"
        << "set_property HD.CLK_SRC BUFGCTRL_X0Y0 [get_ports clk]\n";
    WriteTextFile(syn_dir / "constraints.xdc", xdc.str());
  }

  // 2. vivado.tcl (out-of-context synthesis + place & route, fails if setup WNS < 0 or hold WHS < 0)
  {
    std::ostringstream tcl = MakeClassicStream();
    tcl << "# Generated by Falcata FPGA exporter — AMD Vivado OOC synthesis & P&R\n"
        << "set part [expr {[info exists ::env(FALCATA_PART)] ? $::env(FALCATA_PART) : {" << part << "}}]\n"
        << "set rtl_dir [file normalize \"../rtl\"]\n"
        << "read_verilog [list";
    for (const auto& f : ExplicitRtlFiles(ir, "")) {
      tcl << " \"$rtl_dir/" << f << "\"";
    }
    tcl << "]\n"
        << "read_xdc [file normalize \"constraints.xdc\"]\n"
        << "synth_design -top falcata_model -part $part -mode out_of_context\n"
        << "opt_design\n"
        << "place_design -directive Default\n"
        << "route_design -directive Default\n"
        << "report_utilization -file utilization.rpt\n"
        << "report_timing_summary -file timing.rpt\n"
        << "report_power -file power.rpt\n"
        << "set setup_paths [get_timing_paths -max_paths 1 -nworst 1 -setup]\n"
        << "set hold_paths  [get_timing_paths -max_paths 1 -nworst 1 -hold]\n"
        << "if {[llength $setup_paths] == 0 || [llength $hold_paths] == 0} {\n"
        << "  puts \"ERROR: Missing timing paths (unconstrained design)\"\n"
        << "  exit 1\n"
        << "}\n"
        << "set wns [get_property SLACK $setup_paths]\n"
        << "set whs [get_property SLACK $hold_paths]\n"
        << "puts \"FALCATA_WNS_NS=$wns FALCATA_WHS_NS=$whs\"\n"
        << "if {$wns < 0.0 || $whs < 0.0} {\n"
        << "  puts \"ERROR: Timing failed (WNS=$wns ns, WHS=$whs ns)\"\n"
        << "  exit 1\n"
        << "}\n"
        << "exit 0\n";
    WriteTextFile(syn_dir / "vivado.tcl", tcl.str());
  }

  // 3. constraints.sdc & quartus.tcl (Altera / Intel Quartus, enforces setup & hold slack >= 0)
  {
    std::ostringstream sdc = MakeClassicStream();
    sdc << "# Generated by Falcata FPGA exporter\n"
        << "create_clock -name clk -period " << std::fixed << std::setprecision(3) << clk_ns
        << " [get_ports {clk}]\n"
        << "derive_clock_uncertainty\n";
    WriteTextFile(syn_dir / "constraints.sdc", sdc.str());

    std::ostringstream q;
    q << "# Generated by Falcata FPGA exporter — Altera Quartus synthesis & fit\n"
      << "package require ::quartus::project\n"
      << "package require ::quartus::flow\n"
      << "package require ::quartus::sta\n"
      << "set family [expr {[info exists ::env(FALCATA_FAMILY)] ? $::env(FALCATA_FAMILY) : {Cyclone 10 LP}}]\n"
      << "set device [expr {[info exists ::env(FALCATA_DEVICE)] ? $::env(FALCATA_DEVICE) : {10CL120YF780I7G}}]\n"
      << "project_new falcata_model -overwrite\n"
      << "set_global_assignment -name FAMILY $family\n"
      << "set_global_assignment -name DEVICE $device\n"
      << "set_global_assignment -name TOP_LEVEL_ENTITY falcata_model\n"
      << "set_global_assignment -name SDC_FILE constraints.sdc\n"
      << "foreach f [list";
    for (const auto& f : ExplicitRtlFiles(ir, "../rtl/")) {
      q << " \"" << f << "\"";
    }
    q << "] {\n"
      << "  set_global_assignment -name VERILOG_FILE $f\n"
      << "}\n"
      << "execute_flow -compile\n"
      << "create_timing_netlist\n"
      << "read_sdc constraints.sdc\n"
      << "update_timing_netlist\n"
      << "set setup_paths [get_timing_paths -setup -npaths 1]\n"
      << "set hold_paths  [get_timing_paths -hold  -npaths 1]\n"
      << "if {[get_collection_size $setup_paths] == 0 || [get_collection_size $hold_paths] == 0} {\n"
      << "  puts \"ERROR: Missing timing paths in Quartus STA\"\n"
      << "  project_close\n"
      << "  exit 1\n"
      << "}\n"
      << "set wns [get_path_info -slack [lindex [get_collection_elements $setup_paths] 0]]\n"
      << "set whs [get_path_info -slack [lindex [get_collection_elements $hold_paths] 0]]\n"
      << "puts \"FALCATA_QUARTUS_WNS_NS=$wns FALCATA_QUARTUS_WHS_NS=$whs\"\n"
      << "project_close\n"
      << "if {$wns < 0.0 || $whs < 0.0} {\n"
      << "  puts \"ERROR: Quartus timing failed (WNS=$wns ns, WHS=$whs ns)\"\n"
      << "  exit 1\n"
      << "}\n"
      << "exit 0\n";
    WriteTextFile(syn_dir / "quartus.tcl", q.str());
  }

  // 4. yosys_nextpnr.sh + Gowin Tang Nano 20K OOC pin harness (4 physical pins for wide input buses)
  {
    const int total_in_bits = ir.num_features * ir.input_width;
    const int total_out_bits = ir.num_classes * ir.score_width;
    const int reload_bits =
        (ir.opts.reload == "leaves") ? (1 + ir.cfg_addr_bits + ir.leaf_reg_width) : 0;
    const int sr_bits = std::max(2, total_in_bits + reload_bits);
    std::ostringstream gw = MakeClassicStream();
    gw << "// Generated by Falcata FPGA exporter — 4-pin OOC harness for Gowin Tang Nano 20K P&R\n"
       << "`timescale 1ns/1ps\n\n"
       << "module falcata_gowin_ooc_top (\n"
       << "  input  wire clk,\n"
       << "  input  wire rst,\n"
       << "  input  wire serial_in,\n"
       << "  output reg  serial_out\n"
       << ");\n"
       << "  reg [" << (sr_bits - 1) << ":0] feat_sr;\n"
       << "  reg in_v;\n"
       << "  always @(posedge clk) begin\n"
       << "    if (rst) begin\n"
       << "      feat_sr <= {" << sr_bits << "{1'b0}};\n"
       << "      in_v <= 1'b0;\n"
       << "    end else begin\n"
       << "      feat_sr <= {feat_sr[" << (sr_bits - 2) << ":0], serial_in};\n"
       << "      in_v <= serial_in;\n"
       << "    end\n"
       << "  end\n"
       << "  wire out_v;\n"
       << "  wire [" << (total_out_bits - 1) << ":0] sc;\n"
       << "  (* keep_hierarchy *)\n"
       << "  falcata_model u_dut (\n"
       << "    .clk       (clk),\n"
       << "    .rst       (rst),\n"
       << "    .in_valid  (in_v),\n"
       << "    .features  (feat_sr[" << (total_in_bits - 1) << ":0]),\n";
    if (ir.opts.reload == "leaves") {
      const int cfg_we_bit = total_in_bits;
      const int cfg_addr_lo = total_in_bits + 1;
      const int cfg_addr_hi = cfg_addr_lo + ir.cfg_addr_bits - 1;
      const int cfg_wdata_lo = cfg_addr_hi + 1;
      const int cfg_wdata_hi = cfg_wdata_lo + ir.leaf_reg_width - 1;
      gw << "    .cfg_we    (feat_sr[" << cfg_we_bit << "]),\n";
      if (ir.cfg_addr_bits == 1) {
        gw << "    .cfg_addr  (feat_sr[" << cfg_addr_lo << "]),\n";
      } else {
        gw << "    .cfg_addr  (feat_sr[" << cfg_addr_hi << ":" << cfg_addr_lo << "]),\n";
      }
      gw << "    .cfg_wdata (feat_sr[" << cfg_wdata_hi << ":" << cfg_wdata_lo << "]),\n";
    }
    gw << "    .out_valid (out_v),\n";
    if (ir.opts.emit_argmax && ir.num_classes > 1) {
      gw << "    .argmax    (),\n";
    }
    gw << "    .score     (sc)\n"
       << "  );\n"
       << "  always @(posedge clk) begin\n"
       << "    serial_out <= out_v ^ (^sc);\n"
       << "  end\n"
       << "endmodule\n";
    WriteTextFile(syn_dir / "gowin_ooc_top.v", gw.str());

    WriteTextFile(syn_dir / "tang20k.cst",
                  "IO_LOC \"clk\" 4;\nIO_LOC \"rst\" 15;\n"
                  "IO_LOC \"serial_in\" 16;\nIO_LOC \"serial_out\" 17;\n");

    std::ostringstream sh = MakeClassicStream();
    sh << "#!/usr/bin/env bash\n"
       << "# Generated by Falcata FPGA exporter — Open-source Yosys + nextpnr flow\n"
       << "set -euo pipefail\n"
       << "SCRIPT_DIR=\"$(cd \"$(dirname \"${BASH_SOURCE[0]}\")\" && pwd)\"\n"
       << "cd \"$SCRIPT_DIR\"\n"
       << "TARGET=\"${FALCATA_OPEN_TARGET:-gowin}\"   # gowin | ecp5 | xilinx7_synth\n"
       << "FREQ_MHZ=\"${FALCATA_FREQ_MHZ:-" << std::fixed << std::setprecision(2) << freq_mhz << "}\"\n"
       << "SEED=\"${FALCATA_SEED:-1}\"\n"
       << "RTL_FILES=\"";
    {
      const auto rtl_files = ExplicitRtlFiles(ir, "../rtl/");
      for (size_t i = 0; i < rtl_files.size(); ++i) {
        if (i > 0) sh << " ";
        sh << rtl_files[i];
      }
    }
    sh << "\"\n\n"
       << "if [ \"$TARGET\" = \"xilinx7_synth\" ]; then\n"
       << "  yosys -q -l yosys_xilinx7.log -p \"read_verilog $RTL_FILES; synth_xilinx -family xc7 -top falcata_model -noiopad; tee -o stat_xilinx7.txt stat -width\"\n"
       << "  cat stat_xilinx7.txt\n"
       << "  exit 0\n"
       << "elif [ \"$TARGET\" = \"ecp5\" ]; then\n"
       << "  yosys -q -l yosys_ecp5.log -p \"read_verilog $RTL_FILES; synth_ecp5 -top falcata_model -noiopad -json netlist_ecp5.json; tee -o stat_ecp5.txt stat\"\n"
       << "  cat stat_ecp5.txt\n"
       << "  nextpnr-ecp5 --85k --package CABGA381 --speed 8 --seed \"$SEED\" --freq \"$FREQ_MHZ\" --out-of-context \\\n"
       << "    --json netlist_ecp5.json --write pnr_ecp5.json\n"
       << "  exit 0\n"
       << "else\n"
       << "  # Default: Sipeed Tang Nano 20K (Gowin GW2AR-18, ~20,736 LUT4)\n"
       << "  yosys -q -l yosys_gowin.log -p \"read_verilog $RTL_FILES gowin_ooc_top.v; synth_gowin -family gw2a -top falcata_gowin_ooc_top -json netlist_gowin.json; tee -o stat_gowin.txt stat\"\n"
       << "  cat stat_gowin.txt\n"
       << "  nextpnr-himbaechel --json netlist_gowin.json \\\n"
       << "    --write pnr_gowin.json \\\n"
       << "    --device GW2AR-LV18QN88C8/I7 --vopt family=GW2A-18C --vopt cst=tang20k.cst \\\n"
       << "    --seed \"$SEED\" --freq \"$FREQ_MHZ\"\n"
       << "fi\n";
    const fs::path sh_path = syn_dir / "yosys_nextpnr.sh";
    WriteTextFile(sh_path, sh.str());
    std::error_code ec;
    fs::permissions(sh_path,
                    fs::perms::owner_exec | fs::perms::group_exec | fs::perms::others_exec,
                    fs::perm_options::add, ec);
  }
}

void EmitReportsAndMeta(const FpgaModelIR& ir,
                        const FpgaExportReport& rep,
                        const fs::path& out_root,
                        std::string* out_report_json) {
  using json11_internal_lightgbm::Json;

  // report.json
  Json::object res_est;
  res_est["lut6"] = Json(static_cast<double>(rep.est_lut6));
  res_est["lut4"] = Json(static_cast<double>(rep.est_lut4));
  res_est["ff"] = Json(static_cast<double>(rep.est_ff));
  res_est["bram"] = Json(static_cast<double>(rep.est_bram));
  res_est["dsp"] = Json(static_cast<double>(rep.est_dsp));

  Json::object robj;
  robj["target"] = Json(rep.target);
  robj["input_mode"] = Json(rep.input_mode);
  robj["reload_mode"] = Json(rep.reload_mode);
  robj["share_comparators"] = Json(rep.share_comparators);
  robj["num_features"] = Json(rep.num_features);
  robj["num_used_features"] = Json(rep.num_used_features);
  robj["num_trees"] = Json(rep.num_trees);
  robj["num_classes"] = Json(rep.num_classes);
  robj["num_trees_per_class"] = Json(rep.num_trees_per_class);
  robj["start_iteration"] = Json(rep.start_iteration);
  robj["num_iteration"] = Json(rep.num_iteration);
  robj["num_internal_nodes"] = Json(rep.num_internal_nodes);
  robj["num_numeric_nodes"] = Json(rep.num_numeric_nodes);
  robj["num_categorical_nodes"] = Json(rep.num_categorical_nodes);
  robj["num_leaves"] = Json(rep.num_leaves);
  robj["max_tree_depth"] = Json(rep.max_tree_depth);
  robj["max_leaves_per_tree"] = Json(rep.max_leaves_per_tree);
  robj["num_distinct_comparators"] = Json(rep.num_distinct_comparators);
  robj["num_distinct_cat_tables"] = Json(rep.num_distinct_cat_tables);
  robj["num_decision_wires"] = Json(rep.num_decision_wires);
  robj["sharing_ratio"] = Json(rep.sharing_ratio);
  robj["num_adders"] = Json(rep.num_adders);
  robj["adder_tree_depth"] = Json(rep.adder_tree_depth);
  robj["pipeline_depth"] = Json(rep.pipeline_depth);
  robj["clock_ns"] = Json(rep.clock_ns);
  robj["estimated_latency_ns"] = Json(rep.estimated_latency_ns);
  robj["input_width"] = Json(rep.input_width);
  robj["frac_bits"] = Json(rep.frac_bits);
  robj["score_width"] = Json(rep.score_width);
  robj["leaf_reg_width"] = Json(rep.leaf_reg_width);
  robj["theoretical_error_bound"] = Json(rep.theoretical_error_bound);
  robj["exact_max_error_bound"] = Json(rep.exact_max_error_bound);
  robj["average_output"] = Json(rep.average_output);
  robj["average_divisor"] = Json(rep.average_divisor);
  robj["num_test_vectors"] = Json(rep.num_test_vectors);
  robj["export_time_ms"] = Json(rep.export_time_ms);
  robj["resource_estimate"] = Json(res_est);

  const std::string rjson = Json(robj).dump();
  WriteTextFile(out_root / "report.json", rjson + "\n");
  if (out_report_json != nullptr) {
    *out_report_json = rjson;
  }

  // model_meta.json
  Json::array feat_arr;
  feat_arr.reserve(ir.features.size());
  for (const auto& fm : ir.features) {
    Json::array edges_arr;
    edges_arr.reserve(fm.bin_edges.size());
    for (float e : fm.bin_edges) {
      if (std::isfinite(e)) {
        edges_arr.push_back(Json(static_cast<double>(e)));
      } else {
        edges_arr.push_back(Json(e > 0 ? "Infinity" : "-Infinity"));
      }
    }
    Json::object feat_obj;
    feat_obj["index"] = Json(fm.feature_id);
    feat_obj["name"] = Json(fm.name);
    feat_obj["used_numeric"] = Json(fm.used_numeric);
    feat_obj["used_categorical"] = Json(fm.used_categorical);
    feat_obj["needs_zero_detect"] = Json(fm.needs_zero_detect);
    feat_obj["max_cat_id"] = Json(fm.max_cat_id);
    feat_obj["bin_edges"] = Json(edges_arr);
    feat_arr.push_back(Json(feat_obj));
  }

  Json::array trees_arr;
  trees_arr.reserve(ir.trees.size());
  for (const auto& t : ir.trees) {
    Json::object to;
    to["tree_index"] = Json(t.tree_index);
    to["class_id"] = Json(t.class_id);
    to["num_leaves"] = Json(t.num_leaves);
    to["leaf_addr_base"] = Json(t.leaf_addr_base);
    to["output_width"] = Json(t.output_width);
    trees_arr.push_back(Json(to));
  }

  Json::object bin_enc;
  bin_enc["rule"] = Json("lower_bound_le");
  bin_enc["nan_bin"] = Json(255);
  bin_enc["zero_bin_when_needed"] = Json(254);

  Json::object mobj;
  mobj["num_features"] = Json(ir.num_features);
  mobj["num_classes"] = Json(ir.num_classes);
  mobj["num_trees"] = Json(ir.num_trees);
  mobj["start_iteration"] = Json(ir.resolved_start_iteration);
  mobj["num_iteration"] = Json(ir.resolved_num_iteration);
  mobj["objective"] = Json(ir.objective_name);
  mobj["input_mode"] = Json(ir.opts.input);
  mobj["input_width"] = Json(ir.input_width);
  mobj["reload_mode"] = Json(ir.opts.reload);
  mobj["frac_bits"] = Json(ir.frac_bits);
  mobj["score_width"] = Json(ir.score_width);
  mobj["pipeline_depth"] = Json(ir.pipeline_depth);
  mobj["average_output"] = Json(ir.average_output);
  mobj["average_divisor"] = Json(ir.average_divisor);
  mobj["score_convention"] = Json(ir.average_divisor > 1 ? "averaged_pre_link_margin" : "raw_pre_link_margin");
  mobj["leaf_reg_width"] = Json(ir.leaf_reg_width);
  mobj["cfg_addr_bits"] = Json(ir.cfg_addr_bits);
  mobj["leaf_quant_scale"] = Json(std::ldexp(1.0, ir.frac_bits) / static_cast<double>(ir.average_divisor));
  mobj["binned_encoding"] = Json(bin_enc);
  mobj["trees"] = Json(trees_arr);
  mobj["features"] = Json(feat_arr);
  WriteTextFile(out_root / "model_meta.json", Json(mobj).dump() + "\n");
}

}  // namespace

void ExportBoosterToFpga(const GBDT& gbdt,
                         const FpgaExportOptions& opts,
                         const std::string& out_dir,
                         const float* calib_data,
                         int32_t calib_nrow,
                         int32_t calib_ncol,
                         FpgaExportReport* out_report) {
  const auto t0 = std::chrono::steady_clock::now();
  if (out_dir.empty()) {
    Log::Fatal("FPGA export: out_dir must be non-empty");
  }

  FpgaModelIR ir = ExtractFpgaModelIR(gbdt, opts);

  // ALWAYS verify IR routing & error bounds against GBDT BEFORE creating or writing any files!
  std::vector<TestVector> vectors;
  if (opts.write_test_vectors) {
    vectors = GenerateAndVerifyTestVectors(gbdt, ir, calib_data, calib_nrow, calib_ncol);
  } else {
    // Run compact verification (baseline + calibration + 16 synthetic rows) without writing tb/.
    FpgaModelIR verify_ir = ir;
    verify_ir.opts.num_synthetic_rows = std::min(16, std::max(1, ir.opts.num_synthetic_rows));
    (void)GenerateAndVerifyTestVectors(gbdt, verify_ir, calib_data, calib_nrow, calib_ncol);
  }

  // Prepare destination subdirectories non-destructively (never delete user-owned files).
  // Previous exporter-owned files are tracked via .falcata_fpga_manifest so only stale
  // artifacts from an earlier Falcata export are pruned after the new export succeeds.
  const fs::path root(out_dir);
  const fs::path rtl_dir = root / "rtl";
  const fs::path ref_dir = root / "ref";
  const fs::path tb_dir = root / "tb";
  const fs::path sim_dir = root / "sim";
  const fs::path syn_dir = root / "syn";
  const fs::path manifest_path = root / ".falcata_fpga_manifest";
  RejectSymlink(root);
  RejectSymlink(manifest_path);

  std::vector<std::string> prev_manifest;
  {
    std::error_code ec;
    if (fs::is_regular_file(manifest_path, ec)) {
      std::ifstream ifs(manifest_path);
      std::string line;
      while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') {
          line.pop_back();
        }
        if (IsSafeRelativeManifestEntry(line)) {
          prev_manifest.push_back(std::move(line));
        }
      }
    }
  }

  auto ensure_dir = [&](const fs::path& p) {
    RejectSymlink(p);
    std::error_code ec;
    fs::create_directories(p, ec);
    if (ec) {
      Log::Fatal("FPGA export: failed to create '%s': %s", p.string().c_str(), ec.message().c_str());
    }
    RejectSymlink(p);
  };
  ensure_dir(rtl_dir);
  ensure_dir(ref_dir);
  ensure_dir(syn_dir);
  if (opts.write_test_vectors) {
    ensure_dir(tb_dir);
    ensure_dir(sim_dir);
  }

  ManifestCollector collector{root, {}};
  FpgaExportReport rep;
  {
    ManifestScope scope(&collector);

    // Emit RTL.
    EmitComparatorsVerilog(ir, rtl_dir);
    auto bindings = EmitTreesVerilog(ir, rtl_dir);
    EmitAdderTreeVerilog(ir, rtl_dir);
    EmitTopVerilog(ir, bindings, rtl_dir);

    // Emit standalone bit-exact C++ reference header.
    EmitCppReferenceHeader(ir, ref_dir);

    // Emit testbench & simulation Makefile when requested.
    if (opts.write_test_vectors) {
      EmitTestbenchAndSim(ir, vectors, tb_dir, sim_dir);
    }

    // Emit vendor & open-source synthesis / place-and-route scripts.
    EmitSynScripts(ir, syn_dir);

    // Populate report.
    rep.num_features = ir.num_features;
    rep.num_used_features = ir.num_used_features;
    rep.num_trees = ir.num_trees;
    rep.num_classes = ir.num_classes;
    rep.num_trees_per_class = ir.num_trees_per_class;
    rep.start_iteration = ir.resolved_start_iteration;
    rep.num_iteration = ir.resolved_num_iteration;
    rep.num_internal_nodes = ir.num_internal_nodes;
    rep.num_numeric_nodes = ir.num_numeric_nodes;
    rep.num_categorical_nodes = ir.num_categorical_nodes;
    rep.num_leaves = ir.num_leaves;
    rep.max_tree_depth = ir.max_tree_depth;
    rep.max_leaves_per_tree = ir.max_leaves_per_tree;
    rep.num_distinct_comparators = static_cast<int>(ir.numeric_comparators.size());
    rep.num_distinct_cat_tables = static_cast<int>(ir.cat_tables.size());
    rep.num_decision_wires = static_cast<int>(ir.decisions.size());
    rep.sharing_ratio = (rep.num_distinct_comparators > 0)
                            ? static_cast<double>(rep.num_numeric_nodes) /
                                  static_cast<double>(rep.num_distinct_comparators)
                            : 1.0;
    for (const auto& at : ir.adder_trees) {
      rep.num_adders += at.num_adders;
    }
    rep.adder_tree_depth = ir.adder_tree_depth;
    rep.pipeline_depth = ir.pipeline_depth;
    rep.clock_ns = ir.opts.clock_ns;
    rep.estimated_latency_ns = static_cast<double>(ir.pipeline_depth) * ir.opts.clock_ns;
    rep.input_width = ir.input_width;
    rep.frac_bits = ir.frac_bits;
    rep.score_width = ir.score_width;
    rep.leaf_reg_width = ir.leaf_reg_width;
    rep.theoretical_error_bound = ir.theoretical_error_bound;
    rep.exact_max_error_bound = ir.exact_max_error_bound;
    rep.average_output = ir.average_output;
    rep.average_divisor = ir.average_divisor;
    rep.input_mode = ir.opts.input;
    rep.reload_mode = ir.opts.reload;
    rep.target = ir.opts.target;
    rep.share_comparators = ir.opts.share_comparators;
    rep.num_test_vectors = static_cast<int>(vectors.size());
    ComputeResourceEstimates(ir, &rep);

    const auto t1 = std::chrono::steady_clock::now();
    rep.export_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    EmitReportsAndMeta(ir, rep, root, &rep.report_json);
  }

  // Prune stale exporter-owned files before committing the updated manifest; if any stale
  // file cannot be removed (e.g. locked on Windows), keep it in the manifest so a future
  // export can retry cleanup.
  std::set<std::string> owned_set(collector.files.begin(), collector.files.end());
  for (const auto& old_rel : prev_manifest) {
    if (owned_set.find(old_rel) == owned_set.end()) {
      const fs::path stale = root / old_rel;
      std::error_code ec;
      const fs::file_status st = fs::symlink_status(stale, ec);
      if (ec || st.type() == fs::file_type::not_found) {
        continue;
      }
      if (fs::is_symlink(st)) {
        Log::Warning("FPGA export: skipping stale cleanup of symlink '%s'", stale.string().c_str());
        continue;
      }
      fs::remove(stale, ec);
      if (ec) {
        Log::Warning("FPGA export: failed to remove stale file '%s' (%s); retaining in manifest for retry",
                     stale.string().c_str(), ec.message().c_str());
        owned_set.insert(old_rel);
      }
    }
  }
  {
    std::ostringstream mf = MakeClassicStream();
    for (const auto& rel : owned_set) {
      mf << rel << "\n";
    }
    WriteTextFile(manifest_path, mf.str());
  }
  if (!opts.write_test_vectors) {
    for (const auto& maybe_empty : {tb_dir, sim_dir}) {
      std::error_code ec;
      const fs::file_status st = fs::symlink_status(maybe_empty, ec);
      if (!ec && !fs::is_symlink(st) && fs::is_directory(st) && fs::is_empty(maybe_empty, ec)) {
        fs::remove(maybe_empty, ec);
      }
    }
  }

  if (out_report != nullptr) {
    *out_report = std::move(rep);
  }
}

}  // namespace FpgaExport
}  // namespace Falcata
