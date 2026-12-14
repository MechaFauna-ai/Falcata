/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "compilers.hpp"

#include <Falcata/objective_function.h>
#include <Falcata/tree.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../boosting/gbdt.h"
#include "tree_access.hpp"

namespace Falcata {
namespace Compressor {

namespace {

inline float FloatThresholdBelow(double t) {
  if (std::isnan(t)) return std::numeric_limits<float>::quiet_NaN();
  if (t >= static_cast<double>(std::numeric_limits<float>::max())) {
    return std::numeric_limits<float>::infinity();
  }
  if (t < static_cast<double>(-std::numeric_limits<float>::max())) {
    return -std::numeric_limits<float>::infinity();
  }
  float f = static_cast<float>(t);
  if (static_cast<double>(f) > t) {
    f = std::nextafter(f, -std::numeric_limits<float>::infinity());
  }
  return f;
}

// LLVM IR requires exact double-precision hex bit pattern (0x...) or exact decimal for float/double.
std::string FormatLlvmDouble(double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  char buf[32];
  std::snprintf(buf, sizeof(buf), "0x%016" PRIX64, bits);
  return std::string(buf);
}

// LLVM IR float literal must be representable in float32 promoted to double hex (exact 24-bit mantissa).
std::string FormatLlvmFloat(float v) {
  double d = static_cast<double>(v);
  return FormatLlvmDouble(d);
}

void ValidateSingleOutputNumerical(const GBDT& gbdt, const char* name, CodegenStats* stats) {
  if (GBDTAccess::IsLinear(gbdt)) {
    Log::Fatal("%s compiler does not support linear_tree models.", name);
  }
  if (GBDTAccess::NumTreePerIteration(gbdt) != 1 || GBDTAccess::LeafValueDim(gbdt) != 1) {
    Log::Fatal("%s compiler currently supports single-output scalar models.", name);
  }
  const auto& models = GBDTAccess::Models(gbdt);
  stats->original_num_trees = static_cast<int>(models.size());
  stats->num_features = std::max(0, GBDTAccess::MaxFeatureIdx(gbdt) + 1);
  for (size_t t = 0; t < models.size(); ++t) {
    const Tree& tree = *models[t];
    if (TreeAccess::NumCat(tree) > 0) {
      Log::Fatal("%s compiler does not support categorical splits (tree %zu).", name, t);
    }
    if (TreeAccess::NumOblique(tree) > 0) {
      Log::Fatal("%s compiler does not support oblique splits (tree %zu).", name, t);
    }
    const int nl = TreeAccess::NumLeaves(tree);
    stats->original_num_leaves += nl;
    stats->original_num_nodes += nl + std::max(0, nl - 1);
    stats->original_max_depth = std::max(stats->original_max_depth, TreeAccess::ComputeTreeDepth(tree));
  }
}

ObjectiveFunction::OutputTransform ExtractScalarOutputTransform(const GBDT& gbdt, const char* name) {
  const ObjectiveFunction* obj = GBDTAccess::Objective(gbdt);
  if (obj == nullptr) {
    return ObjectiveFunction::OutputTransform{ObjectiveFunction::OutputTransformKind::kNone, 1.0};
  }
  const auto desc = obj->DescribeOutputTransform();
  switch (desc.kind) {
    case ObjectiveFunction::OutputTransformKind::kNone:
    case ObjectiveFunction::OutputTransformKind::kSigmoid:
    case ObjectiveFunction::OutputTransformKind::kExp:
    case ObjectiveFunction::OutputTransformKind::kRegSqrt:
    case ObjectiveFunction::OutputTransformKind::kSoftplus:
      return desc;
    default:
      Log::Fatal("%s compiler does not support output transform for objective '%s'.",
                 name, obj->ToString().c_str());
      return desc;
  }
}

void EmitCTreeNode(const Tree& tree, int node, int indent, std::string* out) {
  auto pad = [&](int k) { out->append(static_cast<size_t>(k * 2), ' '); };
  if (node < 0) {
    pad(indent);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "return %.17g;\n",
                  TreeAccess::LeafValues(tree)[static_cast<size_t>(~node)]);
    out->append(buf);
    return;
  }
  const int f = TreeAccess::SplitFeature(tree)[static_cast<size_t>(node)];
  const double thr_f64 = TreeAccess::Threshold(tree)[static_cast<size_t>(node)];
  const float thr = FloatThresholdBelow(thr_f64);
  const int8_t dt = TreeAccess::DecisionType(tree)[static_cast<size_t>(node)];
  const uint8_t mt = Tree::GetMissingType(dt);
  const bool def_left = (dt & kDefaultLeftMask) != 0;
  char thr_lit[64];
  if (std::isinf(thr)) {
    std::snprintf(thr_lit, sizeof(thr_lit), "%sINFINITY", thr < 0 ? "-" : "");
  } else {
    std::snprintf(thr_lit, sizeof(thr_lit), "%af", static_cast<double>(thr));
  }
  char hdr[512];
  if (mt == MissingType::Zero) {
    // MissingType::Zero: NaN or |v| <= kZeroThreshold (1e-35f, exact in float32) routes to default_left.
    static_assert(static_cast<double>(static_cast<float>(kZeroThreshold)) == kZeroThreshold,
                  "kZeroThreshold must be exactly representable in float32");
    const float z_lim = static_cast<float>(kZeroThreshold);
    char z_lit[64];
    std::snprintf(z_lit, sizeof(z_lit), "%af", static_cast<double>(z_lim));
    if (def_left) {
      std::snprintf(hdr, sizeof(hdr),
                    "if ((!(row[%d] == row[%d]) || (row[%d] >= -%s && row[%d] <= %s)) ? 1 : (row[%d] <= %s)) {\n",
                    f, f, f, z_lit, f, z_lit, f, thr_lit);
    } else {
      std::snprintf(hdr, sizeof(hdr),
                    "if ((!(row[%d] == row[%d]) || (row[%d] >= -%s && row[%d] <= %s)) ? 0 : (row[%d] <= %s)) {\n",
                    f, f, f, z_lit, f, z_lit, f, thr_lit);
    }
  } else {
    // MissingType::None maps NaN -> 0.0, equivalent to NaN-default-left = (0.0 <= thr_f64).
    const bool eff_def_left = (mt == MissingType::None) ? (0.0 <= thr_f64) : def_left;
    if (eff_def_left) {
      // IEEE-754: !(v > thr) is true for both v <= thr AND NaN in a single comparison!
      std::snprintf(hdr, sizeof(hdr), "if (!(row[%d] > %s)) {\n", f, thr_lit);
    } else {
      // IEEE-754: (v <= thr) is true iff v <= thr, false for v > thr AND false for NaN!
      std::snprintf(hdr, sizeof(hdr), "if (row[%d] <= %s) {\n", f, thr_lit);
    }
  }
  pad(indent);
  out->append(hdr);
  EmitCTreeNode(tree, TreeAccess::LeftChild(tree)[static_cast<size_t>(node)], indent + 1, out);
  pad(indent);
  out->append("} else {\n");
  EmitCTreeNode(tree, TreeAccess::RightChild(tree)[static_cast<size_t>(node)], indent + 1, out);
  pad(indent);
  out->append("}\n");
}

void EmitLlvmTreeNode(const Tree& tree, int node, int* reg_counter, std::string* out) {
  if (node < 0) {
    const double val = TreeAccess::LeafValues(tree)[static_cast<size_t>(~node)];
    out->append("  ret double ");
    out->append(FormatLlvmDouble(val));
    out->append("\n");
    return;
  }
  const int id = (*reg_counter)++;
  const int f = TreeAccess::SplitFeature(tree)[static_cast<size_t>(node)];
  const double thr_f64 = TreeAccess::Threshold(tree)[static_cast<size_t>(node)];
  const float thr = FloatThresholdBelow(thr_f64);
  const int8_t dt = TreeAccess::DecisionType(tree)[static_cast<size_t>(node)];
  const uint8_t mt = Tree::GetMissingType(dt);
  const bool def_left = (dt & kDefaultLeftMask) != 0;
  const int lc = TreeAccess::LeftChild(tree)[static_cast<size_t>(node)];
  const int rc = TreeAccess::RightChild(tree)[static_cast<size_t>(node)];

  char buf[512];
  if (mt == MissingType::Zero) {
    const float z_lim = static_cast<float>(kZeroThreshold);
    const std::string z_neg = FormatLlvmFloat(-z_lim);
    const std::string z_pos = FormatLlvmFloat(z_lim);
    std::snprintf(buf, sizeof(buf),
                  "  %%p%d = getelementptr inbounds float, ptr %%row, i64 %d\n"
                  "  %%v%d = load float, ptr %%p%d, align 4\n"
                  "  %%u%d = fcmp uno float %%v%d, %%v%d\n"
                  "  %%zg%d = fcmp oge float %%v%d, %s\n"
                  "  %%zl%d = fcmp ole float %%v%d, %s\n"
                  "  %%z%d = and i1 %%zg%d, %%zl%d\n"
                  "  %%m%d = or i1 %%u%d, %%z%d\n"
                  "  %%le%d = fcmp ole float %%v%d, %s\n"
                  "  %%c%d = select i1 %%m%d, i1 %s, i1 %%le%d\n"
                  "  br i1 %%c%d, label %%L%d, label %%R%d\n",
                  id, f, id, id,
                  id, id, id,
                  id, id, z_neg.c_str(),
                  id, id, z_pos.c_str(),
                  id, id, id,
                  id, id, id,
                  id, id, FormatLlvmFloat(thr).c_str(),
                  id, id, def_left ? "true" : "false", id,
                  id, id, id);
  } else {
    const bool eff_def_left = (mt == MissingType::None) ? (0.0 <= thr_f64) : def_left;
    std::snprintf(buf, sizeof(buf),
                  "  %%p%d = getelementptr inbounds float, ptr %%row, i64 %d\n"
                  "  %%v%d = load float, ptr %%p%d, align 4\n"
                  "  %%c%d = fcmp %s float %%v%d, %s\n"
                  "  br i1 %%c%d, label %%L%d, label %%R%d\n",
                  id, f, id, id, id, eff_def_left ? "ule" : "ole", id,
                  FormatLlvmFloat(thr).c_str(), id, id, id);
  }
  out->append(buf);

  std::snprintf(buf, sizeof(buf), "L%d:\n", id);
  out->append(buf);
  EmitLlvmTreeNode(tree, lc, reg_counter, out);

  std::snprintf(buf, sizeof(buf), "R%d:\n", id);
  out->append(buf);
  EmitLlvmTreeNode(tree, rc, reg_counter, out);
}

void FillHummingbirdTree(const Tree& tree,
                         int node,
                         int node_offset,
                         int* leaf_cursor,
                         std::vector<std::pair<int, int>>* path,
                         HummingbirdBlock* blk) {
  if (node < 0) {
    const int lidx = (*leaf_cursor)++;
    blk->leaf_values[static_cast<size_t>(lidx)] =
        TreeAccess::LeafValues(tree)[static_cast<size_t>(~node)];
    float d_cnt = 0.0f;
    for (const auto& step : *path) {
      const int global_n = node_offset + step.first;
      const int dir = step.second;  // +1 left, -1 right
      blk->c_matrix[static_cast<size_t>(global_n) * static_cast<size_t>(blk->num_leaves) +
                    static_cast<size_t>(lidx)] = static_cast<float>(dir);
      if (dir > 0) d_cnt += 1.0f;
    }
    blk->d_bias[static_cast<size_t>(lidx)] = d_cnt;
    return;
  }
  const int global_n = node_offset + node;
  const double thr_f64 = TreeAccess::Threshold(tree)[static_cast<size_t>(node)];
  const int8_t dt = TreeAccess::DecisionType(tree)[static_cast<size_t>(node)];
  const uint8_t mt = Tree::GetMissingType(dt);
  const bool def_left = (dt & kDefaultLeftMask) != 0;
  // Pack bits [2:1] = missing_type (1=Zero, 2=NaN; None folded into NaN with eff_dl), bit 0 = eff_dl.
  const uint8_t packed_mt = (mt == MissingType::Zero) ? 1u : 2u;
  const uint8_t eff_dl =
      ((mt == MissingType::None) ? (0.0 <= thr_f64) : def_left) ? 1u : 0u;
  blk->feat_idx[static_cast<size_t>(global_n)] =
      TreeAccess::SplitFeature(tree)[static_cast<size_t>(node)];
  blk->thresholds[static_cast<size_t>(global_n)] = FloatThresholdBelow(thr_f64);
  blk->default_left[static_cast<size_t>(global_n)] =
      static_cast<uint8_t>((packed_mt << 1) | eff_dl);

  path->emplace_back(node, 1);
  FillHummingbirdTree(tree, TreeAccess::LeftChild(tree)[static_cast<size_t>(node)],
                      node_offset, leaf_cursor, path, blk);
  path->back().second = -1;
  FillHummingbirdTree(tree, TreeAccess::RightChild(tree)[static_cast<size_t>(node)],
                      node_offset, leaf_cursor, path, blk);
  path->pop_back();
}

}  // namespace

std::string EmitTreeliteCSource(const GBDT& gbdt, CodegenStats* out_stats) {
  const auto t0 = std::chrono::steady_clock::now();
  CodegenStats stats;
  ValidateSingleOutputNumerical(gbdt, "Treelite-C", &stats);

  const auto& models = GBDTAccess::Models(gbdt);
  const int T = static_cast<int>(models.size());
  const double avg_div = (GBDTAccess::AverageOutput(gbdt) && T > 0) ? static_cast<double>(T) : 1.0;
  const auto xform = ExtractScalarOutputTransform(gbdt, "Treelite-C");

  std::string src;
  src.reserve(static_cast<size_t>(stats.original_num_nodes) * 48 + 4096);
  src.append(
      "#include <math.h>\n"
      "#include <stdint.h>\n"
      "#ifdef _OPENMP\n"
      "#include <omp.h>\n"
      "#endif\n\n");

  src.append("static inline double apply_output_transform(double s) {\n");
  switch (xform.kind) {
    case ObjectiveFunction::OutputTransformKind::kSigmoid: {
      char buf[128];
      std::snprintf(buf, sizeof(buf), "  return 1.0 / (1.0 + exp(-(%.17g) * s));\n", xform.param);
      src.append(buf);
      break;
    }
    case ObjectiveFunction::OutputTransformKind::kExp:
      src.append("  return exp(s);\n");
      break;
    case ObjectiveFunction::OutputTransformKind::kRegSqrt:
      src.append("  return copysign(s * s, s);\n");
      break;
    case ObjectiveFunction::OutputTransformKind::kSoftplus:
      src.append("  return (s > 0.0 ? s : 0.0) + log1p(exp(-fabs(s)));\n");
      break;
    case ObjectiveFunction::OutputTransformKind::kNone:
    default:
      src.append("  return s;\n");
      break;
  }
  src.append("}\n\n");

  for (int t = 0; t < T; ++t) {
    const Tree& tree = *models[static_cast<size_t>(t)];
    char fn_hdr[96];
    std::snprintf(fn_hdr, sizeof(fn_hdr),
                  "static inline double eval_tree_%d(const float* __restrict__ row) {\n", t);
    src.append(fn_hdr);
    if (TreeAccess::NumLeaves(tree) <= 1) {
      char ret[64];
      std::snprintf(ret, sizeof(ret), "  return %.17g;\n", TreeAccess::LeafValues(tree)[0]);
      src.append(ret);
    } else {
      EmitCTreeNode(tree, 0, 1, &src);
    }
    src.append("}\n\n");
  }

  // Group into chunk functions of 64 trees to keep GCC/Clang register allocation fast & linear!
  const int chunk_sz = 64;
  const int n_chunks = (T + chunk_sz - 1) / chunk_sz;
  for (int c = 0; c < n_chunks; ++c) {
    const int t0_c = c * chunk_sz;
    const int t1_c = std::min(T, t0_c + chunk_sz);
    char chdr[128];
    std::snprintf(chdr, sizeof(chdr),
                  "static __attribute__((noinline)) double eval_chunk_%d(const float* __restrict__ row) {\n"
                  "  double s = 0.0;\n", c);
    src.append(chdr);
    for (int t = t0_c; t < t1_c; ++t) {
      char call[64];
      std::snprintf(call, sizeof(call), "  s += eval_tree_%d(row);\n", t);
      src.append(call);
    }
    src.append("  return s;\n}\n\n");
  }

  src.append(
      "void predict_batch_f32(const float* __restrict__ X, int64_t n_rows, int n_cols, "
      "int raw_score, int nthreads, double* __restrict__ out) {\n");
  char consts[256];
  std::snprintf(consts, sizeof(consts),
                "  if (n_rows <= 0 || n_cols < %d) return;\n"
                "  const double inv_avg = (raw_score == 0) ? %.17g : 1.0;\n",
                stats.num_features, 1.0 / avg_div);
  src.append(consts);
  src.append(
      "  if (nthreads <= 1 || n_rows < 256) {\n"
      "    for (int64_t r = 0; r < n_rows; ++r) {\n"
      "      const float* row = X + r * (int64_t)n_cols;\n"
      "      double s = 0.0;\n");
  for (int c = 0; c < n_chunks; ++c) {
    char call[64];
    std::snprintf(call, sizeof(call), "      s += eval_chunk_%d(row);\n", c);
    src.append(call);
  }
  src.append(
      "      s *= inv_avg;\n"
      "      if (!raw_score) {\n"
      "        s = apply_output_transform(s);\n"
      "      }\n"
      "      out[r] = s;\n"
      "    }\n"
      "    return;\n"
      "  }\n"
      "#ifdef _OPENMP\n"
      "  #pragma omp parallel for num_threads(nthreads) schedule(static)\n"
      "#endif\n"
      "  for (int64_t r = 0; r < n_rows; ++r) {\n"
      "    const float* row = X + r * (int64_t)n_cols;\n"
      "    double s = 0.0;\n");
  for (int c = 0; c < n_chunks; ++c) {
    char call[64];
    std::snprintf(call, sizeof(call), "    s += eval_chunk_%d(row);\n", c);
    src.append(call);
  }
  src.append(
      "    s *= inv_avg;\n"
      "    if (!raw_score) {\n"
      "      s = apply_output_transform(s);\n"
      "    }\n"
      "    out[r] = s;\n"
      "  }\n"
      "}\n");

  stats.source_bytes = static_cast<int64_t>(src.size());
  stats.emit_time_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (out_stats != nullptr) *out_stats = stats;
  return src;
}

std::string EmitLleavesLlvmIr(const GBDT& gbdt, CodegenStats* out_stats) {
  const auto t0 = std::chrono::steady_clock::now();
  CodegenStats stats;
  ValidateSingleOutputNumerical(gbdt, "LLVM-IR (lleaves)", &stats);

  const auto& models = GBDTAccess::Models(gbdt);
  const int T = static_cast<int>(models.size());
  const double avg_div = (GBDTAccess::AverageOutput(gbdt) && T > 0) ? static_cast<double>(T) : 1.0;
  const auto xform = ExtractScalarOutputTransform(gbdt, "LLVM-IR (lleaves)");

  std::string ir;
  ir.reserve(static_cast<size_t>(stats.original_num_nodes) * 96 + 4096);
  ir.append("; Falcata lleaves-style direct SSA LLVM IR\n");
  if (xform.kind == ObjectiveFunction::OutputTransformKind::kSigmoid ||
      xform.kind == ObjectiveFunction::OutputTransformKind::kExp ||
      xform.kind == ObjectiveFunction::OutputTransformKind::kSoftplus) {
    ir.append("declare double @exp(double) nounwind readnone\n");
  }
  if (xform.kind == ObjectiveFunction::OutputTransformKind::kSoftplus) {
    ir.append("declare double @log1p(double) nounwind readnone\n");
    ir.append("declare double @llvm.fabs.f64(double) nounwind readnone\n");
  }
  if (xform.kind == ObjectiveFunction::OutputTransformKind::kRegSqrt) {
    ir.append("declare double @llvm.copysign.f64(double, double) nounwind readnone\n");
  }
  ir.append("\n");

  for (int t = 0; t < T; ++t) {
    const Tree& tree = *models[static_cast<size_t>(t)];
    char hdr[128];
    std::snprintf(hdr, sizeof(hdr),
                  "define internal double @tree_%d(ptr noalias readonly %%row) nounwind readonly {\n"
                  "entry:\n", t);
    ir.append(hdr);
    if (TreeAccess::NumLeaves(tree) <= 1) {
      ir.append("  ret double ");
      ir.append(FormatLlvmDouble(TreeAccess::LeafValues(tree)[0]));
      ir.append("\n");
    } else {
      int reg_counter = 0;
      EmitLlvmTreeNode(tree, 0, &reg_counter, &ir);
    }
    ir.append("}\n\n");
  }

  // Group trees into chunks of 64 for fast LLVM optimization & codegen.
  const int chunk_sz = 64;
  const int n_chunks = (T + chunk_sz - 1) / chunk_sz;
  for (int c = 0; c < n_chunks; ++c) {
    const int t0_c = c * chunk_sz;
    const int t1_c = std::min(T, t0_c + chunk_sz);
    char chdr[128];
    std::snprintf(chdr, sizeof(chdr),
                  "define internal double @chunk_%d(ptr noalias readonly %%row) nounwind readonly noinline {\n"
                  "entry:\n", c);
    ir.append(chdr);
    std::string prev = "0.0";
    for (int t = t0_c; t < t1_c; ++t) {
      char line[160];
      std::snprintf(line, sizeof(line),
                    "  %%tv%d = call double @tree_%d(ptr %%row)\n"
                    "  %%acc%d = fadd double %s, %%tv%d\n",
                    t, t, t, prev.c_str(), t);
      ir.append(line);
      char next_prev[32];
      std::snprintf(next_prev, sizeof(next_prev), "%%acc%d", t);
      prev = next_prev;
    }
    ir.append("  ret double ");
    ir.append(prev);
    ir.append("\n}\n\n");
  }

  // Range entry point called in parallel from C++ OpenMP harness.
  ir.append(
      "define void @predict_range_f32(ptr noalias readonly %X, i64 %r_begin, i64 %r_end, "
      "i32 %n_cols, i32 %raw_score, ptr noalias %out) nounwind {\n"
      "entry:\n"
      "  %cols64 = sext i32 %n_cols to i64\n"
      "  %is_raw = icmp ne i32 %raw_score, 0\n"
      "  %cmp0 = icmp slt i64 %r_begin, %r_end\n"
      "  br i1 %cmp0, label %loop, label %done\n"
      "loop:\n"
      "  %r = phi i64 [ %r_begin, %entry ], [ %r_next, %loop_end ]\n"
      "  %off = mul i64 %r, %cols64\n"
      "  %row = getelementptr inbounds float, ptr %X, i64 %off\n");

  std::string prev = "0.0";
  for (int c = 0; c < n_chunks; ++c) {
    char line[160];
    std::snprintf(line, sizeof(line),
                  "  %%cv%d = call double @chunk_%d(ptr %%row)\n"
                  "  %%s%d = fadd double %s, %%cv%d\n",
                  c, c, c, prev.c_str(), c);
    ir.append(line);
    char np[32];
    std::snprintf(np, sizeof(np), "%%s%d", c);
    prev = np;
  }

  char post[1536];
  if (xform.kind == ObjectiveFunction::OutputTransformKind::kSigmoid) {
    std::snprintf(post, sizeof(post),
                  "  br i1 %%is_raw, label %%store_raw, label %%apply_obj\n"
                  "apply_obj:\n"
                  "  %%s_avg = fmul double %s, %s\n"
                  "  %%neg_z = fmul double %%s_avg, %s\n"
                  "  %%e_val = call double @exp(double %%neg_z)\n"
                  "  %%denom = fadd double 1.0, %%e_val\n"
                  "  %%conv = fdiv double 1.0, %%denom\n"
                  "  br label %%loop_end\n"
                  "store_raw:\n"
                  "  br label %%loop_end\n"
                  "loop_end:\n"
                  "  %%final_val = phi double [ %s, %%store_raw ], [ %%conv, %%apply_obj ]\n"
                  "  %%out_p = getelementptr inbounds double, ptr %%out, i64 %%r\n"
                  "  store double %%final_val, ptr %%out_p, align 8\n"
                  "  %%r_next = add i64 %%r, 1\n"
                  "  %%cont = icmp slt i64 %%r_next, %%r_end\n"
                  "  br i1 %%cont, label %%loop, label %%done\n"
                  "done:\n"
                  "  ret void\n}\n",
                  prev.c_str(), FormatLlvmDouble(1.0 / avg_div).c_str(),
                  FormatLlvmDouble(-xform.param).c_str(), prev.c_str());
  } else if (xform.kind == ObjectiveFunction::OutputTransformKind::kExp) {
    std::snprintf(post, sizeof(post),
                  "  br i1 %%is_raw, label %%store_raw, label %%apply_obj\n"
                  "apply_obj:\n"
                  "  %%s_avg = fmul double %s, %s\n"
                  "  %%conv = call double @exp(double %%s_avg)\n"
                  "  br label %%loop_end\n"
                  "store_raw:\n"
                  "  br label %%loop_end\n"
                  "loop_end:\n"
                  "  %%final_val = phi double [ %s, %%store_raw ], [ %%conv, %%apply_obj ]\n"
                  "  %%out_p = getelementptr inbounds double, ptr %%out, i64 %%r\n"
                  "  store double %%final_val, ptr %%out_p, align 8\n"
                  "  %%r_next = add i64 %%r, 1\n"
                  "  %%cont = icmp slt i64 %%r_next, %%r_end\n"
                  "  br i1 %%cont, label %%loop, label %%done\n"
                  "done:\n"
                  "  ret void\n}\n",
                  prev.c_str(), FormatLlvmDouble(1.0 / avg_div).c_str(), prev.c_str());
  } else if (xform.kind == ObjectiveFunction::OutputTransformKind::kRegSqrt) {
    std::snprintf(post, sizeof(post),
                  "  br i1 %%is_raw, label %%store_raw, label %%apply_obj\n"
                  "apply_obj:\n"
                  "  %%s_avg = fmul double %s, %s\n"
                  "  %%sq = fmul double %%s_avg, %%s_avg\n"
                  "  %%conv = call double @llvm.copysign.f64(double %%sq, double %%s_avg)\n"
                  "  br label %%loop_end\n"
                  "store_raw:\n"
                  "  br label %%loop_end\n"
                  "loop_end:\n"
                  "  %%final_val = phi double [ %s, %%store_raw ], [ %%conv, %%apply_obj ]\n"
                  "  %%out_p = getelementptr inbounds double, ptr %%out, i64 %%r\n"
                  "  store double %%final_val, ptr %%out_p, align 8\n"
                  "  %%r_next = add i64 %%r, 1\n"
                  "  %%cont = icmp slt i64 %%r_next, %%r_end\n"
                  "  br i1 %%cont, label %%loop, label %%done\n"
                  "done:\n"
                  "  ret void\n}\n",
                  prev.c_str(), FormatLlvmDouble(1.0 / avg_div).c_str(), prev.c_str());
  } else if (xform.kind == ObjectiveFunction::OutputTransformKind::kSoftplus) {
    std::snprintf(post, sizeof(post),
                  "  br i1 %%is_raw, label %%store_raw, label %%apply_obj\n"
                  "apply_obj:\n"
                  "  %%s_avg = fmul double %s, %s\n"
                  "  %%pos = fcmp ogt double %%s_avg, 0.0\n"
                  "  %%max0 = select i1 %%pos, double %%s_avg, double 0.0\n"
                  "  %%abs_s = call double @llvm.fabs.f64(double %%s_avg)\n"
                  "  %%neg_abs = fsub double 0.0, %%abs_s\n"
                  "  %%e_neg = call double @exp(double %%neg_abs)\n"
                  "  %%lp = call double @log1p(double %%e_neg)\n"
                  "  %%conv = fadd double %%max0, %%lp\n"
                  "  br label %%loop_end\n"
                  "store_raw:\n"
                  "  br label %%loop_end\n"
                  "loop_end:\n"
                  "  %%final_val = phi double [ %s, %%store_raw ], [ %%conv, %%apply_obj ]\n"
                  "  %%out_p = getelementptr inbounds double, ptr %%out, i64 %%r\n"
                  "  store double %%final_val, ptr %%out_p, align 8\n"
                  "  %%r_next = add i64 %%r, 1\n"
                  "  %%cont = icmp slt i64 %%r_next, %%r_end\n"
                  "  br i1 %%cont, label %%loop, label %%done\n"
                  "done:\n"
                  "  ret void\n}\n",
                  prev.c_str(), FormatLlvmDouble(1.0 / avg_div).c_str(), prev.c_str());
  } else {
    std::snprintf(post, sizeof(post),
                  "  %%s_avg = fmul double %s, %s\n"
                  "  %%final_val = select i1 %%is_raw, double %s, double %%s_avg\n"
                  "  br label %%loop_end\n"
                  "loop_end:\n"
                  "  %%out_p = getelementptr inbounds double, ptr %%out, i64 %%r\n"
                  "  store double %%final_val, ptr %%out_p, align 8\n"
                  "  %%r_next = add i64 %%r, 1\n"
                  "  %%cont = icmp slt i64 %%r_next, %%r_end\n"
                  "  br i1 %%cont, label %%loop, label %%done\n"
                  "done:\n"
                  "  ret void\n}\n",
                  prev.c_str(), FormatLlvmDouble(1.0 / avg_div).c_str(), prev.c_str());
  }
  ir.append(post);

  stats.source_bytes = static_cast<int64_t>(ir.size());
  stats.emit_time_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (out_stats != nullptr) *out_stats = stats;
  return ir;
}

HummingbirdModelData ExtractHummingbirdGemm(const GBDT& gbdt, int max_leaves_per_block) {
  const auto t0 = std::chrono::steady_clock::now();
  HummingbirdModelData data;
  ValidateSingleOutputNumerical(gbdt, "Hummingbird-GEMM", &data.stats);

  const auto& models = GBDTAccess::Models(gbdt);
  const int T = static_cast<int>(models.size());
  const auto xform = ExtractScalarOutputTransform(gbdt, "Hummingbird-GEMM");
  data.num_features = data.stats.num_features;
  data.average_divisor = (GBDTAccess::AverageOutput(gbdt) && T > 0) ? static_cast<double>(T) : 1.0;
  data.output_transform_kind = static_cast<int32_t>(xform.kind);
  data.output_transform_param = xform.param;
  if (GBDTAccess::Objective(gbdt) != nullptr) {
    data.objective_str = GBDTAccess::Objective(gbdt)->ToString();
  }

  std::vector<const Tree*> cur_trees;
  int cur_leaves = 0;
  int cur_internal = 0;

  auto flush = [&]() {
    if (cur_trees.empty()) return;
    HummingbirdBlock blk;
    blk.num_trees = static_cast<int>(cur_trees.size());
    blk.num_internal = cur_internal;
    blk.num_leaves = cur_leaves;
    blk.feat_idx.resize(static_cast<size_t>(cur_internal));
    blk.thresholds.resize(static_cast<size_t>(cur_internal));
    blk.default_left.resize(static_cast<size_t>(cur_internal));
    blk.c_matrix.assign(static_cast<size_t>(cur_internal) * static_cast<size_t>(cur_leaves), 0.0f);
    blk.d_bias.assign(static_cast<size_t>(cur_leaves), 0.0f);
    blk.leaf_values.assign(static_cast<size_t>(cur_leaves), 0.0);

    int node_off = 0;
    int leaf_cursor = 0;
    std::vector<std::pair<int, int>> path;
    for (const Tree* tp : cur_trees) {
      const int nl = TreeAccess::NumLeaves(*tp);
      FillHummingbirdTree(*tp, 0, node_off, &leaf_cursor, &path, &blk);
      node_off += nl - 1;
    }
    data.blocks.push_back(std::move(blk));
    cur_trees.clear();
    cur_leaves = 0;
    cur_internal = 0;
  };

  for (int t = 0; t < T; ++t) {
    const Tree& tree = *models[static_cast<size_t>(t)];
    const int nl = TreeAccess::NumLeaves(tree);
    if (nl <= 1) {
      data.constant_bias += TreeAccess::LeafValues(tree)[0];
      continue;
    }
    if (!cur_trees.empty() && cur_leaves + nl > max_leaves_per_block) {
      flush();
    }
    cur_trees.push_back(&tree);
    cur_leaves += nl;
    cur_internal += nl - 1;
  }
  flush();

  data.stats.emit_time_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return data;
}

void RunLlvmRangeParallel(void* fn_ptr,
                          const float* data,
                          int64_t num_rows,
                          int num_cols,
                          int raw_score,
                          int num_threads,
                          double* out) {
  using RangeFn = void (*)(const float*, int64_t, int64_t, int, int, double*);
  RangeFn fn = reinterpret_cast<RangeFn>(fn_ptr);
  const int nthreads = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
  if (nthreads <= 1 || num_rows < 256) {
    fn(data, 0, num_rows, num_cols, raw_score, out);
    return;
  }
  #pragma omp parallel num_threads(nthreads)
  {
    const int tid = omp_get_thread_num();
#ifdef _OPENMP
    const int nt = omp_get_num_threads();
#else
    const int nt = 1;
#endif
    const int64_t chunk = (num_rows + nt - 1) / nt;
    const int64_t r0 = std::min(num_rows, static_cast<int64_t>(tid) * chunk);
    const int64_t r1 = std::min(num_rows, r0 + chunk);
    if (r0 < r1) {
      fn(data, r0, r1, num_cols, raw_score, out);
    }
  }
}

#ifndef USE_CUDA

FilGpuModel::FilGpuModel() = default;
FilGpuModel::~FilGpuModel() = default;

std::unique_ptr<FilGpuModel> CompileFilGpu(const GBDT& /*gbdt*/, FilStats* /*out_stats*/) {
  Log::Fatal("FIL GPU compiler requires Falcata built with USE_CUDA=ON.");
  return nullptr;
}

void FilGpuModel::PredictFloat32(const float* /*host_data*/,
                                 int64_t /*num_rows*/,
                                 int /*num_cols*/,
                                 bool /*raw_score*/,
                                 double* /*host_out*/) const {
  Log::Fatal("FIL GPU compiler requires Falcata built with USE_CUDA=ON.");
}

double FilGpuModel::BenchmarkDeviceKernelMs(const float* /*host_data*/,
                                            int64_t /*num_rows*/,
                                            int /*num_cols*/,
                                            bool /*raw_score*/,
                                            int /*repeats*/,
                                            double* /*host_out*/) const {
  Log::Fatal("FIL GPU compiler requires Falcata built with USE_CUDA=ON.");
  return 0.0;
}

#endif  // !USE_CUDA

}  // namespace Compressor
}  // namespace Falcata
