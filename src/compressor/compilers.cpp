/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "compilers.hpp"

#include <Falcata/meta.h>
#include <Falcata/objective_function.h>
#include <Falcata/tree.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#if defined(_WIN32) && !defined(LGB_R_BUILD)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <atomic>
#elif !defined(_WIN32) && !defined(LGB_R_BUILD)
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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
  if (max_leaves_per_block <= 0) {
    max_leaves_per_block = 1024;
  }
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

namespace {

inline double ApplyScalarOutputTransform(double x, int32_t kind, double param) {
  if (std::isnan(x)) {
    return x;
  }
  using Kind = ObjectiveFunction::OutputTransformKind;
  switch (static_cast<Kind>(kind)) {
    case Kind::kSigmoid: {
      const double z = std::max(-500.0, std::min(500.0, -param * x));
      return 1.0 / (1.0 + std::exp(z));
    }
    case Kind::kExp:
      return std::exp(x);
    case Kind::kRegSqrt:
      return std::copysign(x * x, x);
    case Kind::kSoftplus:
      return std::max(x, 0.0) + std::log1p(std::exp(-std::abs(x)));
    case Kind::kNone:
    default:
      return x;
  }
}

bool LooksLikeUnsupportedOpenMpError(const std::string& err) {
  return (err.find("fopenmp") != std::string::npos ||
          err.find("omp.h") != std::string::npos ||
          err.find("libomp") != std::string::npos ||
          err.find("libgomp") != std::string::npos);
}

#if defined(_WIN32) && !defined(LGB_R_BUILD)

std::string FindExecutableInPath(const std::string& name) {
  if (name.empty()) {
    return std::string();
  }
  if (name.find('\\') != std::string::npos || name.find('/') != std::string::npos ||
      (name.size() >= 2 && name[1] == ':')) {
    const DWORD attrs = GetFileAttributesA(name.c_str());
    if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0) {
      return name;
    }
    return std::string();
  }
  char resolved[MAX_PATH * 4];
  const DWORD n = SearchPathA(nullptr, name.c_str(), ".exe", static_cast<DWORD>(sizeof(resolved)), resolved, nullptr);
  if (n > 0 && n < sizeof(resolved)) {
    return std::string(resolved, n);
  }
  return std::string();
}

std::string ResolveCompilerBinary(NativeCompilerKind kind, const char* compiler_override) {
  if (compiler_override != nullptr && compiler_override[0] != '\0') {
    const std::string resolved = FindExecutableInPath(compiler_override);
    if (resolved.empty()) {
      Log::Fatal("Requested native compiler '%s' was not found or is not executable.", compiler_override);
    }
    return resolved;
  }
  if (kind == NativeCompilerKind::kC) {
    const char* cands[] = {"gcc", "clang", "cc"};
    for (const char* cand : cands) {
      const std::string resolved = FindExecutableInPath(cand);
      if (!resolved.empty()) {
        return resolved;
      }
    }
    Log::Fatal("None of ('gcc', 'clang', 'cc') found on PATH; cannot compile native C model.");
  } else {
    const std::string resolved = FindExecutableInPath("clang");
    if (!resolved.empty()) {
      return resolved;
    }
    Log::Fatal("None of ('clang',) found on PATH; cannot compile native LLVM IR model.");
  }
  return std::string();
}

std::string MakeTempDir(const char* prefix) {
  char tmp_root[MAX_PATH * 2];
  const DWORD n = GetTempPathA(static_cast<DWORD>(sizeof(tmp_root)), tmp_root);
  if (n == 0 || n >= sizeof(tmp_root)) {
    Log::Fatal("Failed to determine Windows temporary directory for native compiler.");
  }
  static std::atomic<uint64_t> counter{0};
  const DWORD pid = GetCurrentProcessId();
  for (int attempt = 0; attempt < 128; ++attempt) {
    const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
    std::string dir = std::string(tmp_root) + prefix + std::to_string(pid) + "_" + std::to_string(seq);
    if (CreateDirectoryA(dir.c_str(), nullptr)) {
      return dir;
    }
  }
  Log::Fatal("Failed to create temporary directory for native compiler.");
  return std::string();
}

std::string QuoteWinArg(const std::string& arg) {
  if (arg.empty() || arg.find_first_of(" \t\n\v\"") != std::string::npos) {
    std::string out = "\"";
    size_t backslashes = 0;
    for (char ch : arg) {
      if (ch == '\\') {
        ++backslashes;
      } else if (ch == '"') {
        out.append(backslashes * 2 + 1, '\\');
        out.push_back('"');
        backslashes = 0;
      } else {
        out.append(backslashes, '\\');
        backslashes = 0;
        out.push_back(ch);
      }
    }
    out.append(backslashes * 2, '\\');
    out.push_back('"');
    return out;
  }
  return arg;
}

int RunSubprocessNoShell(const std::vector<std::string>& args, std::string* out_stderr) {
  SECURITY_ATTRIBUTES sa{};
  sa.nLength = sizeof(sa);
  sa.bInheritHandle = TRUE;
  HANDLE h_read = nullptr;
  HANDLE h_write = nullptr;
  if (!CreatePipe(&h_read, &h_write, &sa, 0)) {
    if (out_stderr != nullptr) *out_stderr = "CreatePipe failed";
    return -1;
  }
  SetHandleInformation(h_read, HANDLE_FLAG_INHERIT, 0);

  std::string cmdline;
  for (size_t i = 0; i < args.size(); ++i) {
    if (i > 0) cmdline.push_back(' ');
    cmdline.append(QuoteWinArg(args[i]));
  }
  std::vector<char> cmd_buf(cmdline.begin(), cmdline.end());
  cmd_buf.push_back('\0');

  STARTUPINFOA si{};
  si.cb = sizeof(si);
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdOutput = h_write;
  si.hStdError = h_write;
  si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);

  PROCESS_INFORMATION pi{};
  const BOOL ok = CreateProcessA(
      args[0].c_str(), cmd_buf.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
  CloseHandle(h_write);
  if (!ok) {
    CloseHandle(h_read);
    if (out_stderr != nullptr) *out_stderr = "CreateProcessA failed";
    return -1;
  }

  constexpr size_t kMaxStderrBytes = 65536;
  char chunk[1024];
  DWORD bytes_read = 0;
  while (ReadFile(h_read, chunk, static_cast<DWORD>(sizeof(chunk)), &bytes_read, nullptr) && bytes_read > 0) {
    if (out_stderr != nullptr && out_stderr->size() < kMaxStderrBytes) {
      const size_t take = std::min<size_t>(static_cast<size_t>(bytes_read), kMaxStderrBytes - out_stderr->size());
      out_stderr->append(chunk, take);
    }
  }
  CloseHandle(h_read);

  WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD exit_code = 1;
  GetExitCodeProcess(pi.hProcess, &exit_code);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
  return static_cast<int>(exit_code);
}

#elif !defined(_WIN32) && !defined(LGB_R_BUILD)

bool IsExecutableFile(const std::string& path) {
  struct stat st;
  if (stat(path.c_str(), &st) != 0) {
    return false;
  }
  if (!S_ISREG(st.st_mode)) {
    return false;
  }
  return access(path.c_str(), X_OK) == 0;
}

std::string FindExecutableInPath(const std::string& name) {
  if (name.empty()) {
    return std::string();
  }
  if (name.find('/') != std::string::npos) {
    return IsExecutableFile(name) ? name : std::string();
  }
  const char* env_path = std::getenv("PATH");
  if (env_path == nullptr) {
    return std::string();
  }
  const std::string path_str(env_path);
  size_t start = 0;
  while (start <= path_str.size()) {
    const size_t colon = path_str.find(':', start);
    const std::string dir = (colon == std::string::npos)
                                ? path_str.substr(start)
                                : path_str.substr(start, colon - start);
    const std::string cand = dir.empty() ? ("./" + name) : (dir + "/" + name);
    if (IsExecutableFile(cand)) {
      return cand;
    }
    if (colon == std::string::npos) {
      break;
    }
    start = colon + 1;
  }
  return std::string();
}

std::string ResolveCompilerBinary(NativeCompilerKind kind, const char* compiler_override) {
  if (compiler_override != nullptr && compiler_override[0] != '\0') {
    const std::string resolved = FindExecutableInPath(compiler_override);
    if (resolved.empty()) {
      Log::Fatal("Requested native compiler '%s' was not found or is not executable.", compiler_override);
    }
    return resolved;
  }
  if (kind == NativeCompilerKind::kC) {
    const char* cands[] = {"gcc", "clang", "cc"};
    for (const char* cand : cands) {
      const std::string resolved = FindExecutableInPath(cand);
      if (!resolved.empty()) {
        return resolved;
      }
    }
    Log::Fatal("None of ('gcc', 'clang', 'cc') found on PATH; cannot compile native C model.");
  } else {
    const std::string resolved = FindExecutableInPath("clang");
    if (!resolved.empty()) {
      return resolved;
    }
    Log::Fatal("None of ('clang',) found on PATH; cannot compile native LLVM IR model.");
  }
  return std::string();
}

std::string MakeTempDir(const char* prefix) {
  std::vector<std::string> roots;
  for (const char* env_name : {"TMPDIR", "TEMP", "TMP"}) {
    const char* val = std::getenv(env_name);
    if (val != nullptr && val[0] != '\0') {
      roots.emplace_back(val);
    }
  }
  roots.emplace_back("/tmp");

  int last_err = 0;
  for (std::string base : roots) {
    while (base.size() > 1 && base.back() == '/') {
      base.pop_back();
    }
    std::string tmpl = base + "/" + prefix + "XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* created = mkdtemp(buf.data());
    if (created != nullptr) {
      char* abs_path = realpath(created, nullptr);
      if (abs_path != nullptr) {
        std::string resolved(abs_path);
        std::free(abs_path);
        return resolved;
      }
      return std::string(created);
    }
    last_err = errno;
  }
  Log::Fatal("Failed to create temporary directory for native compiler: %s", std::strerror(last_err));
  return std::string();
}

int RunSubprocessNoShell(const std::vector<std::string>& args, std::string* out_stderr) {
  int pipe_fd[2] = {-1, -1};
  if (pipe(pipe_fd) != 0) {
    if (out_stderr != nullptr) {
      *out_stderr = std::string("pipe() failed: ") + std::strerror(errno);
    }
    return -1;
  }
  (void)fcntl(pipe_fd[0], F_SETFD, FD_CLOEXEC);
  (void)fcntl(pipe_fd[1], F_SETFD, FD_CLOEXEC);

  // Build execv argv BEFORE fork() so the child performs zero heap allocations (async-signal-safe).
  std::vector<char*> argv;
  argv.reserve(args.size() + 1);
  for (const std::string& a : args) {
    argv.push_back(const_cast<char*>(a.c_str()));
  }
  argv.push_back(nullptr);

  pid_t pid = fork();
  if (pid < 0) {
    const int saved = errno;
    close(pipe_fd[0]);
    close(pipe_fd[1]);
    if (out_stderr != nullptr) {
      *out_stderr = std::string("fork() failed: ") + std::strerror(saved);
    }
    return -1;
  }
  if (pid == 0) {
    // Child process: strictly async-signal-safe syscalls only.
    if (pipe_fd[0] != STDERR_FILENO) {
      close(pipe_fd[0]);
    }
    if (pipe_fd[1] != STDERR_FILENO) {
      (void)dup2(pipe_fd[1], STDERR_FILENO);
      close(pipe_fd[1]);
    } else {
      // Clear FD_CLOEXEC if pipe_fd[1] happened to be fd 2.
      (void)fcntl(STDERR_FILENO, F_SETFD, 0);
    }
    const int devnull = open("/dev/null", O_WRONLY);
    if (devnull >= 0) {
      if (devnull != STDOUT_FILENO) {
        (void)dup2(devnull, STDOUT_FILENO);
        close(devnull);
      }
    }
    execv(argv[0], argv.data());
    static constexpr char kExecErr[] = "execv failed\n";
    const ssize_t written = write(STDERR_FILENO, kExecErr, sizeof(kExecErr) - 1);
    (void)written;
    _exit(127);
  }

  close(pipe_fd[1]);
  constexpr size_t kMaxStderrBytes = 65536;
  char chunk[1024];
  while (true) {
    const ssize_t n = read(pipe_fd[0], chunk, sizeof(chunk));
    if (n > 0) {
      if (out_stderr != nullptr && out_stderr->size() < kMaxStderrBytes) {
        const size_t take = std::min<size_t>(static_cast<size_t>(n), kMaxStderrBytes - out_stderr->size());
        out_stderr->append(chunk, take);
      }
    } else if (n == 0) {
      break;
    } else if (errno != EINTR) {
      break;
    }
  }
  close(pipe_fd[0]);

  int status = 0;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) {
      if (out_stderr != nullptr && out_stderr->empty()) {
        *out_stderr = std::string("waitpid() failed: ") + std::strerror(errno);
      }
      return -1;
    }
  }
  if (WIFEXITED(status)) {
    return WEXITSTATUS(status);
  }
  if (WIFSIGNALED(status) && out_stderr != nullptr) {
    out_stderr->append("\nCompiler terminated by signal " + std::to_string(WTERMSIG(status)));
  }
  return -1;
}

#endif  // platform subprocess helpers

}  // namespace

void TensorModel::BuildExecutionIndex() {
  int64_t matrix_bytes = 0;
  int max_leaves = 0;
  sparse_blocks_.clear();
  sparse_blocks_.resize(data_.blocks.size());
  for (size_t b = 0; b < data_.blocks.size(); ++b) {
    const auto& blk = data_.blocks[b];
    auto& sblk = sparse_blocks_[b];
    max_leaves = std::max(max_leaves, blk.num_leaves);
    matrix_bytes += static_cast<int64_t>(blk.feat_idx.size() * sizeof(int32_t) +
                                         blk.thresholds.size() * sizeof(float) +
                                         blk.default_left.size() * sizeof(uint8_t) +
                                         blk.c_matrix.size() * sizeof(float) +
                                         blk.d_bias.size() * sizeof(float) +
                                         blk.leaf_values.size() * sizeof(double));
    uint8_t has_zm = 0;
    for (uint8_t flags : blk.default_left) {
      if (((flags >> 1u) & 3u) == 1u) {
        has_zm = 1;
        break;
      }
    }
    sblk.has_zero_missing = has_zm;
    const int ni = blk.num_internal;
    const int nl = blk.num_leaves;
    sblk.pos_offsets.resize(static_cast<size_t>(ni + 1), 0);
    sblk.neg_offsets.resize(static_cast<size_t>(ni + 1), 0);
    sblk.pos_cols.clear();
    sblk.neg_cols.clear();
    for (int i = 0; i < ni; ++i) {
      const float* c_row = blk.c_matrix.data() + static_cast<size_t>(i) * static_cast<size_t>(nl);
      for (int l = 0; l < nl; ++l) {
        if (c_row[l] > 0.5f) {
          sblk.pos_cols.push_back(l);
        } else if (c_row[l] < -0.5f) {
          sblk.neg_cols.push_back(l);
        }
      }
      sblk.pos_offsets[static_cast<size_t>(i + 1)] = static_cast<int32_t>(sblk.pos_cols.size());
      sblk.neg_offsets[static_cast<size_t>(i + 1)] = static_cast<int32_t>(sblk.neg_cols.size());
    }
  }
  max_block_leaves_ = max_leaves;
  stats_.original_num_trees = data_.stats.original_num_trees;
  stats_.original_num_nodes = data_.stats.original_num_nodes;
  stats_.original_num_leaves = data_.stats.original_num_leaves;
  stats_.original_max_depth = data_.stats.original_max_depth;
  stats_.num_features = data_.num_features;
  stats_.num_blocks = static_cast<int>(data_.blocks.size());
  stats_.matrix_bytes = matrix_bytes;
}

std::string TensorModel::Serialize() const {
  std::string buf;
  auto write_pod = [&](const auto& v) {
    buf.append(reinterpret_cast<const char*>(&v), sizeof(v));
  };
  const int32_t nf = data_.num_features;
  const int32_t nb = static_cast<int32_t>(data_.blocks.size());
  write_pod(nf);
  write_pod(nb);
  write_pod(data_.output_transform_kind);
  write_pod(data_.average_divisor);
  write_pod(data_.constant_bias);
  write_pod(data_.output_transform_param);
  for (const auto& blk : data_.blocks) {
    const int32_t nt = blk.num_trees;
    const int32_t ni = blk.num_internal;
    const int32_t nl = blk.num_leaves;
    write_pod(nt);
    write_pod(ni);
    write_pod(nl);
    if (ni > 0) {
      buf.append(reinterpret_cast<const char*>(blk.feat_idx.data()),
                 static_cast<size_t>(ni) * sizeof(int32_t));
      buf.append(reinterpret_cast<const char*>(blk.thresholds.data()),
                 static_cast<size_t>(ni) * sizeof(float));
      buf.append(reinterpret_cast<const char*>(blk.default_left.data()),
                 static_cast<size_t>(ni) * sizeof(uint8_t));
      buf.append(reinterpret_cast<const char*>(blk.c_matrix.data()),
                 blk.c_matrix.size() * sizeof(float));
    }
    if (nl > 0) {
      buf.append(reinterpret_cast<const char*>(blk.d_bias.data()),
                 static_cast<size_t>(nl) * sizeof(float));
      buf.append(reinterpret_cast<const char*>(blk.leaf_values.data()),
                 static_cast<size_t>(nl) * sizeof(double));
    }
  }
  return buf;
}

std::unique_ptr<TensorModel> TensorModel::Deserialize(const char* data, size_t len, int batch_size) {
  if (data == nullptr && len > 0) {
    Log::Fatal("TensorModel::Deserialize: data pointer is null with non-zero length.");
  }
  size_t pos = 0;
  auto read_bytes = [&](void* dst, size_t n) {
    if (n > len - pos) {
      Log::Fatal("TensorModel::Deserialize: truncated serialized buffer.");
    }
    if (n > 0) {
      std::memcpy(dst, data + pos, n);
      pos += n;
    }
  };
  auto read_pod = [&](auto* v) { read_bytes(v, sizeof(*v)); };

  auto model = std::unique_ptr<TensorModel>(new TensorModel());
  model->batch_size_ = (batch_size > 0) ? batch_size : 4096;
  int32_t nf = 0;
  int32_t nb = 0;
  read_pod(&nf);
  read_pod(&nb);
  read_pod(&model->data_.output_transform_kind);
  read_pod(&model->data_.average_divisor);
  read_pod(&model->data_.constant_bias);
  read_pod(&model->data_.output_transform_param);
  if (nf < 0 || nb < 0) {
    Log::Fatal("TensorModel::Deserialize: invalid header dimensions (num_features=%d, num_blocks=%d).", nf, nb);
  }
  model->data_.num_features = nf;
  model->data_.blocks.resize(static_cast<size_t>(nb));
  int total_trees = 0;
  int total_leaves = 0;
  int total_nodes = 0;
  for (int32_t b = 0; b < nb; ++b) {
    auto& blk = model->data_.blocks[static_cast<size_t>(b)];
    read_pod(&blk.num_trees);
    read_pod(&blk.num_internal);
    read_pod(&blk.num_leaves);
    if (blk.num_trees < 0 || blk.num_internal < 0 || blk.num_leaves < 0) {
      Log::Fatal("TensorModel::Deserialize: invalid block %d dimensions.", b);
    }
    const size_t ni = static_cast<size_t>(blk.num_internal);
    const size_t nl = static_cast<size_t>(blk.num_leaves);
    if (ni > 0 && nl > (len - pos) / sizeof(float) / ni) {
      Log::Fatal("TensorModel::Deserialize: block %d c_matrix exceeds buffer bounds.", b);
    }
    blk.feat_idx.resize(ni);
    blk.thresholds.resize(ni);
    blk.default_left.resize(ni);
    blk.c_matrix.resize(ni * nl);
    blk.d_bias.resize(nl);
    blk.leaf_values.resize(nl);
    if (ni > 0) {
      read_bytes(blk.feat_idx.data(), ni * sizeof(int32_t));
      read_bytes(blk.thresholds.data(), ni * sizeof(float));
      read_bytes(blk.default_left.data(), ni * sizeof(uint8_t));
      read_bytes(blk.c_matrix.data(), ni * nl * sizeof(float));
      for (size_t i = 0; i < ni; ++i) {
        if (blk.feat_idx[i] < 0 || blk.feat_idx[i] >= nf) {
          Log::Fatal("TensorModel::Deserialize: block %d feat_idx[%zu]=%d out of [0, %d).",
                     b, i, blk.feat_idx[i], nf);
        }
      }
    }
    if (nl > 0) {
      read_bytes(blk.d_bias.data(), nl * sizeof(float));
      read_bytes(blk.leaf_values.data(), nl * sizeof(double));
    }
    total_trees += blk.num_trees;
    total_leaves += blk.num_leaves;
    total_nodes += blk.num_leaves + blk.num_internal;
  }
  model->data_.stats.original_num_trees = total_trees;
  model->data_.stats.original_num_leaves = total_leaves;
  model->data_.stats.original_num_nodes = total_nodes;
  model->data_.stats.num_features = nf;
  model->BuildExecutionIndex();
  return model;
}

std::unique_ptr<TensorModel> CompileTensorModel(const GBDT& gbdt,
                                                int max_leaves_per_block,
                                                int batch_size,
                                                TensorStats* out_stats) {
  const auto t0 = std::chrono::steady_clock::now();
  const int eff_max_leaves = (max_leaves_per_block > 0) ? max_leaves_per_block : 1024;
  auto model = std::unique_ptr<TensorModel>(new TensorModel());
  model->batch_size_ = (batch_size > 0) ? batch_size : 4096;
  model->data_ = ExtractHummingbirdGemm(gbdt, eff_max_leaves);
  model->BuildExecutionIndex();
  model->stats_.compress_time_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (out_stats != nullptr) {
    *out_stats = model->stats_;
  }
  return model;
}

void TensorModel::PredictFloat32(const float* data,
                                 int64_t num_rows,
                                 int num_cols,
                                 bool raw_score,
                                 int num_threads,
                                 double* out) const {
  if (num_rows < 0) {
    Log::Fatal("TensorModel::PredictFloat32: num_rows (%" PRId64 ") must be non-negative.", num_rows);
  }
  if (num_cols < data_.num_features) {
    Log::Fatal("TensorModel::PredictFloat32: input has %d columns, expected at least %d.",
               num_cols, data_.num_features);
  }
  if (num_rows == 0) {
    return;
  }
  if (data == nullptr || out == nullptr) {
    Log::Fatal("TensorModel::PredictFloat32: data and out buffers must be non-null when num_rows > 0.");
  }

  constexpr float kZeroLim = static_cast<float>(kZeroThreshold);
  const int nthreads = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
  const int eff_threads = (num_rows >= 64) ? std::max(1, nthreads) : 1;
  (void)eff_threads;
  const int num_blocks = static_cast<int>(data_.blocks.size());
  const double const_bias = data_.constant_bias;
  const double avg_div = data_.average_divisor;
  const int32_t xform_kind = data_.output_transform_kind;
  const double xform_param = data_.output_transform_param;
  const int max_leaves = max_block_leaves_;
  const int64_t chunk_rows = static_cast<int64_t>(std::max(1, std::min(batch_size_, 256)));
  const int64_t num_chunks = (num_rows + chunk_rows - 1) / chunk_rows;

  OMP_INIT_EX();
  #pragma omp parallel num_threads(eff_threads) if (eff_threads > 1)
  {
    std::vector<int32_t> scores;
    bool alloc_ok = false;
    OMP_LOOP_EX_BEGIN();
    scores.assign(static_cast<size_t>(std::max(1, max_leaves)), 0);
    alloc_ok = true;
    OMP_LOOP_EX_END();

    #pragma omp for schedule(static)
    for (int64_t ch = 0; ch < num_chunks; ++ch) {
      if (!alloc_ok) {
        continue;
      }
      OMP_LOOP_EX_BEGIN();
      const int64_t r0 = ch * chunk_rows;
      const int64_t r1 = std::min(num_rows, r0 + chunk_rows);
      for (int64_t r = r0; r < r1; ++r) {
        out[r] = const_bias;
      }
      for (int b = 0; b < num_blocks; ++b) {
        const auto& blk = data_.blocks[static_cast<size_t>(b)];
        const auto& sblk = sparse_blocks_[static_cast<size_t>(b)];
        const int ni = blk.num_internal;
        const int nl = blk.num_leaves;
        if (nl <= 0) {
          continue;
        }
        const bool has_zm = (sblk.has_zero_missing != 0);
        const int32_t* fidx = blk.feat_idx.data();
        const float* thr = blk.thresholds.data();
        const uint8_t* flags = blk.default_left.data();
        const int32_t* pos_off = sblk.pos_offsets.data();
        const int32_t* pos_col = sblk.pos_cols.data();
        const int32_t* neg_off = sblk.neg_offsets.data();
        const int32_t* neg_col = sblk.neg_cols.data();
        const float* d_bias = blk.d_bias.data();
        const double* leaves = blk.leaf_values.data();

        for (int64_t r = r0; r < r1; ++r) {
          const float* row = data + static_cast<size_t>(r) * static_cast<size_t>(num_cols);
          std::fill(scores.begin(), scores.begin() + nl, 0);
          for (int i = 0; i < ni; ++i) {
            const float x = row[fidx[i]];
            const uint8_t fl = flags[i];
            const bool def_left = (fl & 1u) != 0u;
            bool go_left = def_left ? !(x > thr[i]) : (x <= thr[i]);
            if (has_zm && (((fl >> 1u) & 3u) == 1u) &&
                (std::isnan(x) || (x >= -kZeroLim && x <= kZeroLim))) {
              go_left = def_left;
            }
            if (go_left) {
              const int32_t p0 = pos_off[i];
              const int32_t p1 = pos_off[i + 1];
              for (int32_t k = p0; k < p1; ++k) {
                ++scores[static_cast<size_t>(pos_col[k])];
              }
              const int32_t n0 = neg_off[i];
              const int32_t n1 = neg_off[i + 1];
              for (int32_t k = n0; k < n1; ++k) {
                --scores[static_cast<size_t>(neg_col[k])];
              }
            }
          }
          double acc = out[r];
          for (int l = 0; l < nl; ++l) {
            if (static_cast<float>(scores[static_cast<size_t>(l)]) >= d_bias[l] - 0.5f) {
              acc += leaves[l];
            }
          }
          out[r] = acc;
        }
      }
      if (!raw_score) {
        for (int64_t r = r0; r < r1; ++r) {
          double acc = out[r];
          if (avg_div > 1.0) {
            acc /= avg_div;
          }
          out[r] = ApplyScalarOutputTransform(acc, xform_kind, xform_param);
        }
      }
      OMP_LOOP_EX_END();
    }
  }
  OMP_THROW_EX();
}

CompiledNativeModel::~CompiledNativeModel() {
#if defined(_WIN32) && !defined(LGB_R_BUILD)
  if (dl_handle_ != nullptr) {
    FreeLibrary(reinterpret_cast<HMODULE>(dl_handle_));
    dl_handle_ = nullptr;
  }
  fn_ptr_ = nullptr;
  if (!src_path_.empty()) {
    DeleteFileA(src_path_.c_str());
  }
  if (!so_path_.empty()) {
    DeleteFileA(so_path_.c_str());
  }
  if (!temp_dir_.empty()) {
    RemoveDirectoryA(temp_dir_.c_str());
  }
#elif !defined(_WIN32) && !defined(LGB_R_BUILD)
  if (dl_handle_ != nullptr) {
    dlclose(dl_handle_);
    dl_handle_ = nullptr;
  }
  fn_ptr_ = nullptr;
  if (!src_path_.empty()) {
    std::remove(src_path_.c_str());
  }
  if (!so_path_.empty()) {
    std::remove(so_path_.c_str());
  }
  if (!temp_dir_.empty()) {
    rmdir(temp_dir_.c_str());
  }
#endif
}

std::unique_ptr<CompiledNativeModel> CompileNativeModel(const GBDT& gbdt,
                                                        NativeCompilerKind kind,
                                                        int opt_level,
                                                        const char* compiler_override,
                                                        NativeCompileStats* out_stats) {
  if (opt_level < 0 || opt_level > 3) {
    Log::Fatal("CompileNativeModel: opt_level must lie in [0, 3], got %d.", opt_level);
  }
#if defined(LGB_R_BUILD)
  (void)gbdt;
  (void)kind;
  (void)compiler_override;
  (void)out_stats;
  Log::Fatal("Native C/LLVM AOT compilation is disabled in R CRAN builds.");
  return nullptr;
#else
  const auto t_total = std::chrono::steady_clock::now();
  CodegenStats cg_stats;
  std::string src;
  if (kind == NativeCompilerKind::kC) {
    src = EmitTreeliteCSource(gbdt, &cg_stats);
  } else if (kind == NativeCompilerKind::kLlvm) {
    src = EmitLleavesLlvmIr(gbdt, &cg_stats);
  } else {
    Log::Fatal("CompileNativeModel: unsupported compiler backend kind %d.", static_cast<int>(kind));
  }

  const std::string cc = ResolveCompilerBinary(kind, compiler_override);
  auto model = std::unique_ptr<CompiledNativeModel>(new CompiledNativeModel());
  model->kind_ = kind;
  model->num_features_ = cg_stats.num_features;
  model->temp_dir_ = MakeTempDir(kind == NativeCompilerKind::kC ? "falcata_tl2cgen_" : "falcata_llvm_");
#if defined(_WIN32)
  const std::string sep = "\\";
  const std::string lib_ext = ".dll";
#else
  const std::string sep = "/";
  const std::string lib_ext = ".so";
#endif
  model->src_path_ = model->temp_dir_ + sep + (kind == NativeCompilerKind::kC ? "model.c" : "model.ll");
  model->so_path_ = model->temp_dir_ + sep + "model" + lib_ext;

  {
    std::ofstream ofs(model->src_path_, std::ios::binary);
    if (!ofs) {
      Log::Fatal("CompileNativeModel: failed to write generated source '%s'.", model->src_path_.c_str());
    }
    ofs.write(src.data(), static_cast<std::streamsize>(src.size()));
    if (!ofs) {
      Log::Fatal("CompileNativeModel: failed while flushing generated source '%s'.", model->src_path_.c_str());
    }
  }

  const std::string opt_flag = "-O" + std::to_string(opt_level);
  auto build_cmd = [&](bool with_openmp) {
    std::vector<std::string> cmd;
    if (kind == NativeCompilerKind::kC) {
      cmd.push_back(cc);
      cmd.push_back(opt_flag);
      cmd.push_back("-march=native");
      if (with_openmp) {
        cmd.push_back("-fopenmp");
      }
      cmd.push_back("-shared");
#if !defined(_WIN32)
      cmd.push_back("-fPIC");
#endif
      cmd.push_back(model->src_path_);
      cmd.push_back("-lm");
      cmd.push_back("-o");
      cmd.push_back(model->so_path_);
    } else {
      cmd.push_back(cc);
      cmd.push_back(opt_flag);
      cmd.push_back("-march=native");
      cmd.push_back("-Wno-override-module");
      cmd.push_back("-shared");
#if !defined(_WIN32)
      cmd.push_back("-fPIC");
#endif
      cmd.push_back("-x");
      cmd.push_back("ir");
      cmd.push_back(model->src_path_);
      cmd.push_back("-lm");
      cmd.push_back("-o");
      cmd.push_back(model->so_path_);
    }
    return cmd;
  };

  const auto t_cc = std::chrono::steady_clock::now();
  std::vector<std::string> cmd = build_cmd(/*with_openmp=*/true);
  std::string err_text;
  int rc = RunSubprocessNoShell(cmd, &err_text);
  if (rc != 0 && kind == NativeCompilerKind::kC && LooksLikeUnsupportedOpenMpError(err_text)) {
    std::string retry_err;
    std::vector<std::string> retry_cmd = build_cmd(/*with_openmp=*/false);
    const int retry_rc = RunSubprocessNoShell(retry_cmd, &retry_err);
    if (retry_rc == 0) {
      rc = 0;
      cmd = std::move(retry_cmd);
      err_text.clear();
    } else {
      err_text = retry_err;
    }
  }
  const double compile_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cc).count();
  if (rc != 0) {
    std::ostringstream cmd_s;
    for (size_t i = 0; i < cmd.size(); ++i) {
      if (i > 0) cmd_s << ' ';
      cmd_s << cmd[i];
    }
    Log::Fatal("%s compilation failed (%s):\n%s",
               (kind == NativeCompilerKind::kC) ? "C" : "LLVM IR",
               cmd_s.str().c_str(),
               err_text.c_str());
  }

  int64_t so_bytes = 0;
  const char* sym_name = (kind == NativeCompilerKind::kC) ? "predict_batch_f32" : "predict_range_f32";
#if defined(_WIN32)
  WIN32_FILE_ATTRIBUTE_DATA fad{};
  if (GetFileAttributesExA(model->so_path_.c_str(), GetFileExInfoStandard, &fad)) {
    so_bytes = (static_cast<int64_t>(fad.nFileSizeHigh) << 32) | static_cast<int64_t>(fad.nFileSizeLow);
  }
  HMODULE mod = LoadLibraryA(model->so_path_.c_str());
  if (mod == nullptr) {
    Log::Fatal("CompileNativeModel: LoadLibraryA('%s') failed (error=%" PRIu32 ").",
               model->so_path_.c_str(), static_cast<uint32_t>(GetLastError()));
  }
  model->dl_handle_ = reinterpret_cast<void*>(mod);
  FARPROC sym = GetProcAddress(mod, sym_name);
  if (sym == nullptr) {
    Log::Fatal("CompileNativeModel: GetProcAddress('%s') failed (error=%" PRIu32 ").",
               sym_name, static_cast<uint32_t>(GetLastError()));
  }
  model->fn_ptr_ = reinterpret_cast<void*>(sym);
#else
  struct stat st;
  if (stat(model->so_path_.c_str(), &st) == 0) {
    so_bytes = static_cast<int64_t>(st.st_size);
  }
  model->dl_handle_ = dlopen(model->so_path_.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (model->dl_handle_ == nullptr) {
    const char* derr = dlerror();
    Log::Fatal("CompileNativeModel: dlopen('%s') failed: %s",
               model->so_path_.c_str(), derr != nullptr ? derr : "unknown error");
  }
  model->fn_ptr_ = dlsym(model->dl_handle_, sym_name);
  if (model->fn_ptr_ == nullptr) {
    const char* derr = dlerror();
    Log::Fatal("CompileNativeModel: dlsym('%s') failed: %s",
               sym_name, derr != nullptr ? derr : "unknown error");
  }
#endif

  model->stats_.original_num_trees = cg_stats.original_num_trees;
  model->stats_.original_num_nodes = cg_stats.original_num_nodes;
  model->stats_.original_num_leaves = cg_stats.original_num_leaves;
  model->stats_.original_max_depth = cg_stats.original_max_depth;
  model->stats_.num_features = cg_stats.num_features;
  model->stats_.source_bytes = cg_stats.source_bytes;
  model->stats_.so_bytes = so_bytes;
  model->stats_.emit_time_s = cg_stats.emit_time_s;
  model->stats_.compile_time_s = compile_s;
  model->stats_.total_time_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_total).count();
  model->stats_.compiler_used = cc;
  if (out_stats != nullptr) {
    *out_stats = model->stats_;
  }
  return model;
#endif
}

void CompiledNativeModel::PredictFloat32(const float* data,
                                         int64_t num_rows,
                                         int num_cols,
                                         bool raw_score,
                                         int num_threads,
                                         double* out) const {
  if (num_rows < 0) {
    Log::Fatal("CompiledNativeModel::PredictFloat32: num_rows (%" PRId64 ") must be non-negative.", num_rows);
  }
  if (num_cols < num_features_) {
    Log::Fatal("CompiledNativeModel::PredictFloat32: input has %d columns, expected at least %d.",
               num_cols, num_features_);
  }
  if (num_rows == 0) {
    return;
  }
  if (data == nullptr || out == nullptr) {
    Log::Fatal("CompiledNativeModel::PredictFloat32: data and out buffers must be non-null when num_rows > 0.");
  }
  if (fn_ptr_ == nullptr) {
    Log::Fatal("CompiledNativeModel::PredictFloat32: compiled function handle is null.");
  }
  if (kind_ == NativeCompilerKind::kC) {
    using BatchFn = void (*)(const float*, int64_t, int, int, int, double*);
    BatchFn fn = reinterpret_cast<BatchFn>(fn_ptr_);
    const int nthreads = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
    fn(data, num_rows, num_cols, raw_score ? 1 : 0, nthreads, out);
  } else {
    RunLlvmRangeParallel(fn_ptr_, data, num_rows, num_cols, raw_score ? 1 : 0, num_threads, out);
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
