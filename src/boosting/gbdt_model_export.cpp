/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 *
 * Native zero-dependency model exporters for Falcata Boosters:
 *  - Treelite v4/v5 JSON (matching Treelite's dump_as_json schema, with lossless 1-way
 *    CatCTR / FeaturePool-freq / 1-term ObliquePool elimination when exact, vector leaves,
 *    and complete falcata_preprocessing tables when pools/oblique splits remain)
 *  - ONNX protobuf binary (.onnx, IR v8, opset 18 + ai.onnx.ml v3) compiling CatCTRPool,
 *    FeaturePool, ObliquePool, sparse oblique tree splits (double precision), truncated
 *    native categorical splits, exact MissingType::Zero intervals, vector leaves, and
 *    explicit output transforms into a standalone graph on raw float32[N, P_raw] inputs
 *  - PMML 4.4 XML (.pmml) with TransformationDictionary + MiningModel segmentation and
 *    explicit raw/transformed OutputFields (including multiclass softmax RegressionModel)
 *
 * All tree traversals use explicit heap stacks so arbitrarily deep trees (e.g. 20k-level
 * chains) never overflow the call stack.
 */

#include <Falcata/cat_ctr_pool.h>
#include <Falcata/feature_pool.h>
#include <Falcata/meta.h>
#include <Falcata/oblique_pool.h>
#include <Falcata/objective_function.h>
#include <Falcata/tree.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../objective/rmse_with_uncertainty_math.hpp"
#include "gbdt.h"

namespace Falcata {

namespace ModelExport {

namespace {

constexpr const char* kProducerName = "Falcata";
constexpr const char* kProducerVersion = "1.5";
constexpr size_t kMaxProtobufBytes = static_cast<size_t>(2147483647u);

std::string JsonQuote(const std::string& s) {
  static const char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (const char c : s) {
    const unsigned char u = static_cast<unsigned char>(c);
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(c);
    } else if (u < 0x20) {
      out += "\\u00";
      out.push_back(kHex[u >> 4]);
      out.push_back(kHex[u & 0xF]);
    } else {
      out.push_back(c);
    }
  }
  out.push_back('"');
  return out;
}

std::string XmlEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (const char c : s) {
    const unsigned char u = static_cast<unsigned char>(c);
    // Reject/strip illegal XML 1.0 control characters (keep \t=0x09, \n=0x0A, \r=0x0D).
    if (u < 0x20 && u != 0x09 && u != 0x0A && u != 0x0D) {
      out.push_back('_');
      continue;
    }
    switch (c) {
      case '&': out += "&amp;"; break;
      case '<': out += "&lt;"; break;
      case '>': out += "&gt;"; break;
      case '"': out += "&quot;"; break;
      case '\'': out += "&apos;"; break;
      default: out.push_back(c); break;
    }
  }
  return out;
}

std::string FormatDoubleStrict(double v, const char* context) {
  if (!std::isfinite(v)) {
    Log::Fatal("ModelExport (%s): cannot serialize non-finite floating-point value (%g).", context, v);
  }
  if (v == 0.0) {
    v = 0.0;  // canonicalize -0.0
  }
  std::stringstream oss;
  Common::C_stringstream(oss);
  oss << std::setprecision(17) << v;
  return oss.str();
}

// A split that only separates missing values has the threshold +inf, which JSON cannot hold: write the largest double.
// Only an input of +inf can tell the two apart.
std::string FormatThresholdJson(double thr, const char* context) {
  return FormatDoubleStrict(thr == std::numeric_limits<double>::infinity() ? std::numeric_limits<double>::max() : thr,
                            context);
}

// "field <= thr" and "field > thr" in PMML. Every value that is not missing is <= +inf.
std::string PmmlLessOrEqual(const std::string& fname, double thr) {
  if (thr == std::numeric_limits<double>::infinity()) {
    return "<SimplePredicate field=\"" + fname + "\" operator=\"isNotMissing\"/>";
  }
  return "<SimplePredicate field=\"" + fname + "\" operator=\"lessOrEqual\" value=\"" +
         FormatDoubleStrict(thr, "PMML threshold") + "\"/>";
}

std::string PmmlGreaterThan(const std::string& fname, double thr) {
  if (thr == std::numeric_limits<double>::infinity()) {
    return "<False/>";
  }
  return "<SimplePredicate field=\"" + fname + "\" operator=\"greaterThan\" value=\"" +
         FormatDoubleStrict(thr, "PMML threshold") + "\"/>";
}

// Compute the largest float32 <= thr so float32 BRANCH_LEQ matches double(x) <= thr
// for every float32 input x (avoids upward rounding across a real input value).
float DoubleToFloatLeqThreshold(double thr) {
  if (std::isnan(thr)) {
    Log::Fatal("ExportOnnx: encountered NaN split threshold.");
  }
  if (thr >= static_cast<double>(std::numeric_limits<float>::max())) {
    // an input of +inf goes left only if the threshold is +inf itself
    return std::isinf(thr) ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::max();
  }
  if (thr < -static_cast<double>(std::numeric_limits<float>::max())) {
    return -std::numeric_limits<float>::infinity();
  }
  float f = static_cast<float>(thr);
  if (static_cast<double>(f) > thr) {
    f = std::nextafter(f, -std::numeric_limits<float>::infinity());
  }
  return f;
}

// Compute clamped [start_model, end_model) range in 64-bit arithmetic.
std::pair<int, int> ClampIterRange(size_t num_models,
                                   int num_tree_per_iteration,
                                   int start_iteration,
                                   int num_iteration) {
  const int64_t total_models = static_cast<int64_t>(num_models);
  if (total_models <= 0 || num_tree_per_iteration <= 0) {
    return {0, 0};
  }
  const int64_t tpi = static_cast<int64_t>(num_tree_per_iteration);
  const int64_t total_iters = total_models / tpi;
  const int64_t s_iter = std::min<int64_t>(std::max<int64_t>(start_iteration, 0), total_iters);
  const int64_t start_m = std::min<int64_t>(s_iter * tpi, total_models);
  int64_t end_m = total_models;
  if (num_iteration > 0) {
    const int64_t e_iter = s_iter + static_cast<int64_t>(num_iteration);
    if (e_iter <= total_iters) {
      end_m = std::min<int64_t>(e_iter * tpi, total_models);
    }
  }
  end_m = std::max(start_m, end_m);
  return {static_cast<int>(start_m), static_cast<int>(end_m)};
}

// Deduplicated sparse oblique hyperplane key (with -0.0 canonicalized to +0.0).
struct ObliqueHyperplane {
  std::vector<int32_t> features;
  std::vector<double> weights;
  std::vector<double> imputes;

  void Canonicalize() {
    for (double& w : weights) {
      if (w == 0.0) w = 0.0;
    }
    for (double& imp : imputes) {
      if (imp == 0.0) imp = 0.0;
    }
  }

  bool operator==(const ObliqueHyperplane& o) const {
    return features == o.features && weights == o.weights && imputes == o.imputes;
  }
};

struct ObliqueHyperplaneHash {
  size_t operator()(const ObliqueHyperplane& h) const {
    size_t seed = h.features.size();
    for (size_t i = 0; i < h.features.size(); ++i) {
      seed ^= std::hash<int32_t>{}(h.features[i]) + 0x9e3779b9U + (seed << 6) + (seed >> 2);
      const double w = (h.weights[i] == 0.0) ? 0.0 : h.weights[i];
      const double imp = (h.imputes[i] == 0.0) ? 0.0 : h.imputes[i];
      uint64_t wb = 0, ib = 0;
      std::memcpy(&wb, &w, sizeof(wb));
      std::memcpy(&ib, &imp, sizeof(ib));
      seed ^= std::hash<uint64_t>{}(wb) + 0x9e3779b9U + (seed << 6) + (seed >> 2);
      seed ^= std::hash<uint64_t>{}(ib) + 0x9e3779b9U + (seed << 6) + (seed >> 2);
    }
    return seed;
  }
};

// Endian-portable little-endian byte helpers for protobuf raw_data / fixed32.
inline void AppendLE32(std::vector<char>* out, uint32_t v) {
  out->push_back(static_cast<char>(v & 0xFFu));
  out->push_back(static_cast<char>((v >> 8) & 0xFFu));
  out->push_back(static_cast<char>((v >> 16) & 0xFFu));
  out->push_back(static_cast<char>((v >> 24) & 0xFFu));
}

inline void AppendLE64(std::vector<char>* out, uint64_t v) {
  for (int s = 0; s < 64; s += 8) {
    out->push_back(static_cast<char>((v >> s) & 0xFFu));
  }
}

inline void AppendFloatLE(std::vector<char>* out, float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  AppendLE32(out, bits);
}

inline void AppendDoubleLE(std::vector<char>* out, double d) {
  uint64_t bits = 0;
  std::memcpy(&bits, &d, sizeof(bits));
  AppendLE64(out, bits);
}

// Minimal zero-dependency protobuf wire writer (endian-portable).
class ProtoWriter {
 public:
  void WriteVarint(uint64_t v) {
    while (v >= 0x80ULL) {
      buf_.push_back(static_cast<char>((v & 0x7FULL) | 0x80ULL));
      v >>= 7;
    }
    buf_.push_back(static_cast<char>(v));
  }

  void WriteTag(uint32_t field_number, uint32_t wire_type) {
    WriteVarint((static_cast<uint64_t>(field_number) << 3) | wire_type);
  }

  void WriteInt64(uint32_t field_number, int64_t v) {
    WriteTag(field_number, 0);
    WriteVarint(static_cast<uint64_t>(v));
  }

  void WriteInt32(uint32_t field_number, int32_t v) {
    WriteInt64(field_number, static_cast<int64_t>(v));
  }

  void WriteFloat(uint32_t field_number, float v) {
    WriteTag(field_number, 5);
    AppendFloatLE(&buf_, v);
  }

  void WriteBytes(uint32_t field_number, const void* data, size_t len) {
    WriteTag(field_number, 2);
    WriteVarint(static_cast<uint64_t>(len));
    if (len > 0) {
      const char* p = static_cast<const char*>(data);
      buf_.insert(buf_.end(), p, p + len);
    }
  }

  void WriteString(uint32_t field_number, const std::string& s) {
    WriteBytes(field_number, s.data(), s.size());
  }

  void WriteSubmessage(uint32_t field_number, const ProtoWriter& sub) {
    WriteBytes(field_number, sub.buf_.data(), sub.buf_.size());
  }

  void WritePackedInt64(uint32_t field_number, const std::vector<int64_t>& vals) {
    if (vals.empty()) return;
    ProtoWriter tmp;
    for (int64_t v : vals) {
      tmp.WriteVarint(static_cast<uint64_t>(v));
    }
    WriteSubmessage(field_number, tmp);
  }

  void WritePackedFloat(uint32_t field_number, const std::vector<float>& vals) {
    if (vals.empty()) return;
    std::vector<char> raw;
    raw.reserve(vals.size() * 4);
    for (float f : vals) AppendFloatLE(&raw, f);
    WriteBytes(field_number, raw.data(), raw.size());
  }

  size_t size() const { return buf_.size(); }
  std::vector<char> take() { return std::move(buf_); }

 private:
  std::vector<char> buf_;
};

// ONNX TensorProto DataType constants.
constexpr int32_t kOnnxFloat = 1;
constexpr int32_t kOnnxInt64 = 7;
constexpr int32_t kOnnxDouble = 11;

// ONNX AttributeProto AttributeType constants.
constexpr int32_t kAttrFloat = 1;
constexpr int32_t kAttrInt = 2;
constexpr int32_t kAttrString = 3;
constexpr int32_t kAttrFloats = 6;
constexpr int32_t kAttrInts = 7;
constexpr int32_t kAttrStrings = 8;

ProtoWriter MakeAttrFloat(const std::string& name, float v) {
  ProtoWriter w;
  w.WriteString(1, name);
  w.WriteFloat(2, v);
  w.WriteInt32(20, kAttrFloat);
  return w;
}

ProtoWriter MakeAttrInt(const std::string& name, int64_t v) {
  ProtoWriter w;
  w.WriteString(1, name);
  w.WriteInt64(3, v);
  w.WriteInt32(20, kAttrInt);
  return w;
}

ProtoWriter MakeAttrString(const std::string& name, const std::string& v) {
  ProtoWriter w;
  w.WriteString(1, name);
  w.WriteString(4, v);
  w.WriteInt32(20, kAttrString);
  return w;
}

ProtoWriter MakeAttrFloats(const std::string& name, const std::vector<float>& vals) {
  ProtoWriter w;
  w.WriteString(1, name);
  w.WritePackedFloat(7, vals);
  w.WriteInt32(20, kAttrFloats);
  return w;
}

ProtoWriter MakeAttrInts(const std::string& name, const std::vector<int64_t>& vals) {
  ProtoWriter w;
  w.WriteString(1, name);
  w.WritePackedInt64(8, vals);
  w.WriteInt32(20, kAttrInts);
  return w;
}

ProtoWriter MakeAttrStrings(const std::string& name, const std::vector<std::string>& vals) {
  ProtoWriter w;
  w.WriteString(1, name);
  for (const auto& s : vals) {
    w.WriteString(9, s);
  }
  w.WriteInt32(20, kAttrStrings);
  return w;
}

ProtoWriter MakeFloatTensor(const std::string& name,
                            const std::vector<int64_t>& dims,
                            const std::vector<float>& vals) {
  ProtoWriter w;
  w.WritePackedInt64(1, dims);
  w.WriteInt32(2, kOnnxFloat);
  w.WriteString(8, name);
  std::vector<char> raw;
  raw.reserve(vals.size() * 4);
  for (float f : vals) AppendFloatLE(&raw, f);
  w.WriteBytes(9, raw.data(), raw.size());
  return w;
}

ProtoWriter MakeDoubleTensor(const std::string& name,
                             const std::vector<int64_t>& dims,
                             const std::vector<double>& vals) {
  ProtoWriter w;
  w.WritePackedInt64(1, dims);
  w.WriteInt32(2, kOnnxDouble);
  w.WriteString(8, name);
  std::vector<char> raw;
  raw.reserve(vals.size() * 8);
  for (double d : vals) AppendDoubleLE(&raw, d);
  w.WriteBytes(9, raw.data(), raw.size());
  return w;
}

ProtoWriter MakeInt64Tensor(const std::string& name,
                            const std::vector<int64_t>& dims,
                            const std::vector<int64_t>& vals) {
  ProtoWriter w;
  w.WritePackedInt64(1, dims);
  w.WriteInt32(2, kOnnxInt64);
  w.WriteString(8, name);
  std::vector<char> raw;
  raw.reserve(vals.size() * 8);
  for (int64_t v : vals) AppendLE64(&raw, static_cast<uint64_t>(v));
  w.WriteBytes(9, raw.data(), raw.size());
  return w;
}

ProtoWriter MakeNode(const std::string& op_type,
                     const std::string& name,
                     const std::vector<std::string>& inputs,
                     const std::vector<std::string>& outputs,
                     const std::vector<ProtoWriter>& attrs = {},
                     const std::string& domain = "") {
  ProtoWriter w;
  for (const auto& in : inputs) w.WriteString(1, in);
  for (const auto& out : outputs) w.WriteString(2, out);
  w.WriteString(3, name);
  w.WriteString(4, op_type);
  for (const auto& a : attrs) w.WriteSubmessage(5, a);
  if (!domain.empty()) w.WriteString(7, domain);
  return w;
}

ProtoWriter MakeValueInfo2D(const std::string& name, int32_t elem_type, int64_t cols) {
  ProtoWriter dim0;
  dim0.WriteString(2, "N");
  ProtoWriter dim1;
  dim1.WriteInt64(1, cols);
  ProtoWriter shape;
  shape.WriteSubmessage(1, dim0);
  shape.WriteSubmessage(1, dim1);
  ProtoWriter tensor_type;
  tensor_type.WriteInt32(1, elem_type);
  tensor_type.WriteSubmessage(2, shape);
  ProtoWriter type_proto;
  type_proto.WriteSubmessage(1, tensor_type);
  ProtoWriter vi;
  vi.WriteString(1, name);
  vi.WriteSubmessage(2, type_proto);
  return vi;
}

struct OnnxGraphBuilder {
  std::vector<ProtoWriter> nodes;
  std::vector<ProtoWriter> initializers;
  int next_id = 0;

  std::string Fresh(const std::string& prefix) {
    return prefix + "_" + std::to_string(next_id++);
  }

  std::string AddFloatInit(const std::string& prefix,
                           const std::vector<int64_t>& dims,
                           const std::vector<float>& vals) {
    const std::string name = Fresh(prefix);
    initializers.push_back(MakeFloatTensor(name, dims, vals));
    return name;
  }

  // Rank-0 scalar float32 tensor (required by strict ONNX Clip schema).
  std::string AddFloatScalar(const std::string& prefix, float v) {
    return AddFloatInit(prefix, {}, {v});
  }

  std::string AddDoubleScalar(const std::string& prefix, double v) {
    const std::string name = Fresh(prefix);
    initializers.push_back(MakeDoubleTensor(name, {}, {v}));
    return name;
  }

  std::string AddInt64Init(const std::string& prefix,
                           const std::vector<int64_t>& dims,
                           const std::vector<int64_t>& vals) {
    const std::string name = Fresh(prefix);
    initializers.push_back(MakeInt64Tensor(name, dims, vals));
    return name;
  }

  std::string AddInt64Scalar(const std::string& prefix, int64_t v) {
    return AddInt64Init(prefix, {}, {v});
  }

  std::string AddUnary(const std::string& op, const std::string& in,
                       const std::vector<ProtoWriter>& attrs = {},
                       const std::string& domain = "") {
    const std::string out = Fresh(op);
    nodes.push_back(MakeNode(op, out + "_n", {in}, {out}, attrs, domain));
    return out;
  }

  std::string AddBinary(const std::string& op, const std::string& a, const std::string& b,
                        const std::vector<ProtoWriter>& attrs = {}) {
    const std::string out = Fresh(op);
    nodes.push_back(MakeNode(op, out + "_n", {a, b}, {out}, attrs));
    return out;
  }

  std::string AddWhere(const std::string& cond, const std::string& x, const std::string& y) {
    const std::string out = Fresh("Where");
    nodes.push_back(MakeNode("Where", out + "_n", {cond, x, y}, {out}));
    return out;
  }

  std::string GatherCol(const std::string& mat, int32_t col) {
    const std::string idx = AddInt64Init("col_idx", {1}, {static_cast<int64_t>(col)});
    return AddBinary("Gather", mat, idx, {MakeAttrInt("axis", 1)});
  }

  // Matches EmbeddedCatCTRPool::EncodeCatCode in double precision + int64 increment:
  // non-finite or <0 or floor(v+0.5) > 2147483646 -> 0, else int64(floor(v+0.5)) + 1.
  std::string EncodeCatCodeInt64(const std::string& col_f32) {
    const std::string vd = AddUnary("Cast", col_f32, {MakeAttrInt("to", kOnnxDouble)});
    const std::string is_nan = AddUnary("IsNaN", vd);
    const std::string is_inf = AddUnary("IsInf", vd);
    const std::string non_fin = AddBinary("Or", is_nan, is_inf);
    const std::string d_zero = AddDoubleScalar("d0", 0.0);
    const std::string d_half = AddDoubleScalar("d_half", 0.5);
    const std::string d_max = AddDoubleScalar("d_max", 2147483646.0);
    const std::string lt0 = AddBinary("Less", vd, d_zero);
    const std::string safe_v = AddWhere(AddBinary("Or", non_fin, lt0), d_zero, vd);
    const std::string rounded = AddUnary("Floor", AddBinary("Add", safe_v, d_half));
    const std::string gtmax = AddBinary("Greater", rounded, d_max);
    const std::string invalid = AddBinary("Or", AddBinary("Or", non_fin, lt0), gtmax);
    const std::string r_i64 = AddUnary("Cast", AddWhere(invalid, d_zero, rounded), {MakeAttrInt("to", kOnnxInt64)});
    const std::string i_zero = AddInt64Scalar("i0", 0);
    const std::string i_one = AddInt64Scalar("i1", 1);
    return AddWhere(invalid, i_zero, AddBinary("Add", r_i64, i_one));
  }

  // Matches Tree::CategoricalDecision truncation to int32:
  // out-of-range / NaN / Inf / int(x) < 0 -> -1.0f (guaranteed non-match for non-negative categories);
  // valid x in (-1.0, INT_MAX] -> float(trunc(x)) (e.g. -0.5 -> 0, 2.7 -> 2).
  std::string TruncateNativeCatCol(const std::string& col_f32) {
    const std::string vd = AddUnary("Cast", col_f32, {MakeAttrInt("to", kOnnxDouble)});
    const std::string non_fin = AddBinary("Or", AddUnary("IsNaN", vd), AddUnary("IsInf", vd));
    const std::string d_min = AddDoubleScalar("c_min", static_cast<double>(std::numeric_limits<int>::min()));
    const std::string d_max = AddDoubleScalar("c_max", static_cast<double>(std::numeric_limits<int>::max()));
    const std::string out_range = AddBinary("Or", AddBinary("Less", vd, d_min), AddBinary("Greater", vd, d_max));
    const std::string invalid = AddBinary("Or", non_fin, out_range);
    const std::string d_zero = AddDoubleScalar("d0", 0.0);
    const std::string safe_v = AddWhere(invalid, d_zero, vd);
    // C++ static_cast<int>(double) truncates toward zero: floor(x) for x >= 0, ceil(x) for x < 0.
    const std::string trunc_d = AddWhere(AddBinary("Less", safe_v, d_zero),
                                         AddUnary("Ceil", safe_v), AddUnary("Floor", safe_v));
    const std::string neg_int = AddBinary("Less", trunc_d, d_zero);
    const std::string bad = AddBinary("Or", invalid, neg_int);
    const std::string f_neg1 = AddFloatScalar("f_neg1", -1.0f);
    const std::string trunc_f = AddUnary("Cast", trunc_d, {MakeAttrInt("to", kOnnxFloat)});
    return AddWhere(bad, f_neg1, trunc_f);
  }

  // Matches EmbeddedFeaturePool quantile binning: non-finite -> 0, else 1 + count(v > edge_j).
  std::string EncodeQuantileBinInt64(const std::string& col_f32,
                                     const std::vector<float>& edges) {
    const std::string invalid = AddBinary("Or", AddUnary("IsNaN", col_f32), AddUnary("IsInf", col_f32));
    const std::string e_init = AddFloatInit("bin_edges", {1, static_cast<int64_t>(edges.size())}, edges);
    const std::string gt = AddBinary("Greater", col_f32, e_init);
    const std::string gt_i64 = AddUnary("Cast", gt, {MakeAttrInt("to", kOnnxInt64)});
    const std::string axes = AddInt64Init("axis1", {1}, {1});
    const std::string sum_i64 = AddBinary("ReduceSum", gt_i64, axes, {MakeAttrInt("keepdims", 1)});
    const std::string i_one = AddInt64Scalar("i1", 1);
    const std::string i_zero = AddInt64Scalar("i0", 0);
    return AddWhere(invalid, i_zero, AddBinary("Add", sum_i64, i_one));
  }

  std::string AddLabelEncoderInt64ToFloat(const std::string& keys_in,
                                          const std::vector<int64_t>& keys,
                                          const std::vector<float>& vals,
                                          float default_val) {
    const std::string out = Fresh("LabelEncoder");
    std::vector<ProtoWriter> attrs;
    if (!keys.empty()) {
      attrs.push_back(MakeAttrInts("keys_int64s", keys));
      attrs.push_back(MakeAttrFloats("values_floats", vals));
    } else {
      attrs.push_back(MakeAttrInts("keys_int64s", {-1}));
      attrs.push_back(MakeAttrFloats("values_floats", {default_val}));
    }
    attrs.push_back(MakeAttrFloat("default_float", default_val));
    nodes.push_back(MakeNode("LabelEncoder", out + "_n", {keys_in}, {out}, attrs, "ai.onnx.ml"));
    return out;
  }

  // Clamp finite values to [-max_abs, max_abs], turning non-finite values to NaN (matches ClampAbs + EvalInteractionOp).
  std::string ClampFiniteOrNaN(const std::string& x, const std::string& extra_non_fin,
                               const std::string& c_lo, const std::string& c_hi, const std::string& c_nan) {
    const std::string x_non_fin = AddBinary("Or", AddUnary("IsNaN", x), AddUnary("IsInf", x));
    const std::string non_fin = extra_non_fin.empty() ? x_non_fin : AddBinary("Or", x_non_fin, extra_non_fin);
    const std::string clipped = Fresh("Clip");
    nodes.push_back(MakeNode("Clip", clipped + "_n", {x, c_lo, c_hi}, {clipped}));
    return AddWhere(non_fin, c_nan, clipped);
  }

  std::string SignedLog1p(const std::string& x) {
    const std::string ax = AddUnary("Abs", x);
    const std::string c1 = AddFloatScalar("c1", 1.0f);
    const std::string lp = AddUnary("Log", AddBinary("Add", ax, c1));
    const std::string sgn = AddUnary("Sign", x);
    return AddBinary("Mul", sgn, lp);
  }
};

// Compute smoothed CTR mirroring EmbeddedCatCTRPool::ComputeSmoothedCTR (including prior > 1e100 guard).
inline double ComputeSmoothedCTRValue(double sum, double cnt, double prior, double global_prior) {
  if (prior > 1e100) {
    return global_prior;
  }
  return (sum + prior * global_prior) / (cnt + prior);
}

// 1-way pool elimination descriptors for Treelite JSON (using native float32 output semantics).
struct OneWayCatElim {
  int32_t raw_col = -1;
  // Sorted pairs (raw_cat_int, float32-rounded output_value).
  std::vector<std::pair<int32_t, float>> entries;
  float default_value = 0.0f;
  // Exact value for key 0 (NaN / negative / out-of-range); equals default_value if key 0 not in table.
  float key0_value = 0.0f;
};

struct OneWayAffineElim {
  int32_t raw_col = -1;
  float center = 0.0f;
  float scale = 1.0f;
  float weight = 1.0f;
};

}  // namespace

struct Exporter {
  static int32_t RawFeatureCount(const GBDT& gbdt) {
    if (gbdt.cat_ctr_pool_ != nullptr) {
      return gbdt.cat_ctr_pool_->num_raw_features;
    }
    if (gbdt.feature_pool_ != nullptr) {
      return gbdt.feature_pool_->num_input_features;
    }
    if (gbdt.oblique_pool_ != nullptr) {
      return gbdt.oblique_pool_->num_raw_features;
    }
    return gbdt.max_feature_idx_ + 1;
  }

  // Unpack categorical bitset for split node into sorted non-negative integer category IDs.
  static std::vector<int32_t> UnpackCatIds(const Tree& tree, int node) {
    const int cat_idx = static_cast<int>(tree.threshold_[static_cast<size_t>(node)]);
    const int start = tree.cat_boundaries_[static_cast<size_t>(cat_idx)];
    const int end = tree.cat_boundaries_[static_cast<size_t>(cat_idx + 1)];
    std::vector<int32_t> ids;
    for (int w = start; w < end; ++w) {
      uint32_t word = tree.cat_threshold_[static_cast<size_t>(w)];
      const int base = (w - start) * 32;
      while (word != 0u) {
        const uint32_t lsb = word & (~word + 1u);
        int bit = 0;
        uint32_t tmp = lsb;
        while (tmp > 1u) {
          tmp >>= 1;
          ++bit;
        }
        ids.push_back(base + bit);
        word ^= lsb;
      }
    }
    return ids;
  }

  static bool IsObliqueNode(const Tree& tree, int node) {
    return tree.num_oblique_ > 0 &&
           node >= 0 &&
           static_cast<size_t>(node) < tree.oblique_node_idx_.size() &&
           tree.oblique_node_idx_[static_cast<size_t>(node)] >= 0;
  }

  static ObliqueHyperplane ExtractObliqueHyperplane(const Tree& tree, int node) {
    ObliqueHyperplane h;
    const int ob_idx = tree.oblique_node_idx_[static_cast<size_t>(node)];
    const int start = tree.oblique_boundaries_[static_cast<size_t>(ob_idx)];
    const int end = tree.oblique_boundaries_[static_cast<size_t>(ob_idx + 1)];
    h.features.reserve(static_cast<size_t>(end - start));
    h.weights.reserve(static_cast<size_t>(end - start));
    h.imputes.reserve(static_cast<size_t>(end - start));
    for (int k = start; k < end; ++k) {
      h.features.push_back(tree.oblique_features_[static_cast<size_t>(k)]);
      h.weights.push_back(tree.oblique_weights_[static_cast<size_t>(k)]);
      h.imputes.push_back(tree.oblique_imputes_[static_cast<size_t>(k)]);
    }
    h.Canonicalize();
    return h;
  }

  static std::vector<ObliqueHyperplane> CollectObliqueHyperplanes(
      const std::vector<std::unique_ptr<Tree>>& models,
      int start_m, int end_m,
      std::unordered_map<ObliqueHyperplane, int32_t, ObliqueHyperplaneHash>* out_map) {
    std::vector<ObliqueHyperplane> list;
    out_map->clear();
    for (int m = start_m; m < end_m; ++m) {
      const Tree& t = *models[static_cast<size_t>(m)];
      if (t.num_oblique_ <= 0) continue;
      const int n_int = t.num_leaves_ - 1;
      for (int n = 0; n < n_int; ++n) {
        if (!IsObliqueNode(t, n)) continue;
        ObliqueHyperplane h = ExtractObliqueHyperplane(t, n);
        if (out_map->find(h) == out_map->end()) {
          const int32_t idx = static_cast<int32_t>(list.size());
          (*out_map)[h] = idx;
          list.push_back(std::move(h));
        }
      }
    }
    return list;
  }

  // Collect all distinct feature indices used in native categorical splits across [start_m, end_m).
  static std::vector<int32_t> CollectNativeCatSplitFeatures(
      const std::vector<std::unique_ptr<Tree>>& models, int start_m, int end_m) {
    std::unordered_set<int32_t> seen;
    std::vector<int32_t> cols;
    for (int m = start_m; m < end_m; ++m) {
      const Tree& t = *models[static_cast<size_t>(m)];
      const int n_int = t.num_leaves_ - 1;
      for (int n = 0; n < n_int; ++n) {
        if (!IsObliqueNode(t, n) && Tree::GetDecisionType(t.decision_type_[static_cast<size_t>(n)], kCategoricalMask)) {
          const int32_t f = t.split_feature_[static_cast<size_t>(n)];
          if (seen.insert(f).second) {
            cols.push_back(f);
          }
        }
      }
    }
    std::sort(cols.begin(), cols.end());
    return cols;
  }

  // Compute iterative post-order traversal of internal/leaf nodes for a Tree (stack-safe for 20k+ depth).
  static std::vector<int> PostOrderNodes(const Tree& tree) {
    const int root = (tree.num_leaves_ > 1) ? 0 : ~0;
    std::vector<int> order;
    order.reserve(static_cast<size_t>(2 * tree.num_leaves_ - 1));
    std::vector<std::pair<int, bool>> stack;
    stack.emplace_back(root, false);
    while (!stack.empty()) {
      const auto top = stack.back();
      stack.pop_back();
      if (top.first < 0 || top.second) {
        order.push_back(top.first);
      } else {
        stack.emplace_back(top.first, true);
        stack.emplace_back(tree.right_child_[static_cast<size_t>(top.first)], false);
        stack.emplace_back(tree.left_child_[static_cast<size_t>(top.first)], false);
      }
    }
    return order;
  }

  // Build maps of 1-way eliminable pool features -> raw columns (for Treelite pool expansion).
  static void BuildOneWayPoolElimMaps(
      const EmbeddedCatCTRPool* ctr,
      const EmbeddedFeaturePool* fp,
      const EmbeddedObliquePool* obq,
      std::unordered_map<int32_t, OneWayCatElim>* out_cat_elim,
      std::unordered_map<int32_t, OneWayAffineElim>* out_affine_elim) {
    out_cat_elim->clear();
    out_affine_elim->clear();

    if (ctr != nullptr) {
      int32_t col_cursor = ctr->num_raw_features;
      const int32_t n_priors = static_cast<int32_t>(ctr->priors.size());
      for (int32_t s = 0; s < ctr->num_specs; ++s) {
        const bool is_rsfc =
            !ctr->rsfc_spec_offsets.empty() &&
            ctr->rsfc_spec_offsets[static_cast<size_t>(s + 1)] > ctr->rsfc_spec_offsets[static_cast<size_t>(s)];
        const bool is_one_way = !is_rsfc && ctr->spec_col1[static_cast<size_t>(s)] < 0 &&
                                ctr->spec_col0[static_cast<size_t>(s)] >= 0;
        const int64_t lo = ctr->table_offsets[static_cast<size_t>(s)];
        const int64_t hi = ctr->table_offsets[static_cast<size_t>(s + 1)];
        const int32_t raw_c = ctr->spec_col0[static_cast<size_t>(s)];

        // Feature 0: log1p(count) rounded to float32 (matches ComputeCTRRowFloat).
        if (is_one_way) {
          OneWayCatElim e;
          e.raw_col = raw_c;
          e.default_value = 0.0f;
          e.key0_value = 0.0f;
          for (int64_t idx = lo; idx < hi; ++idx) {
            const uint64_t key = ctr->table_keys[static_cast<size_t>(idx)];
            const float val = std::log1p(ctr->table_counts[static_cast<size_t>(idx)]);
            if (key == 0ULL) {
              e.key0_value = val;
            } else {
              e.entries.emplace_back(static_cast<int32_t>(key - 1ULL), val);
            }
          }
          (*out_cat_elim)[col_cursor] = std::move(e);
        }
        ++col_cursor;

        // Features 1..num_targets*num_priors: smoothed target statistics rounded to float32.
        for (int32_t t = 0; t < ctr->num_targets; ++t) {
          const double g_prior =
              (ctr->num_targets == 1) ? ctr->global_prior : ctr->global_priors[static_cast<size_t>(t)];
          for (int32_t p = 0; p < n_priors; ++p) {
            if (is_one_way) {
              const double prior = ctr->priors[static_cast<size_t>(p)];
              OneWayCatElim e;
              e.raw_col = raw_c;
              e.default_value = static_cast<float>(g_prior);
              e.key0_value = e.default_value;
              for (int64_t idx = lo; idx < hi; ++idx) {
                const uint64_t key = ctr->table_keys[static_cast<size_t>(idx)];
                const double cnt = static_cast<double>(ctr->table_counts[static_cast<size_t>(idx)]);
                const double sum = static_cast<double>(
                    ctr->table_sums[static_cast<size_t>(idx) * static_cast<size_t>(ctr->num_targets) +
                                    static_cast<size_t>(t)]);
                const float val = static_cast<float>(ComputeSmoothedCTRValue(sum, cnt, prior, g_prior));
                if (key == 0ULL) {
                  e.key0_value = val;
                } else {
                  e.entries.emplace_back(static_cast<int32_t>(key - 1ULL), val);
                }
              }
              (*out_cat_elim)[col_cursor] = std::move(e);
            }
            ++col_cursor;
          }
        }
      }
    }

    if (fp != nullptr) {
      const int32_t freq_base = fp->num_input_features + fp->num_interactions +
                                fp->num_groupby * fp->gb_features_per_spec;
      const int32_t raw_limit = (ctr != nullptr) ? ctr->num_raw_features : fp->num_input_features;
      for (int32_t fi = 0; fi < fp->num_freq; ++fi) {
        const int32_t col = fp->freq_col[static_cast<size_t>(fi)];
        if (col >= 0 && col < raw_limit) {
          OneWayCatElim e;
          e.raw_col = col;
          e.default_value = 0.0f;
          e.key0_value = 0.0f;
          const int64_t lo = fp->freq_offsets[static_cast<size_t>(fi)];
          const int64_t hi = fp->freq_offsets[static_cast<size_t>(fi + 1)];
          for (int64_t idx = lo; idx < hi; ++idx) {
            const uint32_t key = fp->freq_keys[static_cast<size_t>(idx)];
            const float val = static_cast<float>(fp->freq_vals[static_cast<size_t>(idx)]);
            if (key == 0u) {
              e.key0_value = val;
            } else {
              e.entries.emplace_back(static_cast<int32_t>(key - 1u), val);
            }
          }
          (*out_cat_elim)[freq_base + fi] = std::move(e);
        }
      }
    }

    if (obq != nullptr && !obq->HasRankGauss()) {
      const int32_t raw_limit = (ctr != nullptr) ? ctr->num_raw_features
                                                 : ((fp != nullptr) ? fp->num_input_features : obq->num_raw_features);
      for (int32_t p = 0; p < obq->num_proj; ++p) {
        const int64_t lo = obq->proj_offsets[static_cast<size_t>(p)];
        const int64_t hi = obq->proj_offsets[static_cast<size_t>(p + 1)];
        if (hi - lo == 1) {
          const int32_t c = obq->proj_cols[static_cast<size_t>(lo)];
          const float w = static_cast<float>(obq->proj_weights[static_cast<size_t>(lo)]);
          const float sc = static_cast<float>(obq->scale[static_cast<size_t>(c)]);
          if (c >= 0 && c < raw_limit && std::fabs(w) > 0.0f && sc > 0.0f) {
            OneWayAffineElim a;
            a.raw_col = c;
            a.center = static_cast<float>(obq->center[static_cast<size_t>(c)]);
            a.scale = sc;
            a.weight = w;
            (*out_affine_elim)[obq->num_raw_features + p] = a;
          }
        }
      }
    }
  }

  // ---- Treelite v4/v5 JSON Export (exact dump_as_json schema) ----
  struct TlNode {
    int id = 0;
    bool is_leaf = false;
    int cleft = -1;
    int cright = -1;
    int32_t split_index = 0;
    bool default_left = false;
    bool is_categorical = false;
    double threshold = 0.0;
    std::string cmp_op = "<=";
    std::vector<int32_t> category_list;
    bool category_list_right_child = false;
    std::vector<double> leaf_values;
  };

  // Iterative post-order Treelite tree construction (zero recursion; safe for 20k-deep trees).
  static int BuildTreeliteTreeIterative(
      const Tree& tree,
      double leaf_scale,
      bool expand_pools,
      int32_t oblique_col_base,
      const std::unordered_map<ObliqueHyperplane, int32_t, ObliqueHyperplaneHash>& obq_map,
      const std::unordered_map<int32_t, OneWayCatElim>& cat_elim,
      const std::unordered_map<int32_t, OneWayAffineElim>& affine_elim,
      std::vector<TlNode>* out_nodes) {
    const auto post = PostOrderNodes(tree);
    std::vector<int> leaf_id_map(static_cast<size_t>(tree.num_leaves_), -1);
    std::vector<int> node_id_map(static_cast<size_t>(std::max(0, tree.num_leaves_ - 1)), -1);

    auto get_mapped = [&](int child) -> int {
      return (child < 0) ? leaf_id_map[static_cast<size_t>(~child)]
                         : node_id_map[static_cast<size_t>(child)];
    };

    int root_id = -1;
    for (int cur : post) {
      if (cur < 0) {
        const int leaf_idx = ~cur;
        TlNode ln;
        ln.id = static_cast<int>(out_nodes->size());
        ln.is_leaf = true;
        ln.leaf_values.resize(static_cast<size_t>(tree.leaf_value_dim_));
        for (int t = 0; t < tree.leaf_value_dim_; ++t) {
          ln.leaf_values[static_cast<size_t>(t)] = tree.LeafOutput(leaf_idx, t) * leaf_scale;
        }
        leaf_id_map[static_cast<size_t>(leaf_idx)] = ln.id;
        out_nodes->push_back(std::move(ln));
        root_id = leaf_id_map[static_cast<size_t>(leaf_idx)];
        continue;
      }

      const int left_id = get_mapped(tree.left_child_[static_cast<size_t>(cur)]);
      const int right_id = get_mapped(tree.right_child_[static_cast<size_t>(cur)]);
      int emitted_id = -1;

      if (IsObliqueNode(tree, cur)) {
        const ObliqueHyperplane h = ExtractObliqueHyperplane(tree, cur);
        const int32_t ob_idx = obq_map.at(h);
        TlNode n;
        n.id = static_cast<int>(out_nodes->size());
        n.cleft = left_id;
        n.cright = right_id;
        n.split_index = oblique_col_base + ob_idx;
        n.threshold = tree.threshold_[static_cast<size_t>(cur)];
        n.cmp_op = "<=";
        n.default_left = (0.0 <= n.threshold);
        emitted_id = n.id;
        out_nodes->push_back(std::move(n));
      } else {
        const int32_t feat = tree.split_feature_[static_cast<size_t>(cur)];
        const int8_t dt = tree.decision_type_[static_cast<size_t>(cur)];
        const bool is_cat = Tree::GetDecisionType(dt, kCategoricalMask);

        if (is_cat) {
          TlNode n;
          n.id = static_cast<int>(out_nodes->size());
          n.cleft = left_id;
          n.cright = right_id;
          n.split_index = feat;
          n.is_categorical = true;
          n.category_list = UnpackCatIds(tree, cur);
          n.category_list_right_child = false;
          n.default_left = false;
          emitted_id = n.id;
          out_nodes->push_back(std::move(n));
        } else {
          const double thr = tree.threshold_[static_cast<size_t>(cur)];
          const uint8_t mtype = Tree::GetMissingType(dt);
          const bool def_left = Tree::GetDecisionType(dt, kDefaultLeftMask);
          bool eliminated = false;

          if (expand_pools) {
            auto cit = cat_elim.find(feat);
            if (cit != cat_elim.end()) {
              const OneWayCatElim& e = cit->second;
              auto eval_goes_left = [&](float vf) -> bool {
                const double v = static_cast<double>(vf);
                if (mtype == MissingType::Zero && v >= -static_cast<double>(kZeroThreshold) &&
                    v <= static_cast<double>(kZeroThreshold)) {
                  return def_left;
                }
                return v <= thr;
              };
              const bool unseen_left = eval_goes_left(e.default_value);
              const bool key0_left = eval_goes_left(e.key0_value);
              // Only eliminate when key 0 (NaN/negative/out-of-range) routes identically to unseen categories!
              if (key0_left == unseen_left) {
                std::vector<int32_t> diff_cats;
                for (const auto& kv : e.entries) {
                  if (eval_goes_left(kv.second) != unseen_left) {
                    diff_cats.push_back(kv.first);
                  }
                }
                TlNode n;
                n.id = static_cast<int>(out_nodes->size());
                n.cleft = left_id;
                n.cright = right_id;
                n.split_index = e.raw_col;
                n.is_categorical = true;
                n.category_list = std::move(diff_cats);
                n.category_list_right_child = unseen_left;
                n.default_left = unseen_left;
                emitted_id = n.id;
                out_nodes->push_back(std::move(n));
                eliminated = true;
              }
            }

            if (!eliminated) {
              auto ait = affine_elim.find(feat);
              if (ait != affine_elim.end()) {
                const OneWayAffineElim& a = ait->second;
                const bool zero_mismatch = (mtype == MissingType::Zero) && (def_left != (0.0 <= thr));
                if (!zero_mismatch) {
                  // Find exact float32 decision boundary matching w * ((x - center) / scale) <= thr.
                  auto eval_proj_left = [&](float xf) -> bool {
                    const float p = a.weight * ((xf - a.center) / a.scale);
                    return static_cast<double>(p) <= thr;
                  };
                  const double est = static_cast<double>(a.center) +
                                     static_cast<double>(a.scale) * (thr / static_cast<double>(a.weight));
                  if (std::isfinite(est) &&
                      std::fabs(est) < static_cast<double>(std::numeric_limits<float>::max()) * 0.5) {
                    float f_thr = static_cast<float>(est);
                    // Adjust by up to 4 float32 ULPs so the float32 boundary is exact.
                    if (a.weight > 0.0f) {
                      for (int step = 0; step < 4 && !eval_proj_left(f_thr); ++step) {
                        f_thr = std::nextafter(f_thr, -std::numeric_limits<float>::infinity());
                      }
                      for (int step = 0; step < 4 &&
                           eval_proj_left(std::nextafter(f_thr, std::numeric_limits<float>::infinity())); ++step) {
                        f_thr = std::nextafter(f_thr, std::numeric_limits<float>::infinity());
                      }
                      // Set threshold midway between f_thr and nextafter(f_thr, +inf) in double so float32 inputs match.
                      const float f_next = std::nextafter(f_thr, std::numeric_limits<float>::infinity());
                      const double exact_thr = 0.5 * (static_cast<double>(f_thr) + static_cast<double>(f_next));
                      TlNode n;
                      n.id = static_cast<int>(out_nodes->size());
                      n.split_index = a.raw_col;
                      n.threshold = exact_thr;
                      n.cleft = left_id;
                      n.cright = right_id;
                      n.cmp_op = "<=";
                      n.default_left = (mtype == MissingType::Zero) ? def_left : (0.0 <= thr);
                      emitted_id = n.id;
                      out_nodes->push_back(std::move(n));
                      eliminated = true;
                    } else {
                      for (int step = 0; step < 4 && !eval_proj_left(f_thr); ++step) {
                        f_thr = std::nextafter(f_thr, std::numeric_limits<float>::infinity());
                      }
                      for (int step = 0; step < 4 &&
                           eval_proj_left(std::nextafter(f_thr, -std::numeric_limits<float>::infinity())); ++step) {
                        f_thr = std::nextafter(f_thr, -std::numeric_limits<float>::infinity());
                      }
                      const float f_prev = std::nextafter(f_thr, -std::numeric_limits<float>::infinity());
                      const double exact_thr = 0.5 * (static_cast<double>(f_prev) + static_cast<double>(f_thr));
                      TlNode n;
                      n.id = static_cast<int>(out_nodes->size());
                      n.split_index = a.raw_col;
                      n.threshold = exact_thr;
                      n.cleft = right_id;
                      n.cright = left_id;
                      n.cmp_op = "<";
                      n.default_left = !((mtype == MissingType::Zero) ? def_left : (0.0 <= thr));
                      emitted_id = n.id;
                      out_nodes->push_back(std::move(n));
                      eliminated = true;
                    }
                  }
                }
              }
            }
          }

          if (!eliminated) {
            const double eps = static_cast<double>(kZeroThreshold);
            const bool nan_goes_left = (mtype == MissingType::NaN || mtype == MissingType::Zero)
                                           ? def_left
                                           : (0.0 <= thr);
            const bool zero_override = (mtype == MissingType::Zero) && (def_left != (0.0 <= thr));
            if (!zero_override) {
              TlNode n;
              n.id = static_cast<int>(out_nodes->size());
              n.cleft = left_id;
              n.cright = right_id;
              n.split_index = feat;
              n.threshold = thr;
              n.cmp_op = "<=";
              n.default_left = nan_goes_left;
              emitted_id = n.id;
              out_nodes->push_back(std::move(n));
            } else if (thr >= 0.0 && !def_left) {
              // Tree::IsZero(x) is inclusive [-eps, +eps]:
              // x < -eps -> left; else (x <= +eps -> right; else (x <= thr -> left else right)).
              TlNode n_thr;
              n_thr.id = static_cast<int>(out_nodes->size());
              n_thr.cleft = left_id;
              n_thr.cright = right_id;
              n_thr.split_index = feat;
              n_thr.threshold = thr;
              n_thr.cmp_op = "<=";
              n_thr.default_left = false;
              const int thr_id = n_thr.id;
              out_nodes->push_back(std::move(n_thr));

              TlNode n_pos;
              n_pos.id = static_cast<int>(out_nodes->size());
              n_pos.cleft = right_id;
              n_pos.cright = thr_id;
              n_pos.split_index = feat;
              n_pos.threshold = eps;
              n_pos.cmp_op = "<=";
              n_pos.default_left = true;
              const int pos_id = n_pos.id;
              out_nodes->push_back(std::move(n_pos));

              TlNode n_neg;
              n_neg.id = static_cast<int>(out_nodes->size());
              n_neg.cleft = left_id;
              n_neg.cright = pos_id;
              n_neg.split_index = feat;
              n_neg.threshold = -eps;
              n_neg.cmp_op = "<";
              n_neg.default_left = false;
              emitted_id = n_neg.id;
              out_nodes->push_back(std::move(n_neg));
            } else {
              // thr < 0.0 && def_left:
              // x <= thr -> left; else (x < -eps -> right; else (x <= +eps -> left else right)).
              TlNode n_pos;
              n_pos.id = static_cast<int>(out_nodes->size());
              n_pos.cleft = left_id;
              n_pos.cright = right_id;
              n_pos.split_index = feat;
              n_pos.threshold = eps;
              n_pos.cmp_op = "<=";
              n_pos.default_left = true;
              const int pos_id = n_pos.id;
              out_nodes->push_back(std::move(n_pos));

              TlNode n_neg;
              n_neg.id = static_cast<int>(out_nodes->size());
              n_neg.cleft = right_id;
              n_neg.cright = pos_id;
              n_neg.split_index = feat;
              n_neg.threshold = -eps;
              n_neg.cmp_op = "<";
              n_neg.default_left = false;
              const int neg_id = n_neg.id;
              out_nodes->push_back(std::move(n_neg));

              TlNode n_thr;
              n_thr.id = static_cast<int>(out_nodes->size());
              n_thr.cleft = left_id;
              n_thr.cright = neg_id;
              n_thr.split_index = feat;
              n_thr.threshold = thr;
              n_thr.cmp_op = "<=";
              n_thr.default_left = true;
              emitted_id = n_thr.id;
              out_nodes->push_back(std::move(n_thr));
            }
          }
        }
      }

      node_id_map[static_cast<size_t>(cur)] = emitted_id;
      root_id = emitted_id;
    }
    return root_id;
  }

  // Renumber Treelite nodes root-first (node 0 = root), duplicating shared subtrees so
  // every tree is a strict tree (no DAG sharing inside Treelite JSON).
  static std::vector<TlNode> ReorderStrictTreeRootFirst(const std::vector<TlNode>& raw, int root_id) {
    std::vector<TlNode> res;
    res.reserve(raw.size());
    struct Frame {
      int orig_id;
      int new_id;
    };
    res.push_back(raw[static_cast<size_t>(root_id)]);
    res[0].id = 0;
    std::vector<Frame> stack = {{root_id, 0}};
    while (!stack.empty()) {
      const Frame fr = stack.back();
      stack.pop_back();
      const TlNode& orig = raw[static_cast<size_t>(fr.orig_id)];
      if (orig.is_leaf) continue;
      const int left_new = static_cast<int>(res.size());
      res.push_back(raw[static_cast<size_t>(orig.cleft)]);
      res[static_cast<size_t>(left_new)].id = left_new;
      const int right_new = static_cast<int>(res.size());
      res.push_back(raw[static_cast<size_t>(orig.cright)]);
      res[static_cast<size_t>(right_new)].id = right_new;
      res[static_cast<size_t>(fr.new_id)].cleft = left_new;
      res[static_cast<size_t>(fr.new_id)].cright = right_new;
      stack.push_back({orig.cright, right_new});
      stack.push_back({orig.cleft, left_new});
    }
    return res;
  }

  static void WritePreprocessingJson(
      std::stringstream* oss,
      int32_t num_raw_features,
      const EmbeddedCatCTRPool* ctr,
      const EmbeddedFeaturePool* fp,
      const EmbeddedObliquePool* obq,
      const std::vector<ObliqueHyperplane>& obq_splits,
      int32_t obq_split_base) {
    auto write_dvec = [&](const std::vector<double>& v) {
      *oss << "[";
      for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) *oss << ",";
        *oss << FormatDoubleStrict(v[i], "Treelite preprocessing");
      }
      *oss << "]";
    };
    auto write_fvec = [&](const std::vector<float>& v) {
      *oss << "[";
      for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) *oss << ",";
        *oss << FormatDoubleStrict(static_cast<double>(v[i]), "Treelite preprocessing");
      }
      *oss << "]";
    };
    auto write_ivec = [&](const auto& v) {
      *oss << "[";
      for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) *oss << ",";
        *oss << v[i];
      }
      *oss << "]";
    };

    *oss << ",\"falcata_preprocessing\":{";
    *oss << "\"num_raw_features\":" << num_raw_features;
    if (ctr != nullptr) {
      *oss << ",\"cat_ctr_pool\":{"
           << "\"num_raw_features\":" << ctr->num_raw_features
           << ",\"num_ctr_features\":" << ctr->num_ctr_features
           << ",\"num_targets\":" << ctr->num_targets
           << ",\"num_specs\":" << ctr->num_specs
           << ",\"has_rsfc\":" << (ctr->HasRSFC() ? "true" : "false")
           << ",\"global_priors\":";
      if (ctr->num_targets == 1) {
        write_dvec({ctr->global_prior});
      } else {
        write_dvec(ctr->global_priors);
      }
      *oss << ",\"priors\":";
      write_dvec(ctr->priors);
      *oss << ",\"spec_col0\":";
      write_ivec(ctr->spec_col0);
      *oss << ",\"spec_col1\":";
      write_ivec(ctr->spec_col1);
      *oss << ",\"table_offsets\":";
      write_ivec(ctr->table_offsets);
      *oss << ",\"table_keys\":";
      write_ivec(ctr->table_keys);
      *oss << ",\"table_counts\":";
      write_fvec(ctr->table_counts);
      *oss << ",\"table_sums\":";
      write_fvec(ctr->table_sums);
      if (ctr->HasRSFC()) {
        *oss << ",\"rsfc_spec_offsets\":";
        write_ivec(ctr->rsfc_spec_offsets);
        *oss << ",\"rsfc_spec_cols\":";
        write_ivec(ctr->rsfc_spec_cols);
        *oss << ",\"col_bin_offsets\":";
        write_ivec(ctr->col_bin_offsets);
        *oss << ",\"col_bin_edges\":";
        write_dvec(ctr->col_bin_edges);
      }
      *oss << "}";
    }
    if (fp != nullptr) {
      *oss << ",\"feature_pool\":{"
           << "\"num_input_features\":" << fp->num_input_features
           << ",\"num_generated_features\":" << fp->num_generated_features
           << ",\"gb_features_per_spec\":" << fp->gb_features_per_spec
           << ",\"inter_col0\":";
      write_ivec(fp->inter_col0);
      *oss << ",\"inter_col1\":";
      write_ivec(fp->inter_col1);
      *oss << ",\"inter_op\":";
      write_ivec(fp->inter_op);
      *oss << ",\"gb_cat_col\":";
      write_ivec(fp->gb_cat_col);
      *oss << ",\"gb_num_col\":";
      write_ivec(fp->gb_num_col);
      *oss << ",\"gb_global_mean\":";
      write_dvec(fp->gb_global_mean);
      *oss << ",\"gb_global_std\":";
      write_dvec(fp->gb_global_std);
      *oss << ",\"gb_table_offsets\":";
      write_ivec(fp->gb_table_offsets);
      *oss << ",\"gb_table_keys\":";
      write_ivec(fp->gb_table_keys);
      *oss << ",\"gb_table_mean\":";
      write_dvec(fp->gb_table_mean);
      *oss << ",\"gb_table_std\":";
      write_dvec(fp->gb_table_std);
      *oss << ",\"gb_bin_offsets\":";
      write_ivec(fp->gb_bin_offsets);
      *oss << ",\"gb_bin_edges\":";
      write_dvec(fp->gb_bin_edges);
      *oss << ",\"freq_col\":";
      write_ivec(fp->freq_col);
      *oss << ",\"freq_offsets\":";
      write_ivec(fp->freq_offsets);
      *oss << ",\"freq_keys\":";
      write_ivec(fp->freq_keys);
      *oss << ",\"freq_vals\":";
      write_dvec(fp->freq_vals);
      *oss << ",\"num_row_stats\":" << fp->num_row_stats
           << ",\"svd_rank\":" << fp->svd_rank
           << "}";
    }
    if (obq != nullptr) {
      *oss << ",\"oblique_pool\":{"
           << "\"num_raw_features\":" << obq->num_raw_features
           << ",\"num_proj\":" << obq->num_proj
           << ",\"na_summary_blocks\":" << obq->na_summary_blocks
           << ",\"na_raw_limit\":" << obq->EffectiveNaRawLimit()
           << ",\"has_rank_gauss\":" << (obq->HasRankGauss() ? "true" : "false")
           << ",\"center\":";
      write_dvec(obq->center);
      *oss << ",\"scale\":";
      write_dvec(obq->scale);
      if (obq->HasRankGauss()) {
        *oss << ",\"rg_offsets\":";
        write_ivec(obq->rg_offsets);
        *oss << ",\"rg_knots_x\":";
        write_dvec(obq->rg_knots_x);
        *oss << ",\"rg_knots_z\":";
        write_dvec(obq->rg_knots_z);
      }
      *oss << ",\"projections\":[";
      for (int32_t p = 0; p < obq->num_proj; ++p) {
        if (p > 0) *oss << ",";
        const int64_t lo = obq->proj_offsets[static_cast<size_t>(p)];
        const int64_t hi = obq->proj_offsets[static_cast<size_t>(p + 1)];
        *oss << "{\"output_col\":" << (obq->num_raw_features + p) << ",\"cols\":[";
        for (int64_t k = lo; k < hi; ++k) {
          if (k > lo) *oss << ",";
          *oss << obq->proj_cols[static_cast<size_t>(k)];
        }
        *oss << "],\"weights\":[";
        for (int64_t k = lo; k < hi; ++k) {
          if (k > lo) *oss << ",";
          *oss << FormatDoubleStrict(obq->proj_weights[static_cast<size_t>(k)], "Treelite oblique_pool");
        }
        *oss << "]}";
      }
      *oss << "]}";
    }
    if (!obq_splits.empty()) {
      *oss << ",\"oblique_splits\":[";
      for (size_t i = 0; i < obq_splits.size(); ++i) {
        if (i > 0) *oss << ",";
        const auto& h = obq_splits[i];
        *oss << "{\"output_col\":" << (obq_split_base + static_cast<int32_t>(i)) << ",\"features\":";
        write_ivec(h.features);
        *oss << ",\"weights\":";
        write_dvec(h.weights);
        *oss << ",\"imputes\":";
        write_dvec(h.imputes);
        *oss << "}";
      }
      *oss << "]";
    }
    *oss << "}";
  }

  static std::string ExportTreeliteJson(const GBDT& gbdt,
                                        int start_iteration,
                                        int num_iteration,
                                        bool expand_pools,
                                        bool raw_score) {
    gbdt.FlushLazyShrinkage();
    if (gbdt.linear_tree_) {
      Log::Fatal("ExportTreeliteJson does not support linear_tree=true models (Treelite only supports constant leaves).");
    }
    const auto range = ClampIterRange(gbdt.models_.size(), gbdt.num_tree_per_iteration_,
                                      start_iteration, num_iteration);
    const int start_m = range.first;
    const int end_m = range.second;
    if (end_m <= start_m) {
      Log::Fatal("ExportTreeliteJson: model has no trees in the requested iteration range.");
    }

    const int32_t num_aug_features = gbdt.max_feature_idx_ + 1;
    const int32_t num_raw_features = RawFeatureCount(gbdt);
    const bool has_pools = (gbdt.cat_ctr_pool_ != nullptr || gbdt.feature_pool_ != nullptr ||
                            gbdt.oblique_pool_ != nullptr);

    std::unordered_map<ObliqueHyperplane, int32_t, ObliqueHyperplaneHash> obq_map;
    const auto obq_splits = CollectObliqueHyperplanes(gbdt.models_, start_m, end_m, &obq_map);
    const int32_t total_expanded_features = num_aug_features + static_cast<int32_t>(obq_splits.size());

    std::unordered_map<int32_t, OneWayCatElim> cat_elim;
    std::unordered_map<int32_t, OneWayAffineElim> affine_elim;
    if (expand_pools && has_pools) {
      BuildOneWayPoolElimMaps(gbdt.cat_ctr_pool_.get(), gbdt.feature_pool_.get(),
                              gbdt.oblique_pool_.get(), &cat_elim, &affine_elim);
    }

    const int num_iters = (end_m - start_m) / gbdt.num_tree_per_iteration_;
    const double leaf_scale = (!raw_score && gbdt.average_output_ && num_iters > 0)
                                  ? (1.0 / static_cast<double>(num_iters))
                                  : 1.0;

    std::vector<std::vector<TlNode>> tl_trees;
    tl_trees.reserve(static_cast<size_t>(end_m - start_m));
    bool any_non_raw_feature_used = false;
    for (int m = start_m; m < end_m; ++m) {
      const Tree& t = *gbdt.models_[static_cast<size_t>(m)];
      if (t.is_linear_) {
        Log::Fatal("ExportTreeliteJson does not support linear_tree models.");
      }
      std::vector<TlNode> raw_nodes;
      const int root_id = BuildTreeliteTreeIterative(
          t, leaf_scale, expand_pools, num_aug_features, obq_map, cat_elim, affine_elim, &raw_nodes);
      auto ordered = ReorderStrictTreeRootFirst(raw_nodes, root_id);
      for (const auto& n : ordered) {
        if (!n.is_leaf && n.split_index >= num_raw_features) {
          any_non_raw_feature_used = true;
        }
      }
      tl_trees.push_back(std::move(ordered));
    }

    const bool fully_eliminated = expand_pools && !any_non_raw_feature_used && obq_splits.empty();
    const int32_t exported_num_features =
        fully_eliminated ? num_raw_features : total_expanded_features;

    const bool is_vec_leaf = gbdt.vector_leaf_mode_ || gbdt.leaf_value_dim_ > 1;
    const int n_outputs = is_vec_leaf ? gbdt.leaf_value_dim_ : gbdt.num_tree_per_iteration_;
    const auto transform = (!raw_score && gbdt.objective_function_ != nullptr)
                               ? gbdt.objective_function_->DescribeOutputTransform()
                               : ObjectiveFunction::OutputTransform{ObjectiveFunction::OutputTransformKind::kNone, 1.0};

    std::string task_type = "kRegressor";
    std::string postprocessor = "identity";
    double sigmoid_alpha = 1.0;
    if (!raw_score) {
      switch (transform.kind) {
        case ObjectiveFunction::OutputTransformKind::kNone:
          postprocessor = "identity";
          break;
        case ObjectiveFunction::OutputTransformKind::kSigmoid:
          sigmoid_alpha = transform.param;
          if (n_outputs == 1) {
            task_type = "kBinaryClf";
            postprocessor = "sigmoid";
          } else {
            task_type = "kMultiClf";
            postprocessor = "multiclass_ova";
          }
          break;
        case ObjectiveFunction::OutputTransformKind::kSoftmax:
          task_type = "kMultiClf";
          postprocessor = "softmax";
          break;
        case ObjectiveFunction::OutputTransformKind::kExp:
          postprocessor = "exponential";
          break;
        case ObjectiveFunction::OutputTransformKind::kRegSqrt:
          postprocessor = "signed_square";
          break;
        case ObjectiveFunction::OutputTransformKind::kSoftplus:
          postprocessor = "logarithm_one_plus_exp";
          break;
        default:
          Log::Fatal("ExportTreeliteJson: output transform for objective '%s' is not natively supported by Treelite; "
                     "pass raw_score=True to export raw margins.",
                     gbdt.objective_function_ != nullptr ? gbdt.objective_function_->ToString().c_str() : "unknown");
      }
    }

    const bool is_multiclf = (task_type == "kMultiClf");
    const int tl_num_target = is_multiclf ? 1 : n_outputs;
    const int lv_rows = is_vec_leaf ? (is_multiclf ? 1 : n_outputs) : 1;
    const int lv_cols = is_vec_leaf ? (is_multiclf ? n_outputs : 1) : 1;

    std::vector<int> target_ids(tl_trees.size(), 0);
    std::vector<int> class_ids(tl_trees.size(), 0);
    for (size_t ti = 0; ti < tl_trees.size(); ++ti) {
      if (is_vec_leaf) {
        target_ids[ti] = is_multiclf ? 0 : -1;
        class_ids[ti] = is_multiclf ? -1 : 0;
      } else {
        const int slot = static_cast<int>(ti % static_cast<size_t>(gbdt.num_tree_per_iteration_));
        target_ids[ti] = is_multiclf ? 0 : slot;
        class_ids[ti] = is_multiclf ? slot : 0;
      }
    }

    const std::string attrs_json =
        std::string("{\"producer\":\"") + kProducerName + "\",\"pool_expanded\":" +
        (fully_eliminated ? "true" : "false") + "}";

    std::stringstream oss;
    Common::C_stringstream(oss);
    oss << "{";
    oss << "\"threshold_type\":\"float64\"";
    oss << ",\"leaf_output_type\":\"float64\"";
    oss << ",\"num_feature\":" << exported_num_features;
    oss << ",\"task_type\":" << JsonQuote(task_type);
    oss << ",\"average_tree_output\":false";
    oss << ",\"num_target\":" << tl_num_target;
    oss << ",\"num_class\":[";
    if (is_multiclf) {
      oss << n_outputs;
    } else {
      for (int t = 0; t < tl_num_target; ++t) {
        if (t > 0) oss << ",";
        oss << 1;
      }
    }
    oss << "]";
    oss << ",\"leaf_vector_shape\":[" << lv_rows << "," << lv_cols << "]";
    oss << ",\"target_id\":[";
    for (size_t i = 0; i < target_ids.size(); ++i) {
      if (i > 0) oss << ",";
      oss << target_ids[i];
    }
    oss << "]";
    oss << ",\"class_id\":[";
    for (size_t i = 0; i < class_ids.size(); ++i) {
      if (i > 0) oss << ",";
      oss << class_ids[i];
    }
    oss << "]";
    oss << ",\"postprocessor\":" << JsonQuote(postprocessor);
    oss << ",\"sigmoid_alpha\":" << FormatDoubleStrict(sigmoid_alpha, "Treelite sigmoid_alpha");
    oss << ",\"ratio_c\":1.0";
    oss << ",\"base_scores\":[";
    for (int t = 0; t < n_outputs; ++t) {
      if (t > 0) oss << ",";
      oss << "0.0";
    }
    oss << "]";
    oss << ",\"attributes\":" << JsonQuote(attrs_json);

    oss << ",\"trees\":[";
    for (size_t ti = 0; ti < tl_trees.size(); ++ti) {
      if (ti > 0) oss << ",";
      const auto& nodes = tl_trees[ti];
      bool has_cat = false;
      for (const auto& n : nodes) {
        if (n.is_categorical) {
          has_cat = true;
          break;
        }
      }
      oss << "{\"num_nodes\":" << nodes.size()
          << ",\"has_categorical_split\":" << (has_cat ? "true" : "false")
          << ",\"nodes\":[";
      for (size_t ni = 0; ni < nodes.size(); ++ni) {
        if (ni > 0) oss << ",";
        const TlNode& n = nodes[ni];
        oss << "{\"node_id\":" << n.id;
        if (n.is_leaf) {
          if (is_vec_leaf) {
            oss << ",\"leaf_value\":[";
            for (size_t d = 0; d < n.leaf_values.size(); ++d) {
              if (d > 0) oss << ",";
              oss << FormatDoubleStrict(n.leaf_values[d], "Treelite leaf_value");
            }
            oss << "]";
          } else {
            oss << ",\"leaf_value\":" << FormatDoubleStrict(n.leaf_values[0], "Treelite leaf_value");
          }
        } else {
          oss << ",\"split_feature_id\":" << n.split_index
              << ",\"default_left\":" << (n.default_left ? "true" : "false");
          if (n.is_categorical) {
            oss << ",\"node_type\":\"categorical_test_node\""
                << ",\"category_list_right_child\":" << (n.category_list_right_child ? "true" : "false")
                << ",\"category_list\":[";
            for (size_t ci = 0; ci < n.category_list.size(); ++ci) {
              if (ci > 0) oss << ",";
              oss << n.category_list[ci];
            }
            oss << "]";
          } else {
            oss << ",\"node_type\":\"numerical_test_node\""
                << ",\"comparison_op\":" << JsonQuote(n.cmp_op)
                << ",\"threshold\":" << FormatThresholdJson(n.threshold, "Treelite threshold");
          }
          oss << ",\"left_child\":" << n.cleft
              << ",\"right_child\":" << n.cright;
        }
        oss << "}";
      }
      oss << "]}";
    }
    oss << "]";

    if (!fully_eliminated && (has_pools || !obq_splits.empty())) {
      WritePreprocessingJson(&oss, num_raw_features, gbdt.cat_ctr_pool_.get(),
                             gbdt.feature_pool_.get(), gbdt.oblique_pool_.get(),
                             obq_splits, num_aug_features);
    }
    oss << "}";
    return oss.str();
  }

  // ---- ONNX Protobuf Export ----
  struct OnnxTreeArrays {
    std::vector<int64_t> nodes_treeids;
    std::vector<int64_t> nodes_nodeids;
    std::vector<int64_t> nodes_featureids;
    std::vector<std::string> nodes_modes;
    std::vector<float> nodes_values;
    std::vector<int64_t> nodes_truenodeids;
    std::vector<int64_t> nodes_falsenodeids;
    std::vector<int64_t> nodes_missing_value_tracks_true;
    std::vector<float> nodes_hitrates;

    std::vector<int64_t> target_treeids;
    std::vector<int64_t> target_nodeids;
    std::vector<int64_t> target_ids;
    std::vector<float> target_weights;
  };

  struct OnnxNodeTmp {
    bool is_leaf = false;
    int64_t feature_id = 0;
    std::string mode = "LEAF";
    float value = 0.0f;
    int true_idx = 0;
    int false_idx = 0;
    int64_t missing_tracks_true = 0;
    std::vector<float> leaf_weights;
  };

  // Iterative post-order ONNX tree construction (zero recursion; safe for 20k-deep trees).
  static int BuildOnnxTreeIterative(
      const Tree& tree,
      double leaf_scale,
      const std::unordered_map<int32_t, int32_t>& cat_trunc_col_map,
      const std::unordered_map<int, int32_t>& oblique_node_col_map,
      std::vector<OnnxNodeTmp>* out) {
    const auto post = PostOrderNodes(tree);
    std::vector<int> leaf_id_map(static_cast<size_t>(tree.num_leaves_), -1);
    std::vector<int> node_id_map(static_cast<size_t>(std::max(0, tree.num_leaves_ - 1)), -1);

    auto get_mapped = [&](int child) -> int {
      return (child < 0) ? leaf_id_map[static_cast<size_t>(~child)]
                         : node_id_map[static_cast<size_t>(child)];
    };

    int root_idx = -1;
    for (int cur : post) {
      if (cur < 0) {
        const int leaf_idx = ~cur;
        OnnxNodeTmp ln;
        ln.is_leaf = true;
        ln.mode = "LEAF";
        ln.leaf_weights.resize(static_cast<size_t>(tree.leaf_value_dim_));
        for (int t = 0; t < tree.leaf_value_dim_; ++t) {
          ln.leaf_weights[static_cast<size_t>(t)] = static_cast<float>(tree.LeafOutput(leaf_idx, t) * leaf_scale);
        }
        leaf_id_map[static_cast<size_t>(leaf_idx)] = static_cast<int>(out->size());
        out->push_back(std::move(ln));
        root_idx = leaf_id_map[static_cast<size_t>(leaf_idx)];
        continue;
      }

      const int left_idx = get_mapped(tree.left_child_[static_cast<size_t>(cur)]);
      const int right_idx = get_mapped(tree.right_child_[static_cast<size_t>(cur)]);
      int emitted_idx = -1;

      if (IsObliqueNode(tree, cur)) {
        // Double-precision predicate col holds 1.0f if acc_f64 <= thr_f64 else 0.0f;
        // test col > 0.5f <=> !(col <= 0.5f) so true_idx=right_idx, false_idx=left_idx.
        const int32_t pred_col = oblique_node_col_map.at(cur);
        OnnxNodeTmp n;
        n.feature_id = static_cast<int64_t>(pred_col);
        n.mode = "BRANCH_LEQ";
        n.value = 0.5f;
        n.true_idx = right_idx;
        n.false_idx = left_idx;
        n.missing_tracks_true = 1;
        emitted_idx = static_cast<int>(out->size());
        out->push_back(std::move(n));
      } else {
        const int32_t feat = tree.split_feature_[static_cast<size_t>(cur)];
        const int8_t dt = tree.decision_type_[static_cast<size_t>(cur)];
        const bool is_cat = Tree::GetDecisionType(dt, kCategoricalMask);

        if (is_cat) {
          const auto cats = UnpackCatIds(tree, cur);
          if (cats.empty()) {
            emitted_idx = right_idx;
          } else {
            const int32_t cat_col = cat_trunc_col_map.at(feat);
            int cur_else = right_idx;
            for (int i = static_cast<int>(cats.size()) - 1; i >= 0; --i) {
              OnnxNodeTmp n;
              n.feature_id = static_cast<int64_t>(cat_col);
              n.mode = "BRANCH_EQ";
              n.value = static_cast<float>(cats[static_cast<size_t>(i)]);
              n.true_idx = left_idx;
              n.false_idx = cur_else;
              n.missing_tracks_true = 0;
              out->push_back(std::move(n));
              cur_else = static_cast<int>(out->size()) - 1;
            }
            emitted_idx = cur_else;
          }
        } else {
          const double thr_d = tree.threshold_[static_cast<size_t>(cur)];
          const float thr = DoubleToFloatLeqThreshold(thr_d);
          const uint8_t mtype = Tree::GetMissingType(dt);
          const bool def_left = Tree::GetDecisionType(dt, kDefaultLeftMask);
          const int64_t nan_tracks_true =
              (mtype == MissingType::NaN || mtype == MissingType::Zero)
                  ? (def_left ? 1 : 0)
                  : ((0.0 <= thr_d) ? 1 : 0);
          const bool zero_override = (mtype == MissingType::Zero) && (def_left != (0.0 <= thr_d));
          if (!zero_override) {
            OnnxNodeTmp n;
            n.feature_id = static_cast<int64_t>(feat);
            n.mode = "BRANCH_LEQ";
            n.value = thr;
            n.true_idx = left_idx;
            n.false_idx = right_idx;
            n.missing_tracks_true = nan_tracks_true;
            emitted_idx = static_cast<int>(out->size());
            out->push_back(std::move(n));
          } else {
            // Exact inclusive interval [-kZeroThreshold, +kZeroThreshold] using BRANCH_LT on -eps and BRANCH_LEQ on +eps.
            const float eps = static_cast<float>(kZeroThreshold);
            if (thr_d >= 0.0 && !def_left) {
              OnnxNodeTmp n_thr;
              n_thr.feature_id = feat;
              n_thr.mode = "BRANCH_LEQ";
              n_thr.value = thr;
              n_thr.true_idx = left_idx;
              n_thr.false_idx = right_idx;
              n_thr.missing_tracks_true = 0;
              const int thr_id = static_cast<int>(out->size());
              out->push_back(std::move(n_thr));

              OnnxNodeTmp n_pos;
              n_pos.feature_id = feat;
              n_pos.mode = "BRANCH_LEQ";
              n_pos.value = eps;
              n_pos.true_idx = right_idx;
              n_pos.false_idx = thr_id;
              n_pos.missing_tracks_true = 1;
              const int pos_id = static_cast<int>(out->size());
              out->push_back(std::move(n_pos));

              OnnxNodeTmp n_neg;
              n_neg.feature_id = feat;
              n_neg.mode = "BRANCH_LT";
              n_neg.value = -eps;
              n_neg.true_idx = left_idx;
              n_neg.false_idx = pos_id;
              n_neg.missing_tracks_true = 0;
              emitted_idx = static_cast<int>(out->size());
              out->push_back(std::move(n_neg));
            } else {
              OnnxNodeTmp n_pos;
              n_pos.feature_id = feat;
              n_pos.mode = "BRANCH_LEQ";
              n_pos.value = eps;
              n_pos.true_idx = left_idx;
              n_pos.false_idx = right_idx;
              n_pos.missing_tracks_true = 1;
              const int pos_id = static_cast<int>(out->size());
              out->push_back(std::move(n_pos));

              OnnxNodeTmp n_neg;
              n_neg.feature_id = feat;
              n_neg.mode = "BRANCH_LT";
              n_neg.value = -eps;
              n_neg.true_idx = right_idx;
              n_neg.false_idx = pos_id;
              n_neg.missing_tracks_true = 0;
              const int neg_id = static_cast<int>(out->size());
              out->push_back(std::move(n_neg));

              OnnxNodeTmp n_thr;
              n_thr.feature_id = feat;
              n_thr.mode = "BRANCH_LEQ";
              n_thr.value = thr;
              n_thr.true_idx = left_idx;
              n_thr.false_idx = neg_id;
              n_thr.missing_tracks_true = 1;
              emitted_idx = static_cast<int>(out->size());
              out->push_back(std::move(n_thr));
            }
          }
        }
      }

      node_id_map[static_cast<size_t>(cur)] = emitted_idx;
      root_idx = emitted_idx;
    }
    return root_idx;
  }

  static void AppendOnnxTree(
      const std::vector<OnnxNodeTmp>& raw,
      int root_idx,
      int64_t tree_id,
      bool is_vec_leaf,
      int64_t scalar_target_id,
      OnnxTreeArrays* arr) {
    std::vector<int> old_to_new(raw.size(), -1);
    std::vector<int> order;
    order.reserve(raw.size());
    std::vector<int> stack = {root_idx};
    while (!stack.empty()) {
      const int cur = stack.back();
      stack.pop_back();
      if (old_to_new[static_cast<size_t>(cur)] >= 0) continue;
      old_to_new[static_cast<size_t>(cur)] = static_cast<int>(order.size());
      order.push_back(cur);
      const auto& n = raw[static_cast<size_t>(cur)];
      if (!n.is_leaf) {
        stack.push_back(n.false_idx);
        stack.push_back(n.true_idx);
      }
    }
    for (size_t nid = 0; nid < order.size(); ++nid) {
      const auto& n = raw[static_cast<size_t>(order[nid])];
      arr->nodes_treeids.push_back(tree_id);
      arr->nodes_nodeids.push_back(static_cast<int64_t>(nid));
      arr->nodes_featureids.push_back(n.is_leaf ? 0 : n.feature_id);
      arr->nodes_modes.push_back(n.mode);
      arr->nodes_values.push_back(n.is_leaf ? 0.0f : n.value);
      arr->nodes_truenodeids.push_back(n.is_leaf ? 0 : old_to_new[static_cast<size_t>(n.true_idx)]);
      arr->nodes_falsenodeids.push_back(n.is_leaf ? 0 : old_to_new[static_cast<size_t>(n.false_idx)]);
      arr->nodes_missing_value_tracks_true.push_back(n.is_leaf ? 0 : n.missing_tracks_true);
      arr->nodes_hitrates.push_back(1.0f);
      if (n.is_leaf) {
        if (is_vec_leaf) {
          for (size_t t = 0; t < n.leaf_weights.size(); ++t) {
            arr->target_treeids.push_back(tree_id);
            arr->target_nodeids.push_back(static_cast<int64_t>(nid));
            arr->target_ids.push_back(static_cast<int64_t>(t));
            arr->target_weights.push_back(n.leaf_weights[t]);
          }
        } else {
          arr->target_treeids.push_back(tree_id);
          arr->target_nodeids.push_back(static_cast<int64_t>(nid));
          arr->target_ids.push_back(scalar_target_id);
          arr->target_weights.push_back(n.leaf_weights[0]);
        }
      }
    }
  }

  static std::string EmitOnnxCatCTRPool(OnnxGraphBuilder* gb,
                                        const std::string& cur_in,
                                        const EmbeddedCatCTRPool& ctr) {
    if (ctr.HasRSFC()) {
      Log::Fatal("ExportOnnx does not yet support CatCTRPool v3 k-way RSFC hash specs.");
    }
    std::vector<std::string> concat_inputs = {cur_in};
    const int32_t n_priors = static_cast<int32_t>(ctr.priors.size());

    for (int32_t s = 0; s < ctr.num_specs; ++s) {
      const int32_t c0 = ctr.spec_col0[static_cast<size_t>(s)];
      const int32_t c1 = ctr.spec_col1[static_cast<size_t>(s)];
      const std::string k0 = gb->EncodeCatCodeInt64(gb->GatherCol(cur_in, c0));
      std::string key_i64 = k0;
      if (c1 >= 0) {
        const std::string k1 = gb->EncodeCatCodeInt64(gb->GatherCol(cur_in, c1));
        const std::string shift32 = gb->AddInt64Scalar("sh32", static_cast<int64_t>(1LL << 32));
        key_i64 = gb->AddBinary("Add", gb->AddBinary("Mul", k0, shift32), k1);
      }
      const int64_t lo = ctr.table_offsets[static_cast<size_t>(s)];
      const int64_t hi = ctr.table_offsets[static_cast<size_t>(s + 1)];
      std::vector<int64_t> keys;
      std::vector<float> log1p_counts;
      keys.reserve(static_cast<size_t>(hi - lo));
      log1p_counts.reserve(static_cast<size_t>(hi - lo));
      for (int64_t idx = lo; idx < hi; ++idx) {
        keys.push_back(static_cast<int64_t>(ctr.table_keys[static_cast<size_t>(idx)]));
        log1p_counts.push_back(std::log1p(ctr.table_counts[static_cast<size_t>(idx)]));
      }
      concat_inputs.push_back(gb->AddLabelEncoderInt64ToFloat(key_i64, keys, log1p_counts, 0.0f));

      for (int32_t t = 0; t < ctr.num_targets; ++t) {
        const double g_prior =
            (ctr.num_targets == 1) ? ctr.global_prior : ctr.global_priors[static_cast<size_t>(t)];
        for (int32_t p = 0; p < n_priors; ++p) {
          const double prior = ctr.priors[static_cast<size_t>(p)];
          std::vector<float> ctr_vals;
          ctr_vals.reserve(static_cast<size_t>(hi - lo));
          for (int64_t idx = lo; idx < hi; ++idx) {
            const double cnt = static_cast<double>(ctr.table_counts[static_cast<size_t>(idx)]);
            const double sum = static_cast<double>(
                ctr.table_sums[static_cast<size_t>(idx) * static_cast<size_t>(ctr.num_targets) +
                               static_cast<size_t>(t)]);
            ctr_vals.push_back(static_cast<float>(ComputeSmoothedCTRValue(sum, cnt, prior, g_prior)));
          }
          concat_inputs.push_back(
              gb->AddLabelEncoderInt64ToFloat(key_i64, keys, ctr_vals, static_cast<float>(g_prior)));
        }
      }
    }

    const std::string out = gb->Fresh("ConcatCTR");
    gb->nodes.push_back(MakeNode("Concat", out + "_n", concat_inputs, {out}, {MakeAttrInt("axis", 1)}));
    return out;
  }

  static std::string EmitOnnxFeaturePool(OnnxGraphBuilder* gb,
                                         const std::string& cur_in,
                                         const EmbeddedFeaturePool& fp) {
    if (fp.num_row_stats > 0 || fp.svd_rank > 0) {
      Log::Fatal("ExportOnnx does not yet support FeaturePool row_stats or sparse SVD blocks.");
    }
    std::vector<std::string> concat_inputs = {cur_in};
    const std::string c_eps = gb->AddFloatScalar("fp_eps", static_cast<float>(EmbeddedFeaturePool::kRatioEps));
    const std::string c_neg_eps = gb->AddFloatScalar("fp_neps", -static_cast<float>(EmbeddedFeaturePool::kRatioEps));
    const std::string c_z_eps = gb->AddFloatScalar("fp_zeps", static_cast<float>(EmbeddedFeaturePool::kZScoreEps));
    const std::string c_zero = gb->AddFloatScalar("fp_zero", 0.0f);
    const std::string c_lo = gb->AddFloatScalar("fp_lo", -static_cast<float>(EmbeddedFeaturePool::kMaxAbsValue));
    const std::string c_hi = gb->AddFloatScalar("fp_hi", static_cast<float>(EmbeddedFeaturePool::kMaxAbsValue));
    const std::string c_nan = gb->AddFloatScalar("fp_nan", std::numeric_limits<float>::quiet_NaN());

    // 1. Pairwise numeric interactions (ops 0..6), preserving NaN for any non-finite operand.
    for (int32_t i = 0; i < fp.num_interactions; ++i) {
      const std::string a = gb->GatherCol(cur_in, fp.inter_col0[static_cast<size_t>(i)]);
      const std::string b = gb->GatherCol(cur_in, fp.inter_col1[static_cast<size_t>(i)]);
      const std::string a_bad = gb->AddBinary("Or", gb->AddUnary("IsNaN", a), gb->AddUnary("IsInf", a));
      const std::string b_bad = gb->AddBinary("Or", gb->AddUnary("IsNaN", b), gb->AddUnary("IsInf", b));
      const std::string in_bad = gb->AddBinary("Or", a_bad, b_bad);
      const int32_t op = fp.inter_op[static_cast<size_t>(i)];
      std::string raw;
      if (op == EmbeddedFeaturePool::kOpDiff) {
        raw = gb->AddBinary("Sub", a, b);
      } else if (op == EmbeddedFeaturePool::kOpSum) {
        raw = gb->AddBinary("Add", a, b);
      } else if (op == EmbeddedFeaturePool::kOpProd) {
        raw = gb->AddBinary("Mul", a, b);
      } else if (op == EmbeddedFeaturePool::kOpRatio) {
        raw = gb->AddBinary("Div", a, gb->AddBinary("Add", gb->AddUnary("Abs", b), c_eps));
      } else if (op == EmbeddedFeaturePool::kOpSignedRatio) {
        const std::string off = gb->AddWhere(gb->AddBinary("Less", b, c_zero), c_neg_eps, c_eps);
        raw = gb->AddBinary("Div", a, gb->AddBinary("Add", b, off));
      } else if (op == EmbeddedFeaturePool::kOpNormDiff) {
        const std::string denom =
            gb->AddBinary("Add", gb->AddBinary("Add", gb->AddUnary("Abs", a), gb->AddUnary("Abs", b)), c_eps);
        raw = gb->AddBinary("Div", gb->AddBinary("Sub", a, b), denom);
      } else {
        raw = gb->AddBinary("Sub", gb->SignedLog1p(a), gb->SignedLog1p(b));
      }
      concat_inputs.push_back(gb->ClampFiniteOrNaN(raw, in_bad, c_lo, c_hi, c_nan));
    }

    // 2. Group-by aggregations (categorical or quantile-binned), preserving NaN for non-finite num_col.
    for (int32_t g = 0; g < fp.num_groupby; ++g) {
      const std::string cat_col = gb->GatherCol(cur_in, fp.gb_cat_col[static_cast<size_t>(g)]);
      const std::string num_col = gb->GatherCol(cur_in, fp.gb_num_col[static_cast<size_t>(g)]);
      const std::string num_bad = gb->AddBinary("Or", gb->AddUnary("IsNaN", num_col), gb->AddUnary("IsInf", num_col));
      std::string key_i64;
      const bool has_bins = !fp.gb_bin_offsets.empty() &&
                            fp.gb_bin_offsets[static_cast<size_t>(g + 1)] > fp.gb_bin_offsets[static_cast<size_t>(g)];
      if (has_bins) {
        const int64_t blo = fp.gb_bin_offsets[static_cast<size_t>(g)];
        const int64_t bhi = fp.gb_bin_offsets[static_cast<size_t>(g + 1)];
        std::vector<float> edges;
        edges.reserve(static_cast<size_t>(bhi - blo));
        for (int64_t k = blo; k < bhi; ++k) {
          edges.push_back(static_cast<float>(fp.gb_bin_edges[static_cast<size_t>(k)]));
        }
        key_i64 = gb->EncodeQuantileBinInt64(cat_col, edges);
      } else {
        key_i64 = gb->EncodeCatCodeInt64(cat_col);
      }

      const int64_t lo = fp.gb_table_offsets[static_cast<size_t>(g)];
      const int64_t hi = fp.gb_table_offsets[static_cast<size_t>(g + 1)];
      std::vector<int64_t> keys;
      std::vector<float> means, stds;
      keys.reserve(static_cast<size_t>(hi - lo));
      means.reserve(static_cast<size_t>(hi - lo));
      stds.reserve(static_cast<size_t>(hi - lo));
      for (int64_t idx = lo; idx < hi; ++idx) {
        keys.push_back(static_cast<int64_t>(fp.gb_table_keys[static_cast<size_t>(idx)]));
        means.push_back(static_cast<float>(EmbeddedFeaturePool::ClampAbs(fp.gb_table_mean[static_cast<size_t>(idx)])));
        stds.push_back(static_cast<float>(EmbeddedFeaturePool::ClampAbs(fp.gb_table_std[static_cast<size_t>(idx)])));
      }
      const std::string g_mean = gb->AddLabelEncoderInt64ToFloat(
          key_i64, keys, means,
          static_cast<float>(EmbeddedFeaturePool::ClampAbs(fp.gb_global_mean[static_cast<size_t>(g)])));
      const std::string g_std = gb->AddLabelEncoderInt64ToFloat(
          key_i64, keys, stds,
          static_cast<float>(EmbeddedFeaturePool::ClampAbs(fp.gb_global_std[static_cast<size_t>(g)])));
      const std::string diff = gb->AddBinary("Sub", num_col, g_mean);
      const std::string z_raw = gb->AddBinary("Div", diff, gb->AddBinary("Add", g_std, c_z_eps));
      concat_inputs.push_back(g_mean);
      concat_inputs.push_back(g_std);
      concat_inputs.push_back(gb->ClampFiniteOrNaN(z_raw, num_bad, c_lo, c_hi, c_nan));
      if (fp.gb_features_per_spec >= EmbeddedFeaturePool::kGroupByFeaturesV2) {
        concat_inputs.push_back(gb->ClampFiniteOrNaN(diff, num_bad, c_lo, c_hi, c_nan));
        const std::string r_den = gb->AddBinary("Add", gb->AddBinary("Add", gb->AddUnary("Abs", g_mean), g_std), c_eps);
        const std::string r_raw = gb->AddBinary("Div", num_col, r_den);
        concat_inputs.push_back(gb->ClampFiniteOrNaN(r_raw, num_bad, c_lo, c_hi, c_nan));
      }
    }

    // 3. Frequency encoding.
    for (int32_t fi = 0; fi < fp.num_freq; ++fi) {
      const std::string key_i64 = gb->EncodeCatCodeInt64(gb->GatherCol(cur_in, fp.freq_col[static_cast<size_t>(fi)]));
      const int64_t lo = fp.freq_offsets[static_cast<size_t>(fi)];
      const int64_t hi = fp.freq_offsets[static_cast<size_t>(fi + 1)];
      std::vector<int64_t> keys;
      std::vector<float> vals;
      keys.reserve(static_cast<size_t>(hi - lo));
      vals.reserve(static_cast<size_t>(hi - lo));
      for (int64_t idx = lo; idx < hi; ++idx) {
        keys.push_back(static_cast<int64_t>(fp.freq_keys[static_cast<size_t>(idx)]));
        vals.push_back(static_cast<float>(EmbeddedFeaturePool::ClampAbs(fp.freq_vals[static_cast<size_t>(idx)])));
      }
      concat_inputs.push_back(gb->AddLabelEncoderInt64ToFloat(key_i64, keys, vals, 0.0f));
    }

    const std::string out = gb->Fresh("ConcatFP");
    gb->nodes.push_back(MakeNode("Concat", out + "_n", concat_inputs, {out}, {MakeAttrInt("axis", 1)}));
    return out;
  }

  static std::string EmitOnnxObliquePool(OnnxGraphBuilder* gb,
                                         const std::string& cur_in,
                                         const EmbeddedObliquePool& obq) {
    if (obq.HasRankGauss()) {
      Log::Fatal("ExportOnnx does not yet support ObliquePool v2 RankGauss knot tables.");
    }
    std::vector<std::string> concat_inputs = {cur_in};
    const int32_t P = obq.num_raw_features;

    if (obq.num_proj > 0) {
      // Standardize each referenced column once using exact float32 division (matches ComputeProjectionsRow),
      // then accumulate sparse sums over proj_cols[lo..hi) so unreferenced Inf columns never cause Inf*0=NaN.
      const std::string c_zero = gb->AddFloatScalar("obq_zero", 0.0f);
      std::unordered_map<int32_t, std::string> std_col;
      auto get_std_col = [&](int32_t c) -> const std::string& {
        auto it = std_col.find(c);
        if (it != std_col.end()) return it->second;
        const std::string xc = gb->GatherCol(cur_in, c);
        const std::string c_ctr = gb->AddFloatScalar("obq_c", static_cast<float>(obq.center[static_cast<size_t>(c)]));
        const float sc = (obq.scale[static_cast<size_t>(c)] > 0.0)
                             ? static_cast<float>(obq.scale[static_cast<size_t>(c)])
                             : 1.0f;
        const std::string c_sc = gb->AddFloatScalar("obq_s", sc);
        const std::string z = gb->AddBinary("Div", gb->AddBinary("Sub", xc, c_ctr), c_sc);
        const std::string clean = gb->AddWhere(gb->AddUnary("IsNaN", xc), c_zero, z);
        return std_col.emplace(c, clean).first->second;
      };

      for (int32_t k = 0; k < obq.num_proj; ++k) {
        const int64_t lo = obq.proj_offsets[static_cast<size_t>(k)];
        const int64_t hi = obq.proj_offsets[static_cast<size_t>(k + 1)];
        std::string acc;
        for (int64_t t = lo; t < hi; ++t) {
          const int32_t c = obq.proj_cols[static_cast<size_t>(t)];
          const float w = static_cast<float>(obq.proj_weights[static_cast<size_t>(t)]);
          const std::string term = gb->AddBinary("Mul", get_std_col(c), gb->AddFloatScalar("obq_w", w));
          acc = acc.empty() ? term : gb->AddBinary("Add", acc, term);
        }
        if (acc.empty()) {
          const std::string x0 = gb->GatherCol(cur_in, 0);
          acc = gb->AddUnary("Cast", gb->AddBinary("Greater", x0, x0), {MakeAttrInt("to", kOnnxFloat)});
        }
        concat_inputs.push_back(acc);
      }
    }

    if (obq.na_summary_blocks > 0) {
      const int32_t lim = obq.EffectiveNaRawLimit();
      const int32_t B = obq.na_summary_blocks;
      std::vector<float> M(static_cast<size_t>(P) * static_cast<size_t>(1 + B), 0.0f);
      for (int32_t c = 0; c < lim; ++c) {
        M[static_cast<size_t>(c) * static_cast<size_t>(1 + B) + 0] = 1.0f;
        const int32_t blk = static_cast<int32_t>((static_cast<int64_t>(c) * B) / lim);
        M[static_cast<size_t>(c) * static_cast<size_t>(1 + B) + static_cast<size_t>(1 + blk)] = 1.0f;
      }
      const std::string is_nan_f = gb->AddUnary("Cast", gb->AddUnary("IsNaN", cur_in), {MakeAttrInt("to", kOnnxFloat)});
      const std::string m_init = gb->AddFloatInit("obq_na_M", {P, 1 + B}, M);
      concat_inputs.push_back(gb->AddBinary("MatMul", is_nan_f, m_init));
    }

    const std::string out = gb->Fresh("ConcatObq");
    gb->nodes.push_back(MakeNode("Concat", out + "_n", concat_inputs, {out}, {MakeAttrInt("axis", 1)}));
    return out;
  }

  static std::vector<char> ExportOnnx(const GBDT& gbdt,
                                      int start_iteration,
                                      int num_iteration,
                                      const std::string& model_name,
                                      bool raw_score) {
    gbdt.FlushLazyShrinkage();
    if (gbdt.linear_tree_) {
      Log::Fatal("ExportOnnx does not support linear_tree=true models.");
    }
    const auto range = ClampIterRange(gbdt.models_.size(), gbdt.num_tree_per_iteration_,
                                      start_iteration, num_iteration);
    const int start_m = range.first;
    const int end_m = range.second;
    if (end_m <= start_m) {
      Log::Fatal("ExportOnnx: model has no trees in the requested iteration range.");
    }

    const int32_t num_aug_features = gbdt.max_feature_idx_ + 1;
    const int32_t num_raw_features = RawFeatureCount(gbdt);
    const bool is_vec_leaf = gbdt.vector_leaf_mode_ || gbdt.leaf_value_dim_ > 1;
    const int n_outputs = is_vec_leaf ? gbdt.leaf_value_dim_ : gbdt.num_tree_per_iteration_;

    OnnxGraphBuilder gb;
    std::string cur_x = "X";
    if (gbdt.cat_ctr_pool_ != nullptr) {
      cur_x = EmitOnnxCatCTRPool(&gb, cur_x, *gbdt.cat_ctr_pool_);
    }
    if (gbdt.feature_pool_ != nullptr) {
      cur_x = EmitOnnxFeaturePool(&gb, cur_x, *gbdt.feature_pool_);
    }
    if (gbdt.oblique_pool_ != nullptr) {
      cur_x = EmitOnnxObliquePool(&gb, cur_x, *gbdt.oblique_pool_);
    }

    // Append truncated categorical columns for native categorical splits and double-precision
    // predicate columns for sparse oblique tree splits (1.0f if acc_f64 <= thr_f64 else 0.0f).
    const auto cat_split_cols = CollectNativeCatSplitFeatures(gbdt.models_, start_m, end_m);
    std::unordered_map<int32_t, int32_t> cat_trunc_col_map;
    std::vector<std::string> extra_cols;
    int32_t next_col = num_aug_features;
    for (int32_t c : cat_split_cols) {
      cat_trunc_col_map[c] = next_col++;
      extra_cols.push_back(gb.TruncateNativeCatCol(gb.GatherCol(cur_x, c)));
    }

    // Cache deduplicated oblique hyperplanes in double precision and emit per-(hyperplane, threshold) indicator.
    std::unordered_map<ObliqueHyperplane, std::string, ObliqueHyperplaneHash> obq_acc_f64;
    struct ObliquePredKey {
      ObliqueHyperplane h;
      double thr;
      bool operator==(const ObliquePredKey& o) const { return h == o.h && thr == o.thr; }
    };
    struct ObliquePredKeyHash {
      size_t operator()(const ObliquePredKey& k) const {
        size_t s = ObliqueHyperplaneHash()(k.h);
        const double t = (k.thr == 0.0) ? 0.0 : k.thr;
        uint64_t tb = 0;
        std::memcpy(&tb, &t, sizeof(tb));
        return s ^ (std::hash<uint64_t>{}(tb) + 0x9e3779b9U + (s << 6) + (s >> 2));
      }
    };
    std::unordered_map<ObliquePredKey, int32_t, ObliquePredKeyHash> obq_pred_col;
    std::vector<std::unordered_map<int, int32_t>> tree_obq_node_col(static_cast<size_t>(end_m - start_m));

    for (int m = start_m; m < end_m; ++m) {
      const Tree& t = *gbdt.models_[static_cast<size_t>(m)];
      if (t.num_oblique_ <= 0) continue;
      const int n_int = t.num_leaves_ - 1;
      for (int n = 0; n < n_int; ++n) {
        if (!IsObliqueNode(t, n)) continue;
        ObliqueHyperplane h = ExtractObliqueHyperplane(t, n);
        const double thr_d = t.threshold_[static_cast<size_t>(n)];
        ObliquePredKey pk{h, thr_d};
        auto pit = obq_pred_col.find(pk);
        if (pit != obq_pred_col.end()) {
          tree_obq_node_col[static_cast<size_t>(m - start_m)][n] = pit->second;
          continue;
        }
        std::string acc;
        auto ait = obq_acc_f64.find(h);
        if (ait != obq_acc_f64.end()) {
          acc = ait->second;
        } else {
          for (size_t k = 0; k < h.features.size(); ++k) {
            const std::string x_d = gb.AddUnary("Cast", gb.GatherCol(cur_x, h.features[k]),
                                                {MakeAttrInt("to", kOnnxDouble)});
            const std::string imp_d = gb.AddDoubleScalar("ob_imp", h.imputes[k]);
            const std::string v_d = gb.AddWhere(gb.AddUnary("IsNaN", x_d), imp_d, x_d);
            const std::string w_d = gb.AddDoubleScalar("ob_w", h.weights[k]);
            const std::string term = gb.AddBinary("Mul", v_d, w_d);
            acc = acc.empty() ? term : gb.AddBinary("Add", acc, term);
          }
          if (acc.empty()) {
            // Genuine constant 0.0 double column (immune to NaN/Inf in X[:,0]).
            const std::string x0 = gb.GatherCol(cur_x, 0);
            acc = gb.AddUnary("Cast", gb.AddBinary("Greater", x0, x0), {MakeAttrInt("to", kOnnxDouble)});
          }
          obq_acc_f64[h] = acc;
        }
        const std::string thr_s = gb.AddDoubleScalar("ob_thr", thr_d);
        const std::string leq = gb.AddBinary("LessOrEqual", acc, thr_s);
        const std::string leq_f = gb.AddUnary("Cast", leq, {MakeAttrInt("to", kOnnxFloat)});
        const int32_t col_id = next_col++;
        obq_pred_col[pk] = col_id;
        extra_cols.push_back(leq_f);
        tree_obq_node_col[static_cast<size_t>(m - start_m)][n] = col_id;
      }
    }

    if (!extra_cols.empty()) {
      std::vector<std::string> concat_in;
      concat_in.reserve(extra_cols.size() + 1);
      concat_in.push_back(cur_x);
      concat_in.insert(concat_in.end(), extra_cols.begin(), extra_cols.end());
      const std::string out = gb.Fresh("ConcatAux");
      gb.nodes.push_back(MakeNode("Concat", out + "_n", concat_in, {out}, {MakeAttrInt("axis", 1)}));
      cur_x = out;
    }

    const int num_iters = (end_m - start_m) / gbdt.num_tree_per_iteration_;
    const double leaf_scale = (!raw_score && gbdt.average_output_ && num_iters > 0)
                                  ? (1.0 / static_cast<double>(num_iters))
                                  : 1.0;

    OnnxTreeArrays arr;
    for (int m = start_m; m < end_m; ++m) {
      const Tree& t = *gbdt.models_[static_cast<size_t>(m)];
      if (t.is_linear_) {
        Log::Fatal("ExportOnnx does not support linear_tree models.");
      }
      std::vector<OnnxNodeTmp> raw_nodes;
      const int root_idx = BuildOnnxTreeIterative(
          t, leaf_scale, cat_trunc_col_map, tree_obq_node_col[static_cast<size_t>(m - start_m)], &raw_nodes);
      const int64_t tid = static_cast<int64_t>(m - start_m);
      const int64_t scalar_target = static_cast<int64_t>((m - start_m) % gbdt.num_tree_per_iteration_);
      AppendOnnxTree(raw_nodes, root_idx, tid, is_vec_leaf, scalar_target, &arr);
    }

    const auto transform = (!raw_score && gbdt.objective_function_ != nullptr)
                               ? gbdt.objective_function_->DescribeOutputTransform()
                               : ObjectiveFunction::OutputTransform{ObjectiveFunction::OutputTransformKind::kNone, 1.0};

    // Always emit an explicit Sigmoid node for kSigmoid (ONNX Runtime ignores post_transform="LOGISTIC"
    // on single-target TreeEnsembleRegressor). SOFTMAX is natively handled by TreeEnsembleRegressor.
    std::string te_post = "NONE";
    bool need_post_graph = false;
    if (!raw_score) {
      switch (transform.kind) {
        case ObjectiveFunction::OutputTransformKind::kNone:
          te_post = "NONE";
          break;
        case ObjectiveFunction::OutputTransformKind::kSoftmax:
          te_post = "SOFTMAX";
          break;
        case ObjectiveFunction::OutputTransformKind::kSigmoid:
        case ObjectiveFunction::OutputTransformKind::kExp:
        case ObjectiveFunction::OutputTransformKind::kRegSqrt:
        case ObjectiveFunction::OutputTransformKind::kSoftplus:
        case ObjectiveFunction::OutputTransformKind::kNormalize:
        case ObjectiveFunction::OutputTransformKind::kMeanVariance:
        case ObjectiveFunction::OutputTransformKind::kSortQuantiles:
          need_post_graph = true;
          break;
        default:
          Log::Fatal("ExportOnnx: output transform for objective '%s' is not natively representable; "
                     "pass raw_score=True to export raw margins.",
                     gbdt.objective_function_ != nullptr ? gbdt.objective_function_->ToString().c_str() : "unknown");
      }
    }

    const std::string te_out = need_post_graph ? gb.Fresh("raw_scores") : std::string("Y");
    std::vector<ProtoWriter> te_attrs = {
        MakeAttrString("aggregate_function", "SUM"),
        MakeAttrFloats("base_values", std::vector<float>(static_cast<size_t>(n_outputs), 0.0f)),
        MakeAttrInt("n_targets", static_cast<int64_t>(n_outputs)),
        MakeAttrInts("nodes_falsenodeids", arr.nodes_falsenodeids),
        MakeAttrInts("nodes_featureids", arr.nodes_featureids),
        MakeAttrFloats("nodes_hitrates", arr.nodes_hitrates),
        MakeAttrInts("nodes_missing_value_tracks_true", arr.nodes_missing_value_tracks_true),
        MakeAttrStrings("nodes_modes", arr.nodes_modes),
        MakeAttrInts("nodes_nodeids", arr.nodes_nodeids),
        MakeAttrInts("nodes_treeids", arr.nodes_treeids),
        MakeAttrInts("nodes_truenodeids", arr.nodes_truenodeids),
        MakeAttrFloats("nodes_values", arr.nodes_values),
        MakeAttrString("post_transform", te_post),
        MakeAttrInts("target_ids", arr.target_ids),
        MakeAttrInts("target_nodeids", arr.target_nodeids),
        MakeAttrInts("target_treeids", arr.target_treeids),
        MakeAttrFloats("target_weights", arr.target_weights),
    };
    gb.nodes.push_back(MakeNode("TreeEnsembleRegressor", "TreeEnsembleRegressor_0",
                                {cur_x}, {te_out}, te_attrs, "ai.onnx.ml"));

    if (need_post_graph) {
      if (transform.kind == ObjectiveFunction::OutputTransformKind::kSigmoid) {
        std::string sig_in = te_out;
        if (std::fabs(transform.param - 1.0) >= 1e-12) {
          sig_in = gb.AddBinary("Mul", te_out, gb.AddFloatScalar("sig_p", static_cast<float>(transform.param)));
        }
        gb.nodes.push_back(MakeNode("Sigmoid", "PostSigmoid", {sig_in}, {"Y"}));
      } else if (transform.kind == ObjectiveFunction::OutputTransformKind::kExp) {
        gb.nodes.push_back(MakeNode("Exp", "PostExp", {te_out}, {"Y"}));
      } else if (transform.kind == ObjectiveFunction::OutputTransformKind::kRegSqrt) {
        const std::string sq = gb.AddBinary("Mul", te_out, te_out);
        const std::string sgn = gb.AddUnary("Sign", te_out);
        gb.nodes.push_back(MakeNode("Mul", "PostRegSqrt", {sgn, sq}, {"Y"}));
      } else if (transform.kind == ObjectiveFunction::OutputTransformKind::kSoftplus) {
        gb.nodes.push_back(MakeNode("Softplus", "PostSoftplus", {te_out}, {"Y"}));
      } else if (transform.kind == ObjectiveFunction::OutputTransformKind::kNormalize) {
        const std::string c0 = gb.AddFloatScalar("n0", 0.0f);
        const std::string pos = gb.AddBinary("Max", te_out, c0);
        const std::string axes = gb.AddInt64Init("n_ax", {1}, {1});
        const std::string sum = gb.AddBinary("ReduceSum", pos, axes, {MakeAttrInt("keepdims", 1)});
        const std::string valid = gb.AddBinary("Greater", sum, c0);
        const std::string c1 = gb.AddFloatScalar("n1", 1.0f);
        const std::string safe_sum = gb.AddWhere(valid, sum, c1);
        const std::string normed = gb.AddBinary("Div", pos, safe_sum);
        const std::string unif = gb.AddFloatScalar("nunif", 1.0f / static_cast<float>(n_outputs));
        gb.nodes.push_back(MakeNode("Where", "PostNormalize", {valid, normed, unif}, {"Y"}));
      } else if (transform.kind == ObjectiveFunction::OutputTransformKind::kMeanVariance) {
        const std::string mu = gb.GatherCol(te_out, 0);
        const std::string log_std = gb.GatherCol(te_out, 1);
        const std::string lo = gb.AddFloatScalar("mv_lo", static_cast<float>(kUncertaintyLogStdMin));
        const std::string hi = gb.AddFloatScalar("mv_hi", static_cast<float>(kUncertaintyLogStdMax));
        const std::string cl = gb.Fresh("Clip");
        gb.nodes.push_back(MakeNode("Clip", cl + "_n", {log_std, lo, hi}, {cl}));
        const std::string var = gb.AddUnary("Exp", gb.AddBinary("Mul", cl, gb.AddFloatScalar("mv_2", 2.0f)));
        gb.nodes.push_back(MakeNode("Concat", "PostMeanVar", {mu, var}, {"Y"}, {MakeAttrInt("axis", 1)}));
      } else if (transform.kind == ObjectiveFunction::OutputTransformKind::kSortQuantiles) {
        const std::string k_init = gb.AddInt64Init("topk_k", {1}, {static_cast<int64_t>(n_outputs)});
        const std::string unused_idx = gb.Fresh("topk_idx");
        gb.nodes.push_back(MakeNode("TopK", "PostSortQuantiles", {te_out, k_init}, {"Y", unused_idx},
                                    {MakeAttrInt("axis", 1), MakeAttrInt("largest", 0), MakeAttrInt("sorted", 1)}));
      }
    }

    ProtoWriter graph;
    for (const auto& n : gb.nodes) graph.WriteSubmessage(1, n);
    graph.WriteString(2, model_name.empty() ? "falcata_model" : model_name);
    for (const auto& init : gb.initializers) graph.WriteSubmessage(5, init);
    graph.WriteSubmessage(11, MakeValueInfo2D("X", kOnnxFloat, static_cast<int64_t>(num_raw_features)));
    graph.WriteSubmessage(12, MakeValueInfo2D("Y", kOnnxFloat, static_cast<int64_t>(n_outputs)));

    ProtoWriter model;
    model.WriteInt64(1, 8);
    model.WriteString(2, kProducerName);
    model.WriteString(3, kProducerVersion);
    model.WriteInt64(5, 1);
    model.WriteSubmessage(7, graph);

    ProtoWriter opset_core;
    opset_core.WriteString(1, "");
    opset_core.WriteInt64(2, 18);
    model.WriteSubmessage(8, opset_core);

    ProtoWriter opset_ml;
    opset_ml.WriteString(1, "ai.onnx.ml");
    opset_ml.WriteInt64(2, 3);
    model.WriteSubmessage(8, opset_ml);

    if (model.size() > kMaxProtobufBytes) {
      Log::Fatal("ExportOnnx: serialized protobuf (%zu bytes) exceeds the 2 GiB protobuf message limit.",
                 model.size());
    }
    return model.take();
  }

  // ---- PMML 4.4 XML Export ----
  static std::string PmmlFieldName(const GBDT& gbdt, int32_t col,
                                   int32_t num_raw, int32_t num_aug) {
    if (col < num_raw) {
      if (col >= 0 && static_cast<size_t>(col) < gbdt.feature_names_.size() &&
          !gbdt.feature_names_[static_cast<size_t>(col)].empty()) {
        return gbdt.feature_names_[static_cast<size_t>(col)];
      }
      return "f" + std::to_string(col);
    }
    if (col < num_aug) {
      return "falcata_pool_" + std::to_string(col - num_raw);
    }
    return "falcata_oblique_" + std::to_string(col - num_aug);
  }

  static std::string PmmlCatCodeField(int32_t raw_col) {
    return "falcata_catcode_" + std::to_string(raw_col);
  }

  static std::string PmmlCatTruncField(int32_t col) {
    return "falcata_cattrunc_" + std::to_string(col);
  }

  // Iterative PMML <Node> emitter (explicit heap stack; zero recursion for 20k-deep trees).
  static void WritePmmlTreeIterative(
      std::stringstream* oss,
      const GBDT& gbdt,
      const Tree& tree,
      int target_idx,
      double leaf_scale,
      int32_t num_raw,
      int32_t num_aug,
      const std::unordered_map<ObliqueHyperplane, int32_t, ObliqueHyperplaneHash>& obq_map) {
    struct Frame {
      int node_or_leaf;
      bool closing;
      std::string pred_xml;
    };
    std::vector<Frame> stack;
    stack.push_back({(tree.num_leaves_ > 1) ? 0 : ~0, false, "<True/>"});
    int next_id = 0;

    while (!stack.empty()) {
      Frame fr = std::move(stack.back());
      stack.pop_back();
      if (fr.closing) {
        *oss << "</Node>\n";
        continue;
      }
      const int nid = next_id++;
      if (fr.node_or_leaf < 0) {
        const int leaf = ~fr.node_or_leaf;
        const double score = tree.LeafOutput(leaf, target_idx) * leaf_scale;
        *oss << "<Node id=\"" << nid << "\" score=\"" << FormatDoubleStrict(score, "PMML leaf score") << "\">"
             << fr.pred_xml << "</Node>\n";
        continue;
      }

      *oss << "<Node id=\"" << nid << "\">" << fr.pred_xml << "\n";
      const int node = fr.node_or_leaf;
      std::string left_pred, right_pred;

      if (IsObliqueNode(tree, node)) {
        const auto h = ExtractObliqueHyperplane(tree, node);
        const int32_t ob_idx = obq_map.at(h);
        const std::string fname = XmlEscape(PmmlFieldName(gbdt, num_aug + ob_idx, num_raw, num_aug));
        const double thr_d = tree.threshold_[static_cast<size_t>(node)];
        left_pred = PmmlLessOrEqual(fname, thr_d);
        right_pred = PmmlGreaterThan(fname, thr_d);
      } else {
        const int32_t feat = tree.split_feature_[static_cast<size_t>(node)];
        const int8_t dt = tree.decision_type_[static_cast<size_t>(node)];
        if (Tree::GetDecisionType(dt, kCategoricalMask)) {
          const std::string fname = XmlEscape(PmmlCatTruncField(feat));
          const auto cats = UnpackCatIds(tree, node);
          std::ostringstream arr;
          for (size_t i = 0; i < cats.size(); ++i) {
            if (i > 0) arr << " ";
            arr << cats[i];
          }
          left_pred = "<SimpleSetPredicate field=\"" + fname + "\" booleanOperator=\"isIn\">"
                      "<Array n=\"" + std::to_string(cats.size()) + "\" type=\"int\">" + arr.str() +
                      "</Array></SimpleSetPredicate>";
          right_pred = "<True/>";
        } else {
          const std::string fname = XmlEscape(PmmlFieldName(gbdt, feat, num_raw, num_aug));
          const double thr_d = tree.threshold_[static_cast<size_t>(node)];
          const std::string leq_pred = PmmlLessOrEqual(fname, thr_d);
          const std::string gt_pred = PmmlGreaterThan(fname, thr_d);
          const uint8_t mtype = Tree::GetMissingType(dt);
          const bool def_left = Tree::GetDecisionType(dt, kDefaultLeftMask);
          const bool nan_left = (mtype == MissingType::NaN || mtype == MissingType::Zero)
                                    ? def_left
                                    : (0.0 <= thr_d);
          const std::string eps_s = FormatDoubleStrict(static_cast<double>(kZeroThreshold), "PMML eps");
          const std::string neg_eps_s = FormatDoubleStrict(-static_cast<double>(kZeroThreshold), "PMML -eps");
          if (mtype == MissingType::Zero && def_left != (0.0 <= thr_d)) {
            if (thr_d >= 0.0 && !def_left) {
              // x < -eps OR (x > +eps AND x <= thr)
              left_pred = "<CompoundPredicate booleanOperator=\"or\">"
                          "<SimplePredicate field=\"" + fname + "\" operator=\"lessThan\" value=\"" + neg_eps_s + "\"/>"
                          "<CompoundPredicate booleanOperator=\"and\">"
                          "<SimplePredicate field=\"" + fname + "\" operator=\"greaterThan\" value=\"" + eps_s + "\"/>"
                          + leq_pred +
                          "</CompoundPredicate></CompoundPredicate>";
            } else {
              // x <= thr OR (x >= -eps AND x <= +eps) OR isMissing
              left_pred = "<CompoundPredicate booleanOperator=\"or\">"
                          + leq_pred +
                          "<CompoundPredicate booleanOperator=\"and\">"
                          "<SimplePredicate field=\"" + fname + "\" operator=\"greaterOrEqual\" value=\"" + neg_eps_s + "\"/>"
                          "<SimplePredicate field=\"" + fname + "\" operator=\"lessOrEqual\" value=\"" + eps_s + "\"/>"
                          "</CompoundPredicate>"
                          "<SimplePredicate field=\"" + fname + "\" operator=\"isMissing\"/>"
                          "</CompoundPredicate>";
            }
            right_pred = "<True/>";
          } else if (nan_left) {
            left_pred = "<CompoundPredicate booleanOperator=\"or\">"
                        + leq_pred +
                        "<SimplePredicate field=\"" + fname + "\" operator=\"isMissing\"/>"
                        "</CompoundPredicate>";
            right_pred = gt_pred;
          } else {
            left_pred = leq_pred;
            right_pred = "<CompoundPredicate booleanOperator=\"or\">"
                         + gt_pred +
                         "<SimplePredicate field=\"" + fname + "\" operator=\"isMissing\"/>"
                         "</CompoundPredicate>";
          }
        }
      }

      // Push closing marker, then right child, then left child so left is emitted first.
      stack.push_back({node, true, ""});
      stack.push_back({tree.right_child_[static_cast<size_t>(node)], false, std::move(right_pred)});
      stack.push_back({tree.left_child_[static_cast<size_t>(node)], false, std::move(left_pred)});
    }
  }

  static std::string ExportPmml(const GBDT& gbdt,
                                int start_iteration,
                                int num_iteration,
                                const std::string& model_name,
                                bool raw_score) {
    gbdt.FlushLazyShrinkage();
    if (gbdt.linear_tree_) {
      Log::Fatal("ExportPmml does not support linear_tree=true models.");
    }
    const auto range = ClampIterRange(gbdt.models_.size(), gbdt.num_tree_per_iteration_,
                                      start_iteration, num_iteration);
    const int start_m = range.first;
    const int end_m = range.second;
    if (end_m <= start_m) {
      Log::Fatal("ExportPmml: model has no trees in the requested iteration range.");
    }

    const int32_t num_aug = gbdt.max_feature_idx_ + 1;
    const int32_t num_raw = RawFeatureCount(gbdt);
    const bool is_vec_leaf = gbdt.vector_leaf_mode_ || gbdt.leaf_value_dim_ > 1;
    const int n_outputs = is_vec_leaf ? gbdt.leaf_value_dim_ : gbdt.num_tree_per_iteration_;
    const int num_iters = (end_m - start_m) / gbdt.num_tree_per_iteration_;
    const double leaf_scale = (!raw_score && gbdt.average_output_ && num_iters > 0)
                                  ? (1.0 / static_cast<double>(num_iters))
                                  : 1.0;

    std::unordered_map<ObliqueHyperplane, int32_t, ObliqueHyperplaneHash> obq_map;
    const auto obq_splits = CollectObliqueHyperplanes(gbdt.models_, start_m, end_m, &obq_map);
    const auto cat_split_cols = CollectNativeCatSplitFeatures(gbdt.models_, start_m, end_m);

    const auto transform = (!raw_score && gbdt.objective_function_ != nullptr)
                               ? gbdt.objective_function_->DescribeOutputTransform()
                               : ObjectiveFunction::OutputTransform{ObjectiveFunction::OutputTransformKind::kNone, 1.0};

    if (!raw_score) {
      switch (transform.kind) {
        case ObjectiveFunction::OutputTransformKind::kNone:
        case ObjectiveFunction::OutputTransformKind::kSigmoid:
        case ObjectiveFunction::OutputTransformKind::kSoftmax:
        case ObjectiveFunction::OutputTransformKind::kExp:
        case ObjectiveFunction::OutputTransformKind::kRegSqrt:
        case ObjectiveFunction::OutputTransformKind::kSoftplus:
          break;
        default:
          Log::Fatal("ExportPmml: output transform for objective '%s' is not natively supported in PMML; "
                     "pass raw_score=True or use ExportOnnx.",
                     gbdt.objective_function_ != nullptr ? gbdt.objective_function_->ToString().c_str() : "unknown");
      }
    }

    std::stringstream oss;
    Common::C_stringstream(oss);
    oss << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        << "<PMML version=\"4.4\" xmlns=\"http://www.dmg.org/PMML-4_4\">\n"
        << "<Header description=\"" << XmlEscape(model_name.empty() ? "Falcata model" : model_name) << "\">\n"
        << "  <Application name=\"" << kProducerName << "\" version=\"" << kProducerVersion << "\"/>\n"
        << "</Header>\n";

    oss << "<DataDictionary numberOfFields=\"" << (num_raw + n_outputs) << "\">\n";
    for (int32_t c = 0; c < num_raw; ++c) {
      oss << "  <DataField name=\"" << XmlEscape(PmmlFieldName(gbdt, c, num_raw, num_aug))
          << "\" optype=\"continuous\" dataType=\"double\"/>\n";
    }
    for (int t = 0; t < n_outputs; ++t) {
      oss << "  <DataField name=\"target_" << t << "\" optype=\"continuous\" dataType=\"double\"/>\n";
    }
    oss << "</DataDictionary>\n";

    const bool has_transforms = (gbdt.cat_ctr_pool_ != nullptr || gbdt.feature_pool_ != nullptr ||
                                 gbdt.oblique_pool_ != nullptr || !obq_splits.empty() || !cat_split_cols.empty());
    if (has_transforms) {
      oss << "<TransformationDictionary>\n";

      // Emit encoded cat-code helper DerivedFields once per referenced column (maps missing/neg -> 0, else floor(v+0.5)+1).
      std::unordered_set<int32_t> emitted_catcodes;
      auto ensure_catcode_field = [&](int32_t col) {
        if (!emitted_catcodes.insert(col).second) return;
        const std::string src = XmlEscape(PmmlFieldName(gbdt, col, num_raw, num_aug));
        const std::string dst = XmlEscape(PmmlCatCodeField(col));
        oss << "  <DerivedField name=\"" << dst << "\" optype=\"categorical\" dataType=\"integer\">\n"
            << "    <Apply function=\"if\">\n"
            << "      <Apply function=\"or\"><Apply function=\"isMissing\"><FieldRef field=\"" << src << "\"/></Apply>"
            << "<Apply function=\"lessThan\"><FieldRef field=\"" << src << "\"/><Constant dataType=\"double\">0.0</Constant></Apply></Apply>\n"
            << "      <Constant dataType=\"integer\">0</Constant>\n"
            << "      <Apply function=\"+\"><Apply function=\"floor\"><Apply function=\"+\"><FieldRef field=\"" << src
            << "\"/><Constant dataType=\"double\">0.5</Constant></Apply></Apply><Constant dataType=\"integer\">1</Constant></Apply>\n"
            << "    </Apply>\n  </DerivedField>\n";
      };

      // CatCTRPool derived fields (1-way / 2-way, preserving key-0 & mapMissingTo).
      if (gbdt.cat_ctr_pool_ != nullptr) {
        const auto& ctr = *gbdt.cat_ctr_pool_;
        if (ctr.HasRSFC()) {
          Log::Fatal("ExportPmml does not yet support CatCTRPool v3 k-way RSFC hash specs.");
        }
        int32_t col_cursor = ctr.num_raw_features;
        const int32_t n_priors = static_cast<int32_t>(ctr.priors.size());
        for (int32_t s = 0; s < ctr.num_specs; ++s) {
          const int32_t c0 = ctr.spec_col0[static_cast<size_t>(s)];
          const int32_t c1 = ctr.spec_col1[static_cast<size_t>(s)];
          ensure_catcode_field(c0);
          if (c1 >= 0) ensure_catcode_field(c1);
          const std::string f0 = XmlEscape(PmmlCatCodeField(c0));
          const std::string f1 = (c1 >= 0) ? XmlEscape(PmmlCatCodeField(c1)) : "";
          const int64_t lo = ctr.table_offsets[static_cast<size_t>(s)];
          const int64_t hi = ctr.table_offsets[static_cast<size_t>(s + 1)];

          auto emit_ctr_map = [&](int32_t out_col, double def_val, auto val_fn) {
            const std::string def_s = FormatDoubleStrict(def_val, "PMML CTR default");
            oss << "  <DerivedField name=\"" << XmlEscape(PmmlFieldName(gbdt, out_col, num_raw, num_aug))
                << "\" optype=\"continuous\" dataType=\"double\">\n"
                << "    <MapValues defaultValue=\"" << def_s << "\" mapMissingTo=\"" << def_s
                << "\" outputColumn=\"val\">\n"
                << "      <FieldColumnPair field=\"" << f0 << "\" column=\"k0\"/>\n";
            if (c1 >= 0) {
              oss << "      <FieldColumnPair field=\"" << f1 << "\" column=\"k1\"/>\n";
            }
            oss << "      <InlineTable>\n";
            for (int64_t idx = lo; idx < hi; ++idx) {
              const uint64_t key = ctr.table_keys[static_cast<size_t>(idx)];
              if (c1 < 0) {
                oss << "        <row><k0>" << key << "</k0><val>"
                    << FormatDoubleStrict(val_fn(idx), "PMML CTR val") << "</val></row>\n";
              } else {
                const uint32_t k0 = static_cast<uint32_t>(key >> 32);
                const uint32_t k1 = static_cast<uint32_t>(key & 0xFFFFFFFFULL);
                oss << "        <row><k0>" << k0 << "</k0><k1>" << k1 << "</k1><val>"
                    << FormatDoubleStrict(val_fn(idx), "PMML CTR val") << "</val></row>\n";
              }
            }
            oss << "      </InlineTable>\n    </MapValues>\n  </DerivedField>\n";
          };

          emit_ctr_map(col_cursor++, 0.0, [&](int64_t idx) {
            return std::log1p(static_cast<double>(ctr.table_counts[static_cast<size_t>(idx)]));
          });
          for (int32_t t = 0; t < ctr.num_targets; ++t) {
            const double g_prior =
                (ctr.num_targets == 1) ? ctr.global_prior : ctr.global_priors[static_cast<size_t>(t)];
            for (int32_t p = 0; p < n_priors; ++p) {
              const double prior = ctr.priors[static_cast<size_t>(p)];
              emit_ctr_map(col_cursor++, g_prior, [&](int64_t idx) {
                const double cnt = static_cast<double>(ctr.table_counts[static_cast<size_t>(idx)]);
                const double sum = static_cast<double>(
                    ctr.table_sums[static_cast<size_t>(idx) * static_cast<size_t>(ctr.num_targets) +
                                   static_cast<size_t>(t)]);
                return ComputeSmoothedCTRValue(sum, cnt, prior, g_prior);
              });
            }
          }
        }
      }

      // FeaturePool derived fields (all 7 pairwise interaction ops 0..6 with clamp + freq with key-0).
      if (gbdt.feature_pool_ != nullptr) {
        const auto& fp = *gbdt.feature_pool_;
        if (fp.num_groupby > 0 || fp.num_row_stats > 0 || fp.svd_rank > 0) {
          Log::Fatal("ExportPmml currently supports FeaturePool interactions and frequency specs "
                     "(use ExportOnnx for groupby / advanced FeaturePool pipelines).");
        }
        int32_t col_cursor = fp.num_input_features;
        const std::string max_abs = FormatDoubleStrict(EmbeddedFeaturePool::kMaxAbsValue, "PMML clamp");
        const std::string neg_max_abs = FormatDoubleStrict(-EmbeddedFeaturePool::kMaxAbsValue, "PMML -clamp");
        for (int32_t i = 0; i < fp.num_interactions; ++i) {
          const std::string fa = XmlEscape(PmmlFieldName(gbdt, fp.inter_col0[static_cast<size_t>(i)], num_raw, num_aug));
          const std::string fb = XmlEscape(PmmlFieldName(gbdt, fp.inter_col1[static_cast<size_t>(i)], num_raw, num_aug));
          const int32_t op = fp.inter_op[static_cast<size_t>(i)];
          std::string expr;
          if (op == EmbeddedFeaturePool::kOpDiff) {
            expr = "<Apply function=\"-\"><FieldRef field=\"" + fa + "\"/><FieldRef field=\"" + fb + "\"/></Apply>";
          } else if (op == EmbeddedFeaturePool::kOpSum) {
            expr = "<Apply function=\"+\"><FieldRef field=\"" + fa + "\"/><FieldRef field=\"" + fb + "\"/></Apply>";
          } else if (op == EmbeddedFeaturePool::kOpProd) {
            expr = "<Apply function=\"*\"><FieldRef field=\"" + fa + "\"/><FieldRef field=\"" + fb + "\"/></Apply>";
          } else if (op == EmbeddedFeaturePool::kOpRatio) {
            expr = "<Apply function=\"/\"><FieldRef field=\"" + fa + "\"/><Apply function=\"+\">"
                   "<Apply function=\"abs\"><FieldRef field=\"" + fb + "\"/></Apply>"
                   "<Constant dataType=\"double\">0.001</Constant></Apply></Apply>";
          } else if (op == EmbeddedFeaturePool::kOpSignedRatio) {
            expr = "<Apply function=\"/\"><FieldRef field=\"" + fa + "\"/><Apply function=\"+\">"
                   "<FieldRef field=\"" + fb + "\"/><Apply function=\"if\">"
                   "<Apply function=\"lessThan\"><FieldRef field=\"" + fb + "\"/><Constant dataType=\"double\">0.0</Constant></Apply>"
                   "<Constant dataType=\"double\">-0.001</Constant><Constant dataType=\"double\">0.001</Constant>"
                   "</Apply></Apply></Apply>";
          } else if (op == EmbeddedFeaturePool::kOpNormDiff) {
            expr = "<Apply function=\"/\"><Apply function=\"-\"><FieldRef field=\"" + fa + "\"/><FieldRef field=\"" + fb +
                   "\"/></Apply><Apply function=\"+\"><Apply function=\"+\">"
                   "<Apply function=\"abs\"><FieldRef field=\"" + fa + "\"/></Apply>"
                   "<Apply function=\"abs\"><FieldRef field=\"" + fb + "\"/></Apply></Apply>"
                   "<Constant dataType=\"double\">0.001</Constant></Apply></Apply>";
          } else if (op == EmbeddedFeaturePool::kOpLogRatio) {
            auto slog = [](const std::string& f) {
              return "<Apply function=\"if\"><Apply function=\"lessThan\"><FieldRef field=\"" + f +
                     "\"/><Constant dataType=\"double\">0.0</Constant></Apply>"
                     "<Apply function=\"*\"><Constant dataType=\"double\">-1.0</Constant>"
                     "<Apply function=\"ln\"><Apply function=\"-\"><Constant dataType=\"double\">1.0</Constant>"
                     "<FieldRef field=\"" + f + "\"/></Apply></Apply></Apply>"
                     "<Apply function=\"ln\"><Apply function=\"+\"><Constant dataType=\"double\">1.0</Constant>"
                     "<FieldRef field=\"" + f + "\"/></Apply></Apply></Apply>";
            };
            expr = "<Apply function=\"-\">" + slog(fa) + slog(fb) + "</Apply>";
          } else {
            Log::Fatal("ExportPmml: unsupported FeaturePool interaction op %d.", op);
          }
          // As in EmbeddedFeaturePool, the feature is missing if an operand or the result is missing or infinite. min and
          // max alone would skip a missing operand and return the clamp value.
          const auto is_finite = [](const std::string& x) {
            return "<Apply function=\"lessOrEqual\"><Apply function=\"abs\">" + x +
                   "</Apply><Constant dataType=\"double\">1.7976931348623157e+308</Constant></Apply>";
          };
          oss << "  <DerivedField name=\"" << XmlEscape(PmmlFieldName(gbdt, col_cursor++, num_raw, num_aug))
              << "\" optype=\"continuous\" dataType=\"double\">\n"
              << "    <Apply function=\"if\"><Apply function=\"and\">" << is_finite("<FieldRef field=\"" + fa + "\"/>")
              << is_finite("<FieldRef field=\"" + fb + "\"/>") << is_finite(expr) << "</Apply>"
              << "<Apply function=\"max\"><Constant dataType=\"double\">" << neg_max_abs
              << "</Constant><Apply function=\"min\"><Constant dataType=\"double\">" << max_abs << "</Constant>"
              << expr << "</Apply></Apply></Apply>\n"
              << "  </DerivedField>\n";
        }
        for (int32_t fi = 0; fi < fp.num_freq; ++fi) {
          const int32_t fc_idx = fp.freq_col[static_cast<size_t>(fi)];
          ensure_catcode_field(fc_idx);
          const std::string fc = XmlEscape(PmmlCatCodeField(fc_idx));
          const int64_t lo = fp.freq_offsets[static_cast<size_t>(fi)];
          const int64_t hi = fp.freq_offsets[static_cast<size_t>(fi + 1)];
          oss << "  <DerivedField name=\"" << XmlEscape(PmmlFieldName(gbdt, col_cursor++, num_raw, num_aug))
              << "\" optype=\"continuous\" dataType=\"double\">\n"
              << "    <MapValues defaultValue=\"0.0\" mapMissingTo=\"0.0\" outputColumn=\"val\">\n"
              << "      <FieldColumnPair field=\"" << fc << "\" column=\"k0\"/>\n"
              << "      <InlineTable>\n";
          for (int64_t idx = lo; idx < hi; ++idx) {
            oss << "        <row><k0>" << fp.freq_keys[static_cast<size_t>(idx)] << "</k0><val>"
                << FormatDoubleStrict(fp.freq_vals[static_cast<size_t>(idx)], "PMML freq val") << "</val></row>\n";
          }
          oss << "      </InlineTable>\n    </MapValues>\n  </DerivedField>\n";
        }
      }

      // ObliquePool derived fields (v1 affine).
      if (gbdt.oblique_pool_ != nullptr) {
        const auto& obq = *gbdt.oblique_pool_;
        if (obq.HasRankGauss() || obq.na_summary_blocks > 0) {
          Log::Fatal("ExportPmml does not yet support ObliquePool RankGauss or NA-summary blocks (use ExportOnnx).");
        }
        for (int32_t p = 0; p < obq.num_proj; ++p) {
          const int64_t lo = obq.proj_offsets[static_cast<size_t>(p)];
          const int64_t hi = obq.proj_offsets[static_cast<size_t>(p + 1)];
          oss << "  <DerivedField name=\""
              << XmlEscape(PmmlFieldName(gbdt, obq.num_raw_features + p, num_raw, num_aug))
              << "\" optype=\"continuous\" dataType=\"double\">\n"
              << "    <Apply function=\"sum\">\n";
          for (int64_t t = lo; t < hi; ++t) {
            const int32_t c = obq.proj_cols[static_cast<size_t>(t)];
            const double w = obq.proj_weights[static_cast<size_t>(t)];
            const double ctr_v = obq.center[static_cast<size_t>(c)];
            const double sc_v = (obq.scale[static_cast<size_t>(c)] > 0.0) ? obq.scale[static_cast<size_t>(c)] : 1.0;
            const std::string fc = XmlEscape(PmmlFieldName(gbdt, c, num_raw, num_aug));
            oss << "      <Apply function=\"*\">\n"
                << "        <Constant dataType=\"double\">" << FormatDoubleStrict(w / sc_v, "PMML obq weight") << "</Constant>\n"
                << "        <Apply function=\"-\"><FieldRef field=\"" << fc << "\" mapMissingTo=\""
                << FormatDoubleStrict(ctr_v, "PMML obq center") << "\"/><Constant dataType=\"double\">"
                << FormatDoubleStrict(ctr_v, "PMML obq center") << "</Constant></Apply>\n"
                << "      </Apply>\n";
          }
          oss << "    </Apply>\n  </DerivedField>\n";
        }
      }

      // Truncated integer derived fields for native categorical splits (matches Tree::CategoricalDecision truncation).
      for (int32_t c : cat_split_cols) {
        const std::string src = XmlEscape(PmmlFieldName(gbdt, c, num_raw, num_aug));
        const std::string dst = XmlEscape(PmmlCatTruncField(c));
        oss << "  <DerivedField name=\"" << dst << "\" optype=\"categorical\" dataType=\"integer\">\n"
            << "    <Apply function=\"if\">\n"
            << "      <Apply function=\"isMissing\"><FieldRef field=\"" << src << "\"/></Apply>\n"
            << "      <Constant dataType=\"integer\">-1</Constant>\n"
            << "      <Apply function=\"if\"><Apply function=\"lessThan\"><FieldRef field=\"" << src
            << "\"/><Constant dataType=\"double\">0.0</Constant></Apply>"
            << "<Apply function=\"ceil\"><FieldRef field=\"" << src << "\"/></Apply>"
            << "<Apply function=\"floor\"><FieldRef field=\"" << src << "\"/></Apply></Apply>\n"
            << "    </Apply>\n  </DerivedField>\n";
      }

      // Sparse oblique hyperplanes.
      for (size_t i = 0; i < obq_splits.size(); ++i) {
        const auto& h = obq_splits[i];
        oss << "  <DerivedField name=\""
            << XmlEscape(PmmlFieldName(gbdt, num_aug + static_cast<int32_t>(i), num_raw, num_aug))
            << "\" optype=\"continuous\" dataType=\"double\">\n"
            << "    <Apply function=\"sum\">\n";
        for (size_t k = 0; k < h.features.size(); ++k) {
          const std::string fc = XmlEscape(PmmlFieldName(gbdt, h.features[k], num_raw, num_aug));
          oss << "      <Apply function=\"*\">"
              << "<Constant dataType=\"double\">" << FormatDoubleStrict(h.weights[k], "PMML oblique w") << "</Constant>"
              << "<FieldRef field=\"" << fc << "\" mapMissingTo=\""
              << FormatDoubleStrict(h.imputes[k], "PMML oblique imp") << "\"/>"
              << "</Apply>\n";
        }
        oss << "    </Apply>\n  </DerivedField>\n";
      }
      oss << "</TransformationDictionary>\n";
    }

    // Helper: write one single-target sum-of-trees MiningModel binding raw_target_<t> via OutputField.
    auto write_target_mining = [&](int target_idx, const std::string& m_name, const std::string& raw_out_name,
                                   bool emit_link_output) {
      oss << "<MiningModel modelName=\"" << XmlEscape(m_name) << "\" functionName=\"regression\">\n"
          << "  <MiningSchema>\n";
      for (int32_t c = 0; c < num_raw; ++c) {
        oss << "    <MiningField name=\"" << XmlEscape(PmmlFieldName(gbdt, c, num_raw, num_aug))
            << "\" usageType=\"active\"/>\n";
      }
      oss << "    <MiningField name=\"target_" << target_idx << "\" usageType=\"target\"/>\n"
          << "  </MiningSchema>\n"
          << "  <Output>\n"
          << "    <OutputField name=\"" << XmlEscape(raw_out_name)
          << "\" optype=\"continuous\" dataType=\"double\" feature=\"predictedValue\"/>\n";
      if (emit_link_output && !raw_score) {
        if (transform.kind == ObjectiveFunction::OutputTransformKind::kSigmoid) {
          oss << "    <OutputField name=\"probability_1\" optype=\"continuous\" dataType=\"double\" feature=\"transformedValue\">\n"
              << "      <Apply function=\"/\"><Constant dataType=\"double\">1.0</Constant><Apply function=\"+\">"
              << "<Constant dataType=\"double\">1.0</Constant><Apply function=\"exp\"><Apply function=\"*\">"
              << "<Constant dataType=\"double\">" << FormatDoubleStrict(-transform.param, "PMML sigmoid") << "</Constant>"
              << "<FieldRef field=\"" << XmlEscape(raw_out_name) << "\"/></Apply></Apply></Apply></Apply>\n"
              << "    </OutputField>\n";
        } else if (transform.kind == ObjectiveFunction::OutputTransformKind::kExp) {
          oss << "    <OutputField name=\"prediction\" optype=\"continuous\" dataType=\"double\" feature=\"transformedValue\">\n"
              << "      <Apply function=\"exp\"><FieldRef field=\"" << XmlEscape(raw_out_name) << "\"/></Apply>\n"
              << "    </OutputField>\n";
        } else if (transform.kind == ObjectiveFunction::OutputTransformKind::kRegSqrt) {
          oss << "    <OutputField name=\"prediction\" optype=\"continuous\" dataType=\"double\" feature=\"transformedValue\">\n"
              << "      <Apply function=\"*\"><Apply function=\"abs\"><FieldRef field=\"" << XmlEscape(raw_out_name)
              << "\"/></Apply><FieldRef field=\"" << XmlEscape(raw_out_name) << "\"/></Apply>\n"
              << "    </OutputField>\n";
        } else if (transform.kind == ObjectiveFunction::OutputTransformKind::kSoftplus) {
          oss << "    <OutputField name=\"prediction\" optype=\"continuous\" dataType=\"double\" feature=\"transformedValue\">\n"
              << "      <Apply function=\"ln\"><Apply function=\"+\"><Constant dataType=\"double\">1.0</Constant>"
              << "<Apply function=\"exp\"><FieldRef field=\"" << XmlEscape(raw_out_name) << "\"/></Apply></Apply></Apply>\n"
              << "    </OutputField>\n";
        }
      }
      oss << "  </Output>\n"
          << "  <Segmentation multipleModelMethod=\"sum\">\n";
      int seg_id = 0;
      for (int m = start_m; m < end_m; ++m) {
        if (!is_vec_leaf && ((m - start_m) % gbdt.num_tree_per_iteration_) != target_idx) {
          continue;
        }
        const Tree& t = *gbdt.models_[static_cast<size_t>(m)];
        if (t.is_linear_) {
          Log::Fatal("ExportPmml does not support linear_tree models.");
        }
        oss << "    <Segment id=\"" << (seg_id++) << "\">\n"
            << "      <True/>\n"
            << "      <TreeModel functionName=\"regression\" splitCharacteristic=\"binarySplit\">\n"
            << "        <MiningSchema>\n";
        for (int32_t c = 0; c < num_raw; ++c) {
          oss << "          <MiningField name=\"" << XmlEscape(PmmlFieldName(gbdt, c, num_raw, num_aug))
              << "\" usageType=\"active\"/>\n";
        }
        oss << "        </MiningSchema>\n";
        WritePmmlTreeIterative(&oss, gbdt, t, is_vec_leaf ? target_idx : 0, leaf_scale, num_raw, num_aug, obq_map);
        oss << "      </TreeModel>\n"
            << "    </Segment>\n";
      }
      oss << "  </Segmentation>\n"
          << "</MiningModel>\n";
    };

    if (n_outputs == 1) {
      write_target_mining(0, model_name.empty() ? "falcata_model" : model_name, "raw_target_0", true);
    } else {
      const bool is_softmax = (!raw_score && transform.kind == ObjectiveFunction::OutputTransformKind::kSoftmax);
      oss << "<MiningModel modelName=\"" << XmlEscape(model_name.empty() ? "falcata_model" : model_name)
          << "\" functionName=\"" << (is_softmax ? "classification" : "regression") << "\">\n"
          << "  <MiningSchema>\n";
      for (int32_t c = 0; c < num_raw; ++c) {
        oss << "    <MiningField name=\"" << XmlEscape(PmmlFieldName(gbdt, c, num_raw, num_aug))
            << "\" usageType=\"active\"/>\n";
      }
      oss << "  </MiningSchema>\n";
      if (!is_softmax) {
        // Expose every target's raw/transformed output explicitly so earlier chain segments are not lost.
        oss << "  <Output>\n";
        for (int t = 0; t < n_outputs; ++t) {
          const std::string rn = "raw_target_" + std::to_string(t);
          oss << "    <OutputField name=\"prediction_" << t
              << "\" optype=\"continuous\" dataType=\"double\" feature=\"transformedValue\">\n";
          if (!raw_score && transform.kind == ObjectiveFunction::OutputTransformKind::kSigmoid) {
            oss << "      <Apply function=\"/\"><Constant dataType=\"double\">1.0</Constant><Apply function=\"+\">"
                << "<Constant dataType=\"double\">1.0</Constant><Apply function=\"exp\"><Apply function=\"*\">"
                << "<Constant dataType=\"double\">" << FormatDoubleStrict(-transform.param, "PMML sigmoid")
                << "</Constant><FieldRef field=\"" << rn << "\"/></Apply></Apply></Apply></Apply>\n";
          } else {
            oss << "      <FieldRef field=\"" << rn << "\"/>\n";
          }
          oss << "    </OutputField>\n";
        }
        oss << "  </Output>\n";
      }
      oss << "  <Segmentation multipleModelMethod=\"modelChain\">\n";
      for (int t = 0; t < n_outputs; ++t) {
        oss << "    <Segment id=\"target_" << t << "\">\n<True/>\n";
        write_target_mining(t, "target_" + std::to_string(t), "raw_target_" + std::to_string(t), false);
        oss << "    </Segment>\n";
      }
      if (is_softmax) {
        // Standard PMML 4.4 softmax segment over raw_target_0..raw_target_{C-1}.
        oss << "    <Segment id=\"softmax\">\n<True/>\n"
            << "      <RegressionModel functionName=\"classification\" normalizationMethod=\"softmax\">\n"
            << "        <MiningSchema>\n";
        for (int t = 0; t < n_outputs; ++t) {
          oss << "          <MiningField name=\"raw_target_" << t << "\" usageType=\"active\"/>\n";
        }
        oss << "        </MiningSchema>\n"
            << "        <Output>\n";
        for (int t = 0; t < n_outputs; ++t) {
          oss << "          <OutputField name=\"probability_" << t
              << "\" optype=\"continuous\" dataType=\"double\" feature=\"probability\" value=\"" << t << "\"/>\n";
        }
        oss << "        </Output>\n";
        for (int t = 0; t < n_outputs; ++t) {
          oss << "        <RegressionTable intercept=\"0.0\" targetCategory=\"" << t << "\">\n"
              << "          <NumericPredictor name=\"raw_target_" << t << "\" coefficient=\"1.0\"/>\n"
              << "        </RegressionTable>\n";
        }
        oss << "      </RegressionModel>\n"
            << "    </Segment>\n";
      }
      oss << "  </Segmentation>\n"
          << "</MiningModel>\n";
    }

    oss << "</PMML>\n";
    return oss.str();
  }
};

}  // namespace ModelExport

std::string GBDT::ExportTreeliteJson(int start_iteration, int num_iteration,
                                     bool expand_pools, bool raw_score) const {
  return ModelExport::Exporter::ExportTreeliteJson(*this, start_iteration, num_iteration, expand_pools, raw_score);
}

std::vector<char> GBDT::ExportOnnx(int start_iteration, int num_iteration,
                                   const std::string& model_name, bool raw_score) const {
  return ModelExport::Exporter::ExportOnnx(*this, start_iteration, num_iteration, model_name, raw_score);
}

std::string GBDT::ExportPmml(int start_iteration, int num_iteration,
                             const std::string& model_name, bool raw_score) const {
  return ModelExport::Exporter::ExportPmml(*this, start_iteration, num_iteration, model_name, raw_score);
}

}  // namespace Falcata
