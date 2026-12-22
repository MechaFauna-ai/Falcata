/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 *
 * Native zero-dependency model exporters for Falcata Boosters:
 *  - Treelite v4 JSON (with lossless 1-way CatCTR / FeaturePool-freq / 1-term ObliquePool
 *    split elimination, vector leaves, categorical splits, and structured preprocessing metadata)
 *  - ONNX protobuf binary (.onnx, IR v8, opset 18 + ai.onnx.ml v3) compiling CatCTRPool,
 *    FeaturePool, ObliquePool, sparse oblique tree splits, vector leaves, and output transforms
 *    into a single self-contained inference graph on raw input features
 *  - PMML 4.4 XML (.pmml) with TransformationDictionary + MiningModel segmentation
 */

#include <Falcata/cat_ctr_pool.h>
#include <Falcata/feature_pool.h>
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
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gbdt.h"

namespace Falcata {

namespace ModelExport {

namespace {

constexpr double kZeroThresholdEps = 1e-35;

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

std::string FormatDouble(double v) {
  if (!std::isfinite(v)) {
    if (std::isnan(v)) return "0.0";
    return v > 0.0 ? "1e308" : "-1e308";
  }
  std::stringstream oss;
  Common::C_stringstream(oss);
  oss << std::setprecision(17) << v;
  return oss.str();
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

// Deduplicated sparse oblique hyperplane key.
struct ObliqueHyperplane {
  std::vector<int32_t> features;
  std::vector<double> weights;
  std::vector<double> imputes;

  bool operator==(const ObliqueHyperplane& o) const {
    return features == o.features && weights == o.weights && imputes == o.imputes;
  }
};

struct ObliqueHyperplaneHash {
  size_t operator()(const ObliqueHyperplane& h) const {
    size_t seed = h.features.size();
    for (size_t i = 0; i < h.features.size(); ++i) {
      seed ^= std::hash<int32_t>{}(h.features[i]) + 0x9e3779b9U + (seed << 6) + (seed >> 2);
      uint64_t wb = 0, ib = 0;
      std::memcpy(&wb, &h.weights[i], sizeof(wb));
      std::memcpy(&ib, &h.imputes[i], sizeof(ib));
      seed ^= std::hash<uint64_t>{}(wb) + 0x9e3779b9U + (seed << 6) + (seed >> 2);
      seed ^= std::hash<uint64_t>{}(ib) + 0x9e3779b9U + (seed << 6) + (seed >> 2);
    }
    return seed;
  }
};

// Minimal zero-dependency protobuf wire writer (little-endian host assumed on x86_64/arm64).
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
    char bytes[4];
    std::memcpy(bytes, &v, 4);
    buf_.insert(buf_.end(), bytes, bytes + 4);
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
    WriteBytes(field_number, vals.data(), vals.size() * sizeof(float));
  }

  const std::vector<char>& data() const { return buf_; }
  std::vector<char> take() { return std::move(buf_); }

 private:
  std::vector<char> buf_;
};

// ONNX TensorProto DataType constants.
constexpr int32_t kOnnxFloat = 1;
constexpr int32_t kOnnxInt64 = 7;
constexpr int32_t kOnnxBool = 9;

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
  w.WriteBytes(9, vals.data(), vals.size() * sizeof(float));
  return w;
}

ProtoWriter MakeInt64Tensor(const std::string& name,
                            const std::vector<int64_t>& dims,
                            const std::vector<int64_t>& vals) {
  ProtoWriter w;
  w.WritePackedInt64(1, dims);
  w.WriteInt32(2, kOnnxInt64);
  w.WriteString(8, name);
  w.WriteBytes(9, vals.data(), vals.size() * sizeof(int64_t));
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

  std::string AddFloatScalar(const std::string& prefix, float v) {
    return AddFloatInit(prefix, {1}, {v});
  }

  std::string AddInt64Init(const std::string& prefix,
                           const std::vector<int64_t>& dims,
                           const std::vector<int64_t>& vals) {
    const std::string name = Fresh(prefix);
    initializers.push_back(MakeInt64Tensor(name, dims, vals));
    return name;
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

  std::string GatherCol(const std::string& mat, int32_t col) {
    const std::string idx = AddInt64Init("col_idx", {1}, {static_cast<int64_t>(col)});
    return AddBinary("Gather", mat, idx, {MakeAttrInt("axis", 1)});
  }

  // Matches EmbeddedCatCTRPool::EncodeCatCode: invalid/NaN/Inf/<0/>2147483646 -> 0, else int64(floor(v + 0.5)) + 1.
  std::string EncodeCatCodeInt64(const std::string& col_f32) {
    const std::string is_nan = AddUnary("IsNaN", col_f32);
    const std::string is_inf = AddUnary("IsInf", col_f32);
    const std::string non_fin = AddBinary("Or", is_nan, is_inf);
    const std::string c_zero = AddFloatScalar("c0", 0.0f);
    const std::string c_max = AddFloatScalar("cmax", 2147483646.0f);
    const std::string lt0 = AddBinary("Less", col_f32, c_zero);
    const std::string gtmax = AddBinary("Greater", col_f32, c_max);
    const std::string bad1 = AddBinary("Or", non_fin, lt0);
    const std::string invalid = AddBinary("Or", bad1, gtmax);
    const std::string c_half = AddFloatScalar("chalf", 0.5f);
    const std::string c_one = AddFloatScalar("c1", 1.0f);
    const std::string safe_v = Fresh("Where");
    nodes.push_back(MakeNode("Where", safe_v + "_n", {invalid, c_zero, col_f32}, {safe_v}));
    const std::string rounded = AddUnary("Floor", AddBinary("Add", safe_v, c_half));
    const std::string code_f = AddBinary("Add", rounded, c_one);
    const std::string masked_f = Fresh("Where");
    nodes.push_back(MakeNode("Where", masked_f + "_n", {invalid, c_zero, code_f}, {masked_f}));
    return AddUnary("Cast", masked_f, {MakeAttrInt("to", kOnnxInt64)});
  }

  // Matches EmbeddedFeaturePool quantile binning: non-finite -> 0, else 1 + count(v > edge_j).
  std::string EncodeQuantileBinInt64(const std::string& col_f32,
                                     const std::vector<float>& edges) {
    const std::string is_nan = AddUnary("IsNaN", col_f32);
    const std::string is_inf = AddUnary("IsInf", col_f32);
    const std::string invalid = AddBinary("Or", is_nan, is_inf);
    const std::string e_init = AddFloatInit("bin_edges", {1, static_cast<int64_t>(edges.size())}, edges);
    const std::string gt = AddBinary("Greater", col_f32, e_init);  // [N, E] bool
    const std::string gt_i64 = AddUnary("Cast", gt, {MakeAttrInt("to", kOnnxInt64)});
    const std::string axes = AddInt64Init("axis1", {1}, {1});
    const std::string sum_i64 = AddBinary("ReduceSum", gt_i64, axes, {MakeAttrInt("keepdims", 1)});
    const std::string c_one = AddInt64Init("i1", {1}, {1});
    const std::string c_zero = AddInt64Init("i0", {1}, {0});
    const std::string bin1 = AddBinary("Add", sum_i64, c_one);
    const std::string out = Fresh("Where");
    nodes.push_back(MakeNode("Where", out + "_n", {invalid, c_zero, bin1}, {out}));
    return out;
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
      // LabelEncoder requires at least one key/value pair in some runtimes; insert impossible negative sentinel.
      attrs.push_back(MakeAttrInts("keys_int64s", {-1}));
      attrs.push_back(MakeAttrFloats("values_floats", {default_val}));
    }
    attrs.push_back(MakeAttrFloat("default_float", default_val));
    nodes.push_back(MakeNode("LabelEncoder", out + "_n", {keys_in}, {out}, attrs, "ai.onnx.ml"));
    return out;
  }

  std::string SignedLog1p(const std::string& x) {
    const std::string ax = AddUnary("Abs", x);
    const std::string c1 = AddFloatScalar("c1", 1.0f);
    const std::string lp = AddUnary("Log", AddBinary("Add", ax, c1));
    const std::string sgn = AddUnary("Sign", x);
    return AddBinary("Mul", sgn, lp);
  }
};

// 1-way pool elimination descriptors for Treelite JSON.
struct OneWayCatElim {
  int32_t raw_col = -1;
  // Sorted pairs (raw_cat_int, output_value).
  std::vector<std::pair<int32_t, double>> entries;
  double default_value = 0.0;
};

struct OneWayAffineElim {
  int32_t raw_col = -1;
  double center = 0.0;
  double scale = 1.0;
  double weight = 1.0;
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

        // Feature 0: log1p(count)
        if (is_one_way) {
          OneWayCatElim e;
          e.raw_col = raw_c;
          e.default_value = 0.0;
          for (int64_t idx = lo; idx < hi; ++idx) {
            const uint64_t key = ctr->table_keys[static_cast<size_t>(idx)];
            if (key == 0ULL) continue;  // invalid/missing sentinel uses default
            const int32_t cat_id = static_cast<int32_t>(key - 1ULL);
            e.entries.emplace_back(cat_id, std::log1p(static_cast<double>(ctr->table_counts[static_cast<size_t>(idx)])));
          }
          (*out_cat_elim)[col_cursor] = std::move(e);
        }
        ++col_cursor;

        // Features 1..num_targets*num_priors: smoothed target statistics
        for (int32_t t = 0; t < ctr->num_targets; ++t) {
          const double g_prior = (ctr->num_targets == 1) ? ctr->global_prior : ctr->global_priors[static_cast<size_t>(t)];
          for (int32_t p = 0; p < n_priors; ++p) {
            if (is_one_way) {
              const double prior = ctr->priors[static_cast<size_t>(p)];
              OneWayCatElim e;
              e.raw_col = raw_c;
              e.default_value = g_prior;
              for (int64_t idx = lo; idx < hi; ++idx) {
                const uint64_t key = ctr->table_keys[static_cast<size_t>(idx)];
                if (key == 0ULL) continue;
                const int32_t cat_id = static_cast<int32_t>(key - 1ULL);
                const double cnt = static_cast<double>(ctr->table_counts[static_cast<size_t>(idx)]);
                const double sum = static_cast<double>(
                    ctr->table_sums[static_cast<size_t>(idx) * static_cast<size_t>(ctr->num_targets) +
                                    static_cast<size_t>(t)]);
                const double val = (sum + prior * g_prior) / (cnt + prior);
                e.entries.emplace_back(cat_id, val);
              }
              (*out_cat_elim)[col_cursor] = std::move(e);
            }
            ++col_cursor;
          }
        }
      }
    }

    if (fp != nullptr) {
      // Frequency features start after num_input_features + num_interactions + num_groupby * gb_features_per_spec.
      int32_t freq_base = fp->num_input_features + fp->num_interactions +
                          fp->num_groupby * fp->gb_features_per_spec;
      for (int32_t fi = 0; fi < fp->num_freq; ++fi) {
        const int32_t col = fp->freq_col[static_cast<size_t>(fi)];
        // Only eliminate when freq_col refers to a raw column (not a CTR-derived column).
        const int32_t raw_limit = (ctr != nullptr) ? ctr->num_raw_features : fp->num_input_features;
        if (col >= 0 && col < raw_limit) {
          OneWayCatElim e;
          e.raw_col = col;
          e.default_value = 0.0;
          const int64_t lo = fp->freq_offsets[static_cast<size_t>(fi)];
          const int64_t hi = fp->freq_offsets[static_cast<size_t>(fi + 1)];
          for (int64_t idx = lo; idx < hi; ++idx) {
            const uint32_t key = fp->freq_keys[static_cast<size_t>(idx)];
            if (key == 0u) continue;
            e.entries.emplace_back(static_cast<int32_t>(key - 1u), fp->freq_vals[static_cast<size_t>(idx)]);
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
          const double w = obq->proj_weights[static_cast<size_t>(lo)];
          if (c >= 0 && c < raw_limit && std::fabs(w) > 0.0 && obq->scale[static_cast<size_t>(c)] > 0.0) {
            OneWayAffineElim a;
            a.raw_col = c;
            a.center = obq->center[static_cast<size_t>(c)];
            a.scale = obq->scale[static_cast<size_t>(c)];
            a.weight = w;
            (*out_affine_elim)[obq->num_raw_features + p] = a;
          }
        }
      }
    }
  }

  // ---- Treelite v4 JSON Export ----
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

  static int BuildTreeliteSubtree(
      const Tree& tree,
      int node_or_leaf,
      double leaf_scale,
      bool expand_pools,
      int32_t oblique_col_base,
      const std::unordered_map<ObliqueHyperplane, int32_t, ObliqueHyperplaneHash>& obq_map,
      const std::unordered_map<int32_t, OneWayCatElim>& cat_elim,
      const std::unordered_map<int32_t, OneWayAffineElim>& affine_elim,
      std::vector<TlNode>* out_nodes) {
    if (node_or_leaf < 0) {
      const int leaf_idx = ~node_or_leaf;
      TlNode ln;
      ln.id = static_cast<int>(out_nodes->size());
      ln.is_leaf = true;
      ln.leaf_values.resize(static_cast<size_t>(tree.leaf_value_dim_));
      for (int t = 0; t < tree.leaf_value_dim_; ++t) {
        ln.leaf_values[static_cast<size_t>(t)] = tree.LeafOutput(leaf_idx, t) * leaf_scale;
      }
      out_nodes->push_back(std::move(ln));
      return static_cast<int>(out_nodes->size()) - 1;
    }

    const int left_id = BuildTreeliteSubtree(
        tree, tree.left_child_[static_cast<size_t>(node_or_leaf)], leaf_scale, expand_pools,
        oblique_col_base, obq_map, cat_elim, affine_elim, out_nodes);
    const int right_id = BuildTreeliteSubtree(
        tree, tree.right_child_[static_cast<size_t>(node_or_leaf)], leaf_scale, expand_pools,
        oblique_col_base, obq_map, cat_elim, affine_elim, out_nodes);

    // Sparse oblique node -> rewrite to synthetic oblique feature column.
    if (IsObliqueNode(tree, node_or_leaf)) {
      const ObliqueHyperplane h = ExtractObliqueHyperplane(tree, node_or_leaf);
      const int32_t ob_idx = obq_map.at(h);
      TlNode n;
      n.id = static_cast<int>(out_nodes->size());
      n.cleft = left_id;
      n.cright = right_id;
      n.split_index = oblique_col_base + ob_idx;
      n.threshold = tree.threshold_[static_cast<size_t>(node_or_leaf)];
      n.cmp_op = "<=";
      n.default_left = (0.0 <= n.threshold);
      out_nodes->push_back(std::move(n));
      return static_cast<int>(out_nodes->size()) - 1;
    }

    const int32_t feat = tree.split_feature_[static_cast<size_t>(node_or_leaf)];
    const int8_t dt = tree.decision_type_[static_cast<size_t>(node_or_leaf)];
    const bool is_cat = Tree::GetDecisionType(dt, kCategoricalMask);

    if (is_cat) {
      TlNode n;
      n.id = static_cast<int>(out_nodes->size());
      n.cleft = left_id;
      n.cright = right_id;
      n.split_index = feat;
      n.is_categorical = true;
      n.category_list = UnpackCatIds(tree, node_or_leaf);
      n.category_list_right_child = false;
      n.default_left = false;
      out_nodes->push_back(std::move(n));
      return static_cast<int>(out_nodes->size()) - 1;
    }

    const double thr = tree.threshold_[static_cast<size_t>(node_or_leaf)];
    const uint8_t mtype = Tree::GetMissingType(dt);
    const bool def_left = Tree::GetDecisionType(dt, kDefaultLeftMask);

    // Check 1-way pool elimination if expand_pools is enabled.
    if (expand_pools) {
      auto cit = cat_elim.find(feat);
      if (cit != cat_elim.end()) {
        const OneWayCatElim& e = cit->second;
        auto eval_goes_left = [&](double v) -> bool {
          if (mtype == MissingType::Zero && std::fabs(v) < kZeroThresholdEps) {
            return def_left;
          }
          return v <= thr;
        };
        const bool unseen_left = eval_goes_left(e.default_value);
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
        // If unseen/default goes left, membership in diff_cats sends row to right child.
        n.category_list_right_child = unseen_left;
        n.default_left = unseen_left;
        out_nodes->push_back(std::move(n));
        return static_cast<int>(out_nodes->size()) - 1;
      }

      auto ait = affine_elim.find(feat);
      if (ait != affine_elim.end()) {
        const OneWayAffineElim& a = ait->second;
        // Projection is p(x) = w * (x - center) / scale; NaN -> p = 0.0.
        const bool nan_left = (mtype == MissingType::Zero) ? def_left : (0.0 <= thr);
        const double raw_thr = a.center + a.scale * (thr / a.weight);
        // If mtype == Zero and p == 0 (i.e. x == center) routes differently, handle via standard split if consistent.
        const bool zero_mismatch = (mtype == MissingType::Zero) && (def_left != (0.0 <= thr));
        if (!zero_mismatch) {
          TlNode n;
          n.id = static_cast<int>(out_nodes->size());
          n.split_index = a.raw_col;
          n.threshold = raw_thr;
          if (a.weight > 0.0) {
            n.cleft = left_id;
            n.cright = right_id;
            n.cmp_op = "<=";
            n.default_left = nan_left;
          } else {
            // w * (x - center) / scale <= thr  <=>  x >= raw_thr  <=>  !(x < raw_thr)
            n.cleft = right_id;
            n.cright = left_id;
            n.cmp_op = "<";
            n.default_left = !nan_left;
          }
          out_nodes->push_back(std::move(n));
          return static_cast<int>(out_nodes->size()) - 1;
        }
      }
    }

    const bool nan_goes_left = (mtype == MissingType::NaN)
                                   ? def_left
                                   : ((mtype == MissingType::Zero) ? def_left : (0.0 <= thr));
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
      out_nodes->push_back(std::move(n));
      return static_cast<int>(out_nodes->size()) - 1;
    }

    // Exact MissingType::Zero routing when 0.0 must go opposite to (0.0 <= thr).
    if (thr >= 0.0 && !def_left) {
      // x <= -eps -> left; else (x <= +eps -> right; else (x <= thr -> left else right)).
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
      n_pos.threshold = kZeroThresholdEps;
      n_pos.cmp_op = "<=";
      n_pos.default_left = true;
      const int pos_id = n_pos.id;
      out_nodes->push_back(std::move(n_pos));

      TlNode n_neg;
      n_neg.id = static_cast<int>(out_nodes->size());
      n_neg.cleft = left_id;
      n_neg.cright = pos_id;
      n_neg.split_index = feat;
      n_neg.threshold = -kZeroThresholdEps;
      n_neg.cmp_op = "<=";
      n_neg.default_left = false;
      out_nodes->push_back(std::move(n_neg));
      return static_cast<int>(out_nodes->size()) - 1;
    } else {
      // thr < 0.0 && def_left: x <= thr -> left; else (x <= -eps -> right; else (x <= +eps -> left else right)).
      TlNode n_pos;
      n_pos.id = static_cast<int>(out_nodes->size());
      n_pos.cleft = left_id;
      n_pos.cright = right_id;
      n_pos.split_index = feat;
      n_pos.threshold = kZeroThresholdEps;
      n_pos.cmp_op = "<=";
      n_pos.default_left = true;
      const int pos_id = n_pos.id;
      out_nodes->push_back(std::move(n_pos));

      TlNode n_neg;
      n_neg.id = static_cast<int>(out_nodes->size());
      n_neg.cleft = right_id;
      n_neg.cright = pos_id;
      n_neg.split_index = feat;
      n_neg.threshold = -kZeroThresholdEps;
      n_neg.cmp_op = "<=";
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
      out_nodes->push_back(std::move(n_thr));
      return static_cast<int>(out_nodes->size()) - 1;
    }
  }

  // Renumber Treelite nodes so root is always node 0 (required by Treelite v4 spec).
  static std::vector<TlNode> ReorderRootFirst(const std::vector<TlNode>& raw, int root_id) {
    std::vector<int> old_to_new(raw.size(), -1);
    std::vector<int> order;
    order.reserve(raw.size());
    std::vector<int> stack = {root_id};
    while (!stack.empty()) {
      const int cur = stack.back();
      stack.pop_back();
      if (old_to_new[static_cast<size_t>(cur)] >= 0) continue;
      old_to_new[static_cast<size_t>(cur)] = static_cast<int>(order.size());
      order.push_back(cur);
      const TlNode& n = raw[static_cast<size_t>(cur)];
      if (!n.is_leaf) {
        stack.push_back(n.cright);
        stack.push_back(n.cleft);
      }
    }
    std::vector<TlNode> res;
    res.reserve(order.size());
    for (size_t new_id = 0; new_id < order.size(); ++new_id) {
      TlNode n = raw[static_cast<size_t>(order[new_id])];
      n.id = static_cast<int>(new_id);
      if (!n.is_leaf) {
        n.cleft = old_to_new[static_cast<size_t>(n.cleft)];
        n.cright = old_to_new[static_cast<size_t>(n.cright)];
      }
      res.push_back(std::move(n));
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
    *oss << ",\"falcata_preprocessing\":{";
    *oss << "\"num_raw_features\":" << num_raw_features;
    if (ctr != nullptr) {
      *oss << ",\"cat_ctr_pool\":{"
           << "\"num_raw_features\":" << ctr->num_raw_features
           << ",\"num_ctr_features\":" << ctr->num_ctr_features
           << ",\"num_targets\":" << ctr->num_targets
           << ",\"num_specs\":" << ctr->num_specs
           << ",\"has_rsfc\":" << (ctr->HasRSFC() ? "true" : "false")
           << ",\"priors\":[";
      for (size_t i = 0; i < ctr->priors.size(); ++i) {
        if (i > 0) *oss << ",";
        *oss << FormatDouble(ctr->priors[i]);
      }
      *oss << "]}";
    }
    if (fp != nullptr) {
      *oss << ",\"feature_pool\":{"
           << "\"num_input_features\":" << fp->num_input_features
           << ",\"num_generated_features\":" << fp->num_generated_features
           << ",\"num_interactions\":" << fp->num_interactions
           << ",\"num_groupby\":" << fp->num_groupby
           << ",\"num_freq\":" << fp->num_freq
           << ",\"num_row_stats\":" << fp->num_row_stats
           << ",\"svd_rank\":" << fp->svd_rank
           << "}";
    }
    if (obq != nullptr) {
      *oss << ",\"oblique_pool\":{"
           << "\"num_raw_features\":" << obq->num_raw_features
           << ",\"num_proj\":" << obq->num_proj
           << ",\"na_summary_blocks\":" << obq->na_summary_blocks
           << ",\"has_rank_gauss\":" << (obq->HasRankGauss() ? "true" : "false")
           << ",\"center\":[";
      for (size_t i = 0; i < obq->center.size(); ++i) {
        if (i > 0) *oss << ",";
        *oss << FormatDouble(obq->center[i]);
      }
      *oss << "],\"scale\":[";
      for (size_t i = 0; i < obq->scale.size(); ++i) {
        if (i > 0) *oss << ",";
        *oss << FormatDouble(obq->scale[i]);
      }
      *oss << "],\"projections\":[";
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
          *oss << FormatDouble(obq->proj_weights[static_cast<size_t>(k)]);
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
        *oss << "{\"output_col\":" << (obq_split_base + static_cast<int32_t>(i)) << ",\"features\":[";
        for (size_t k = 0; k < h.features.size(); ++k) {
          if (k > 0) *oss << ",";
          *oss << h.features[k];
        }
        *oss << "],\"weights\":[";
        for (size_t k = 0; k < h.weights.size(); ++k) {
          if (k > 0) *oss << ",";
          *oss << FormatDouble(h.weights[k]);
        }
        *oss << "],\"imputes\":[";
        for (size_t k = 0; k < h.imputes.size(); ++k) {
          if (k > 0) *oss << ",";
          *oss << FormatDouble(h.imputes[k]);
        }
        *oss << "]}";
      }
      *oss << "]";
    }
    *oss << "}";
  }

  static std::string ExportTreeliteJson(const GBDT& gbdt,
                                        int start_iteration,
                                        int num_iteration,
                                        bool expand_pools) {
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
    const double leaf_scale = (gbdt.average_output_ && num_iters > 0)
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
      const int root_id = BuildTreeliteSubtree(
          t, (t.num_leaves_ > 1) ? 0 : ~0, leaf_scale, expand_pools,
          num_aug_features, obq_map, cat_elim, affine_elim, &raw_nodes);
      auto ordered = ReorderRootFirst(raw_nodes, root_id);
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
    const auto transform = (gbdt.objective_function_ != nullptr)
                               ? gbdt.objective_function_->DescribeOutputTransform()
                               : ObjectiveFunction::OutputTransform{ObjectiveFunction::OutputTransformKind::kNone, 1.0};

    std::string task_type = "kRegressor";
    std::string postprocessor = "identity";
    std::string postprocessor_params = "{}";
    if (transform.kind == ObjectiveFunction::OutputTransformKind::kSigmoid) {
      task_type = (n_outputs == 1) ? "kBinaryClf" : "kMultiClf";
      postprocessor = "sigmoid";
      postprocessor_params = "{\"sigmoid_alpha\":" + FormatDouble(transform.param) + "}";
    } else if (transform.kind == ObjectiveFunction::OutputTransformKind::kSoftmax) {
      task_type = "kMultiClf";
      postprocessor = "softmax";
    } else if (transform.kind == ObjectiveFunction::OutputTransformKind::kExp) {
      postprocessor = "exponential";
    } else if (n_outputs > 1) {
      task_type = "kRegressor";
    }

    std::stringstream oss;
    Common::C_stringstream(oss);
    oss << "{";
    oss << "\"num_feature\":" << exported_num_features;
    oss << ",\"task_type\":" << JsonQuote(task_type);
    oss << ",\"average_tree_output\":false";  // average_output baked into leaves for cross-runtime parity
    oss << ",\"num_target\":" << (task_type == "kMultiClf" ? 1 : n_outputs);
    oss << ",\"num_class\":[";
    if (task_type == "kMultiClf") {
      oss << n_outputs;
    } else {
      for (int t = 0; t < n_outputs; ++t) {
        if (t > 0) oss << ",";
        oss << 1;
      }
    }
    oss << "]";
    oss << ",\"leaf_vector_dim\":" << (is_vec_leaf ? n_outputs : 1);
    oss << ",\"postprocessor\":" << JsonQuote(postprocessor);
    oss << ",\"postprocessor_params\":" << postprocessor_params;
    oss << ",\"base_scores\":[";
    for (int t = 0; t < n_outputs; ++t) {
      if (t > 0) oss << ",";
      oss << "0.0";
    }
    oss << "]";
    oss << ",\"attributes\":{\"producer\":\"Falcata\",\"pool_expanded\":"
        << (fully_eliminated ? "true" : "false") << "}";

    oss << ",\"trees\":[";
    for (size_t ti = 0; ti < tl_trees.size(); ++ti) {
      if (ti > 0) oss << ",";
      const auto& nodes = tl_trees[ti];
      const int target_id = is_vec_leaf ? -1 : static_cast<int>(ti % static_cast<size_t>(gbdt.num_tree_per_iteration_));
      bool has_cat = false;
      for (const auto& n : nodes) {
        if (n.is_categorical) {
          has_cat = true;
          break;
        }
      }
      oss << "{\"num_nodes\":" << nodes.size()
          << ",\"has_categorical_split\":" << (has_cat ? "true" : "false")
          << ",\"target_id\":" << (task_type == "kMultiClf" ? 0 : (is_vec_leaf ? -1 : target_id))
          << ",\"class_id\":" << (task_type == "kMultiClf" ? (is_vec_leaf ? -1 : target_id) : 0)
          << ",\"nodes\":[";
      for (size_t ni = 0; ni < nodes.size(); ++ni) {
        if (ni > 0) oss << ",";
        const TlNode& n = nodes[ni];
        oss << "{\"node_id\":" << n.id;
        if (n.is_leaf) {
          if (is_vec_leaf) {
            oss << ",\"leaf_vector\":[";
            for (size_t d = 0; d < n.leaf_values.size(); ++d) {
              if (d > 0) oss << ",";
              oss << FormatDouble(n.leaf_values[d]);
            }
            oss << "]";
          } else {
            oss << ",\"leaf_value\":" << FormatDouble(n.leaf_values[0]);
          }
        } else {
          oss << ",\"split_feature_id\":" << n.split_index
              << ",\"default_left\":" << (n.default_left ? "true" : "false")
              << ",\"left_child\":" << n.cleft
              << ",\"right_child\":" << n.cright;
          if (n.is_categorical) {
            oss << ",\"split_type\":\"categorical\""
                << ",\"categories_list_right_child\":" << (n.category_list_right_child ? "true" : "false")
                << ",\"categories_list\":[";
            for (size_t ci = 0; ci < n.category_list.size(); ++ci) {
              if (ci > 0) oss << ",";
              oss << n.category_list[ci];
            }
            oss << "]";
          } else {
            oss << ",\"split_type\":\"numerical\""
                << ",\"comparison_op\":" << JsonQuote(n.cmp_op)
                << ",\"threshold\":" << FormatDouble(n.threshold);
          }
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

  static int BuildOnnxSubtree(
      const Tree& tree,
      int node_or_leaf,
      double leaf_scale,
      int32_t oblique_col_base,
      const std::unordered_map<ObliqueHyperplane, int32_t, ObliqueHyperplaneHash>& obq_map,
      std::vector<OnnxNodeTmp>* out) {
    if (node_or_leaf < 0) {
      const int leaf_idx = ~node_or_leaf;
      OnnxNodeTmp ln;
      ln.is_leaf = true;
      ln.mode = "LEAF";
      ln.leaf_weights.resize(static_cast<size_t>(tree.leaf_value_dim_));
      for (int t = 0; t < tree.leaf_value_dim_; ++t) {
        ln.leaf_weights[static_cast<size_t>(t)] = static_cast<float>(tree.LeafOutput(leaf_idx, t) * leaf_scale);
      }
      out->push_back(std::move(ln));
      return static_cast<int>(out->size()) - 1;
    }

    const int left_idx = BuildOnnxSubtree(
        tree, tree.left_child_[static_cast<size_t>(node_or_leaf)], leaf_scale,
        oblique_col_base, obq_map, out);
    const int right_idx = BuildOnnxSubtree(
        tree, tree.right_child_[static_cast<size_t>(node_or_leaf)], leaf_scale,
        oblique_col_base, obq_map, out);

    if (IsObliqueNode(tree, node_or_leaf)) {
      const ObliqueHyperplane h = ExtractObliqueHyperplane(tree, node_or_leaf);
      const int32_t ob_idx = obq_map.at(h);
      const float thr = static_cast<float>(tree.threshold_[static_cast<size_t>(node_or_leaf)]);
      OnnxNodeTmp n;
      n.feature_id = static_cast<int64_t>(oblique_col_base + ob_idx);
      n.mode = "BRANCH_LEQ";
      n.value = thr;
      n.true_idx = left_idx;
      n.false_idx = right_idx;
      n.missing_tracks_true = (0.0f <= thr) ? 1 : 0;
      out->push_back(std::move(n));
      return static_cast<int>(out->size()) - 1;
    }

    const int32_t feat = tree.split_feature_[static_cast<size_t>(node_or_leaf)];
    const int8_t dt = tree.decision_type_[static_cast<size_t>(node_or_leaf)];
    const bool is_cat = Tree::GetDecisionType(dt, kCategoricalMask);

    if (is_cat) {
      const auto cats = UnpackCatIds(tree, node_or_leaf);
      if (cats.empty()) {
        // No category matches -> always route to right child.
        return right_idx;
      }
      // Build exact BRANCH_EQ chain: if x == c_0 -> left, else if x == c_1 -> left, ..., else right.
      int cur_else = right_idx;
      for (int i = static_cast<int>(cats.size()) - 1; i >= 0; --i) {
        OnnxNodeTmp n;
        n.feature_id = static_cast<int64_t>(feat);
        n.mode = "BRANCH_EQ";
        n.value = static_cast<float>(cats[static_cast<size_t>(i)]);
        n.true_idx = left_idx;
        n.false_idx = cur_else;
        n.missing_tracks_true = 0;  // NaN always routes to right child in Tree::CategoricalDecision
        out->push_back(std::move(n));
        cur_else = static_cast<int>(out->size()) - 1;
      }
      return cur_else;
    }

    const double thr_d = tree.threshold_[static_cast<size_t>(node_or_leaf)];
    const float thr = static_cast<float>(thr_d);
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
      out->push_back(std::move(n));
      return static_cast<int>(out->size()) - 1;
    }

    const float eps = static_cast<float>(kZeroThresholdEps);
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
      n_neg.mode = "BRANCH_LEQ";
      n_neg.value = -eps;
      n_neg.true_idx = left_idx;
      n_neg.false_idx = pos_id;
      n_neg.missing_tracks_true = 0;
      out->push_back(std::move(n_neg));
      return static_cast<int>(out->size()) - 1;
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
      n_neg.mode = "BRANCH_LEQ";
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
      out->push_back(std::move(n_thr));
      return static_cast<int>(out->size()) - 1;
    }
  }

  static void AppendOnnxTree(
      const std::vector<OnnxNodeTmp>& raw,
      int root_idx,
      int64_t tree_id,
      bool is_vec_leaf,
      int64_t scalar_target_id,
      OnnxTreeArrays* arr) {
    // Reorder root-first (node 0 = root) via DFS, duplicating shared leaf nodes if needed?
    // Each node has a unique node_id; DAG sharing of left_idx in BRANCH_EQ chains is valid in ONNX!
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
        const std::string shift32 = gb->AddInt64Init("sh32", {1}, {static_cast<int64_t>(1LL << 32)});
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
        const double g_prior = (ctr.num_targets == 1) ? ctr.global_prior : ctr.global_priors[static_cast<size_t>(t)];
        for (int32_t p = 0; p < n_priors; ++p) {
          const double prior = ctr.priors[static_cast<size_t>(p)];
          std::vector<float> ctr_vals;
          ctr_vals.reserve(static_cast<size_t>(hi - lo));
          for (int64_t idx = lo; idx < hi; ++idx) {
            const double cnt = static_cast<double>(ctr.table_counts[static_cast<size_t>(idx)]);
            const double sum = static_cast<double>(
                ctr.table_sums[static_cast<size_t>(idx) * static_cast<size_t>(ctr.num_targets) +
                               static_cast<size_t>(t)]);
            ctr_vals.push_back(static_cast<float>((sum + prior * g_prior) / (cnt + prior)));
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

    // 1. Pairwise numeric interactions (ops 0..6).
    for (int32_t i = 0; i < fp.num_interactions; ++i) {
      const std::string a = gb->GatherCol(cur_in, fp.inter_col0[static_cast<size_t>(i)]);
      const std::string b = gb->GatherCol(cur_in, fp.inter_col1[static_cast<size_t>(i)]);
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
        const std::string lt0 = gb->AddBinary("Less", b, c_zero);
        const std::string off = gb->Fresh("Where");
        gb->nodes.push_back(MakeNode("Where", off + "_n", {lt0, c_neg_eps, c_eps}, {off}));
        raw = gb->AddBinary("Div", a, gb->AddBinary("Add", b, off));
      } else if (op == EmbeddedFeaturePool::kOpNormDiff) {
        const std::string denom = gb->AddBinary("Add", gb->AddBinary("Add", gb->AddUnary("Abs", a), gb->AddUnary("Abs", b)), c_eps);
        raw = gb->AddBinary("Div", gb->AddBinary("Sub", a, b), denom);
      } else {
        raw = gb->AddBinary("Sub", gb->SignedLog1p(a), gb->SignedLog1p(b));
      }
      const std::string clipped = gb->Fresh("Clip");
      gb->nodes.push_back(MakeNode("Clip", clipped + "_n", {raw, c_lo, c_hi}, {clipped}));
      concat_inputs.push_back(clipped);
    }

    // 2. Group-by aggregations (categorical or quantile-binned).
    for (int32_t g = 0; g < fp.num_groupby; ++g) {
      const std::string cat_col = gb->GatherCol(cur_in, fp.gb_cat_col[static_cast<size_t>(g)]);
      const std::string num_col = gb->GatherCol(cur_in, fp.gb_num_col[static_cast<size_t>(g)]);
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
        means.push_back(static_cast<float>(fp.gb_table_mean[static_cast<size_t>(idx)]));
        stds.push_back(static_cast<float>(fp.gb_table_std[static_cast<size_t>(idx)]));
      }
      const std::string g_mean = gb->AddLabelEncoderInt64ToFloat(
          key_i64, keys, means, static_cast<float>(fp.gb_global_mean[static_cast<size_t>(g)]));
      const std::string g_std = gb->AddLabelEncoderInt64ToFloat(
          key_i64, keys, stds, static_cast<float>(fp.gb_global_std[static_cast<size_t>(g)]));
      const std::string diff = gb->AddBinary("Sub", num_col, g_mean);
      const std::string z = gb->AddBinary("Div", diff, gb->AddBinary("Add", g_std, c_z_eps));
      const std::string z_clip = gb->Fresh("Clip");
      gb->nodes.push_back(MakeNode("Clip", z_clip + "_n", {z, c_lo, c_hi}, {z_clip}));
      concat_inputs.push_back(g_mean);
      concat_inputs.push_back(g_std);
      concat_inputs.push_back(z_clip);
      if (fp.gb_features_per_spec >= EmbeddedFeaturePool::kGroupByFeaturesV2) {
        const std::string d_clip = gb->Fresh("Clip");
        gb->nodes.push_back(MakeNode("Clip", d_clip + "_n", {diff, c_lo, c_hi}, {d_clip}));
        const std::string r_den = gb->AddBinary("Add", gb->AddBinary("Add", gb->AddUnary("Abs", g_mean), g_std), c_eps);
        const std::string r_raw = gb->AddBinary("Div", num_col, r_den);
        const std::string r_clip = gb->Fresh("Clip");
        gb->nodes.push_back(MakeNode("Clip", r_clip + "_n", {r_raw, c_lo, c_hi}, {r_clip}));
        concat_inputs.push_back(d_clip);
        concat_inputs.push_back(r_clip);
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
        vals.push_back(static_cast<float>(fp.freq_vals[static_cast<size_t>(idx)]));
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
      // Standardize: z = Where(IsNaN(x), 0.0, (x - center) / scale), then MatMul(z, W [P, K]).
      std::vector<float> center_f(static_cast<size_t>(P)), inv_scale_f(static_cast<size_t>(P));
      for (int32_t c = 0; c < P; ++c) {
        center_f[static_cast<size_t>(c)] = static_cast<float>(obq.center[static_cast<size_t>(c)]);
        const double sc = obq.scale[static_cast<size_t>(c)];
        inv_scale_f[static_cast<size_t>(c)] = (sc > 0.0) ? static_cast<float>(1.0 / sc) : 1.0f;
      }
      const std::string c_init = gb->AddFloatInit("obq_center", {1, P}, center_f);
      const std::string s_init = gb->AddFloatInit("obq_inv_scale", {1, P}, inv_scale_f);
      const std::string centered = gb->AddBinary("Sub", cur_in, c_init);
      const std::string scaled = gb->AddBinary("Mul", centered, s_init);
      const std::string is_nan = gb->AddUnary("IsNaN", scaled);
      const std::string c_zero = gb->AddFloatScalar("obq_zero", 0.0f);
      const std::string clean = gb->Fresh("Where");
      gb->nodes.push_back(MakeNode("Where", clean + "_n", {is_nan, c_zero, scaled}, {clean}));

      // Dense [P, num_proj] projection matrix (column-major -> row-major [p_row * K + proj_col]).
      std::vector<float> W(static_cast<size_t>(P) * static_cast<size_t>(obq.num_proj), 0.0f);
      for (int32_t k = 0; k < obq.num_proj; ++k) {
        const int64_t lo = obq.proj_offsets[static_cast<size_t>(k)];
        const int64_t hi = obq.proj_offsets[static_cast<size_t>(k + 1)];
        for (int64_t t = lo; t < hi; ++t) {
          const int32_t c = obq.proj_cols[static_cast<size_t>(t)];
          W[static_cast<size_t>(c) * static_cast<size_t>(obq.num_proj) + static_cast<size_t>(k)] +=
              static_cast<float>(obq.proj_weights[static_cast<size_t>(t)]);
        }
      }
      const std::string w_init = gb->AddFloatInit("obq_W", {P, obq.num_proj}, W);
      concat_inputs.push_back(gb->AddBinary("MatMul", clean, w_init));
    }

    if (obq.na_summary_blocks > 0) {
      const int32_t lim = obq.EffectiveNaRawLimit();
      const int32_t B = obq.na_summary_blocks;
      // Build [P, 1 + B] indicator matrix M where col 0 sums [0..lim) and col 1+b sums block b.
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

  static std::string EmitOnnxObliqueSplits(OnnxGraphBuilder* gb,
                                           const std::string& cur_in,
                                           const std::vector<ObliqueHyperplane>& splits) {
    std::vector<std::string> concat_inputs = {cur_in};
    for (const auto& h : splits) {
      std::string acc;
      for (size_t k = 0; k < h.features.size(); ++k) {
        const std::string x_col = gb->GatherCol(cur_in, h.features[k]);
        const std::string is_nan = gb->AddUnary("IsNaN", x_col);
        const std::string imp = gb->AddFloatScalar("ob_imp", static_cast<float>(h.imputes[k]));
        const std::string v = gb->Fresh("Where");
        gb->nodes.push_back(MakeNode("Where", v + "_n", {is_nan, imp, x_col}, {v}));
        const std::string w = gb->AddFloatScalar("ob_w", static_cast<float>(h.weights[k]));
        const std::string term = gb->AddBinary("Mul", v, w);
        acc = acc.empty() ? term : gb->AddBinary("Add", acc, term);
      }
      if (acc.empty()) {
        // Degenerate empty hyperplane -> zero column shaped like GatherCol(0) * 0.
        const std::string x0 = gb->GatherCol(cur_in, 0);
        acc = gb->AddBinary("Mul", x0, gb->AddFloatScalar("z0", 0.0f));
      }
      concat_inputs.push_back(acc);
    }
    const std::string out = gb->Fresh("ConcatObqSplits");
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

    std::unordered_map<ObliqueHyperplane, int32_t, ObliqueHyperplaneHash> obq_map;
    const auto obq_splits = CollectObliqueHyperplanes(gbdt.models_, start_m, end_m, &obq_map);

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
    if (!obq_splits.empty()) {
      cur_x = EmitOnnxObliqueSplits(&gb, cur_x, obq_splits);
    }

    const int num_iters = (end_m - start_m) / gbdt.num_tree_per_iteration_;
    // In GBDT::ConvertRawToPrediction, average_output divides by num_iters only when raw_score=false.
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
      const int root_idx = BuildOnnxSubtree(
          t, (t.num_leaves_ > 1) ? 0 : ~0, leaf_scale, num_aug_features, obq_map, &raw_nodes);
      const int64_t tid = static_cast<int64_t>(m - start_m);
      const int64_t scalar_target = static_cast<int64_t>((m - start_m) % gbdt.num_tree_per_iteration_);
      AppendOnnxTree(raw_nodes, root_idx, tid, is_vec_leaf, scalar_target, &arr);
    }

    const auto transform = (!raw_score && gbdt.objective_function_ != nullptr)
                               ? gbdt.objective_function_->DescribeOutputTransform()
                               : ObjectiveFunction::OutputTransform{ObjectiveFunction::OutputTransformKind::kNone, 1.0};

    std::string te_post = "NONE";
    bool need_post_graph = false;
    if (!raw_score) {
      switch (transform.kind) {
        case ObjectiveFunction::OutputTransformKind::kNone:
          te_post = "NONE";
          break;
        case ObjectiveFunction::OutputTransformKind::kSigmoid:
          if (std::fabs(transform.param - 1.0) < 1e-12) {
            te_post = "LOGISTIC";
          } else {
            need_post_graph = true;
          }
          break;
        case ObjectiveFunction::OutputTransformKind::kSoftmax:
          te_post = "SOFTMAX";
          break;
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
        const std::string scaled = gb.AddBinary("Mul", te_out, gb.AddFloatScalar("sig_p", static_cast<float>(transform.param)));
        gb.nodes.push_back(MakeNode("Sigmoid", "PostSigmoid", {scaled}, {"Y"}));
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
        const std::string safe_sum = gb.Fresh("Where");
        gb.nodes.push_back(MakeNode("Where", safe_sum + "_n", {valid, sum, c1}, {safe_sum}));
        const std::string normed = gb.AddBinary("Div", pos, safe_sum);
        const std::string unif = gb.AddFloatScalar("nunif", 1.0f / static_cast<float>(n_outputs));
        gb.nodes.push_back(MakeNode("Where", "PostNormalize", {valid, normed, unif}, {"Y"}));
      } else if (transform.kind == ObjectiveFunction::OutputTransformKind::kMeanVariance) {
        const std::string mu = gb.GatherCol(te_out, 0);
        const std::string log_std = gb.GatherCol(te_out, 1);
        const std::string lo = gb.AddFloatScalar("mv_lo", -20.0f);
        const std::string hi = gb.AddFloatScalar("mv_hi", 20.0f);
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

    // Assemble GraphProto.
    ProtoWriter graph;
    for (const auto& n : gb.nodes) graph.WriteSubmessage(1, n);
    graph.WriteString(2, model_name.empty() ? "falcata_model" : model_name);
    for (const auto& init : gb.initializers) graph.WriteSubmessage(5, init);
    graph.WriteSubmessage(11, MakeValueInfo2D("X", kOnnxFloat, static_cast<int64_t>(num_raw_features)));
    graph.WriteSubmessage(12, MakeValueInfo2D("Y", kOnnxFloat, static_cast<int64_t>(n_outputs)));

    // Assemble ModelProto (IR v8, opset "" v18 + "ai.onnx.ml" v3).
    ProtoWriter model;
    model.WriteInt64(1, 8);
    model.WriteString(2, "Falcata");
    model.WriteString(3, "1.4.0");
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

  static void WritePmmlNode(
      std::stringstream* oss,
      const GBDT& gbdt,
      const Tree& tree,
      int node_or_leaf,
      int target_idx,
      double leaf_scale,
      int32_t num_raw,
      int32_t num_aug,
      const std::unordered_map<ObliqueHyperplane, int32_t, ObliqueHyperplaneHash>& obq_map,
      const std::string& predicate_xml,
      int* next_id) {
    const int nid = (*next_id)++;
    if (node_or_leaf < 0) {
      const int leaf = ~node_or_leaf;
      const double score = tree.LeafOutput(leaf, target_idx) * leaf_scale;
      *oss << "<Node id=\"" << nid << "\" score=\"" << FormatDouble(score) << "\">"
           << predicate_xml << "</Node>\n";
      return;
    }

    *oss << "<Node id=\"" << nid << "\">" << predicate_xml << "\n";

    std::string left_pred, right_pred;
    if (IsObliqueNode(tree, node_or_leaf)) {
      const auto h = ExtractObliqueHyperplane(tree, node_or_leaf);
      const int32_t ob_idx = obq_map.at(h);
      const std::string fname = XmlEscape(PmmlFieldName(gbdt, num_aug + ob_idx, num_raw, num_aug));
      const std::string thr = FormatDouble(tree.threshold_[static_cast<size_t>(node_or_leaf)]);
      left_pred = "<SimplePredicate field=\"" + fname + "\" operator=\"lessOrEqual\" value=\"" + thr + "\"/>";
      right_pred = "<SimplePredicate field=\"" + fname + "\" operator=\"greaterThan\" value=\"" + thr + "\"/>";
    } else {
      const int32_t feat = tree.split_feature_[static_cast<size_t>(node_or_leaf)];
      const std::string fname = XmlEscape(PmmlFieldName(gbdt, feat, num_raw, num_aug));
      const int8_t dt = tree.decision_type_[static_cast<size_t>(node_or_leaf)];
      if (Tree::GetDecisionType(dt, kCategoricalMask)) {
        const auto cats = UnpackCatIds(tree, node_or_leaf);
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
        const double thr_d = tree.threshold_[static_cast<size_t>(node_or_leaf)];
        const std::string thr = FormatDouble(thr_d);
        const uint8_t mtype = Tree::GetMissingType(dt);
        const bool def_left = Tree::GetDecisionType(dt, kDefaultLeftMask);
        const bool nan_left = (mtype == MissingType::NaN || mtype == MissingType::Zero)
                                  ? def_left
                                  : (0.0 <= thr_d);
        if (mtype == MissingType::Zero && def_left != (0.0 <= thr_d)) {
          if (thr_d >= 0.0 && !def_left) {
            left_pred = "<CompoundPredicate booleanOperator=\"and\">"
                        "<SimplePredicate field=\"" + fname + "\" operator=\"lessOrEqual\" value=\"" + thr + "\"/>"
                        "<SimplePredicate field=\"" + fname + "\" operator=\"notEqual\" value=\"0\"/>"
                        "</CompoundPredicate>";
          } else {
            left_pred = "<CompoundPredicate booleanOperator=\"or\">"
                        "<SimplePredicate field=\"" + fname + "\" operator=\"lessOrEqual\" value=\"" + thr + "\"/>"
                        "<SimplePredicate field=\"" + fname + "\" operator=\"equal\" value=\"0\"/>"
                        "<SimplePredicate field=\"" + fname + "\" operator=\"isMissing\"/>"
                        "</CompoundPredicate>";
          }
          right_pred = "<True/>";
        } else if (nan_left) {
          left_pred = "<CompoundPredicate booleanOperator=\"or\">"
                      "<SimplePredicate field=\"" + fname + "\" operator=\"lessOrEqual\" value=\"" + thr + "\"/>"
                      "<SimplePredicate field=\"" + fname + "\" operator=\"isMissing\"/>"
                      "</CompoundPredicate>";
          right_pred = "<SimplePredicate field=\"" + fname + "\" operator=\"greaterThan\" value=\"" + thr + "\"/>";
        } else {
          left_pred = "<SimplePredicate field=\"" + fname + "\" operator=\"lessOrEqual\" value=\"" + thr + "\"/>";
          right_pred = "<CompoundPredicate booleanOperator=\"or\">"
                       "<SimplePredicate field=\"" + fname + "\" operator=\"greaterThan\" value=\"" + thr + "\"/>"
                       "<SimplePredicate field=\"" + fname + "\" operator=\"isMissing\"/>"
                       "</CompoundPredicate>";
        }
      }
    }

    WritePmmlNode(oss, gbdt, tree, tree.left_child_[static_cast<size_t>(node_or_leaf)],
                  target_idx, leaf_scale, num_raw, num_aug, obq_map, left_pred, next_id);
    WritePmmlNode(oss, gbdt, tree, tree.right_child_[static_cast<size_t>(node_or_leaf)],
                  target_idx, leaf_scale, num_raw, num_aug, obq_map, right_pred, next_id);
    *oss << "</Node>\n";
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
    // In GBDT::ConvertRawToPrediction, average_output divides by num_iters only when raw_score=false.
    const double leaf_scale = (!raw_score && gbdt.average_output_ && num_iters > 0)
                                  ? (1.0 / static_cast<double>(num_iters))
                                  : 1.0;

    std::unordered_map<ObliqueHyperplane, int32_t, ObliqueHyperplaneHash> obq_map;
    const auto obq_splits = CollectObliqueHyperplanes(gbdt.models_, start_m, end_m, &obq_map);

    const auto transform = (!raw_score && gbdt.objective_function_ != nullptr)
                               ? gbdt.objective_function_->DescribeOutputTransform()
                               : ObjectiveFunction::OutputTransform{ObjectiveFunction::OutputTransformKind::kNone, 1.0};

    std::stringstream oss;
    Common::C_stringstream(oss);
    oss << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        << "<PMML version=\"4.4\" xmlns=\"http://www.dmg.org/PMML-4_4\">\n"
        << "<Header description=\"" << XmlEscape(model_name.empty() ? "Falcata model" : model_name) << "\">\n"
        << "  <Application name=\"Falcata\" version=\"1.4.0\"/>\n"
        << "</Header>\n";

    // DataDictionary: raw features + targets.
    oss << "<DataDictionary numberOfFields=\"" << (num_raw + n_outputs) << "\">\n";
    for (int32_t c = 0; c < num_raw; ++c) {
      oss << "  <DataField name=\"" << XmlEscape(PmmlFieldName(gbdt, c, num_raw, num_aug))
          << "\" optype=\"continuous\" dataType=\"double\"/>\n";
    }
    for (int t = 0; t < n_outputs; ++t) {
      oss << "  <DataField name=\"target_" << t << "\" optype=\"continuous\" dataType=\"double\"/>\n";
    }
    oss << "</DataDictionary>\n";

    // TransformationDictionary for embedded pools & sparse oblique hyperplanes.
    const bool has_transforms = (gbdt.cat_ctr_pool_ != nullptr || gbdt.feature_pool_ != nullptr ||
                                 gbdt.oblique_pool_ != nullptr || !obq_splits.empty());
    if (has_transforms) {
      oss << "<TransformationDictionary>\n";
      // CatCTRPool derived fields (1-way / 2-way).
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
          const std::string f0 = XmlEscape(PmmlFieldName(gbdt, c0, num_raw, num_aug));
          const std::string f1 = (c1 >= 0) ? XmlEscape(PmmlFieldName(gbdt, c1, num_raw, num_aug)) : "";
          const int64_t lo = ctr.table_offsets[static_cast<size_t>(s)];
          const int64_t hi = ctr.table_offsets[static_cast<size_t>(s + 1)];

          auto emit_ctr_map = [&](int32_t out_col, double def_val, auto val_fn) {
            oss << "  <DerivedField name=\"" << XmlEscape(PmmlFieldName(gbdt, out_col, num_raw, num_aug))
                << "\" optype=\"continuous\" dataType=\"double\">\n"
                << "    <MapValues defaultValue=\"" << FormatDouble(def_val) << "\" outputColumn=\"val\">\n"
                << "      <FieldColumnPair field=\"" << f0 << "\" column=\"k0\"/>\n";
            if (c1 >= 0) {
              oss << "      <FieldColumnPair field=\"" << f1 << "\" column=\"k1\"/>\n";
            }
            oss << "      <InlineTable>\n";
            for (int64_t idx = lo; idx < hi; ++idx) {
              const uint64_t key = ctr.table_keys[static_cast<size_t>(idx)];
              if (c1 < 0) {
                if (key == 0ULL) continue;
                oss << "        <row><k0>" << (key - 1ULL) << "</k0><val>"
                    << FormatDouble(val_fn(idx)) << "</val></row>\n";
              } else {
                const uint32_t k0 = static_cast<uint32_t>(key >> 32);
                const uint32_t k1 = static_cast<uint32_t>(key & 0xFFFFFFFFULL);
                if (k0 == 0u || k1 == 0u) continue;
                oss << "        <row><k0>" << (k0 - 1u) << "</k0><k1>" << (k1 - 1u) << "</k1><val>"
                    << FormatDouble(val_fn(idx)) << "</val></row>\n";
              }
            }
            oss << "      </InlineTable>\n    </MapValues>\n  </DerivedField>\n";
          };

          emit_ctr_map(col_cursor++, 0.0, [&](int64_t idx) {
            return std::log1p(static_cast<double>(ctr.table_counts[static_cast<size_t>(idx)]));
          });
          for (int32_t t = 0; t < ctr.num_targets; ++t) {
            const double g_prior = (ctr.num_targets == 1) ? ctr.global_prior : ctr.global_priors[static_cast<size_t>(t)];
            for (int32_t p = 0; p < n_priors; ++p) {
              const double prior = ctr.priors[static_cast<size_t>(p)];
              emit_ctr_map(col_cursor++, g_prior, [&](int64_t idx) {
                const double cnt = static_cast<double>(ctr.table_counts[static_cast<size_t>(idx)]);
                const double sum = static_cast<double>(
                    ctr.table_sums[static_cast<size_t>(idx) * static_cast<size_t>(ctr.num_targets) +
                                   static_cast<size_t>(t)]);
                return (sum + prior * g_prior) / (cnt + prior);
              });
            }
          }
        }
      }

      // FeaturePool derived fields (pairwise interactions + freq).
      if (gbdt.feature_pool_ != nullptr) {
        const auto& fp = *gbdt.feature_pool_;
        if (fp.num_groupby > 0 || fp.num_row_stats > 0 || fp.svd_rank > 0) {
          Log::Fatal("ExportPmml currently supports FeaturePool interactions and frequency specs "
                     "(use ExportOnnx for groupby / advanced FeaturePool pipelines).");
        }
        int32_t col_cursor = fp.num_input_features;
        for (int32_t i = 0; i < fp.num_interactions; ++i) {
          const std::string fa = XmlEscape(PmmlFieldName(gbdt, fp.inter_col0[static_cast<size_t>(i)], num_raw, num_aug));
          const std::string fb = XmlEscape(PmmlFieldName(gbdt, fp.inter_col1[static_cast<size_t>(i)], num_raw, num_aug));
          const int32_t op = fp.inter_op[static_cast<size_t>(i)];
          oss << "  <DerivedField name=\"" << XmlEscape(PmmlFieldName(gbdt, col_cursor++, num_raw, num_aug))
              << "\" optype=\"continuous\" dataType=\"double\">\n";
          if (op == EmbeddedFeaturePool::kOpDiff) {
            oss << "    <Apply function=\"-\"><FieldRef field=\"" << fa << "\"/><FieldRef field=\"" << fb << "\"/></Apply>\n";
          } else if (op == EmbeddedFeaturePool::kOpSum) {
            oss << "    <Apply function=\"+\"><FieldRef field=\"" << fa << "\"/><FieldRef field=\"" << fb << "\"/></Apply>\n";
          } else if (op == EmbeddedFeaturePool::kOpProd) {
            oss << "    <Apply function=\"*\"><FieldRef field=\"" << fa << "\"/><FieldRef field=\"" << fb << "\"/></Apply>\n";
          } else if (op == EmbeddedFeaturePool::kOpRatio) {
            oss << "    <Apply function=\"/\"><FieldRef field=\"" << fa << "\"/><Apply function=\"+\">"
                << "<Apply function=\"abs\"><FieldRef field=\"" << fb << "\"/></Apply>"
                << "<Constant dataType=\"double\">0.001</Constant></Apply></Apply>\n";
          } else {
            oss << "    <Apply function=\"-\"><FieldRef field=\"" << fa << "\"/><FieldRef field=\"" << fb << "\"/></Apply>\n";
          }
          oss << "  </DerivedField>\n";
        }
        for (int32_t fi = 0; fi < fp.num_freq; ++fi) {
          const std::string fc = XmlEscape(PmmlFieldName(gbdt, fp.freq_col[static_cast<size_t>(fi)], num_raw, num_aug));
          const int64_t lo = fp.freq_offsets[static_cast<size_t>(fi)];
          const int64_t hi = fp.freq_offsets[static_cast<size_t>(fi + 1)];
          oss << "  <DerivedField name=\"" << XmlEscape(PmmlFieldName(gbdt, col_cursor++, num_raw, num_aug))
              << "\" optype=\"continuous\" dataType=\"double\">\n"
              << "    <MapValues defaultValue=\"0.0\" outputColumn=\"val\">\n"
              << "      <FieldColumnPair field=\"" << fc << "\" column=\"k0\"/>\n"
              << "      <InlineTable>\n";
          for (int64_t idx = lo; idx < hi; ++idx) {
            if (fp.freq_keys[static_cast<size_t>(idx)] == 0u) continue;
            oss << "        <row><k0>" << (fp.freq_keys[static_cast<size_t>(idx)] - 1u) << "</k0><val>"
                << FormatDouble(fp.freq_vals[static_cast<size_t>(idx)]) << "</val></row>\n";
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
                << "        <Constant dataType=\"double\">" << FormatDouble(w / sc_v) << "</Constant>\n"
                << "        <Apply function=\"-\"><FieldRef field=\"" << fc << "\" mapMissingTo=\""
                << FormatDouble(ctr_v) << "\"/><Constant dataType=\"double\">" << FormatDouble(ctr_v)
                << "</Constant></Apply>\n"
                << "      </Apply>\n";
          }
          oss << "    </Apply>\n  </DerivedField>\n";
        }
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
              << "<Constant dataType=\"double\">" << FormatDouble(h.weights[k]) << "</Constant>"
              << "<FieldRef field=\"" << fc << "\" mapMissingTo=\"" << FormatDouble(h.imputes[k]) << "\"/>"
              << "</Apply>\n";
        }
        oss << "    </Apply>\n  </DerivedField>\n";
      }
      oss << "</TransformationDictionary>\n";
    }

    // MiningModel (one segmentation per target output).
    auto write_target_mining = [&](int target_idx, const std::string& m_name, const std::string& target_field) {
      oss << "<MiningModel modelName=\"" << XmlEscape(m_name) << "\" functionName=\"regression\">\n"
          << "  <MiningSchema>\n";
      for (int32_t c = 0; c < num_raw; ++c) {
        oss << "    <MiningField name=\"" << XmlEscape(PmmlFieldName(gbdt, c, num_raw, num_aug))
            << "\" usageType=\"active\"/>\n";
      }
      oss << "    <MiningField name=\"" << XmlEscape(target_field) << "\" usageType=\"target\"/>\n"
          << "  </MiningSchema>\n";
      if (!raw_score && transform.kind == ObjectiveFunction::OutputTransformKind::kSigmoid) {
        oss << "  <Output>\n"
            << "    <OutputField name=\"probability_1\" optype=\"continuous\" dataType=\"double\" feature=\"transformedValue\">\n"
            << "      <Apply function=\"/\"><Constant dataType=\"double\">1.0</Constant><Apply function=\"+\">"
            << "<Constant dataType=\"double\">1.0</Constant><Apply function=\"exp\"><Apply function=\"*\">"
            << "<Constant dataType=\"double\">" << FormatDouble(-transform.param) << "</Constant>"
            << "<FieldRef field=\"" << XmlEscape(target_field) << "\"/></Apply></Apply></Apply></Apply>\n"
            << "    </OutputField>\n"
            << "  </Output>\n";
      } else if (!raw_score && transform.kind == ObjectiveFunction::OutputTransformKind::kExp) {
        oss << "  <Output>\n"
            << "    <OutputField name=\"prediction\" optype=\"continuous\" dataType=\"double\" feature=\"transformedValue\">\n"
            << "      <Apply function=\"exp\"><FieldRef field=\"" << XmlEscape(target_field) << "\"/></Apply>\n"
            << "    </OutputField>\n"
            << "  </Output>\n";
      }
      oss << "  <Segmentation multipleModelMethod=\"sum\">\n";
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
        int next_nid = 0;
        WritePmmlNode(&oss, gbdt, t, (t.num_leaves_ > 1) ? 0 : ~0,
                      is_vec_leaf ? target_idx : 0, leaf_scale, num_raw, num_aug, obq_map, "<True/>", &next_nid);
        oss << "      </TreeModel>\n"
            << "    </Segment>\n";
      }
      oss << "  </Segmentation>\n"
          << "</MiningModel>\n";
    };

    if (n_outputs == 1) {
      write_target_mining(0, model_name.empty() ? "falcata_model" : model_name, "target_0");
    } else {
      oss << "<MiningModel modelName=\"" << XmlEscape(model_name.empty() ? "falcata_model" : model_name)
          << "\" functionName=\"regression\">\n"
          << "  <MiningSchema>\n";
      for (int32_t c = 0; c < num_raw; ++c) {
        oss << "    <MiningField name=\"" << XmlEscape(PmmlFieldName(gbdt, c, num_raw, num_aug))
            << "\" usageType=\"active\"/>\n";
      }
      oss << "  </MiningSchema>\n"
          << "  <Segmentation multipleModelMethod=\"modelChain\">\n";
      for (int t = 0; t < n_outputs; ++t) {
        oss << "    <Segment id=\"target_" << t << "\">\n<True/>\n";
        write_target_mining(t, "target_" + std::to_string(t), "target_" + std::to_string(t));
        oss << "    </Segment>\n";
      }
      oss << "  </Segmentation>\n"
          << "</MiningModel>\n";
    }

    oss << "</PMML>\n";
    return oss.str();
  }
};

}  // namespace ModelExport

std::string GBDT::ExportTreeliteJson(int start_iteration, int num_iteration, bool expand_pools) const {
  return ModelExport::Exporter::ExportTreeliteJson(*this, start_iteration, num_iteration, expand_pools);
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
