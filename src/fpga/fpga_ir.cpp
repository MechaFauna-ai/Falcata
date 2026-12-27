/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "fpga_ir.hpp"

#include <Falcata/meta.h>
#include <Falcata/tree.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/json11.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../boosting/gbdt.h"
#include "../compressor/tree_access.hpp"

namespace Falcata {
namespace FpgaExport {

namespace {

constexpr float kZeroThresholdF32 = static_cast<float>(kZeroThreshold);
constexpr uint32_t kZeroThresholdMagBits = 0x0554ad2eu;  // exact IEEE-754 float32 bits of 1e-35f

static_assert(sizeof(float) == 4, "IEEE-754 float32 must be 4 bytes");

struct CatKey {
  int feature = 0;
  std::vector<uint32_t> words;
  bool operator==(const CatKey& o) const {
    return feature == o.feature && words == o.words;
  }
};

struct CatKeyHash {
  size_t operator()(const CatKey& k) const {
    size_t h = std::hash<int>{}(k.feature);
    for (uint32_t w : k.words) {
      h ^= std::hash<uint32_t>{}(w) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
  }
};

struct DecisionKey {
  bool is_categorical = false;
  int source_id = 0;
  uint8_t override_mode = 0;
  bool operator==(const DecisionKey& o) const {
    return is_categorical == o.is_categorical &&
           source_id == o.source_id &&
           override_mode == o.override_mode;
  }
};

struct DecisionKeyHash {
  size_t operator()(const DecisionKey& k) const {
    size_t h = static_cast<size_t>(k.source_id);
    h = (h << 4) ^ static_cast<size_t>(k.override_mode) ^ (k.is_categorical ? 0x100u : 0u);
    return std::hash<size_t>{}(h);
  }
};

inline bool CheckedAddI64(int64_t a, int64_t b, int64_t* out) {
#if defined(__SIZEOF_INT128__)
  __int128 sum = static_cast<__int128>(a) + static_cast<__int128>(b);
  if (sum < static_cast<__int128>(std::numeric_limits<int64_t>::min()) ||
      sum > static_cast<__int128>(std::numeric_limits<int64_t>::max())) {
    return false;
  }
  *out = static_cast<int64_t>(sum);
  return true;
#else
  if ((b > 0 && a > std::numeric_limits<int64_t>::max() - b) ||
      (b < 0 && a < std::numeric_limits<int64_t>::min() - b)) {
    return false;
  }
  *out = a + b;
  return true;
#endif
}

inline int HighestSetBit(const std::vector<uint32_t>& words) {
  for (int w = static_cast<int>(words.size()) - 1; w >= 0; --w) {
    if (words[static_cast<size_t>(w)] != 0u) {
      uint32_t v = words[static_cast<size_t>(w)];
      int b = 31;
      while (b > 0 && ((v >> b) & 1u) == 0u) {
        --b;
      }
      return w * 32 + b;
    }
  }
  return -1;
}

inline bool DecodeFloat32ToCatId(uint32_t u, int cat_id_bits, uint32_t* out_cat_id) {
  const uint32_t sign = (u >> 31) & 1u;
  const uint32_t exp = (u >> 23) & 0xFFu;
  const uint32_t mant = u & 0x007FFFFFu;
  if (exp < 127u) {
    // |x| < 1.0f (includes +0.0, -0.0, subnormals, (-1, 1)): static_cast<int>(x) == 0.
    *out_cat_id = 0u;
    return true;
  }
  if (sign != 0u) {
    // x <= -1.0f, -inf, or -NaN -> negative int or out of range -> right child.
    *out_cat_id = 0u;
    return false;
  }
  if (exp >= static_cast<uint32_t>(127 + cat_id_bits) || exp == 255u) {
    // x >= 2^cat_id_bits > max_cat_id, +inf, or +NaN -> right child.
    *out_cat_id = 0u;
    return false;
  }
  const uint32_t shift = exp - 127u;
  const uint32_t sig = 0x00800000u | mant;
  *out_cat_id = sig >> (23u - shift);
  return true;
}

}  // namespace

uint32_t FloatToBits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

float BitsToFloat(uint32_t u) {
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

float FloatThresholdBelow(double t) {
  constexpr double kMaxF32 = static_cast<double>(std::numeric_limits<float>::max());
  float f = 0.0f;
  if (t == std::numeric_limits<double>::infinity()) {
    f = std::numeric_limits<float>::infinity();
  } else if (t >= kMaxF32) {
    f = std::numeric_limits<float>::max();
  } else if (t < -kMaxF32) {
    f = -std::numeric_limits<float>::infinity();
  } else {
    f = static_cast<float>(t);
    if (static_cast<double>(f) > t) {
      f = std::nextafter(f, -std::numeric_limits<float>::infinity());
    }
  }
  // Normalize -0.0f to +0.0f so -0.0f and +0.0f both compare <= threshold +0.0f.
  if (FloatToBits(f) == 0x80000000u) {
    f = 0.0f;
  }
  return f;
}

int SignedBitsNeeded(int64_t lo, int64_t hi) {
  if (lo > hi) {
    std::swap(lo, hi);
  }
  for (int w = 2; w < 64; ++w) {
    const int64_t min_v = -(static_cast<int64_t>(1) << (w - 1));
    const int64_t max_v = (static_cast<int64_t>(1) << (w - 1)) - 1;
    if (lo >= min_v && hi <= max_v) {
      return w;
    }
  }
  return 64;
}

int UnsignedBitsNeeded(uint64_t max_val) {
  int w = 1;
  while (w < 64 && ((static_cast<uint64_t>(1) << w) - 1u) < max_val) {
    ++w;
  }
  return w;
}

FpgaExportOptions ParseFpgaExportOptions(const char* options_json) {
  FpgaExportOptions opts;
  if (options_json == nullptr || options_json[0] == '\0') {
    return opts;
  }
  std::string err;
  auto parsed = json11_internal_lightgbm::Json::parse(options_json, &err);
  if (!err.empty() || !parsed.is_object()) {
    Log::Fatal("Invalid FPGA export options JSON: %s",
               err.empty() ? "root must be a JSON object" : err.c_str());
  }
  const auto& obj = parsed.object_items();

  // Reject unrecognized keys so typos never silently fall back to defaults.
  static const std::set<std::string> kKnownKeys = {
      "target", "clock_ns", "input", "frac_bits", "tolerance", "reload",
      "share_comparators", "start_iteration", "num_iteration",
      "adder_levels_per_stage", "emit_axi_stream", "axi_stream", "emit_argmax",
      "max_calib_rows", "num_synthetic_rows", "seed", "write_test_vectors",
  };
  for (const auto& kv : obj) {
    if (kKnownKeys.find(kv.first) == kKnownKeys.end()) {
      Log::Fatal("Unknown FPGA export option '%s'", kv.first.c_str());
    }
  }

  auto check_str = [&](const std::string& key, std::string* dst) {
    auto it = obj.find(key);
    if (it != obj.end() && !it->second.is_null()) {
      if (!it->second.is_string()) {
        Log::Fatal("FPGA export option '%s' must be a string", key.c_str());
      }
      *dst = it->second.string_value();
    }
  };
  auto check_bool = [&](const std::string& key, bool* dst) {
    auto it = obj.find(key);
    if (it != obj.end() && !it->second.is_null()) {
      if (!it->second.is_bool()) {
        Log::Fatal("FPGA export option '%s' must be a boolean", key.c_str());
      }
      *dst = it->second.bool_value();
    }
  };
  auto check_int = [&](const std::string& key, int* dst) {
    auto it = obj.find(key);
    if (it != obj.end() && !it->second.is_null()) {
      if (!it->second.is_number()) {
        Log::Fatal("FPGA export option '%s' must be an integer", key.c_str());
      }
      const double v = it->second.number_value();
      if (!std::isfinite(v) || std::floor(v) != v ||
          v < static_cast<double>(std::numeric_limits<int>::min()) ||
          v > static_cast<double>(std::numeric_limits<int>::max())) {
        Log::Fatal("FPGA export option '%s' must be a representable 32-bit integer, got %g",
                   key.c_str(), v);
      }
      *dst = static_cast<int>(v);
    }
  };
  auto check_double = [&](const std::string& key, double* dst) {
    auto it = obj.find(key);
    if (it != obj.end() && !it->second.is_null()) {
      if (!it->second.is_number()) {
        Log::Fatal("FPGA export option '%s' must be a number", key.c_str());
      }
      *dst = it->second.number_value();
    }
  };

  check_str("target", &opts.target);
  check_double("clock_ns", &opts.clock_ns);
  check_str("input", &opts.input);
  check_double("tolerance", &opts.tolerance);
  check_str("reload", &opts.reload);
  check_bool("share_comparators", &opts.share_comparators);
  check_int("start_iteration", &opts.start_iteration);
  check_int("num_iteration", &opts.num_iteration);
  check_int("adder_levels_per_stage", &opts.adder_levels_per_stage);
  check_bool("emit_axi_stream", &opts.emit_axi_stream);
  check_bool("axi_stream", &opts.emit_axi_stream);
  check_bool("emit_argmax", &opts.emit_argmax);
  check_int("max_calib_rows", &opts.max_calib_rows);
  check_int("num_synthetic_rows", &opts.num_synthetic_rows);
  check_bool("write_test_vectors", &opts.write_test_vectors);

  auto it_seed = obj.find("seed");
  if (it_seed != obj.end() && !it_seed->second.is_null()) {
    if (!it_seed->second.is_number()) {
      Log::Fatal("FPGA export option 'seed' must be a non-negative integer");
    }
    const double v = it_seed->second.number_value();
    if (!std::isfinite(v) || std::floor(v) != v || v < 0.0 || v > 9007199254740991.0) {
      Log::Fatal("FPGA export option 'seed' must be a non-negative integer <= 2^53-1");
    }
    opts.seed = static_cast<uint64_t>(v);
  }

  auto it_fb = obj.find("frac_bits");
  if (it_fb != obj.end() && !it_fb->second.is_null()) {
    if (it_fb->second.is_string()) {
      if (it_fb->second.string_value() == "auto") {
        opts.frac_bits = -1;
      } else {
        Log::Fatal("FPGA export option 'frac_bits' must be 'auto' or an integer, got '%s'",
                   it_fb->second.string_value().c_str());
      }
    } else if (it_fb->second.is_number()) {
      const double v = it_fb->second.number_value();
      if (!std::isfinite(v) || std::floor(v) != v || v < -1.0 || v > 64.0) {
        Log::Fatal("FPGA export option 'frac_bits' must be an integer, got %g", v);
      }
      opts.frac_bits = static_cast<int>(v);
    } else {
      Log::Fatal("FPGA export option 'frac_bits' must be 'auto' or an integer");
    }
  }
  return opts;
}

uint8_t BinFeatureValue(const FeatureMetaIR& fmeta, float x) {
  const uint32_t u = FloatToBits(x);
  if (fmeta.used_categorical && !fmeta.used_numeric) {
    uint32_t cid = 0u;
    if (!DecodeFloat32ToCatId(u, std::min(fmeta.cat_id_bits, 8), &cid) || cid >= 255u) {
      return 255u;
    }
    return static_cast<uint8_t>(cid);
  }
  if (IsFloatBitsNaN(u)) {
    return 255u;
  }
  if (fmeta.needs_zero_detect && (u & 0x7FFFFFFFu) <= kZeroThresholdMagBits) {
    return 254u;
  }
  // Binary search in sorted float32 bin edges: smallest i with x <= bin_edges[i].
  const auto& edges = fmeta.bin_edges;
  auto it = std::lower_bound(edges.begin(), edges.end(), x);
  const size_t idx = static_cast<size_t>(it - edges.begin());
  return static_cast<uint8_t>(idx);
}

FpgaModelIR ExtractFpgaModelIR(const GBDT& gbdt, const FpgaExportOptions& opts) {
  // 1. Validate options cleanly.
  if (opts.target.empty()) {
    Log::Fatal("FPGA export: target must be non-empty");
  }
  for (unsigned char ch : opts.target) {
    const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                    (ch >= '0' && ch <= '9') || ch == '-' || ch == '_' || ch == '.';
    if (!ok) {
      Log::Fatal("FPGA export: target '%s' contains disallowed character; "
                 "only [A-Za-z0-9._-] are permitted",
                 opts.target.c_str());
    }
  }
  if (opts.input != "float32" && opts.input != "binned") {
    Log::Fatal("FPGA export: unsupported input mode '%s' (expected 'float32' or 'binned')",
               opts.input.c_str());
  }
  if (opts.reload != "none" && opts.reload != "leaves") {
    if (opts.reload == "processor") {
      Log::Fatal("FPGA export: reload='processor' is not implemented in v1/v2; "
                 "use reload='none' or reload='leaves'");
    }
    Log::Fatal("FPGA export: unsupported reload mode '%s' (expected 'none' or 'leaves')",
               opts.reload.c_str());
  }
  if (!(opts.clock_ns > 0.0 && std::isfinite(opts.clock_ns))) {
    Log::Fatal("FPGA export: clock_ns must be positive and finite, got %g", opts.clock_ns);
  }
  if (!(opts.tolerance > 0.0 && std::isfinite(opts.tolerance))) {
    Log::Fatal("FPGA export: tolerance must be positive and finite, got %g", opts.tolerance);
  }
  if (opts.frac_bits != -1 && (opts.frac_bits < 1 || opts.frac_bits > 48)) {
    Log::Fatal("FPGA export: frac_bits must be -1 ('auto') or in [1, 48], got %d", opts.frac_bits);
  }
  if (opts.adder_levels_per_stage < 1) {
    Log::Fatal("FPGA export: adder_levels_per_stage must be >= 1, got %d",
               opts.adder_levels_per_stage);
  }
  if (opts.start_iteration < 0) {
    Log::Fatal("FPGA export: start_iteration must be >= 0, got %d", opts.start_iteration);
  }
  if (opts.max_calib_rows < 0 || opts.num_synthetic_rows < 0) {
    Log::Fatal("FPGA export: max_calib_rows (%d) and num_synthetic_rows (%d) must be >= 0",
               opts.max_calib_rows, opts.num_synthetic_rows);
  }

  // 2. Validate model support — refuse anything unrecognized with a clear error.
  if (gbdt.GetCatCTRPool() != nullptr) {
    Log::Fatal("FPGA export: embedded CatCTRPool is not supported; "
               "compute CatCTR features upstream before feeding the FPGA block");
  }
  if (gbdt.GetFeaturePool() != nullptr) {
    Log::Fatal("FPGA export: embedded FeaturePool is not supported; "
               "compute engineered features upstream before feeding the FPGA block");
  }
  if (gbdt.GetObliquePool() != nullptr) {
    Log::Fatal("FPGA export: embedded ObliquePool is not supported in v1");
  }
  if (Compressor::GBDTAccess::IsLinear(gbdt)) {
    Log::Fatal("FPGA export: linear trees (linear_tree=true) are not supported");
  }
  if (Compressor::GBDTAccess::LeafValueDim(gbdt) != 1) {
    Log::Fatal("FPGA export: vector-valued leaves (leaf_value_dim=%d) are not supported",
               Compressor::GBDTAccess::LeafValueDim(gbdt));
  }

  const auto& models = Compressor::GBDTAccess::Models(gbdt);
  const int num_tree_per_iter = std::max(1, Compressor::GBDTAccess::NumTreePerIteration(gbdt));
  const int total_iters = static_cast<int>(models.size()) / num_tree_per_iter;
  if (models.empty() || total_iters <= 0) {
    Log::Fatal("FPGA export: cannot export an empty model with 0 trees");
  }
  const int start_iter = opts.start_iteration;
  if (start_iter >= total_iters) {
    Log::Fatal("FPGA export: start_iteration=%d is >= total iterations=%d",
               start_iter, total_iters);
  }
  const int avail_iters = total_iters - start_iter;
  const int use_iters = (opts.num_iteration > 0)
                            ? std::min(avail_iters, opts.num_iteration)
                            : avail_iters;
  const int tree_begin = start_iter * num_tree_per_iter;
  const int tree_end = (start_iter + use_iters) * num_tree_per_iter;
  const int num_trees = tree_end - tree_begin;

  FpgaModelIR ir;
  ir.opts = opts;
  ir.resolved_start_iteration = start_iter;
  ir.resolved_num_iteration = use_iters;
  ir.tree_begin = tree_begin;
  ir.num_features = Compressor::GBDTAccess::MaxFeatureIdx(gbdt) + 1;
  if (ir.num_features <= 0) {
    Log::Fatal("FPGA export: model has invalid num_features=%d", ir.num_features);
  }
  ir.num_classes = num_tree_per_iter;
  ir.num_trees = num_trees;
  ir.num_trees_per_class = use_iters;
  ir.average_output = Compressor::GBDTAccess::AverageOutput(gbdt);
  ir.average_divisor = (ir.average_output && use_iters > 1) ? use_iters : 1;
  ir.input_width = (opts.input == "binned") ? 8 : 32;
  if (const auto* obj = Compressor::GBDTAccess::Objective(gbdt)) {
    ir.objective_name = obj->ToString();
  }

  // Initialize feature metadata.
  const auto& fnames = Compressor::GBDTAccess::FeatureNames(gbdt);
  ir.features.resize(static_cast<size_t>(ir.num_features));
  for (int f = 0; f < ir.num_features; ++f) {
    ir.features[static_cast<size_t>(f)].feature_id = f;
    if (static_cast<size_t>(f) < fnames.size() && !fnames[static_cast<size_t>(f)].empty()) {
      ir.features[static_cast<size_t>(f)].name = fnames[static_cast<size_t>(f)];
    } else {
      ir.features[static_cast<size_t>(f)].name = "Column_" + std::to_string(f);
    }
  }

  // 3. Validate every tree & build shared (or unshared) comparator bank and per-node decisions.
  const float neg_below_zero_f32 =
      std::nextafter(-kZeroThresholdF32, -std::numeric_limits<float>::infinity());

  std::unordered_map<uint64_t, int> num_cmp_map;
  std::unordered_map<CatKey, int, CatKeyHash> cat_tbl_map;
  std::unordered_map<DecisionKey, int, DecisionKeyHash> dec_wire_map;

  struct PendingTree {
    const Tree* tree = nullptr;
    int tree_index = 0;
    int class_id = 0;
    std::vector<int> node_decision_id;
  };
  std::vector<PendingTree> pending_trees;
  pending_trees.reserve(static_cast<size_t>(num_trees));

  for (int ti = 0; ti < num_trees; ++ti) {
    const Tree* tree = models[static_cast<size_t>(tree_begin + ti)].get();
    if (tree == nullptr) {
      Log::Fatal("FPGA export: null tree pointer at tree %d", tree_begin + ti);
    }
    if (Compressor::TreeAccess::IsLinear(*tree)) {
      Log::Fatal("FPGA export: tree %d has linear leaves, which are not supported", tree_begin + ti);
    }
    if (Compressor::TreeAccess::NumOblique(*tree) > 0) {
      Log::Fatal("FPGA export: tree %d has %d oblique splits; oblique splits are not supported in v1",
                 tree_begin + ti, Compressor::TreeAccess::NumOblique(*tree));
    }
    if (Compressor::TreeAccess::LeafValueDim(*tree) != 1) {
      Log::Fatal("FPGA export: tree %d has vector leaves (dim=%d), which are not supported",
                 tree_begin + ti, Compressor::TreeAccess::LeafValueDim(*tree));
    }

    const int n_leaves = Compressor::TreeAccess::NumLeaves(*tree);
    if (n_leaves <= 0) {
      Log::Fatal("FPGA export: tree %d has invalid num_leaves=%d", tree_begin + ti, n_leaves);
    }
    ir.num_leaves += n_leaves;
    ir.max_leaves_per_tree = std::max(ir.max_leaves_per_tree, n_leaves);

    PendingTree pt;
    pt.tree = tree;
    pt.tree_index = ti;
    pt.class_id = ti % num_tree_per_iter;

    const int n_nodes = n_leaves - 1;
    ir.num_internal_nodes += n_nodes;
    pt.node_decision_id.resize(static_cast<size_t>(n_nodes), -1);

    if (n_nodes > 0) {
      const auto& sf = Compressor::TreeAccess::SplitFeature(*tree);
      const auto& th = Compressor::TreeAccess::Threshold(*tree);
      const auto& dt = Compressor::TreeAccess::DecisionType(*tree);
      const auto& lc = Compressor::TreeAccess::LeftChild(*tree);
      const auto& rc = Compressor::TreeAccess::RightChild(*tree);
      const auto& cat_b = Compressor::TreeAccess::CatBoundaries(*tree);
      const auto& cat_t = Compressor::TreeAccess::CatThreshold(*tree);

      for (int j = 0; j < n_nodes; ++j) {
        const int feat = sf[static_cast<size_t>(j)];
        if (feat < 0 || feat >= ir.num_features) {
          Log::Fatal("FPGA export: tree %d node %d split feature %d out of range [0, %d)",
                     tree_begin + ti, j, feat, ir.num_features);
        }
        if (lc[static_cast<size_t>(j)] < -n_leaves || lc[static_cast<size_t>(j)] >= n_nodes ||
            rc[static_cast<size_t>(j)] < -n_leaves || rc[static_cast<size_t>(j)] >= n_nodes) {
          Log::Fatal("FPGA export: tree %d node %d has out-of-range child index", tree_begin + ti, j);
        }

        const int8_t d = dt[static_cast<size_t>(j)];
        if ((d & ~0x0F) != 0) {
          Log::Fatal("FPGA export: tree %d node %d has unsupported decision_type flags 0x%02x "
                     "(oblique or unrecognized split type)",
                     tree_begin + ti, j, static_cast<unsigned>(static_cast<uint8_t>(d)));
        }
        const uint8_t raw_missing_type = static_cast<uint8_t>(Tree::GetMissingType(d));
        if (raw_missing_type > static_cast<uint8_t>(MissingType::NaN)) {
          Log::Fatal("FPGA export: tree %d node %d has unrecognized missing_type=%u",
                     tree_begin + ti, j, static_cast<unsigned>(raw_missing_type));
        }
        const double thr = th[static_cast<size_t>(j)];
        if (std::isnan(thr)) {
          Log::Fatal("FPGA export: tree %d node %d has NaN threshold", tree_begin + ti, j);
        }

        const bool is_cat = Tree::GetDecisionType(d, kCategoricalMask);
        if (is_cat) {
          ++ir.num_categorical_nodes;
          if (Compressor::TreeAccess::NumCat(*tree) <= 0 ||
              thr < 0.0 || thr >= static_cast<double>(std::numeric_limits<int>::max())) {
            Log::Fatal("FPGA export: tree %d node %d has invalid categorical split index",
                       tree_begin + ti, j);
          }
          const int cat_idx = static_cast<int>(thr);
          if (static_cast<size_t>(cat_idx) + 1 >= cat_b.size()) {
            Log::Fatal("FPGA export: tree %d node %d categorical index out of bounds",
                       tree_begin + ti, j);
          }
          const int b0 = cat_b[static_cast<size_t>(cat_idx)];
          const int b1 = cat_b[static_cast<size_t>(cat_idx + 1)];
          if (b0 < 0 || b1 < b0 || static_cast<size_t>(b1) > cat_t.size()) {
            Log::Fatal("FPGA export: tree %d node %d categorical bitset span invalid",
                       tree_begin + ti, j);
          }
          std::vector<uint32_t> words(cat_t.begin() + b0, cat_t.begin() + b1);
          while (!words.empty() && words.back() == 0u) {
            words.pop_back();
          }
          const int max_bit = HighestSetBit(words);
          if (max_bit >= (1 << 24)) {
            Log::Fatal("FPGA export: categorical bitset on feature %d exceeds 2^24 max category id",
                       feat);
          }

          auto& fmeta = ir.features[static_cast<size_t>(feat)];
          fmeta.used_categorical = true;
          fmeta.max_cat_id = std::max(fmeta.max_cat_id, max_bit);

          int tbl_id = -1;
          if (opts.share_comparators) {
            CatKey ck{feat, words};
            auto it = cat_tbl_map.find(ck);
            if (it != cat_tbl_map.end()) {
              tbl_id = it->second;
            } else {
              tbl_id = static_cast<int>(ir.cat_tables.size());
              CategoricalTableIR tbl;
              tbl.id = tbl_id;
              tbl.feature = feat;
              tbl.words = std::move(words);
              tbl.max_bit = max_bit;
              ir.cat_tables.push_back(std::move(tbl));
              cat_tbl_map.emplace(std::move(ck), tbl_id);
            }
          } else {
            tbl_id = static_cast<int>(ir.cat_tables.size());
            CategoricalTableIR tbl;
            tbl.id = tbl_id;
            tbl.feature = feat;
            tbl.words = std::move(words);
            tbl.max_bit = max_bit;
            ir.cat_tables.push_back(std::move(tbl));
          }
          ir.cat_tables[static_cast<size_t>(tbl_id)].fanout++;

          DecisionKey dk{true, tbl_id, 0u};
          int dec_id = -1;
          if (opts.share_comparators) {
            auto it = dec_wire_map.find(dk);
            if (it != dec_wire_map.end()) {
              dec_id = it->second;
            } else {
              dec_id = static_cast<int>(ir.decisions.size());
              DecisionWireIR dw;
              dw.id = dec_id;
              dw.is_categorical = true;
              dw.source_id = tbl_id;
              dw.feature = feat;
              dw.override_mode = DecisionOverride::kNanRight;
              ir.decisions.push_back(dw);
              dec_wire_map.emplace(dk, dec_id);
            }
          } else {
            dec_id = static_cast<int>(ir.decisions.size());
            DecisionWireIR dw;
            dw.id = dec_id;
            dw.is_categorical = true;
            dw.source_id = tbl_id;
            dw.feature = feat;
            dw.override_mode = DecisionOverride::kNanRight;
            ir.decisions.push_back(dw);
          }
          ir.decisions[static_cast<size_t>(dec_id)].fanout++;
          pt.node_decision_id[static_cast<size_t>(j)] = dec_id;
        } else {
          // Axis-aligned numerical split.
          ++ir.num_numeric_nodes;
          const uint8_t missing_type = static_cast<uint8_t>(Tree::GetMissingType(d));
          const bool default_left = Tree::GetDecisionType(d, kDefaultLeftMask);

          float thr_f32 = 0.0f;
          DecisionOverride ov = DecisionOverride::kNanRight;
          if (std::fabs(thr) <= kZeroThreshold) {
            // Exact FlatForestF32 folding of PrepareDenseRow |x| <= kZeroThreshold sanitization.
            const bool zero_left = (missing_type == MissingType::Zero) ? default_left : (0.0 <= thr);
            const bool nan_left = (missing_type == MissingType::None) ? (0.0 <= thr) : default_left;
            thr_f32 = zero_left ? kZeroThresholdF32 : neg_below_zero_f32;
            ov = nan_left ? DecisionOverride::kNanLeft : DecisionOverride::kNanRight;
          } else {
            thr_f32 = FloatThresholdBelow(thr);
            if (missing_type == MissingType::NaN) {
              ov = default_left ? DecisionOverride::kNanLeft : DecisionOverride::kNanRight;
            } else if (missing_type == MissingType::Zero) {
              if (default_left && thr > kZeroThreshold) {
                ov = DecisionOverride::kNanLeft;
              } else if (!default_left && thr < -kZeroThreshold) {
                ov = DecisionOverride::kNanRight;
              } else {
                ov = default_left ? DecisionOverride::kNanLeftZeroLeft
                                  : DecisionOverride::kNanRightZeroRight;
              }
            } else {
              // MissingType::None: NaN -> 0.0 -> compare 0.0 <= thr.
              ov = (0.0 <= thr) ? DecisionOverride::kNanLeft : DecisionOverride::kNanRight;
            }
          }

          const uint32_t thr_bits = FloatToBits(thr_f32);
          auto& fmeta = ir.features[static_cast<size_t>(feat)];
          fmeta.used_numeric = true;
          if (ov == DecisionOverride::kNanLeftZeroLeft ||
              ov == DecisionOverride::kNanRightZeroRight) {
            fmeta.needs_zero_detect = true;
          }

          int cmp_id = -1;
          if (opts.share_comparators) {
            const uint64_t key =
                (static_cast<uint64_t>(static_cast<uint32_t>(feat)) << 32) |
                static_cast<uint64_t>(thr_bits);
            auto it = num_cmp_map.find(key);
            if (it != num_cmp_map.end()) {
              cmp_id = it->second;
            } else {
              cmp_id = static_cast<int>(ir.numeric_comparators.size());
              NumericComparatorIR nc;
              nc.id = cmp_id;
              nc.feature = feat;
              nc.threshold_f32 = thr_f32;
              nc.threshold_bits = thr_bits;
              nc.order_key = FloatBitsToOrderKey(thr_bits);
              nc.zero_le_threshold = (0.0f <= thr_f32);
              ir.numeric_comparators.push_back(nc);
              num_cmp_map.emplace(key, cmp_id);
            }
          } else {
            cmp_id = static_cast<int>(ir.numeric_comparators.size());
            NumericComparatorIR nc;
            nc.id = cmp_id;
            nc.feature = feat;
            nc.threshold_f32 = thr_f32;
            nc.threshold_bits = thr_bits;
            nc.order_key = FloatBitsToOrderKey(thr_bits);
            nc.zero_le_threshold = (0.0f <= thr_f32);
            ir.numeric_comparators.push_back(nc);
          }
          ir.numeric_comparators[static_cast<size_t>(cmp_id)].fanout++;

          DecisionKey dk{false, cmp_id, static_cast<uint8_t>(ov)};
          int dec_id = -1;
          if (opts.share_comparators) {
            auto it = dec_wire_map.find(dk);
            if (it != dec_wire_map.end()) {
              dec_id = it->second;
            } else {
              dec_id = static_cast<int>(ir.decisions.size());
              DecisionWireIR dw;
              dw.id = dec_id;
              dw.is_categorical = false;
              dw.source_id = cmp_id;
              dw.feature = feat;
              dw.override_mode = ov;
              ir.decisions.push_back(dw);
              dec_wire_map.emplace(dk, dec_id);
            }
          } else {
            dec_id = static_cast<int>(ir.decisions.size());
            DecisionWireIR dw;
            dw.id = dec_id;
            dw.is_categorical = false;
            dw.source_id = cmp_id;
            dw.feature = feat;
            dw.override_mode = ov;
            ir.decisions.push_back(dw);
          }
          ir.decisions[static_cast<size_t>(dec_id)].fanout++;
          pt.node_decision_id[static_cast<size_t>(j)] = dec_id;
        }
      }
    }
    pending_trees.push_back(std::move(pt));
  }

  // 4. Finalize feature metadata: sorted bin edges, used feature count, cat bit width, binned validation.
  std::vector<std::vector<float>> feat_thresholds(static_cast<size_t>(ir.num_features));
  for (const auto& nc : ir.numeric_comparators) {
    feat_thresholds[static_cast<size_t>(nc.feature)].push_back(nc.threshold_f32);
  }
  for (int f = 0; f < ir.num_features; ++f) {
    auto& fmeta = ir.features[static_cast<size_t>(f)];
    if (fmeta.used_numeric || fmeta.used_categorical) {
      ++ir.num_used_features;
    }
    auto& edges = feat_thresholds[static_cast<size_t>(f)];
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    fmeta.bin_edges = std::move(edges);

    if (fmeta.used_categorical) {
      if (fmeta.used_numeric) {
        ir.can_bin_features = false;
        if (opts.input == "binned") {
          Log::Fatal("FPGA export: feature %d is used as both numeric and categorical, "
                     "which is not supported in input='binned' mode",
                     f);
        }
      }
      fmeta.cat_id_bits = UnsignedBitsNeeded(static_cast<uint64_t>(std::max(1, fmeta.max_cat_id)));
      if (fmeta.max_cat_id >= 255) {
        ir.can_bin_features = false;
        if (opts.input == "binned") {
          Log::Fatal("FPGA export: categorical feature %d has max category id %d >= 255, "
                     "exceeding 8-bit input='binned' mode; use input='float32'",
                     f, fmeta.max_cat_id);
        }
      }
    }
    if (fmeta.used_numeric) {
      const size_t max_edges = fmeta.needs_zero_detect ? 253u : 254u;
      if (fmeta.bin_edges.size() > max_edges) {
        ir.can_bin_features = false;
        if (opts.input == "binned") {
          Log::Fatal("FPGA export: numeric feature %d has %zu distinct thresholds, exceeding "
                     "8-bit pre-binned capacity (%zu); use input='float32'",
                     f, fmeta.bin_edges.size(), max_edges);
        }
      }
    }
  }
  // Map every numeric comparator to its exact 8-bit bin threshold index.
  for (auto& nc : ir.numeric_comparators) {
    const auto& edges = ir.features[static_cast<size_t>(nc.feature)].bin_edges;
    auto it = std::lower_bound(edges.begin(), edges.end(), nc.threshold_f32);
    nc.bin_threshold = static_cast<int>(it - edges.begin());
  }

  // 5. Choose fixed-point fractional bits f and quantize all leaf values.
  const double leaf_scale_factor = 1.0 / static_cast<double>(ir.average_divisor);
  double max_abs_leaf = 0.0;
  for (const auto& pt : pending_trees) {
    const auto& lvals = Compressor::TreeAccess::LeafValues(*pt.tree);
    const int n_leaves = Compressor::TreeAccess::NumLeaves(*pt.tree);
    for (int l = 0; l < n_leaves; ++l) {
      const double v = lvals[static_cast<size_t>(l)] * leaf_scale_factor;
      if (!std::isfinite(v)) {
        Log::Fatal("FPGA export: tree %d leaf %d has non-finite value", pt.tree_index, l);
      }
      max_abs_leaf = std::max(max_abs_leaf, std::fabs(v));
    }
  }

  int chosen_f = opts.frac_bits;
  if (chosen_f < 0) {
    // Find smallest f in [8, 48] satisfying T_per_class * 2^-(f+1) <= tolerance
    // while keeping worst-case sum within signed 62-bit headroom.
    const double max_sum_abs =
        std::max(1.0, static_cast<double>(ir.num_trees_per_class) * std::max(1.0, max_abs_leaf));
    const int max_safe_f = std::max(1, 60 - static_cast<int>(std::ceil(std::log2(max_sum_abs))));
    int found_f = -1;
    for (int f = 8; f <= std::min(48, max_safe_f); ++f) {
      const double bound = static_cast<double>(ir.num_trees_per_class) * std::ldexp(1.0, -(f + 1));
      if (bound <= opts.tolerance) {
        found_f = f;
        break;
      }
    }
    if (found_f < 0) {
      const double best_bound =
          static_cast<double>(ir.num_trees_per_class) * std::ldexp(1.0, -(std::min(48, max_safe_f) + 1));
      Log::Fatal("FPGA export: cannot satisfy requested tolerance=%g within supported fixed-point "
                 "range (best achievable bound=%g at frac_bits=%d); relax tolerance or specify frac_bits",
                 opts.tolerance, best_bound, std::min(48, max_safe_f));
    }
    chosen_f = found_f;
  }
  ir.frac_bits = chosen_f;
  const double quant_scale = std::ldexp(1.0, ir.frac_bits);
  const double inv_quant_scale = std::ldexp(1.0, -ir.frac_bits);
  ir.theoretical_error_bound =
      static_cast<double>(ir.num_trees_per_class) * std::ldexp(1.0, -(ir.frac_bits + 1));

  // 6. Build TreeIRs with leaf paths and quantized leaf values.
  ir.trees.reserve(static_cast<size_t>(num_trees));
  std::vector<double> class_exact_err(static_cast<size_t>(ir.num_classes), 0.0);
  int leaf_addr_cursor = 0;

  for (const auto& pt : pending_trees) {
    TreeIR tir;
    tir.tree_index = pt.tree_index;
    tir.class_id = pt.class_id;
    tir.num_leaves = Compressor::TreeAccess::NumLeaves(*pt.tree);
    tir.leaf_addr_base = leaf_addr_cursor;
    leaf_addr_cursor += tir.num_leaves;

    const auto& lvals = Compressor::TreeAccess::LeafValues(*pt.tree);
    tir.leaf_values_scaled.resize(static_cast<size_t>(tir.num_leaves));
    tir.leaf_values_q.resize(static_cast<size_t>(tir.num_leaves));
    tir.min_q = std::numeric_limits<int64_t>::max();
    tir.max_q = std::numeric_limits<int64_t>::min();

    double max_tree_err = 0.0;
    for (int l = 0; l < tir.num_leaves; ++l) {
      const double v = lvals[static_cast<size_t>(l)] * leaf_scale_factor;
      const double scaled = v * quant_scale;
      if (std::fabs(scaled) >= static_cast<double>(int64_t{1} << 60)) {
        Log::Fatal("FPGA export: quantized leaf value overflows 60-bit fixed-point range "
                   "(tree %d leaf %d, val=%g, frac_bits=%d); reduce frac_bits",
                   pt.tree_index, l, v, ir.frac_bits);
      }
      const int64_t q = static_cast<int64_t>(std::llround(scaled));
      tir.leaf_values_scaled[static_cast<size_t>(l)] = v;
      tir.leaf_values_q[static_cast<size_t>(l)] = q;
      tir.min_q = std::min(tir.min_q, q);
      tir.max_q = std::max(tir.max_q, q);
      max_tree_err = std::max(max_tree_err, std::fabs(v - static_cast<double>(q) * inv_quant_scale));
    }
    class_exact_err[static_cast<size_t>(tir.class_id)] += max_tree_err;
    tir.output_width = SignedBitsNeeded(tir.min_q, tir.max_q);

    // Extract exact root-to-leaf decision paths via iterative DFS with cycle & coverage checks.
    tir.leaf_paths.resize(static_cast<size_t>(tir.num_leaves));
    if (tir.num_leaves > 1) {
      const auto& lc = Compressor::TreeAccess::LeftChild(*pt.tree);
      const auto& rc = Compressor::TreeAccess::RightChild(*pt.tree);
      std::vector<uint8_t> visited_internal(static_cast<size_t>(tir.num_leaves - 1), 0u);
      std::vector<uint8_t> visited_leaf(static_cast<size_t>(tir.num_leaves), 0u);
      struct Frame {
        int node;
        std::vector<PathTermIR> path;
      };
      std::vector<Frame> stack;
      stack.push_back(Frame{0, {}});
      while (!stack.empty()) {
        Frame cur = std::move(stack.back());
        stack.pop_back();
        if (cur.node < 0) {
          const int leaf_idx = ~cur.node;
          if (leaf_idx < 0 || leaf_idx >= tir.num_leaves || visited_leaf[static_cast<size_t>(leaf_idx)] != 0u) {
            Log::Fatal("FPGA export: tree %d has malformed or duplicated leaf index %d",
                       ir.tree_begin + pt.tree_index, leaf_idx);
          }
          visited_leaf[static_cast<size_t>(leaf_idx)] = 1u;
          tir.depth = std::max(tir.depth, static_cast<int>(cur.path.size()));
          tir.leaf_paths[static_cast<size_t>(leaf_idx)] = std::move(cur.path);
        } else {
          if (cur.node >= tir.num_leaves - 1 || visited_internal[static_cast<size_t>(cur.node)] != 0u) {
            Log::Fatal("FPGA export: tree %d has cycle or shared internal node %d",
                       ir.tree_begin + pt.tree_index, cur.node);
          }
          visited_internal[static_cast<size_t>(cur.node)] = 1u;
          const int dec_id = pt.node_decision_id[static_cast<size_t>(cur.node)];
          std::vector<PathTermIR> right_path = cur.path;
          right_path.push_back(PathTermIR{dec_id, false});
          stack.push_back(Frame{rc[static_cast<size_t>(cur.node)], std::move(right_path)});

          cur.path.push_back(PathTermIR{dec_id, true});
          stack.push_back(Frame{lc[static_cast<size_t>(cur.node)], std::move(cur.path)});
        }
      }
      for (int l = 0; l < tir.num_leaves; ++l) {
        if (visited_leaf[static_cast<size_t>(l)] == 0u) {
          Log::Fatal("FPGA export: tree %d has unreachable leaf %d", ir.tree_begin + pt.tree_index, l);
        }
      }
    }
    ir.max_tree_depth = std::max(ir.max_tree_depth, tir.depth);
    ir.trees.push_back(std::move(tir));
  }

  for (double e : class_exact_err) {
    ir.exact_max_error_bound = std::max(ir.exact_max_error_bound, e);
  }
  ir.dbg_leaf_bits = UnsignedBitsNeeded(static_cast<uint64_t>(std::max(1, ir.max_leaves_per_tree - 1)));

  // For reload="leaves", give every tree a uniform writable leaf register width with 2 bits headroom
  // (clamped only by 63 - ceil(log2(T_per_class)), never narrower than any tree's actual output width).
  if (opts.reload == "leaves") {
    int max_needed_w = 2;
    for (const auto& t : ir.trees) {
      max_needed_w = std::max(max_needed_w, t.output_width);
    }
    int adder_growth = 0;
    {
      int n = ir.num_trees_per_class;
      while (n > 1) {
        n = (n + 1) / 2;
        ++adder_growth;
      }
    }
    const int max_allowed_leaf_w = 63 - adder_growth;
    if (max_needed_w > max_allowed_leaf_w) {
      Log::Fatal("FPGA export: reload='leaves' requires %d-bit leaf registers plus %d adder growth bits, "
                 "exceeding 63-bit signed limit; reduce frac_bits",
                 max_needed_w, adder_growth);
    }
    const int desired_w = std::max(16, max_needed_w + 2);
    ir.leaf_reg_width = std::max(max_needed_w, std::min(desired_w, max_allowed_leaf_w));
    ir.cfg_addr_bits = UnsignedBitsNeeded(static_cast<uint64_t>(std::max(1, ir.num_leaves - 1)));
    for (auto& t : ir.trees) {
      t.output_width = ir.leaf_reg_width;
      const int64_t half = static_cast<int64_t>(1) << (ir.leaf_reg_width - 1);
      t.min_q = -half;
      t.max_q = half - 1;
    }
  } else {
    ir.leaf_reg_width = 0;
    ir.cfg_addr_bits = 1;
  }

  // 7. Build balanced binary adder trees per class with exact overflow-proof bit widths.
  ir.adder_trees.resize(static_cast<size_t>(ir.num_classes));
  int max_score_width = 2;
  int max_adder_levels = 0;
  int max_adder_stages = 0;

  for (int c = 0; c < ir.num_classes; ++c) {
    auto& at = ir.adder_trees[static_cast<size_t>(c)];
    at.class_id = c;
    for (int t = c; t < ir.num_trees; t += ir.num_classes) {
      at.tree_indices.push_back(t);
    }

    struct Sig {
      int width;
      int64_t lo;
      int64_t hi;
    };
    std::vector<Sig> cur;
    cur.reserve(at.tree_indices.size());
    for (int tidx : at.tree_indices) {
      const auto& t = ir.trees[static_cast<size_t>(tidx)];
      cur.push_back(Sig{t.output_width, t.min_q, t.max_q});
    }

    // Also prove sequential accumulation order fits int64_t (prevents any signed-overflow UB in software ref).
    {
      int64_t seq_lo = 0;
      int64_t seq_hi = 0;
      for (int tidx : at.tree_indices) {
        const auto& t = ir.trees[static_cast<size_t>(tidx)];
        if (!CheckedAddI64(seq_lo, t.min_q, &seq_lo) || !CheckedAddI64(seq_hi, t.max_q, &seq_hi)) {
          Log::Fatal("FPGA export: worst-case sequential sum for class %d overflows int64; reduce frac_bits", c);
        }
      }
    }

    int lvl = 0;
    while (cur.size() > 1) {
      std::vector<AdderNodeIR> nodes;
      std::vector<Sig> next;
      const int pairs = static_cast<int>(cur.size() / 2);
      const bool has_odd = (cur.size() % 2) == 1;
      nodes.reserve(static_cast<size_t>(pairs + (has_odd ? 1 : 0)));
      next.reserve(static_cast<size_t>(pairs + (has_odd ? 1 : 0)));

      const bool is_reg = ((lvl + 1) % opts.adder_levels_per_stage == 0) ||
                          (pairs + (has_odd ? 1 : 0) == 1);
      if (is_reg) {
        ++at.num_reg_stages;
      }

      for (int p = 0; p < pairs; ++p) {
        const auto& sa = cur[static_cast<size_t>(2 * p)];
        const auto& sb = cur[static_cast<size_t>(2 * p + 1)];
        int64_t lo = 0;
        int64_t hi = 0;
        if (!CheckedAddI64(sa.lo, sb.lo, &lo) || !CheckedAddI64(sa.hi, sb.hi, &hi)) {
          Log::Fatal("FPGA export: worst-case adder tree sum overflows int64; reduce frac_bits");
        }
        // Keep output width >= max(width_a, width_b) so canceling ranges never produce negative sign-extension!
        const int ow = std::max({SignedBitsNeeded(lo, hi), sa.width, sb.width});
        AdderNodeIR node;
        node.level = lvl;
        node.index = p;
        node.in_a = 2 * p;
        node.in_b = 2 * p + 1;
        node.width_a = sa.width;
        node.width_b = sb.width;
        node.out_width = ow;
        node.min_val = lo;
        node.max_val = hi;
        node.is_registered = is_reg;
        nodes.push_back(node);
        next.push_back(Sig{ow, lo, hi});
        ++at.num_adders;
      }
      if (has_odd) {
        const auto& sa = cur.back();
        AdderNodeIR node;
        node.level = lvl;
        node.index = pairs;
        node.in_a = static_cast<int>(cur.size()) - 1;
        node.in_b = -1;
        node.width_a = sa.width;
        node.width_b = 0;
        node.out_width = sa.width;
        node.min_val = sa.lo;
        node.max_val = sa.hi;
        node.is_registered = is_reg;
        nodes.push_back(node);
        next.push_back(sa);
      }
      at.levels.push_back(std::move(nodes));
      cur = std::move(next);
      ++lvl;
    }

    at.out_width = cur[0].width;
    at.min_sum = cur[0].lo;
    at.max_sum = cur[0].hi;
    max_score_width = std::max(max_score_width, at.out_width);
    max_adder_levels = std::max(max_adder_levels, static_cast<int>(at.levels.size()));
    max_adder_stages = std::max(max_adder_stages, at.num_reg_stages);
  }

  ir.score_width = max_score_width;
  ir.adder_tree_depth = max_adder_levels;
  ir.adder_reg_stages = max_adder_stages;
  ir.pipeline_depth = 3 + ir.adder_reg_stages;

  return ir;
}

void EvalIRFixed(const FpgaModelIR& ir,
                 const uint32_t* raw_inputs,
                 int64_t* out_fixed,
                 int* out_leaves) {
  const bool binned = (ir.opts.input == "binned");
  const size_t n_dec = ir.decisions.size();
  std::vector<uint8_t> dec_val(n_dec, 0u);

  // Stage 2: evaluate comparators and categorical tables.
  for (size_t di = 0; di < n_dec; ++di) {
    const auto& dw = ir.decisions[di];
    const uint32_t u = raw_inputs[static_cast<size_t>(dw.feature)];
    if (dw.is_categorical) {
      const auto& tbl = ir.cat_tables[static_cast<size_t>(dw.source_id)];
      const auto& fmeta = ir.features[static_cast<size_t>(dw.feature)];
      bool valid = false;
      uint32_t cid = 0u;
      if (binned) {
        cid = u & 0xFFu;
        valid = (cid < 255u);
      } else {
        valid = DecodeFloat32ToCatId(u, fmeta.cat_id_bits, &cid);
      }
      bool hit = false;
      if (valid && tbl.max_bit >= 0 && cid <= static_cast<uint32_t>(tbl.max_bit)) {
        const size_t word_idx = static_cast<size_t>(cid >> 5);
        const uint32_t bit_idx = cid & 31u;
        if (word_idx < tbl.words.size()) {
          hit = ((tbl.words[word_idx] >> bit_idx) & 1u) != 0u;
        }
      }
      dec_val[di] = hit ? 1u : 0u;
    } else {
      const auto& nc = ir.numeric_comparators[static_cast<size_t>(dw.source_id)];
      bool is_nan = false;
      bool is_zero = false;
      bool cmp = false;
      if (binned) {
        const uint32_t b = u & 0xFFu;
        is_nan = (b == 255u);
        is_zero = ir.features[static_cast<size_t>(dw.feature)].needs_zero_detect && (b == 254u);
        if (is_zero) {
          cmp = nc.zero_le_threshold;
        } else {
          cmp = (static_cast<int>(b) <= nc.bin_threshold);
        }
      } else {
        is_nan = IsFloatBitsNaN(u);
        is_zero = ((u & 0x7FFFFFFFu) <= kZeroThresholdMagBits);
        cmp = (FloatBitsToOrderKey(u) <= nc.order_key);
      }
      bool res = false;
      switch (dw.override_mode) {
        case DecisionOverride::kNanRight:
          res = !is_nan && cmp;
          break;
        case DecisionOverride::kNanLeft:
          res = is_nan || cmp;
          break;
        case DecisionOverride::kNanRightZeroRight:
          res = !is_nan && !is_zero && cmp;
          break;
        case DecisionOverride::kNanLeftZeroLeft:
          res = is_nan || is_zero || cmp;
          break;
      }
      dec_val[di] = res ? 1u : 0u;
    }
  }

  // Stage 3 & 4: select leaf per tree and sum per class using unsigned modular 2's complement
  // (zero signed-overflow UB; proven non-overflowing by ExtractFpgaModelIR).
  std::vector<uint64_t> acc_u(static_cast<size_t>(ir.num_classes), 0u);
  for (int t = 0; t < ir.num_trees; ++t) {
    const auto& tir = ir.trees[static_cast<size_t>(t)];
    int hit_leaf = 0;
    if (tir.num_leaves > 1) {
      int found = -1;
      for (int l = 0; l < tir.num_leaves; ++l) {
        bool ok = true;
        for (const auto& term : tir.leaf_paths[static_cast<size_t>(l)]) {
          const bool d = (dec_val[static_cast<size_t>(term.decision_id)] != 0u);
          if (d != term.go_left) {
            ok = false;
            break;
          }
        }
        if (ok) {
          found = l;
          break;
        }
      }
      CHECK_GE(found, 0);
      hit_leaf = found;
    }
    if (out_leaves != nullptr) {
      out_leaves[t] = hit_leaf;
    }
    acc_u[static_cast<size_t>(tir.class_id)] +=
        static_cast<uint64_t>(tir.leaf_values_q[static_cast<size_t>(hit_leaf)]);
  }
  for (int c = 0; c < ir.num_classes; ++c) {
    out_fixed[c] = static_cast<int64_t>(acc_u[static_cast<size_t>(c)]);
  }
}

std::vector<TestVector> GenerateAndVerifyTestVectors(const GBDT& gbdt,
                                                     const FpgaModelIR& ir,
                                                     const float* calib_data,
                                                     int32_t calib_nrow,
                                                     int32_t calib_ncol) {
  std::vector<std::vector<float>> float_rows;
  const int F = ir.num_features;
  const bool binned = (ir.opts.input == "binned");

  if (calib_nrow > 0) {
    if (calib_data == nullptr) {
      Log::Fatal("FPGA export: calib_data is NULL with calib_nrow=%d", calib_nrow);
    }
    if (calib_ncol != F) {
      Log::Fatal("FPGA export: calibration_data has %d columns, expected %d model features",
                 calib_ncol, F);
    }
  }

  // Compute sensible baseline values per feature (median of thresholds or 0.0f).
  std::vector<float> base_row(static_cast<size_t>(F), 0.0f);
  for (int f = 0; f < F; ++f) {
    const auto& fm = ir.features[static_cast<size_t>(f)];
    if (!fm.bin_edges.empty()) {
      base_row[static_cast<size_t>(f)] = fm.bin_edges[fm.bin_edges.size() / 2];
    } else if (fm.used_categorical && fm.max_cat_id >= 0) {
      base_row[static_cast<size_t>(f)] = 0.0f;
    }
  }

  // 1. Calibration rows (if supplied).
  if (calib_data != nullptr && calib_nrow > 0 && calib_ncol == F) {
    const int n_take = std::min<int>(calib_nrow, std::max(0, ir.opts.max_calib_rows));
    for (int r = 0; r < n_take; ++r) {
      std::vector<float> row(static_cast<size_t>(F), 0.0f);
      const float* src = calib_data + static_cast<size_t>(r) * static_cast<size_t>(calib_ncol);
      std::copy(src, src + F, row.begin());
      float_rows.push_back(std::move(row));
    }
  }

  // 2. For every distinct numeric threshold: threshold, nextafter below, nextafter above.
  //    Pack changes across distinct features simultaneously when possible to keep vector count
  //    manageable on huge models while guaranteeing every single distinct threshold is hit.
  {
    std::vector<std::vector<float>> per_feat_probes(static_cast<size_t>(F));
    size_t max_probes = 0;
    for (int f = 0; f < F; ++f) {
      const auto& fm = ir.features[static_cast<size_t>(f)];
      auto& p = per_feat_probes[static_cast<size_t>(f)];
      for (float t : fm.bin_edges) {
        p.push_back(t);
        if (std::isfinite(t)) {
          p.push_back(std::nextafter(t, -std::numeric_limits<float>::infinity()));
          p.push_back(std::nextafter(t, std::numeric_limits<float>::infinity()));
        }
      }
      // Special IEEE-754 values in every used feature.
      if (fm.used_numeric || fm.used_categorical) {
        p.push_back(std::numeric_limits<float>::quiet_NaN());
        p.push_back(0.0f);
        p.push_back(-0.0f);
        p.push_back(std::numeric_limits<float>::infinity());
        p.push_back(-std::numeric_limits<float>::infinity());
        p.push_back(std::numeric_limits<float>::denorm_min());
        p.push_back(-std::numeric_limits<float>::denorm_min());
        p.push_back(std::numeric_limits<float>::max());
        p.push_back(-std::numeric_limits<float>::max());
        p.push_back(kZeroThresholdF32);
        p.push_back(-kZeroThresholdF32);
        p.push_back(std::nextafter(kZeroThresholdF32, std::numeric_limits<float>::infinity()));
        p.push_back(std::nextafter(-kZeroThresholdF32, -std::numeric_limits<float>::infinity()));
      }
      // Categorical edge cases: seen categories, unseen category ids, negative/fractional values.
      if (fm.used_categorical) {
        const int limit = std::min(fm.max_cat_id + 4, 64);
        for (int c = 0; c <= limit; ++c) {
          p.push_back(static_cast<float>(c));
        }
        p.push_back(static_cast<float>(fm.max_cat_id + 1));
        p.push_back(static_cast<float>(fm.max_cat_id + 17));
        p.push_back(-0.5f);
        p.push_back(-1.0f);
        p.push_back(1.5f);
        p.push_back(1e20f);
      }
      max_probes = std::max(max_probes, p.size());
    }
    for (size_t i = 0; i < max_probes; ++i) {
      std::vector<float> row = base_row;
      for (int f = 0; f < F; ++f) {
        const auto& p = per_feat_probes[static_cast<size_t>(f)];
        if (!p.empty()) {
          row[static_cast<size_t>(f)] = p[i % p.size()];
        }
      }
      float_rows.push_back(std::move(row));
    }
  }

  // 3. Synthetic random rows spanning each feature's threshold range + random NaNs / categories.
  {
    std::mt19937_64 rng(ir.opts.seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const int n_syn = std::max(0, ir.opts.num_synthetic_rows);
    for (int r = 0; r < n_syn; ++r) {
      std::vector<float> row(static_cast<size_t>(F), 0.0f);
      for (int f = 0; f < F; ++f) {
        const auto& fm = ir.features[static_cast<size_t>(f)];
        const double u = u01(rng);
        if (u < 0.05) {
          row[static_cast<size_t>(f)] = std::numeric_limits<float>::quiet_NaN();
        } else if (u < 0.10) {
          row[static_cast<size_t>(f)] = 0.0f;
        } else if (fm.used_categorical && !fm.used_numeric) {
          const int hi = std::max(4, fm.max_cat_id + 3);
          std::uniform_int_distribution<int> cdist(-1, hi);
          row[static_cast<size_t>(f)] = static_cast<float>(cdist(rng));
        } else if (!fm.bin_edges.empty()) {
          // Pick around a random threshold or uniformly across [min - span, max + span].
          if (u < 0.55) {
            std::uniform_int_distribution<size_t> idist(0, fm.bin_edges.size() - 1);
            const float t = fm.bin_edges[idist(rng)];
            const int step = static_cast<int>(rng() % 3) - 1;
            if (step < 0 && std::isfinite(t)) {
              row[static_cast<size_t>(f)] =
                  std::nextafter(t, -std::numeric_limits<float>::infinity());
            } else if (step > 0 && std::isfinite(t)) {
              row[static_cast<size_t>(f)] =
                  std::nextafter(t, std::numeric_limits<float>::infinity());
            } else {
              row[static_cast<size_t>(f)] = t;
            }
          } else {
            double lo = std::numeric_limits<double>::infinity();
            double hi = -std::numeric_limits<double>::infinity();
            for (float edge : fm.bin_edges) {
              if (std::isfinite(edge)) {
                const double ed = static_cast<double>(edge);
                if (ed < lo) lo = ed;
                if (ed > hi) hi = ed;
              }
            }
            if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi) {
              lo = -10.0;
              hi = 10.0;
            }
            const double span = std::max(1.0, hi - lo);
            constexpr double kMaxSampleAbs = 1e37;
            double sample_lo = std::max(-kMaxSampleAbs, lo - 0.25 * span);
            double sample_hi = std::min(kMaxSampleAbs, hi + 0.25 * span);
            if (!std::isfinite(sample_lo) || !std::isfinite(sample_hi) || !(sample_lo < sample_hi)) {
              sample_lo = -10.0;
              sample_hi = 10.0;
            }
            std::uniform_real_distribution<double> rdist(sample_lo, sample_hi);
            row[static_cast<size_t>(f)] = static_cast<float>(rdist(rng));
          }
        } else {
          std::normal_distribution<float> ndist(0.0f, 1.0f);
          row[static_cast<size_t>(f)] = ndist(rng);
        }
      }
      float_rows.push_back(std::move(row));
    }
  }

  // Guarantee at least one baseline vector even for constant-only models with num_synthetic_rows==0.
  if (float_rows.empty()) {
    float_rows.push_back(base_row);
  }

  // 4. Evaluate every vector in EvalIRFixed AND cross-check bit-exact leaf routing
  //    and fixed-point error bound against Falcata's GBDT predictor!
  const auto& models = Compressor::GBDTAccess::Models(gbdt);
  const int tree_begin = ir.tree_begin;
  const double inv_scale = std::ldexp(1.0, -ir.frac_bits);
  const double div = static_cast<double>(ir.average_divisor);

  std::vector<TestVector> out;
  out.reserve(float_rows.size());
  std::vector<double> row_d(static_cast<size_t>(F), 0.0);
  std::vector<double> gbdt_scores(static_cast<size_t>(ir.num_classes), 0.0);

  for (size_t r = 0; r < float_rows.size(); ++r) {
    TestVector tv;
    tv.float_inputs = std::move(float_rows[r]);
    tv.raw_inputs.resize(static_cast<size_t>(F), 0u);
    tv.expected_fixed.resize(static_cast<size_t>(ir.num_classes), 0);
    tv.expected_leaves.resize(static_cast<size_t>(ir.num_trees), 0);

    for (int f = 0; f < F; ++f) {
      const float x = tv.float_inputs[static_cast<size_t>(f)];
      if (binned) {
        tv.raw_inputs[static_cast<size_t>(f)] =
            static_cast<uint32_t>(BinFeatureValue(ir.features[static_cast<size_t>(f)], x));
      } else {
        tv.raw_inputs[static_cast<size_t>(f)] = FloatToBits(x);
      }
      // PrepareDenseRow sanitizes |x| <= kZeroThreshold to 0.0 for double predictor parity.
      const double xd = static_cast<double>(x);
      row_d[static_cast<size_t>(f)] = (std::fabs(xd) <= kZeroThreshold) ? 0.0 : xd;
    }

    EvalIRFixed(ir, tv.raw_inputs.data(), tv.expected_fixed.data(), tv.expected_leaves.data());

    // Verify exact per-tree leaf match and score bound against Falcata's Tree::PredictLeafIndex
    // (summing unaveraged leaf outputs and dividing once at the end, matching ConvertRawToPrediction).
    std::fill(gbdt_scores.begin(), gbdt_scores.end(), 0.0);
    for (int t = 0; t < ir.num_trees; ++t) {
      const Tree* tree = models[static_cast<size_t>(tree_begin + t)].get();
      const int ref_leaf = tree->PredictLeafIndex(row_d.data());
      if (ref_leaf != tv.expected_leaves[static_cast<size_t>(t)]) {
        Log::Fatal("FPGA export internal verification failed: leaf mismatch at vector %zu "
                   "tree %d (expected Falcata leaf %d, got FPGA IR leaf %d)",
                   r, t, ref_leaf, tv.expected_leaves[static_cast<size_t>(t)]);
      }
      gbdt_scores[static_cast<size_t>(t % ir.num_classes)] += tree->LeafOutput(ref_leaf);
    }
    for (int c = 0; c < ir.num_classes; ++c) {
      const double ref_score = (ir.average_divisor > 1) ? (gbdt_scores[static_cast<size_t>(c)] / div)
                                                        : gbdt_scores[static_cast<size_t>(c)];
      const double hw_score = static_cast<double>(tv.expected_fixed[static_cast<size_t>(c)]) * inv_scale;
      const double diff = std::fabs(hw_score - ref_score);
      // Allow tiny double summation rounding margin on top of the exact fixed-point bound.
      const double allowed =
          ir.theoretical_error_bound + 1e-11 * std::max(1.0, std::fabs(ref_score));
      if (diff > allowed) {
        Log::Fatal("FPGA export internal verification failed: score bound exceeded at vector %zu "
                   "class %d (diff=%g > bound=%g, hw=%g, ref=%g)",
                   r, c, diff, allowed, hw_score, ref_score);
      }
    }

    out.push_back(std::move(tv));
  }

  return out;
}

}  // namespace FpgaExport
}  // namespace Falcata
