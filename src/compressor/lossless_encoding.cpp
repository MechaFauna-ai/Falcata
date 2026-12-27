/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "lossless_encoding.hpp"

#include <Falcata/objective_function.h>
#include <Falcata/tree.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Falcata/utils/zlib_codec.hpp>

#include "../boosting/gbdt.h"
#include "embedded_transform.hpp"
#include "tree_access.hpp"

namespace Falcata {
namespace Compressor {

namespace {

constexpr uint32_t kEncMagic = 0x434E4546u;  // "FENC"
constexpr uint32_t kEncVersion = 1u;
constexpr uint32_t kPoolTrailerMagic = 0x4C4F4F50u;  // "POOL"
constexpr int kMaxDepthBuckets = 32;
constexpr int kFeatDepthBuckets = 4;  // d=0, d=1, d in [2..3], d >= 4
constexpr uint32_t kRangeTop = 1u << 24;
constexpr uint32_t kRangeBot = 1u << 16;

inline int FeatDepthBucket(int depth, bool conditioned) {
  if (!conditioned) return 0;
  if (depth <= 0) return 0;
  if (depth == 1) return 1;
  if (depth <= 3) return 2;
  return 3;
}

inline uint64_t DoubleToBits(double v) {
  uint64_t b = 0;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

inline double BitsToDouble(uint64_t b) {
  double v = 0.0;
  std::memcpy(&v, &b, sizeof(v));
  return v;
}

// Carry-free 32-bit range coder (Subbotin / Schindler style) achieving <0.01 bits/symbol overhead.
class RangeEncoder {
 public:
  void Encode(uint32_t cum_low, uint32_t freq, uint32_t total) {
    range_ /= total;
    low_ += cum_low * range_;
    range_ *= freq;
    while ((low_ ^ (low_ + range_)) < kRangeTop ||
           (range_ < kRangeBot && ((range_ = (0u - low_) & (kRangeBot - 1u)), true))) {
      buf_.push_back(static_cast<char>(low_ >> 24));
      low_ <<= 8;
      range_ <<= 8;
    }
  }

  void EncodeUniform(uint32_t sym, uint32_t alphabet_size) {
    if (alphabet_size <= 1) return;
    if (alphabet_size <= 32768u) {
      Encode(sym, 1u, alphabet_size);
    } else {
      const uint32_t hi = sym >> 15;
      const uint32_t lo = sym & 32767u;
      const uint32_t hi_max = ((alphabet_size - 1u) >> 15) + 1u;
      Encode(hi, 1u, hi_max);
      const uint32_t lo_max = (hi + 1u == hi_max) ? (alphabet_size - (hi << 15)) : 32768u;
      if (lo_max > 1u) Encode(lo, 1u, lo_max);
    }
  }

  std::string Finish() {
    for (int i = 0; i < 4; ++i) {
      buf_.push_back(static_cast<char>(low_ >> 24));
      low_ <<= 8;
    }
    return std::move(buf_);
  }

 private:
  uint32_t low_ = 0;
  uint32_t range_ = 0xFFFFFFFFu;
  std::string buf_;
};

class RangeDecoder {
 public:
  RangeDecoder(const char* data, size_t len) : data_(data), len_(len), pos_(0) {
    for (int i = 0; i < 4; ++i) {
      code_ = (code_ << 8) | NextByte();
    }
  }

  uint32_t GetFreq(uint32_t total) {
    if (total == 0) {
      Log::Fatal("LosslessEncoding decompress: zero frequency total.");
    }
    range_ /= total;
    if (range_ == 0) {
      Log::Fatal("LosslessEncoding decompress: corrupted range coder state.");
    }
    uint32_t v = (code_ - low_) / range_;
    return (v >= total) ? (total - 1u) : v;
  }

  void Advance(uint32_t cum_low, uint32_t freq) {
    low_ += cum_low * range_;
    range_ *= freq;
    while ((low_ ^ (low_ + range_)) < kRangeTop ||
           (range_ < kRangeBot && ((range_ = (0u - low_) & (kRangeBot - 1u)), true))) {
      code_ = (code_ << 8) | NextByte();
      low_ <<= 8;
      range_ <<= 8;
    }
  }

  uint32_t DecodeUniform(uint32_t alphabet_size) {
    if (alphabet_size <= 1) return 0;
    if (alphabet_size <= 32768u) {
      uint32_t s = GetFreq(alphabet_size);
      Advance(s, 1u);
      return s;
    }
    const uint32_t hi_max = ((alphabet_size - 1u) >> 15) + 1u;
    const uint32_t hi = GetFreq(hi_max);
    Advance(hi, 1u);
    const uint32_t lo_max = (hi + 1u == hi_max) ? (alphabet_size - (hi << 15)) : 32768u;
    uint32_t lo = 0;
    if (lo_max > 1u) {
      lo = GetFreq(lo_max);
      Advance(lo, 1u);
    }
    return (hi << 15) | lo;
  }

 private:
  uint32_t NextByte() {
    if (pos_ < len_) {
      return static_cast<uint8_t>(data_[pos_++]);
    }
    return 0u;
  }

  const char* data_;
  size_t len_;
  size_t pos_;
  uint32_t low_ = 0;
  uint32_t range_ = 0xFFFFFFFFu;
  uint32_t code_ = 0;
};

// Normalize empirical counts to sum <= 16384 so total always fits cleanly below kRangeBot (65536).
struct FreqModel {
  std::vector<uint16_t> freq;
  std::vector<uint32_t> cum;
  uint32_t total = 0;

  void BuildFromCounts(const std::vector<uint64_t>& counts) {
    const size_t K = counts.size();
    freq.assign(K, 0);
    cum.assign(K + 1, 0);
    uint64_t sum = 0;
    for (uint64_t c : counts) sum += c;
    if (sum == 0 || K == 0) {
      total = 0;
      return;
    }
    constexpr uint32_t kMaxTotal = 16384u;
    if (sum <= kMaxTotal) {
      for (size_t i = 0; i < K; ++i) {
        freq[i] = static_cast<uint16_t>(counts[i]);
      }
    } else {
      // Scale proportionally while keeping every non-zero symbol >= 1.
      uint32_t nz = 0;
      for (uint64_t c : counts) {
        if (c > 0) ++nz;
      }
      if (nz > kMaxTotal) {
        // Alphabet exceeds 16384 active symbols: fall back to exact uniform interval coding.
        total = 0;
        return;
      }
      const uint32_t budget = kMaxTotal - nz;
      for (size_t i = 0; i < K; ++i) {
        if (counts[i] > 0) {
          uint32_t scaled = static_cast<uint32_t>((counts[i] * budget) / sum);
          freq[i] = static_cast<uint16_t>(1u + scaled);
        }
      }
    }
    uint32_t acc = 0;
    for (size_t i = 0; i < K; ++i) {
      cum[i] = acc;
      acc += freq[i];
    }
    cum[K] = acc;
    total = acc;
  }

  void BuildFromFreqs(const std::vector<uint16_t>& f) {
    freq = f;
    cum.assign(f.size() + 1, 0);
    uint32_t acc = 0;
    for (size_t i = 0; i < f.size(); ++i) {
      cum[i] = acc;
      acc += f[i];
    }
    cum[f.size()] = acc;
    total = acc;
  }

  uint32_t DecodeSymbol(RangeDecoder* dec) const {
    if (total == 0 || freq.empty()) {
      Log::Fatal("LosslessEncoding decompress: empty frequency model.");
    }
    const uint32_t target = dec->GetFreq(total);
    auto it = std::upper_bound(cum.begin(), cum.end(), target);
    if (it == cum.begin()) {
      Log::Fatal("LosslessEncoding decompress: invalid symbol lookup.");
    }
    const uint32_t sym = static_cast<uint32_t>((it - cum.begin()) - 1);
    if (sym >= freq.size() || freq[sym] == 0) {
      Log::Fatal("LosslessEncoding decompress: decoded out-of-range or zero-freq symbol.");
    }
    dec->Advance(cum[sym], freq[sym]);
    return sym;
  }

  // Decode symbol restricted to feasible sub-interval [lo, hi] (Painsky & Rosset interval coding!).
  void EncodeInRange(RangeEncoder* enc, uint32_t sym, uint32_t lo, uint32_t hi) const {
    if (lo == hi) return;
    const uint32_t sub_total = (total > 0) ? (cum[hi + 1] - cum[lo]) : 0u;
    if (sub_total > 0 && sub_total <= 32768u) {
      enc->Encode(cum[sym] - cum[lo], freq[sym], sub_total);
    } else {
      enc->EncodeUniform(sym - lo, hi - lo + 1);
    }
  }

  uint32_t DecodeInRange(RangeDecoder* dec, uint32_t lo, uint32_t hi) const {
    if (lo > hi) {
      Log::Fatal("LosslessEncoding decompress: invalid decode range.");
    }
    if (lo == hi) return lo;
    if (total > 0 && static_cast<size_t>(hi) + 1 >= cum.size()) {
      Log::Fatal("LosslessEncoding decompress: decode range exceeds frequency table.");
    }
    const uint32_t sub_total = (total > 0) ? (cum[hi + 1] - cum[lo]) : 0u;
    if (sub_total > 0 && sub_total <= 32768u) {
      const uint32_t target = dec->GetFreq(sub_total) + cum[lo];
      auto it = std::upper_bound(cum.begin() + static_cast<ptrdiff_t>(lo),
                                 cum.begin() + static_cast<ptrdiff_t>(hi + 2), target);
      if (it == cum.begin()) {
        Log::Fatal("LosslessEncoding decompress: invalid range symbol lookup.");
      }
      const uint32_t sym = static_cast<uint32_t>((it - cum.begin()) - 1);
      if (sym >= freq.size() || freq[sym] == 0) {
        Log::Fatal("LosslessEncoding decompress: decoded invalid range symbol.");
      }
      dec->Advance(cum[sym] - cum[lo], freq[sym]);
      return sym;
    }
    return lo + dec->DecodeUniform(hi - lo + 1);
  }
};

template <typename T>
inline void WritePod(std::string* out, const T& v) {
  out->append(reinterpret_cast<const char*>(&v), sizeof(T));
}

template <typename T>
inline bool ReadPod(const char* p, size_t len, size_t* pos, T* v) {
  if (*pos + sizeof(T) > len) return false;
  std::memcpy(v, p + *pos, sizeof(T));
  *pos += sizeof(T);
  return true;
}

inline void WriteVarUint(std::string* out, uint64_t v) {
  while (v >= 0x80ULL) {
    out->push_back(static_cast<char>((v & 0x7FULL) | 0x80ULL));
    v >>= 7;
  }
  out->push_back(static_cast<char>(v));
}

inline bool ReadVarUint(const char* p, size_t len, size_t* pos, uint64_t* out) {
  uint64_t v = 0;
  int shift = 0;
  while (*pos < len && shift < 64) {
    const uint8_t b = static_cast<uint8_t>(p[(*pos)++]);
    v |= static_cast<uint64_t>(b & 0x7Fu) << shift;
    if ((b & 0x80u) == 0) {
      *out = v;
      return true;
    }
    shift += 7;
  }
  return false;
}

std::string ZlibCompress(const std::string& in) {
  if (in.empty()) return std::string();
  size_t dst_len = ZlibCodec::CompressBound(in.size());
  if (dst_len == 0) {
    Log::Fatal("LosslessEncoding: input size (%zu) exceeds zlib compress bound.", in.size());
  }
  std::string out(dst_len, '\0');
  const ZlibCodec::Status rc = ZlibCodec::Compress(
      reinterpret_cast<uint8_t*>(&out[0]), &dst_len,
      reinterpret_cast<const uint8_t*>(in.data()), in.size(), 9);
  if (rc != ZlibCodec::Status::kOk) {
    Log::Fatal("LosslessEncoding: zlib compress failed (%s).", ZlibCodec::StatusString(rc));
  }
  out.resize(dst_len);
  return out;
}

std::string ZlibDecompress(const char* data, size_t compressed_len, size_t raw_len) {
  if (raw_len == 0) return std::string();
  // Cap declared uncompressed size against zlib's ~1032x theoretical max ratio (and 512 MiB hard cap)
  // so a tiny crafted header cannot trigger an OOM allocation before decompression runs.
  constexpr size_t kMaxRawBytes = 512ULL * 1024ULL * 1024ULL;
  const size_t max_ratio_bytes =
      (compressed_len > kMaxRawBytes / 1032ULL) ? kMaxRawBytes : std::max<size_t>(65536ULL, compressed_len * 1032ULL);
  if (raw_len > std::min(kMaxRawBytes, max_ratio_bytes)) {
    Log::Fatal("LosslessEncoding: declared uncompressed size (%zu) exceeds safe limit for %zu compressed bytes.",
               raw_len, compressed_len);
  }
  std::string out(raw_len, '\0');
  size_t dst_len = raw_len;
  const ZlibCodec::Status rc = ZlibCodec::Decompress(
      reinterpret_cast<uint8_t*>(&out[0]), &dst_len,
      reinterpret_cast<const uint8_t*>(data), compressed_len);
  if (rc != ZlibCodec::Status::kOk || dst_len != raw_len) {
    Log::Fatal("LosslessEncoding: zlib uncompress failed (%s).", ZlibCodec::StatusString(rc));
  }
  return out;
}

void WriteFreqModel(std::string* out, const FreqModel& fm) {
  // Sparse encoding of non-zero frequencies: count of non-zero entries + (delta_idx, freq).
  uint32_t nz = 0;
  for (uint16_t f : fm.freq) {
    if (f > 0) ++nz;
  }
  WriteVarUint(out, fm.freq.size());
  WriteVarUint(out, nz);
  uint32_t prev = 0;
  for (uint32_t i = 0; i < static_cast<uint32_t>(fm.freq.size()); ++i) {
    if (fm.freq[i] > 0) {
      WriteVarUint(out, i - prev);
      WriteVarUint(out, fm.freq[i]);
      prev = i + 1;
    }
  }
}

bool ReadFreqModel(const char* p, size_t len, size_t* pos, FreqModel* fm) {
  uint64_t k = 0, nz = 0;
  if (!ReadVarUint(p, len, pos, &k) || !ReadVarUint(p, len, pos, &nz)) return false;
  if (k > (1ULL << 26) || nz > k) return false;
  std::vector<uint16_t> f(static_cast<size_t>(k), 0);
  uint64_t idx = 0;
  for (uint64_t i = 0; i < nz; ++i) {
    uint64_t delta = 0, val = 0;
    if (!ReadVarUint(p, len, pos, &delta) || !ReadVarUint(p, len, pos, &val)) return false;
    if (val == 0 || val > 65535ULL || delta > k - idx) return false;
    idx += delta;
    if (idx >= k) return false;
    f[static_cast<size_t>(idx)] = static_cast<uint16_t>(val);
    ++idx;
  }
  fm->BuildFromFreqs(f);
  return true;
}

struct PreorderTreeEvents {
  std::vector<uint8_t> is_internal;
  std::vector<uint8_t> depth;
  std::vector<int32_t> split_feature;
  std::vector<int8_t> decision_type;
  std::vector<uint32_t> thr_idx;
  std::vector<uint8_t> thr_in_range;
  std::vector<uint32_t> thr_lo;
  std::vector<uint32_t> thr_hi;
  std::vector<double> leaf_values;
};

void CollectTreePreorder(
    const Tree& tree,
    int node,
    int depth,
    const std::vector<std::unordered_map<uint64_t, uint32_t>>& feat_thr_map,
    const std::vector<uint32_t>& feat_thr_counts,
    bool use_interval_narrowing,
    std::vector<int64_t>* lo_bound,
    std::vector<int64_t>* hi_bound,
    PreorderTreeEvents* ev) {
  const uint8_t d_clamped = static_cast<uint8_t>(std::min(depth, kMaxDepthBuckets - 1));
  if (node < 0) {
    ev->is_internal.push_back(0);
    ev->depth.push_back(d_clamped);
    ev->leaf_values.push_back(TreeAccess::LeafValues(tree)[static_cast<size_t>(~node)]);
    return;
  }
  ev->is_internal.push_back(1);
  ev->depth.push_back(d_clamped);
  const int f = TreeAccess::SplitFeature(tree)[static_cast<size_t>(node)];
  const int8_t dt = TreeAccess::DecisionType(tree)[static_cast<size_t>(node)];
  const double thr = TreeAccess::Threshold(tree)[static_cast<size_t>(node)];
  const uint32_t q = feat_thr_map[static_cast<size_t>(f)].at(DoubleToBits(thr));

  ev->split_feature.push_back(f);
  ev->decision_type.push_back(dt);
  ev->thr_idx.push_back(q);

  const int64_t cur_lo = (*lo_bound)[static_cast<size_t>(f)];
  const int64_t cur_hi = (*hi_bound)[static_cast<size_t>(f)];
  if (use_interval_narrowing && cur_lo <= static_cast<int64_t>(q) &&
      static_cast<int64_t>(q) <= cur_hi) {
    ev->thr_in_range.push_back(1);
    ev->thr_lo.push_back(static_cast<uint32_t>(cur_lo));
    ev->thr_hi.push_back(static_cast<uint32_t>(cur_hi));
  } else {
    ev->thr_in_range.push_back(0);
    ev->thr_lo.push_back(0);
    ev->thr_hi.push_back(feat_thr_counts[static_cast<size_t>(f)] - 1u);
  }

  // Recurse left (x_f <= h_{f,q} => next threshold on f must be < q)
  const int64_t saved_hi = (*hi_bound)[static_cast<size_t>(f)];
  if (use_interval_narrowing) {
    (*hi_bound)[static_cast<size_t>(f)] = std::min(saved_hi, static_cast<int64_t>(q) - 1);
  }
  CollectTreePreorder(tree, TreeAccess::LeftChild(tree)[static_cast<size_t>(node)],
                      depth + 1, feat_thr_map, feat_thr_counts, use_interval_narrowing,
                      lo_bound, hi_bound, ev);
  (*hi_bound)[static_cast<size_t>(f)] = saved_hi;

  // Recurse right (x_f > h_{f,q} => next threshold on f must be > q)
  const int64_t saved_lo = (*lo_bound)[static_cast<size_t>(f)];
  if (use_interval_narrowing) {
    (*lo_bound)[static_cast<size_t>(f)] = std::max(saved_lo, static_cast<int64_t>(q) + 1);
  }
  CollectTreePreorder(tree, TreeAccess::RightChild(tree)[static_cast<size_t>(node)],
                      depth + 1, feat_thr_map, feat_thr_counts, use_interval_narrowing,
                      lo_bound, hi_bound, ev);
  (*lo_bound)[static_cast<size_t>(f)] = saved_lo;
}

struct ReconstructedTree {
  std::vector<int> split_feature;
  std::vector<double> threshold;
  std::vector<int8_t> decision_type;
  std::vector<int> left_child;
  std::vector<int> right_child;
  std::vector<double> leaf_value;
};

int DecodeTreePreorder(
    int depth,
    bool use_depth_cond,
    bool use_interval_narrowing,
    const std::vector<FreqModel>& topo_models,
    const std::vector<FreqModel>& feat_models,
    const FreqModel& dt_model,
    const FreqModel& escape_model,
    const std::vector<FreqModel>& thr_models,
    const std::vector<std::vector<double>>& thr_dicts,
    RangeDecoder* topo_dec,
    RangeDecoder* feat_dec,
    RangeDecoder* dt_dec,
    RangeDecoder* thr_dec,
    std::vector<int64_t>* lo_bound,
    std::vector<int64_t>* hi_bound,
    const std::vector<double>& all_leaves,
    size_t* leaf_cursor,
    ReconstructedTree* out) {
  if (depth > 4096) {
    Log::Fatal("LosslessEncoding decompress: tree depth exceeds maximum safe limit (4096).");
  }
  const int d_idx = use_depth_cond ? std::min(depth, kMaxDepthBuckets - 1) : 0;
  if (static_cast<size_t>(d_idx) >= topo_models.size()) {
    Log::Fatal("LosslessEncoding decompress: depth bucket out of range.");
  }
  const uint32_t is_int = topo_models[static_cast<size_t>(d_idx)].DecodeSymbol(topo_dec);
  if (is_int == 0) {
    if (*leaf_cursor >= all_leaves.size()) {
      Log::Fatal("LosslessEncoding decompress: decoded more leaves than header count.");
    }
    const int lidx = static_cast<int>(out->leaf_value.size());
    out->leaf_value.push_back(all_leaves[(*leaf_cursor)++]);
    return ~lidx;
  }

  const int fb = FeatDepthBucket(depth, use_depth_cond);
  if (static_cast<size_t>(fb) >= feat_models.size() || thr_dicts.empty()) {
    Log::Fatal("LosslessEncoding decompress: feature model out of range.");
  }
  const FreqModel& ffm = feat_models[static_cast<size_t>(fb)];
  const int f = static_cast<int>(
      (ffm.total > 0) ? ffm.DecodeSymbol(feat_dec)
                      : feat_dec->DecodeUniform(static_cast<uint32_t>(thr_dicts.size())));
  if (f < 0 || static_cast<size_t>(f) >= thr_dicts.size() ||
      static_cast<size_t>(f) >= thr_models.size() || thr_dicts[static_cast<size_t>(f)].empty()) {
    Log::Fatal("LosslessEncoding decompress: decoded invalid split feature %d.", f);
  }
  const int8_t dt = static_cast<int8_t>(dt_model.DecodeSymbol(dt_dec));

  uint32_t q = 0;
  const uint32_t m_f = static_cast<uint32_t>(thr_dicts[static_cast<size_t>(f)].size());
  if (m_f > 1) {
    const uint32_t in_rng = use_interval_narrowing ? escape_model.DecodeSymbol(thr_dec) : 0u;
    const int64_t cur_lo = (*lo_bound)[static_cast<size_t>(f)];
    const int64_t cur_hi = (*hi_bound)[static_cast<size_t>(f)];
    if (in_rng == 1 && cur_lo >= 0 && cur_lo <= cur_hi && cur_hi < static_cast<int64_t>(m_f)) {
      q = thr_models[static_cast<size_t>(f)].DecodeInRange(
          thr_dec, static_cast<uint32_t>(cur_lo), static_cast<uint32_t>(cur_hi));
    } else {
      q = thr_models[static_cast<size_t>(f)].DecodeInRange(thr_dec, 0u, m_f - 1u);
    }
  }
  if (q >= m_f) {
    Log::Fatal("LosslessEncoding decompress: decoded threshold index out of range.");
  }

  const int node_idx = static_cast<int>(out->split_feature.size());
  out->split_feature.push_back(f);
  out->threshold.push_back(thr_dicts[static_cast<size_t>(f)][q]);
  out->decision_type.push_back(dt);
  out->left_child.push_back(0);
  out->right_child.push_back(0);

  const int64_t saved_hi = (*hi_bound)[static_cast<size_t>(f)];
  if (use_interval_narrowing) {
    (*hi_bound)[static_cast<size_t>(f)] = std::min(saved_hi, static_cast<int64_t>(q) - 1);
  }
  const int lchild = DecodeTreePreorder(
      depth + 1, use_depth_cond, use_interval_narrowing, topo_models, feat_models, dt_model,
      escape_model, thr_models, thr_dicts, topo_dec, feat_dec, dt_dec, thr_dec,
      lo_bound, hi_bound, all_leaves, leaf_cursor, out);
  (*hi_bound)[static_cast<size_t>(f)] = saved_hi;

  const int64_t saved_lo = (*lo_bound)[static_cast<size_t>(f)];
  if (use_interval_narrowing) {
    (*lo_bound)[static_cast<size_t>(f)] = std::max(saved_lo, static_cast<int64_t>(q) + 1);
  }
  const int rchild = DecodeTreePreorder(
      depth + 1, use_depth_cond, use_interval_narrowing, topo_models, feat_models, dt_model,
      escape_model, thr_models, thr_dicts, topo_dec, feat_dec, dt_dec, thr_dec,
      lo_bound, hi_bound, all_leaves, leaf_cursor, out);
  (*lo_bound)[static_cast<size_t>(f)] = saved_lo;

  out->left_child[static_cast<size_t>(node_idx)] = lchild;
  out->right_child[static_cast<size_t>(node_idx)] = rchild;
  return node_idx;
}

}  // namespace

std::string CompressLosslessEncoding(
    const GBDT& gbdt,
    const LosslessEncodingConfig& config,
    LosslessEncodingStats* out_stats) {
  const auto t0 = std::chrono::steady_clock::now();

  if (GBDTAccess::IsLinear(gbdt)) {
    Log::Fatal("LosslessEncoding compressor does not support linear_tree models.");
  }
  if (GBDTAccess::LeafValueDim(gbdt) != 1) {
    Log::Fatal("LosslessEncoding compressor supports scalar-leaf models only.");
  }

  const auto& models = GBDTAccess::Models(gbdt);
  const int num_trees = static_cast<int>(models.size());
  const int num_features = std::max(0, GBDTAccess::MaxFeatureIdx(gbdt) + 1);

  LosslessEncodingStats stats;
  stats.original_num_trees = num_trees;

  // 1. Collect per-feature unique sorted thresholds.
  std::vector<std::vector<double>> thr_dicts(static_cast<size_t>(num_features));
  for (int t = 0; t < num_trees; ++t) {
    const Tree& tree = *models[static_cast<size_t>(t)];
    if (TreeAccess::NumCat(tree) > 0) {
      Log::Fatal("LosslessEncoding compressor does not support categorical splits (tree %d).", t);
    }
    if (TreeAccess::NumOblique(tree) > 0) {
      Log::Fatal("LosslessEncoding compressor does not support oblique splits (tree %d).", t);
    }
    const int nl = TreeAccess::NumLeaves(tree);
    const int ni = std::max(0, nl - 1);
    stats.original_num_leaves += nl;
    stats.original_num_nodes += nl + ni;
    stats.original_max_depth = std::max(stats.original_max_depth, TreeAccess::ComputeTreeDepth(tree));
    const auto& sf = TreeAccess::SplitFeature(tree);
    const auto& thr = TreeAccess::Threshold(tree);
    for (int i = 0; i < ni; ++i) {
      const int f = sf[static_cast<size_t>(i)];
      thr_dicts[static_cast<size_t>(f)].push_back(thr[static_cast<size_t>(i)]);
    }
  }

  std::vector<std::unordered_map<uint64_t, uint32_t>> feat_thr_map(
      static_cast<size_t>(num_features));
  std::vector<uint32_t> feat_thr_counts(static_cast<size_t>(num_features), 0);
  for (int f = 0; f < num_features; ++f) {
    auto& td = thr_dicts[static_cast<size_t>(f)];
    std::sort(td.begin(), td.end());
    td.erase(std::unique(td.begin(), td.end()), td.end());
    feat_thr_counts[static_cast<size_t>(f)] = static_cast<uint32_t>(td.size());
    stats.unique_thresholds += static_cast<int64_t>(td.size());
    for (uint32_t q = 0; q < td.size(); ++q) {
      feat_thr_map[static_cast<size_t>(f)][DoubleToBits(td[q])] = q;
    }
  }

  // 2. Extract pre-order DFS events with path-narrowed threshold intervals across all trees.
  PreorderTreeEvents ev;
  std::vector<int64_t> lo_bound(static_cast<size_t>(num_features), 0);
  std::vector<int64_t> hi_bound(static_cast<size_t>(num_features), 0);
  for (int t = 0; t < num_trees; ++t) {
    for (int f = 0; f < num_features; ++f) {
      lo_bound[static_cast<size_t>(f)] = 0;
      hi_bound[static_cast<size_t>(f)] =
          static_cast<int64_t>(feat_thr_counts[static_cast<size_t>(f)]) - 1;
    }
    const Tree& tree = *models[static_cast<size_t>(t)];
    if (TreeAccess::NumLeaves(tree) <= 1) {
      ev.is_internal.push_back(0);
      ev.depth.push_back(0);
      ev.leaf_values.push_back(TreeAccess::LeafValues(tree)[0]);
    } else {
      CollectTreePreorder(tree, 0, 0, feat_thr_map, feat_thr_counts,
                          config.use_interval_narrowing, &lo_bound, &hi_bound, &ev);
    }
  }

  // 3. Build empirical probability models for each stream.
  const int topo_buckets = config.use_depth_conditioning ? kMaxDepthBuckets : 1;
  std::vector<std::vector<uint64_t>> topo_counts(
      static_cast<size_t>(topo_buckets), std::vector<uint64_t>(2, 0));
  for (size_t i = 0; i < ev.is_internal.size(); ++i) {
    const int b = config.use_depth_conditioning ? ev.depth[i] : 0;
    ++topo_counts[static_cast<size_t>(b)][ev.is_internal[i]];
  }
  std::vector<FreqModel> topo_models(static_cast<size_t>(topo_buckets));
  for (int b = 0; b < topo_buckets; ++b) {
    topo_models[static_cast<size_t>(b)].BuildFromCounts(topo_counts[static_cast<size_t>(b)]);
  }

  const int feat_buckets = config.use_depth_conditioning ? kFeatDepthBuckets : 1;
  std::vector<std::vector<uint64_t>> feat_counts(
      static_cast<size_t>(feat_buckets), std::vector<uint64_t>(static_cast<size_t>(num_features), 0));
  std::vector<uint64_t> dt_counts(256, 0);
  std::vector<uint64_t> escape_counts(2, 0);
  std::vector<std::vector<uint64_t>> thr_counts(static_cast<size_t>(num_features));
  for (int f = 0; f < num_features; ++f) {
    thr_counts[static_cast<size_t>(f)].assign(feat_thr_counts[static_cast<size_t>(f)], 0);
  }

  size_t int_idx = 0;
  for (size_t i = 0; i < ev.is_internal.size(); ++i) {
    if (ev.is_internal[i] == 1) {
      const int fb = FeatDepthBucket(ev.depth[i], config.use_depth_conditioning);
      const int f = ev.split_feature[int_idx];
      ++feat_counts[static_cast<size_t>(fb)][static_cast<size_t>(f)];
      ++dt_counts[static_cast<uint8_t>(ev.decision_type[int_idx])];
      if (feat_thr_counts[static_cast<size_t>(f)] > 1) {
        ++escape_counts[ev.thr_in_range[int_idx]];
      }
      ++thr_counts[static_cast<size_t>(f)][ev.thr_idx[int_idx]];
      ++int_idx;
    }
  }

  std::vector<FreqModel> feat_models(static_cast<size_t>(feat_buckets));
  for (int b = 0; b < feat_buckets; ++b) {
    feat_models[static_cast<size_t>(b)].BuildFromCounts(feat_counts[static_cast<size_t>(b)]);
  }
  FreqModel dt_model;
  dt_model.BuildFromCounts(dt_counts);
  FreqModel escape_model;
  escape_model.BuildFromCounts(escape_counts);
  std::vector<FreqModel> thr_models(static_cast<size_t>(num_features));
  for (int f = 0; f < num_features; ++f) {
    thr_models[static_cast<size_t>(f)].BuildFromCounts(thr_counts[static_cast<size_t>(f)]);
  }

  // 4. Arithmetic-encode streams: Topology, Features, DecisionType, Path-Interval Thresholds.
  RangeEncoder topo_enc;
  for (size_t i = 0; i < ev.is_internal.size(); ++i) {
    const int b = config.use_depth_conditioning ? ev.depth[i] : 0;
    const uint32_t sym = ev.is_internal[i];
    const FreqModel& fm = topo_models[static_cast<size_t>(b)];
    topo_enc.Encode(fm.cum[sym], fm.freq[sym], fm.total);
  }
  std::string topo_stream = topo_enc.Finish();

  RangeEncoder feat_enc;
  RangeEncoder dt_enc;
  RangeEncoder thr_enc;
  int_idx = 0;
  for (size_t i = 0; i < ev.is_internal.size(); ++i) {
    if (ev.is_internal[i] == 1) {
      const int fb = FeatDepthBucket(ev.depth[i], config.use_depth_conditioning);
      const uint32_t f = static_cast<uint32_t>(ev.split_feature[int_idx]);
      const FreqModel& ffm = feat_models[static_cast<size_t>(fb)];
      if (ffm.total > 0) {
        feat_enc.Encode(ffm.cum[f], ffm.freq[f], ffm.total);
      } else {
        feat_enc.EncodeUniform(f, static_cast<uint32_t>(num_features));
      }

      const uint32_t dt = static_cast<uint8_t>(ev.decision_type[int_idx]);
      dt_enc.Encode(dt_model.cum[dt], dt_model.freq[dt], dt_model.total);

      if (feat_thr_counts[f] > 1) {
        if (config.use_interval_narrowing) {
          const uint32_t ir = ev.thr_in_range[int_idx];
          thr_enc.Encode(escape_model.cum[ir], escape_model.freq[ir], escape_model.total);
        }
        thr_models[f].EncodeInRange(&thr_enc, ev.thr_idx[int_idx],
                                    ev.thr_lo[int_idx], ev.thr_hi[int_idx]);
      }
      ++int_idx;
    }
  }
  std::string feat_stream = feat_enc.Finish();
  std::string dt_stream = dt_enc.Finish();
  std::string thr_idx_stream = thr_enc.Finish();

  // 5. Encode per-feature sorted threshold dictionaries (auto-detect exact float32 precision + zlib).
  std::string thr_dict_raw;
  for (int f = 0; f < num_features; ++f) {
    const auto& td = thr_dicts[static_cast<size_t>(f)];
    WriteVarUint(&thr_dict_raw, td.size());
    bool all_f32_exact = !td.empty();
    for (double v : td) {
      if (static_cast<double>(static_cast<float>(v)) != v) {
        all_f32_exact = false;
        break;
      }
    }
    thr_dict_raw.push_back(all_f32_exact ? 1 : 0);
    if (all_f32_exact) {
      uint32_t prev = 0;
      for (double v : td) {
        float fv = static_cast<float>(v);
        uint32_t bits = 0;
        std::memcpy(&bits, &fv, sizeof(bits));
        uint32_t x = bits ^ prev;
        WritePod(&thr_dict_raw, x);
        prev = bits;
      }
    } else {
      uint64_t prev = 0;
      for (double v : td) {
        uint64_t bits = DoubleToBits(v);
        uint64_t x = bits ^ prev;
        WritePod(&thr_dict_raw, x);
        prev = bits;
      }
    }
  }
  std::string thr_dict_z = ZlibCompress(thr_dict_raw);

  // 6. Encode Leaf Values losslessly: pick smaller of (a) Unique Dictionary + Range Coding vs
  //    (b) IEEE-754 Sign/Exponent Arithmetic Coding + Mantissa byte-plane zlib.
  std::unordered_map<uint64_t, uint32_t> leaf_map;
  std::vector<double> uniq_leaves;
  std::vector<uint32_t> leaf_indices;
  leaf_indices.reserve(ev.leaf_values.size());
  std::vector<uint64_t> leaf_counts;
  for (double v : ev.leaf_values) {
    const uint64_t b = DoubleToBits(v);
    auto it = leaf_map.find(b);
    if (it == leaf_map.end()) {
      const uint32_t idx = static_cast<uint32_t>(uniq_leaves.size());
      leaf_map[b] = idx;
      uniq_leaves.push_back(v);
      leaf_counts.push_back(1);
      leaf_indices.push_back(idx);
    } else {
      ++leaf_counts[it->second];
      leaf_indices.push_back(it->second);
    }
  }
  stats.unique_leaves = static_cast<int64_t>(uniq_leaves.size());

  // Candidate A: Dictionary + Range Coding (great when leaves repeat, e.g. RFs).
  std::string leaf_cand_dict;
  const bool try_dict = !uniq_leaves.empty() &&
                        (uniq_leaves.size() <= 16384 && uniq_leaves.size() * 2 <= ev.leaf_values.size());
  if (try_dict) {
    FreqModel lfm;
    lfm.BuildFromCounts(leaf_counts);
    RangeEncoder lenc;
    for (uint32_t idx : leaf_indices) {
      lenc.Encode(lfm.cum[idx], lfm.freq[idx], lfm.total);
    }
    std::string lstream = lenc.Finish();
    std::string ltable_raw;
    WriteVarUint(&ltable_raw, uniq_leaves.size());
    for (double v : uniq_leaves) {
      WritePod(&ltable_raw, DoubleToBits(v));
    }
    WriteFreqModel(&ltable_raw, lfm);
    std::string ltable_z = ZlibCompress(ltable_raw);
    WriteVarUint(&leaf_cand_dict, ltable_raw.size());
    WriteVarUint(&leaf_cand_dict, ltable_z.size());
    leaf_cand_dict.append(ltable_z);
    WriteVarUint(&leaf_cand_dict, lstream.size());
    leaf_cand_dict.append(lstream);
  }

  // Candidate B: IEEE-754 Sign/Exponent Arithmetic Coding + Exact Mantissa Byte-Planes (zlib).
  std::string leaf_cand_ieee;
  {
    bool all_f32_exact = !ev.leaf_values.empty();
    for (double v : ev.leaf_values) {
      if (static_cast<double>(static_cast<float>(v)) != v) {
        all_f32_exact = false;
        break;
      }
    }
    std::vector<uint64_t> se_counts(4096, 0);  // 1-bit sign + 11-bit exponent
    std::vector<uint16_t> se_syms;
    se_syms.reserve(ev.leaf_values.size());
    std::string mant_planes;
    const size_t N = ev.leaf_values.size();
    if (all_f32_exact) {
      // 3 byte planes for 23-bit float32 mantissa
      mant_planes.resize(N * 3);
      for (size_t i = 0; i < N; ++i) {
        float fv = static_cast<float>(ev.leaf_values[i]);
        uint32_t bits = 0;
        std::memcpy(&bits, &fv, sizeof(bits));
        uint16_t se = static_cast<uint16_t>((bits >> 23) & 0x1FFu);
        se_syms.push_back(se);
        ++se_counts[se];
        uint32_t m = bits & 0x7FFFFFu;
        mant_planes[i] = static_cast<char>((m >> 16) & 0xFFu);
        mant_planes[N + i] = static_cast<char>((m >> 8) & 0xFFu);
        mant_planes[2 * N + i] = static_cast<char>(m & 0xFFu);
      }
    } else {
      // 7 byte planes (top 4 bits + 6 full bytes) for exact 52-bit float64 mantissa
      mant_planes.resize(N * 7);
      for (size_t i = 0; i < N; ++i) {
        uint64_t bits = DoubleToBits(ev.leaf_values[i]);
        uint16_t se = static_cast<uint16_t>((bits >> 52) & 0xFFFu);
        se_syms.push_back(se);
        ++se_counts[se];
        uint64_t m = bits & 0xFFFFFFFFFFFFFULL;
        for (int p = 0; p < 7; ++p) {
          mant_planes[static_cast<size_t>(p) * N + i] =
              static_cast<char>((m >> (48 - p * 8)) & 0xFFu);
        }
      }
    }
    FreqModel se_fm;
    se_fm.BuildFromCounts(se_counts);
    RangeEncoder se_enc;
    for (uint16_t s : se_syms) {
      se_enc.Encode(se_fm.cum[s], se_fm.freq[s], se_fm.total);
    }
    std::string se_stream = se_enc.Finish();
    std::string se_tbl_raw;
    WriteFreqModel(&se_tbl_raw, se_fm);
    std::string se_tbl_z = ZlibCompress(se_tbl_raw);
    std::string mant_z = ZlibCompress(mant_planes);

    leaf_cand_ieee.push_back(all_f32_exact ? 1 : 0);
    WriteVarUint(&leaf_cand_ieee, se_tbl_raw.size());
    WriteVarUint(&leaf_cand_ieee, se_tbl_z.size());
    leaf_cand_ieee.append(se_tbl_z);
    WriteVarUint(&leaf_cand_ieee, se_stream.size());
    leaf_cand_ieee.append(se_stream);
    WriteVarUint(&leaf_cand_ieee, mant_planes.size());
    WriteVarUint(&leaf_cand_ieee, mant_z.size());
    leaf_cand_ieee.append(mant_z);
  }

  const bool use_dict = try_dict && (leaf_cand_dict.size() < leaf_cand_ieee.size());
  stats.used_leaf_dict = use_dict;
  const std::string& leaf_payload = use_dict ? leaf_cand_dict : leaf_cand_ieee;

  // 7. Serialize metadata + model frequency tables (zlib-compressed).
  std::string meta_raw;
  WriteVarUint(&meta_raw, static_cast<uint64_t>(num_trees));
  WriteVarUint(&meta_raw, static_cast<uint64_t>(num_features));
  WriteVarUint(&meta_raw, static_cast<uint64_t>(GBDTAccess::NumClass(gbdt)));
  WriteVarUint(&meta_raw, static_cast<uint64_t>(GBDTAccess::NumTreePerIteration(gbdt)));
  meta_raw.push_back(GBDTAccess::AverageOutput(gbdt) ? 1 : 0);
  meta_raw.push_back(config.use_depth_conditioning ? 1 : 0);
  meta_raw.push_back(config.use_interval_narrowing ? 1 : 0);
  meta_raw.push_back(use_dict ? 1 : 0);
  WriteVarUint(&meta_raw, ev.leaf_values.size());

  const std::string obj_str =
      (GBDTAccess::Objective(gbdt) != nullptr) ? GBDTAccess::Objective(gbdt)->ToString() : "";
  WriteVarUint(&meta_raw, obj_str.size());
  meta_raw.append(obj_str);

  const auto& fnames = GBDTAccess::FeatureNames(gbdt);
  WriteVarUint(&meta_raw, fnames.size());
  for (const auto& fn : fnames) {
    WriteVarUint(&meta_raw, fn.size());
    meta_raw.append(fn);
  }

  std::string tables_raw;
  WriteVarUint(&tables_raw, topo_models.size());
  for (const auto& fm : topo_models) WriteFreqModel(&tables_raw, fm);
  WriteVarUint(&tables_raw, feat_models.size());
  for (const auto& fm : feat_models) WriteFreqModel(&tables_raw, fm);
  WriteFreqModel(&tables_raw, dt_model);
  WriteFreqModel(&tables_raw, escape_model);
  WriteVarUint(&tables_raw, thr_models.size());
  for (const auto& fm : thr_models) WriteFreqModel(&tables_raw, fm);

  std::string meta_z = ZlibCompress(meta_raw);
  std::string tables_z = ZlibCompress(tables_raw);

  // 8. Assemble final binary container.
  std::string out;
  WritePod(&out, kEncMagic);
  WritePod(&out, kEncVersion);

  auto append_blob = [&](const std::string& blob, uint64_t raw_sz) {
    WriteVarUint(&out, raw_sz);
    WriteVarUint(&out, blob.size());
    out.append(blob);
  };
  append_blob(meta_z, meta_raw.size());
  append_blob(tables_z, tables_raw.size());
  append_blob(thr_dict_z, thr_dict_raw.size());

  WriteVarUint(&out, topo_stream.size());
  out.append(topo_stream);
  WriteVarUint(&out, feat_stream.size());
  out.append(feat_stream);
  WriteVarUint(&out, dt_stream.size());
  out.append(dt_stream);
  WriteVarUint(&out, thr_idx_stream.size());
  out.append(thr_idx_stream);
  WriteVarUint(&out, leaf_payload.size());
  out.append(leaf_payload);

  int64_t pool_trailer_bytes = 0;
  if (gbdt.GetCatCTRPool() != nullptr || gbdt.GetFeaturePool() != nullptr || gbdt.GetObliquePool() != nullptr) {
    EmbeddedFeatureTransform xform;
    xform.InitFromBoosting(gbdt, static_cast<int32_t>(num_features));
    const std::string pool_raw = xform.SerializeTextSection();
    const std::string pool_z = ZlibCompress(pool_raw);
    const size_t before_sz = out.size();
    WritePod(&out, kPoolTrailerMagic);
    append_blob(pool_z, pool_raw.size());
    pool_trailer_bytes = static_cast<int64_t>(out.size() - before_sz);
  }

  stats.meta_bytes = static_cast<int64_t>(meta_z.size() + tables_z.size() + 8) + pool_trailer_bytes;
  stats.topology_bytes = static_cast<int64_t>(topo_stream.size());
  stats.feature_bytes = static_cast<int64_t>(feat_stream.size());
  stats.decision_bytes = static_cast<int64_t>(dt_stream.size());
  stats.threshold_dict_bytes = static_cast<int64_t>(thr_dict_z.size());
  stats.threshold_idx_bytes = static_cast<int64_t>(thr_idx_stream.size());
  stats.leaf_bytes = static_cast<int64_t>(leaf_payload.size());
  stats.total_compressed_bytes = static_cast<int64_t>(out.size());
  stats.compress_time_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  if (out_stats != nullptr) {
    *out_stats = stats;
  }
  return out;
}

std::unique_ptr<GBDT> DecompressLosslessEncoding(
    const std::string& payload,
    double* out_decompress_time_s) {
  const auto t0 = std::chrono::steady_clock::now();
  const char* p = payload.data();
  const size_t len = payload.size();
  size_t pos = 0;

  uint32_t magic = 0, version = 0;
  if (!ReadPod(p, len, &pos, &magic) || magic != kEncMagic) {
    Log::Fatal("LosslessEncoding decompress: invalid magic header.");
  }
  if (!ReadPod(p, len, &pos, &version) || version != kEncVersion) {
    Log::Fatal("LosslessEncoding decompress: unsupported version %u.", version);
  }

  auto read_zblob = [&]() -> std::string {
    uint64_t raw_sz = 0, comp_sz = 0;
    if (!ReadVarUint(p, len, &pos, &raw_sz) || !ReadVarUint(p, len, &pos, &comp_sz) ||
        comp_sz > static_cast<uint64_t>(len - pos)) {
      Log::Fatal("LosslessEncoding decompress: truncated zlib section.");
    }
    std::string dec = ZlibDecompress(p + pos, static_cast<size_t>(comp_sz), static_cast<size_t>(raw_sz));
    pos += static_cast<size_t>(comp_sz);
    return dec;
  };

  auto read_slice = [&](const char** ptr, size_t* slen) {
    uint64_t sz = 0;
    if (!ReadVarUint(p, len, &pos, &sz) || sz > static_cast<uint64_t>(len - pos)) {
      Log::Fatal("LosslessEncoding decompress: truncated stream.");
    }
    *ptr = p + pos;
    *slen = static_cast<size_t>(sz);
    pos += static_cast<size_t>(sz);
  };

  std::string meta_raw = read_zblob();
  std::string tables_raw = read_zblob();
  std::string thr_dict_raw = read_zblob();

  const char *topo_ptr = nullptr, *feat_ptr = nullptr, *dt_ptr = nullptr;
  const char *thr_ptr = nullptr, *leaf_ptr = nullptr;
  size_t topo_len = 0, feat_len = 0, dt_len = 0, thr_len = 0, leaf_len = 0;
  read_slice(&topo_ptr, &topo_len);
  read_slice(&feat_ptr, &feat_len);
  read_slice(&dt_ptr, &dt_len);
  read_slice(&thr_ptr, &thr_len);
  read_slice(&leaf_ptr, &leaf_len);

  // Parse metadata.
  size_t mpos = 0;
  uint64_t num_trees = 0, num_features = 0, num_class = 1, num_tpi = 1, total_leaves = 0;
  if (!ReadVarUint(meta_raw.data(), meta_raw.size(), &mpos, &num_trees) ||
      !ReadVarUint(meta_raw.data(), meta_raw.size(), &mpos, &num_features) ||
      !ReadVarUint(meta_raw.data(), meta_raw.size(), &mpos, &num_class) ||
      !ReadVarUint(meta_raw.data(), meta_raw.size(), &mpos, &num_tpi) ||
      mpos + 4 > meta_raw.size()) {
    Log::Fatal("LosslessEncoding decompress: corrupted metadata.");
  }
  const uint64_t kMaxInt = static_cast<uint64_t>(std::numeric_limits<int>::max());
  if (num_trees > kMaxInt || num_features > kMaxInt || num_class == 0 || num_class > kMaxInt ||
      num_tpi == 0 || num_tpi > kMaxInt) {
    Log::Fatal("LosslessEncoding decompress: invalid metadata counts (num_trees=%" PRIu64
               ", num_features=%" PRIu64 ", num_class=%" PRIu64 ", num_tpi=%" PRIu64 ").",
               num_trees, num_features, num_class, num_tpi);
  }
  if (num_trees > 0 && num_tpi != num_class) {
    Log::Fatal("LosslessEncoding decompress: inconsistent num_tree_per_iteration=%" PRIu64
               " vs num_class=%" PRIu64 ".",
               num_tpi, num_class);
  }
  if (num_trees % num_tpi != 0) {
    Log::Fatal("LosslessEncoding decompress: num_trees=%" PRIu64 " is not divisible by num_tpi=%" PRIu64 ".",
               num_trees, num_tpi);
  }
  const bool average_output = (meta_raw[mpos++] != 0);
  const bool use_depth_cond = (meta_raw[mpos++] != 0);
  const bool use_interval_narrowing = (meta_raw[mpos++] != 0);
  const bool use_leaf_dict = (meta_raw[mpos++] != 0);
  if (!ReadVarUint(meta_raw.data(), meta_raw.size(), &mpos, &total_leaves)) {
    Log::Fatal("LosslessEncoding decompress: truncated leaf count.");
  }
  if ((num_trees == 0 && total_leaves != 0) || (num_trees > 0 && total_leaves < num_trees) ||
      total_leaves > kMaxInt) {
    Log::Fatal("LosslessEncoding decompress: inconsistent total_leaves=%" PRIu64 " for num_trees=%" PRIu64 ".",
               total_leaves, num_trees);
  }
  uint64_t obj_len = 0;
  if (!ReadVarUint(meta_raw.data(), meta_raw.size(), &mpos, &obj_len) ||
      obj_len > static_cast<uint64_t>(meta_raw.size() - mpos)) {
    Log::Fatal("LosslessEncoding decompress: truncated objective.");
  }
  std::string obj_str(meta_raw.data() + mpos, static_cast<size_t>(obj_len));
  mpos += static_cast<size_t>(obj_len);
  uint64_t nfnames = 0;
  if (!ReadVarUint(meta_raw.data(), meta_raw.size(), &mpos, &nfnames)) {
    Log::Fatal("LosslessEncoding decompress: truncated feature names.");
  }
  if (nfnames != num_features) {
    Log::Fatal("LosslessEncoding decompress: feature_names count (%" PRIu64 ") != num_features (%" PRIu64 ").",
               nfnames, num_features);
  }
  if (nfnames > static_cast<uint64_t>(meta_raw.size() - mpos)) {
    Log::Fatal("LosslessEncoding decompress: truncated feature name list.");
  }
  std::vector<std::string> fnames;
  fnames.reserve(static_cast<size_t>(nfnames));
  for (uint64_t i = 0; i < nfnames; ++i) {
    uint64_t fl = 0;
    if (!ReadVarUint(meta_raw.data(), meta_raw.size(), &mpos, &fl) ||
        fl > static_cast<uint64_t>(meta_raw.size() - mpos)) {
      Log::Fatal("LosslessEncoding decompress: truncated feature name.");
    }
    fnames.emplace_back(meta_raw.data() + mpos, static_cast<size_t>(fl));
    mpos += static_cast<size_t>(fl);
  }

  // Parse probability tables.
  size_t tbl_pos = 0;
  uint64_t n_topo_m = 0, n_feat_m = 0, n_thr_m = 0;
  if (!ReadVarUint(tables_raw.data(), tables_raw.size(), &tbl_pos, &n_topo_m) ||
      n_topo_m > static_cast<uint64_t>(tables_raw.size() - tbl_pos)) {
    Log::Fatal("LosslessEncoding decompress: corrupted topo table.");
  }
  std::vector<FreqModel> topo_models(static_cast<size_t>(n_topo_m));
  for (auto& fm : topo_models) {
    if (!ReadFreqModel(tables_raw.data(), tables_raw.size(), &tbl_pos, &fm)) {
      Log::Fatal("LosslessEncoding decompress: corrupted topo freq model.");
    }
  }
  if (!ReadVarUint(tables_raw.data(), tables_raw.size(), &tbl_pos, &n_feat_m) ||
      n_feat_m > static_cast<uint64_t>(tables_raw.size() - tbl_pos)) {
    Log::Fatal("LosslessEncoding decompress: corrupted feat table.");
  }
  std::vector<FreqModel> feat_models(static_cast<size_t>(n_feat_m));
  for (auto& fm : feat_models) {
    if (!ReadFreqModel(tables_raw.data(), tables_raw.size(), &tbl_pos, &fm)) {
      Log::Fatal("LosslessEncoding decompress: corrupted feat freq model.");
    }
  }
  FreqModel dt_model, escape_model;
  if (!ReadFreqModel(tables_raw.data(), tables_raw.size(), &tbl_pos, &dt_model) ||
      !ReadFreqModel(tables_raw.data(), tables_raw.size(), &tbl_pos, &escape_model) ||
      !ReadVarUint(tables_raw.data(), tables_raw.size(), &tbl_pos, &n_thr_m) ||
      n_thr_m != num_features ||
      n_thr_m > static_cast<uint64_t>(tables_raw.size() - tbl_pos)) {
    Log::Fatal("LosslessEncoding decompress: corrupted dt/escape/thr tables.");
  }
  std::vector<FreqModel> thr_models(static_cast<size_t>(n_thr_m));
  for (auto& fm : thr_models) {
    if (!ReadFreqModel(tables_raw.data(), tables_raw.size(), &tbl_pos, &fm)) {
      Log::Fatal("LosslessEncoding decompress: corrupted thr freq model.");
    }
  }

  // Parse threshold dictionaries.
  size_t dpos = 0;
  std::vector<std::vector<double>> thr_dicts(static_cast<size_t>(num_features));
  for (uint64_t f = 0; f < num_features; ++f) {
    uint64_t m_f = 0;
    if (!ReadVarUint(thr_dict_raw.data(), thr_dict_raw.size(), &dpos, &m_f) ||
        dpos >= thr_dict_raw.size()) {
      Log::Fatal("LosslessEncoding decompress: truncated thr dict.");
    }
    const bool is_f32 = (thr_dict_raw[dpos++] != 0);
    const size_t elem_sz = is_f32 ? sizeof(uint32_t) : sizeof(uint64_t);
    if (m_f > static_cast<uint64_t>((thr_dict_raw.size() - dpos) / elem_sz)) {
      Log::Fatal("LosslessEncoding decompress: thr dict entry count exceeds buffer.");
    }
    auto& td = thr_dicts[static_cast<size_t>(f)];
    td.resize(static_cast<size_t>(m_f));
    if (is_f32) {
      uint32_t prev = 0;
      for (uint64_t i = 0; i < m_f; ++i) {
        uint32_t x = 0;
        if (!ReadPod(thr_dict_raw.data(), thr_dict_raw.size(), &dpos, &x)) {
          Log::Fatal("LosslessEncoding decompress: truncated f32 thr dict.");
        }
        uint32_t bits = prev ^ x;
        float fv = 0.0f;
        std::memcpy(&fv, &bits, sizeof(fv));
        td[static_cast<size_t>(i)] = static_cast<double>(fv);
        prev = bits;
      }
    } else {
      uint64_t prev = 0;
      for (uint64_t i = 0; i < m_f; ++i) {
        uint64_t x = 0;
        if (!ReadPod(thr_dict_raw.data(), thr_dict_raw.size(), &dpos, &x)) {
          Log::Fatal("LosslessEncoding decompress: truncated f64 thr dict.");
        }
        uint64_t bits = prev ^ x;
        td[static_cast<size_t>(i)] = BitsToDouble(bits);
        prev = bits;
      }
    }
  }

  // Decode all leaf values (cap total_leaves before allocating when huge).
  constexpr uint64_t kMaxLeaves = 64ULL * 1024ULL * 1024ULL;
  if (total_leaves > kMaxLeaves) {
    Log::Fatal("LosslessEncoding decompress: total_leaves (%" PRIu64 ") exceeds supported limit.", total_leaves);
  }
  std::vector<double> all_leaves(static_cast<size_t>(total_leaves), 0.0);
  size_t lpos = 0;
  if (use_leaf_dict) {
    uint64_t tbl_raw_sz = 0, tbl_z_sz = 0;
    if (!ReadVarUint(leaf_ptr, leaf_len, &lpos, &tbl_raw_sz) ||
        !ReadVarUint(leaf_ptr, leaf_len, &lpos, &tbl_z_sz) ||
        tbl_z_sz > static_cast<uint64_t>(leaf_len - lpos)) {
      Log::Fatal("LosslessEncoding decompress: truncated leaf dict.");
    }
    std::string ltable =
        ZlibDecompress(leaf_ptr + lpos, static_cast<size_t>(tbl_z_sz), static_cast<size_t>(tbl_raw_sz));
    lpos += static_cast<size_t>(tbl_z_sz);
    size_t ltpos = 0;
    uint64_t n_uniq = 0;
    if (!ReadVarUint(ltable.data(), ltable.size(), &ltpos, &n_uniq) ||
        n_uniq > static_cast<uint64_t>((ltable.size() - ltpos) / sizeof(uint64_t))) {
      Log::Fatal("LosslessEncoding decompress: corrupted leaf dict.");
    }
    std::vector<double> uniq_leaves(static_cast<size_t>(n_uniq));
    for (uint64_t i = 0; i < n_uniq; ++i) {
      uint64_t bits = 0;
      if (!ReadPod(ltable.data(), ltable.size(), &ltpos, &bits)) {
        Log::Fatal("LosslessEncoding decompress: truncated uniq leaves.");
      }
      uniq_leaves[static_cast<size_t>(i)] = BitsToDouble(bits);
    }
    FreqModel lfm;
    if (!ReadFreqModel(ltable.data(), ltable.size(), &ltpos, &lfm)) {
      Log::Fatal("LosslessEncoding decompress: corrupted leaf freq model.");
    }
    uint64_t lstream_sz = 0;
    if (!ReadVarUint(leaf_ptr, leaf_len, &lpos, &lstream_sz) ||
        lstream_sz > static_cast<uint64_t>(leaf_len - lpos)) {
      Log::Fatal("LosslessEncoding decompress: truncated leaf stream.");
    }
    RangeDecoder ldec(leaf_ptr + lpos, static_cast<size_t>(lstream_sz));
    for (uint64_t i = 0; i < total_leaves; ++i) {
      const uint32_t sym = lfm.DecodeSymbol(&ldec);
      if (sym >= uniq_leaves.size()) {
        Log::Fatal("LosslessEncoding decompress: leaf symbol out of range.");
      }
      all_leaves[static_cast<size_t>(i)] = uniq_leaves[sym];
    }
  } else {
    if (lpos >= leaf_len) {
      Log::Fatal("LosslessEncoding decompress: empty IEEE leaf block.");
    }
    const bool is_f32 = (leaf_ptr[lpos++] != 0);
    uint64_t se_tbl_raw_sz = 0, se_tbl_z_sz = 0, se_stream_sz = 0, mant_raw_sz = 0, mant_z_sz = 0;
    if (!ReadVarUint(leaf_ptr, leaf_len, &lpos, &se_tbl_raw_sz) ||
        !ReadVarUint(leaf_ptr, leaf_len, &lpos, &se_tbl_z_sz) ||
        se_tbl_z_sz > static_cast<uint64_t>(leaf_len - lpos)) {
      Log::Fatal("LosslessEncoding decompress: truncated se table.");
    }
    std::string se_tbl = ZlibDecompress(leaf_ptr + lpos, static_cast<size_t>(se_tbl_z_sz),
                                        static_cast<size_t>(se_tbl_raw_sz));
    lpos += static_cast<size_t>(se_tbl_z_sz);
    size_t stpos = 0;
    FreqModel se_fm;
    if (!ReadFreqModel(se_tbl.data(), se_tbl.size(), &stpos, &se_fm)) {
      Log::Fatal("LosslessEncoding decompress: corrupted se freq model.");
    }
    if (!ReadVarUint(leaf_ptr, leaf_len, &lpos, &se_stream_sz) ||
        se_stream_sz > static_cast<uint64_t>(leaf_len - lpos)) {
      Log::Fatal("LosslessEncoding decompress: truncated se stream.");
    }
    RangeDecoder se_dec(leaf_ptr + lpos, static_cast<size_t>(se_stream_sz));
    lpos += static_cast<size_t>(se_stream_sz);
    if (!ReadVarUint(leaf_ptr, leaf_len, &lpos, &mant_raw_sz) ||
        !ReadVarUint(leaf_ptr, leaf_len, &lpos, &mant_z_sz) ||
        mant_z_sz > static_cast<uint64_t>(leaf_len - lpos)) {
      Log::Fatal("LosslessEncoding decompress: truncated mantissa block.");
    }
    std::string mant = ZlibDecompress(leaf_ptr + lpos, static_cast<size_t>(mant_z_sz),
                                      static_cast<size_t>(mant_raw_sz));
    const size_t N = static_cast<size_t>(total_leaves);
    const size_t expected_mant = is_f32 ? (N * 3) : (N * 7);
    if (mant.size() != expected_mant) {
      Log::Fatal("LosslessEncoding decompress: mantissa buffer size mismatch (got %zu, expected %zu).",
                 mant.size(), expected_mant);
    }
    if (is_f32) {
      for (size_t i = 0; i < N; ++i) {
        const uint32_t se = se_fm.DecodeSymbol(&se_dec);
        if (se >= 512u) {
          Log::Fatal("LosslessEncoding decompress: f32 sign/exponent symbol out of range.");
        }
        const uint32_t m =
            (static_cast<uint32_t>(static_cast<uint8_t>(mant[i])) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(mant[N + i])) << 8) |
            static_cast<uint32_t>(static_cast<uint8_t>(mant[2 * N + i]));
        const uint32_t bits = (se << 23) | m;
        float fv = 0.0f;
        std::memcpy(&fv, &bits, sizeof(fv));
        all_leaves[i] = static_cast<double>(fv);
      }
    } else {
      for (size_t i = 0; i < N; ++i) {
        const uint64_t se = se_fm.DecodeSymbol(&se_dec);
        uint64_t m = 0;
        for (int b = 0; b < 7; ++b) {
          m |= static_cast<uint64_t>(static_cast<uint8_t>(mant[static_cast<size_t>(b) * N + i]))
               << (48 - b * 8);
        }
        all_leaves[i] = BitsToDouble((se << 52) | (m & 0xFFFFFFFFFFFFFULL));
      }
    }
  }

  // Decode all trees from the 4 range-coded streams.
  RangeDecoder topo_dec(topo_ptr, topo_len);
  RangeDecoder feat_dec(feat_ptr, feat_len);
  RangeDecoder dt_dec(dt_ptr, dt_len);
  RangeDecoder thr_dec(thr_ptr, thr_len);

  std::vector<std::unique_ptr<Tree>> trees;
  trees.reserve(static_cast<size_t>(num_trees));
  std::vector<int64_t> lo_bound(static_cast<size_t>(num_features), 0);
  std::vector<int64_t> hi_bound(static_cast<size_t>(num_features), 0);
  size_t leaf_cursor = 0;

  for (uint64_t t = 0; t < num_trees; ++t) {
    for (uint64_t f = 0; f < num_features; ++f) {
      lo_bound[static_cast<size_t>(f)] = 0;
      hi_bound[static_cast<size_t>(f)] = static_cast<int64_t>(thr_dicts[static_cast<size_t>(f)].size()) - 1;
    }
    ReconstructedTree rt;
    DecodeTreePreorder(0, use_depth_cond, use_interval_narrowing, topo_models, feat_models,
                       dt_model, escape_model, thr_models, thr_dicts, &topo_dec, &feat_dec,
                       &dt_dec, &thr_dec, &lo_bound, &hi_bound, all_leaves, &leaf_cursor, &rt);
    const int nl = static_cast<int>(rt.leaf_value.size());
    trees.push_back(TreeAccess::MakeNumericalTree(
        nl,
        std::move(rt.split_feature),
        std::move(rt.threshold),
        std::move(rt.decision_type),
        std::move(rt.left_child),
        std::move(rt.right_child),
        std::move(rt.leaf_value)));
  }
  if (leaf_cursor != all_leaves.size()) {
    Log::Fatal("LosslessEncoding decompress: decoded %zu leaves, expected %zu.",
               leaf_cursor, all_leaves.size());
  }

  // Assemble a fresh standalone GBDT from decoded metadata & trees.
  std::unique_ptr<GBDT> ref_shell(new GBDT());
  auto out = GBDTAccess::BuildFromTrees(*ref_shell, std::move(trees), average_output);
  GBDTAccess::ConfigureMetadata(out.get(),
                                static_cast<int>(num_features) - 1,
                                static_cast<int>(num_class),
                                static_cast<int>(num_tpi),
                                average_output,
                                obj_str,
                                fnames);

  if (pos < len) {
    uint32_t trailer_magic = 0;
    if (!ReadPod(p, len, &pos, &trailer_magic) || trailer_magic != kPoolTrailerMagic) {
      Log::Fatal("LosslessEncoding decompress: invalid embedded pool trailer.");
    }
    const std::string pool_text = read_zblob();
    if (pos != len) {
      Log::Fatal("LosslessEncoding decompress: unexpected trailing bytes after embedded pool section.");
    }
    EmbeddedFeatureTransform xform = EmbeddedFeatureTransform::DeserializeTextSection(
        pool_text, static_cast<int32_t>(num_features));
    // Attach in reverse execution order: ObliquePool -> FeaturePool -> CatCTRPool.
    if (xform.oblique_pool != nullptr) {
      out->SetObliquePool(std::move(xform.oblique_pool));
    }
    if (xform.feature_pool != nullptr) {
      out->SetFeaturePool(std::move(xform.feature_pool));
    }
    if (xform.cat_ctr_pool != nullptr) {
      out->SetCatCTRPool(std::move(xform.cat_ctr_pool));
    }
  }

  if (out_decompress_time_s != nullptr) {
    *out_decompress_time_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  return out;
}

}  // namespace Compressor
}  // namespace Falcata
