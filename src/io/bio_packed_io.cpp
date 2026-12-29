/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <Falcata/bin.h>
#include <Falcata/c_api.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/feature_group.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "dense_subbyte_bin.hpp"

namespace Falcata {

namespace {

inline uint8_t ReverseByteBits(uint8_t b) {
  b = static_cast<uint8_t>(((b & 0xF0u) >> 4) | ((b & 0x0Fu) << 4));
  b = static_cast<uint8_t>(((b & 0xCCu) >> 2) | ((b & 0x33u) << 2));
  b = static_cast<uint8_t>(((b & 0xAAu) >> 1) | ((b & 0x55u) << 1));
  return b;
}

inline uint8_t ReverseByte2BitPairs(uint8_t b) {
  // Reverse order of four 2-bit pairs within a byte: [p3 p2 p1 p0] -> [p0 p1 p2 p3].
  return static_cast<uint8_t>(((b & 0x03u) << 6) | ((b & 0x0Cu) << 2) |
                              ((b & 0x30u) >> 2) | ((b & 0xC0u) >> 6));
}

inline std::unique_ptr<BinMapper> Build1BitMapper(data_size_t n_rows, int64_t c0, int64_t c1) {
  auto mapper = std::make_unique<BinMapper>();
  const double inf = std::numeric_limits<double>::infinity();
  if (n_rows <= 0 || c0 == n_rows || c1 == n_rows) {
    mapper->InitSubByteNumerical({inf}, c1 > 0 ? 1.0 : 0.0, c1 > 0 ? 1.0 : 0.0,
                                 0u, 0u, MissingType::None, 1.0, true);
  } else {
    const double sr = static_cast<double>(c0) / static_cast<double>(n_rows);
    mapper->InitSubByteNumerical({kZeroThreshold, inf}, 0.0, 1.0,
                                 0u, 0u, MissingType::None, sr, false);
  }
  return mapper;
}

inline std::unique_ptr<BinMapper> Build2BitMapper(data_size_t n_rows,
                                                  int64_t c0, int64_t c1, int64_t c2, int64_t c3,
                                                  bool has_missing_code) {
  auto mapper = std::make_unique<BinMapper>();
  const double inf = std::numeric_limits<double>::infinity();
  const double nan_v = std::numeric_limits<double>::quiet_NaN();
  const int64_t non_miss = c0 + c1 + c2;
  const int distinct_non_miss = (c0 > 0 ? 1 : 0) + (c1 > 0 ? 1 : 0) + (c2 > 0 ? 1 : 0);
  if (n_rows <= 0 || (distinct_non_miss <= 1 && c3 == 0) || (non_miss == 0)) {
    double v = 0.0;
    if (c2 > 0) v = 2.0;
    else if (c1 > 0) v = 1.0;
    mapper->InitSubByteNumerical({inf}, v, v, 0u, 0u, MissingType::None, 1.0, true);
    return mapper;
  }
  const double min_v = (c0 > 0) ? 0.0 : ((c1 > 0) ? 1.0 : 2.0);
  const double max_v = (c2 > 0) ? 2.0 : ((c1 > 0) ? 1.0 : 0.0);
  const double sr = static_cast<double>(c0) / static_cast<double>(n_rows);
  const double ub15 = Common::GetDoubleUpperBound(1.5);
  const double ub25 = Common::GetDoubleUpperBound(2.5);
  if (has_missing_code && c3 > 0) {
    mapper->InitSubByteNumerical({kZeroThreshold, ub15, inf, nan_v}, min_v, max_v,
                                 0u, 0u, MissingType::NaN, sr, false);
  } else if (c2 == 0 && c3 == 0) {
    mapper->InitSubByteNumerical({kZeroThreshold, inf}, min_v, max_v,
                                 0u, 0u, MissingType::None, sr, false);
  } else if (!has_missing_code && c3 > 0) {
    // 4-level ordinal {0, 1, 2, 3} with no missing values.
    mapper->InitSubByteNumerical({kZeroThreshold, ub15, ub25, inf}, min_v, 3.0,
                                 0u, 0u, MissingType::None, sr, false);
  } else {
    mapper->InitSubByteNumerical({kZeroThreshold, ub15, inf}, min_v, max_v,
                                 0u, 0u, MissingType::None, sr, false);
  }
  return mapper;
}

inline void Count1BitBytes(const uint8_t* ptr, data_size_t n_rows, int64_t* out_c0, int64_t* out_c1) {
  const size_t full_bytes = static_cast<size_t>(n_rows) >> 3;
  int64_t c1 = 0;
  size_t i = 0;
  for (; i + 8 <= full_bytes; i += 8) {
    uint64_t w = 0ULL;
    std::memcpy(&w, ptr + i, 8);
    c1 += subbyte_detail::Popcount64(w);
  }
  for (; i < full_bytes; ++i) {
    c1 += subbyte_detail::Popcount64(static_cast<uint64_t>(ptr[i]));
  }
  const int rem = static_cast<int>(n_rows & 7);
  if (rem > 0) {
    const uint8_t mask = static_cast<uint8_t>((1u << rem) - 1u);
    c1 += subbyte_detail::Popcount64(static_cast<uint64_t>(ptr[full_bytes] & mask));
  }
  *out_c1 = c1;
  *out_c0 = static_cast<int64_t>(n_rows) - c1;
}

inline void Count2BitBytes(const uint8_t* ptr, data_size_t n_rows, int64_t counts[4]) {
  counts[0] = counts[1] = counts[2] = counts[3] = 0;
  const size_t full_bytes = static_cast<size_t>(n_rows) >> 2;
  for (size_t i = 0; i < full_bytes; ++i) {
    const uint8_t b = ptr[i];
    ++counts[b & 3u];
    ++counts[(b >> 2) & 3u];
    ++counts[(b >> 4) & 3u];
    ++counts[(b >> 6) & 3u];
  }
  const int rem = static_cast<int>(n_rows & 3);
  if (rem > 0) {
    const uint8_t b = ptr[full_bytes];
    for (int lane = 0; lane < rem; ++lane) {
      ++counts[(b >> (lane << 1)) & 3u];
    }
  }
}

// Convert a 2-bit packed column whose values are exclusively in {0, 1} into a 1-bit packed column.
inline std::unique_ptr<Bin> Downpack2BitTo1Bit(const uint8_t* src2, data_size_t n_rows) {
  auto bin1 = std::make_unique<DenseSubByteBin<1>>(n_rows, false);
  uint8_t* dst = reinterpret_cast<uint8_t*>(bin1->get_data());
  const size_t nbytes1 = DenseSubByteBin<1>::PackedBytes(n_rows);
  for (size_t b = 0; b < nbytes1; ++b) {
    uint8_t out = 0u;
    const data_size_t base = static_cast<data_size_t>(b << 3);
    for (int lane = 0; lane < 8 && (base + lane) < n_rows; ++lane) {
      const data_size_t r = base + lane;
      const uint8_t v = (src2[r >> 2] >> ((r & 3) << 1)) & 1u;
      out = static_cast<uint8_t>(out | (v << lane));
    }
    dst[b] = out;
  }
  bin1->SetLoadedFromRawData();
  return bin1;
}

inline bool ReadLinesTokens(const std::string& path,
                            std::vector<std::string>* out_col,
                            int target_col,
                            bool skip_comments,
                            std::vector<float>* out_pheno = nullptr,
                            int pheno_col = -1) {
  std::ifstream fin(path);
  if (!fin.is_open()) {
    return false;
  }
  std::string line;
  bool header_skipped = false;
  while (std::getline(fin, line)) {
    if (line.empty()) continue;
    if (skip_comments) {
      if (line.size() >= 2 && line[0] == '#' && line[1] == '#') continue;
      if (line[0] == '#') {
        header_skipped = true;
        continue;
      }
      if (!header_skipped && (line.rfind("FID", 0) == 0 || line.rfind("IID", 0) == 0 ||
                              line.rfind("CHROM", 0) == 0)) {
        header_skipped = true;
        continue;
      }
    }
    std::istringstream iss(line);
    std::string tok;
    int idx = 0;
    std::string saved_name;
    std::string saved_pheno;
    while (iss >> tok) {
      if (idx == target_col) saved_name = tok;
      if (pheno_col >= 0 && idx == pheno_col) saved_pheno = tok;
      ++idx;
    }
    if (out_col != nullptr) {
      out_col->push_back(saved_name);
    }
    if (out_pheno != nullptr && pheno_col >= 0) {
      float v = std::numeric_limits<float>::quiet_NaN();
      if (!saved_pheno.empty() && saved_pheno != "NA" && saved_pheno != "nan" && saved_pheno != "-9") {
        char* ep = nullptr;
        const float parsed = std::strtof(saved_pheno.c_str(), &ep);
        if (ep != saved_pheno.c_str()) {
          v = parsed;
        }
      }
      out_pheno->push_back(v);
    }
  }
  return true;
}

inline uint64_t ReadLittleEndianUInt(const uint8_t* p, int nbytes) {
  uint64_t v = 0;
  for (int i = 0; i < nbytes; ++i) {
    v |= static_cast<uint64_t>(p[i]) << (8 * i);
  }
  return v;
}

}  // namespace

void Dataset::ConstructFromPreloadedSubByte(
    data_size_t num_data,
    int num_total_features,
    std::vector<std::unique_ptr<BinMapper>>&& mappers,
    std::vector<std::unique_ptr<Bin>>&& bins,
    const std::vector<std::string>& feature_names,
    const Config& io_config) {
  CHECK_EQ(static_cast<int>(mappers.size()), num_total_features);
  CHECK_EQ(static_cast<int>(bins.size()), num_total_features);

  num_data_ = num_data;
  num_total_features_ = num_total_features;
  max_bin_ = io_config.max_bin;
  min_data_in_bin_ = io_config.min_data_in_bin;
  bin_construct_sample_cnt_ = io_config.bin_construct_sample_cnt;
  use_missing_ = io_config.use_missing;
  zero_as_missing_ = io_config.zero_as_missing;
  device_type_ = io_config.device_type;
  gpu_device_id_ = io_config.gpu_device_id;
  metadata_.Init(num_data_, -1, -1);

  feature_names_.clear();
  feature_names_.reserve(static_cast<size_t>(num_total_features));
  for (int f = 0; f < num_total_features; ++f) {
    if (f < static_cast<int>(feature_names.size()) && !feature_names[static_cast<size_t>(f)].empty()) {
      feature_names_.push_back(feature_names[static_cast<size_t>(f)]);
    } else {
      feature_names_.push_back("Column_" + std::to_string(f));
    }
  }

  used_feature_map_.assign(static_cast<size_t>(num_total_features), -1);
  real_feature_idx_.clear();
  feature2group_.clear();
  feature2subfeature_.clear();
  feature_groups_.clear();
  group_feature_start_.clear();
  group_feature_cnt_.clear();
  group_bin_boundaries_.clear();
  group_bin_boundaries_.push_back(0);
  numeric_feature_map_.clear();
  // SaveBinaryFile writes one (here empty) list of forced bin bounds per feature
  forced_bin_bounds_.assign(static_cast<size_t>(num_total_features), std::vector<double>());

  int used_idx = 0;
  for (int f = 0; f < num_total_features; ++f) {
    if (mappers[static_cast<size_t>(f)] == nullptr ||
        bins[static_cast<size_t>(f)] == nullptr ||
        mappers[static_cast<size_t>(f)]->is_trivial()) {
      continue;
    }
    used_feature_map_[static_cast<size_t>(f)] = used_idx;
    real_feature_idx_.push_back(f);
    feature2group_.push_back(used_idx);
    feature2subfeature_.push_back(0);
    group_feature_start_.push_back(used_idx);
    group_feature_cnt_.push_back(1);
    numeric_feature_map_.push_back(used_idx);

    bins[static_cast<size_t>(f)]->SetLoadedFromRawData();
    auto fg = std::make_unique<FeatureGroup>(std::move(mappers[static_cast<size_t>(f)]),
                                             std::move(bins[static_cast<size_t>(f)]));
    group_bin_boundaries_.push_back(group_bin_boundaries_.back() + static_cast<uint64_t>(fg->num_total_bin_));
    feature_groups_.push_back(std::move(fg));
    ++used_idx;
  }

  num_features_ = used_idx;
  num_groups_ = used_idx;
  num_numeric_features_ = used_idx;
  feature_need_push_zeros_.clear();
#ifdef USE_CUDA
  ReleaseCUDAColumnData();
  if (device_type_ == std::string("cuda")) {
    metadata_.CreateCUDAMetadata(gpu_device_id_);
  }
#endif  // USE_CUDA
  is_finish_load_ = true;
}

void Dataset::GetFeatureBitWidths(std::vector<uint8_t>* out_bit_widths,
                                  uint64_t* out_host_bin_bytes) const {
  if (out_bit_widths != nullptr) {
    out_bit_widths->assign(static_cast<size_t>(num_total_features_), 0u);
    for (int inner = 0; inner < num_features_; ++inner) {
      const int orig = real_feature_idx_[static_cast<size_t>(inner)];
      uint8_t bt = 0u;
      uint32_t min_b = 0u, max_b = 0u, mfb = 0u;
      const void* ptr = GetDenseFeatureData(inner, &bt, &min_b, &max_b, &mfb);
      if (ptr != nullptr && orig >= 0 && orig < num_total_features_) {
        (*out_bit_widths)[static_cast<size_t>(orig)] = bt;
      }
    }
  }
  if (out_host_bin_bytes != nullptr) {
    uint64_t total = 0;
    for (int g = 0; g < num_groups_; ++g) {
      const FeatureGroup* group = feature_groups_[static_cast<size_t>(g)].get();
      const int num_bins = group->is_multi_val_ ? group->num_feature_ : 1;
      for (int i = 0; i < num_bins; ++i) {
        const Bin* bin = group->is_multi_val_ ? group->multi_bin_data_[static_cast<size_t>(i)].get()
                                              : group->bin_data_.get();
        uint8_t bits = 0;
        total += bin->DenseData(&bits) != nullptr
            ? (static_cast<uint64_t>(num_data_) * bits + 7) / 8
            : static_cast<uint64_t>(bin->SizesInByte());
      }
    }
    *out_host_bin_bytes = total;
  }
}

namespace {

std::unique_ptr<Dataset> CreateFromPackedBitsImpl(
    const uint8_t* data,
    int32_t nrow,
    int32_t ncol,
    int32_t bits_per_value,
    int32_t row_major,
    int32_t bitorder_msb,
    int32_t missing_code,
    const char* parameters) {
  if (data == nullptr || nrow <= 0 || ncol <= 0) {
    Log::Fatal("FLC_DatasetCreateFromPackedBits: data must be non-null and nrow/ncol > 0.");
  }
  if (bits_per_value != 1 && bits_per_value != 2) {
    Log::Fatal("FLC_DatasetCreateFromPackedBits: bits_per_value must be 1 or 2, got %d.", bits_per_value);
  }
  Config io_config;
  auto param_map = Config::Str2Map(parameters != nullptr ? parameters : "");
  io_config.Set(param_map);

  std::vector<std::unique_ptr<BinMapper>> mappers(static_cast<size_t>(ncol));
  std::vector<std::unique_ptr<Bin>> bins(static_cast<size_t>(ncol));

  std::array<uint8_t, 256> rev1_lut{};
  std::array<uint8_t, 256> rev2_lut{};
  for (int b = 0; b < 256; ++b) {
    rev1_lut[static_cast<size_t>(b)] = ReverseByteBits(static_cast<uint8_t>(b));
    rev2_lut[static_cast<size_t>(b)] = ReverseByte2BitPairs(static_cast<uint8_t>(b));
  }

  // Optional 2-bit remapping if missing_code in {0, 1, 2} (remap missing_code -> 3).
  uint8_t code_map[4] = {0, 1, 2, 3};
  const bool has_missing_code = (bits_per_value == 2 && missing_code >= 0 && missing_code <= 3);
  if (has_missing_code && missing_code != 3) {
    int nxt = 0;
    for (int v = 0; v < 4; ++v) {
      if (v == missing_code) {
        code_map[v] = 3;
      } else {
        code_map[v] = static_cast<uint8_t>(nxt++);
      }
    }
  }
  std::array<uint8_t, 256> map2_lut{};
  for (int b = 0; b < 256; ++b) {
    const uint8_t src = bitorder_msb ? rev2_lut[static_cast<size_t>(b)] : static_cast<uint8_t>(b);
    const uint8_t v0 = code_map[src & 3u];
    const uint8_t v1 = code_map[(src >> 2) & 3u];
    const uint8_t v2 = code_map[(src >> 4) & 3u];
    const uint8_t v3 = code_map[(src >> 6) & 3u];
    map2_lut[static_cast<size_t>(b)] = static_cast<uint8_t>(v0 | (v1 << 2) | (v2 << 4) | (v3 << 6));
  }

  const int n_threads = OMP_NUM_THREADS();
  if (bits_per_value == 1) {
    const size_t col_bytes = DenseSubByteBin<1>::PackedBytes(nrow);
    const size_t row_bytes = (static_cast<size_t>(ncol) + 7) >> 3;
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int c = 0; c < ncol; ++c) {
      auto bin = std::make_unique<DenseSubByteBin<1>>(nrow, false);
      uint8_t* dst = reinterpret_cast<uint8_t*>(bin->get_data());
      if (row_major == 0) {
        const uint8_t* src = data + static_cast<size_t>(c) * col_bytes;
        if (bitorder_msb == 0) {
          std::memcpy(dst, src, col_bytes);
        } else {
          for (size_t i = 0; i < col_bytes; ++i) {
            dst[i] = rev1_lut[src[i]];
          }
        }
        const int rem = nrow & 7;
        if (rem != 0) {
          dst[col_bytes - 1] &= static_cast<uint8_t>((1u << rem) - 1u);
        }
      } else {
        const size_t src_byte_off = static_cast<size_t>(c) >> 3;
        const int src_shift = bitorder_msb ? (7 - (c & 7)) : (c & 7);
        for (size_t b = 0; b < col_bytes; ++b) {
          uint8_t packed = 0u;
          const int32_t base = static_cast<int32_t>(b << 3);
          for (int lane = 0; lane < 8 && (base + lane) < nrow; ++lane) {
            const uint8_t byte_v = data[static_cast<size_t>(base + lane) * row_bytes + src_byte_off];
            const uint8_t bit = static_cast<uint8_t>((byte_v >> src_shift) & 1u);
            packed = static_cast<uint8_t>(packed | (bit << lane));
          }
          dst[b] = packed;
        }
      }
      int64_t c0 = 0, c1 = 0;
      Count1BitBytes(dst, nrow, &c0, &c1);
      mappers[static_cast<size_t>(c)] = Build1BitMapper(nrow, c0, c1);
      bins[static_cast<size_t>(c)] = std::move(bin);
    }
  } else {
    const size_t col_bytes = DenseSubByteBin<2>::PackedBytes(nrow);
    const size_t row_bytes = (static_cast<size_t>(ncol) + 3) >> 2;
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int c = 0; c < ncol; ++c) {
      auto bin = std::make_unique<DenseSubByteBin<2>>(nrow, false);
      uint8_t* dst = reinterpret_cast<uint8_t*>(bin->get_data());
      if (row_major == 0) {
        const uint8_t* src = data + static_cast<size_t>(c) * col_bytes;
        if (bitorder_msb == 0 && (!has_missing_code || missing_code == 3)) {
          std::memcpy(dst, src, col_bytes);
        } else {
          for (size_t i = 0; i < col_bytes; ++i) {
            dst[i] = map2_lut[src[i]];
          }
        }
        const int rem = nrow & 3;
        if (rem != 0) {
          dst[col_bytes - 1] &= static_cast<uint8_t>((1u << (rem << 1)) - 1u);
        }
      } else {
        const size_t src_byte_off = static_cast<size_t>(c) >> 2;
        const int src_shift = bitorder_msb ? ((3 - (c & 3)) << 1) : ((c & 3) << 1);
        for (size_t b = 0; b < col_bytes; ++b) {
          uint8_t packed = 0u;
          const int32_t base = static_cast<int32_t>(b << 2);
          for (int lane = 0; lane < 4 && (base + lane) < nrow; ++lane) {
            const uint8_t byte_v = data[static_cast<size_t>(base + lane) * row_bytes + src_byte_off];
            const uint8_t code = code_map[(byte_v >> src_shift) & 3u];
            packed = static_cast<uint8_t>(packed | (code << (lane << 1)));
          }
          dst[b] = packed;
        }
      }
      int64_t counts[4];
      Count2BitBytes(dst, nrow, counts);
      mappers[static_cast<size_t>(c)] = Build2BitMapper(nrow, counts[0], counts[1], counts[2], counts[3],
                                                        has_missing_code);
      if (counts[2] == 0 && counts[3] == 0 && !mappers[static_cast<size_t>(c)]->is_trivial()) {
        bins[static_cast<size_t>(c)] = Downpack2BitTo1Bit(dst, nrow);
      } else {
        bins[static_cast<size_t>(c)] = std::move(bin);
      }
    }
  }

  auto ds = std::make_unique<Dataset>();
  ds->ConstructFromPreloadedSubByte(nrow, ncol, std::move(mappers), std::move(bins), {}, io_config);
  return ds;
}

std::unique_ptr<Dataset> CreateFromPlinkBedImpl(
    const char* bed_path,
    const char* bim_path,
    const char* fam_path,
    int32_t n_samples,
    int32_t n_variants,
    int32_t a1_dosage,
    int32_t load_fam_label,
    const char* parameters) {
  if (bed_path == nullptr || bed_path[0] == '\0') {
    Log::Fatal("FLC_DatasetCreateFromPlinkBed: bed_path cannot be empty.");
  }
  std::vector<std::string> variant_names;
  if (bim_path != nullptr && bim_path[0] != '\0') {
    if (!ReadLinesTokens(bim_path, &variant_names, 1, false)) {
      Log::Fatal("FLC_DatasetCreateFromPlinkBed: failed to open bim file: %s", bim_path);
    }
    if (variant_names.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      Log::Fatal("FLC_DatasetCreateFromPlinkBed: bim variant count exceeds int32 max.");
    }
    if (n_variants <= 0) {
      n_variants = static_cast<int32_t>(variant_names.size());
    }
  }
  std::vector<std::string> fam_ids;
  std::vector<float> fam_pheno;
  if (fam_path != nullptr && fam_path[0] != '\0') {
    if (!ReadLinesTokens(fam_path, &fam_ids, 1, false,
                         load_fam_label ? &fam_pheno : nullptr, load_fam_label ? 5 : -1)) {
      Log::Fatal("FLC_DatasetCreateFromPlinkBed: failed to open fam file: %s", fam_path);
    }
    if (fam_ids.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      Log::Fatal("FLC_DatasetCreateFromPlinkBed: fam sample count exceeds int32 max.");
    }
    if (n_samples <= 0) {
      n_samples = static_cast<int32_t>(fam_ids.size());
    }
  }

  std::ifstream fin(bed_path, std::ios::binary | std::ios::ate);
  if (!fin.is_open()) {
    Log::Fatal("FLC_DatasetCreateFromPlinkBed: failed to open bed file: %s", bed_path);
  }
  const std::streamoff raw_file_size = fin.tellg();
  if (raw_file_size < 3) {
    Log::Fatal("FLC_DatasetCreateFromPlinkBed: truncated bed file (< 3 bytes): %s", bed_path);
  }
  fin.seekg(0, std::ios::beg);
  uint8_t hdr[3] = {0, 0, 0};
  fin.read(reinterpret_cast<char*>(hdr), 3);
  if (!fin) {
    Log::Fatal("FLC_DatasetCreateFromPlinkBed: failed to read bed header: %s", bed_path);
  }
  if (hdr[0] != 0x6Cu || hdr[1] != 0x1Bu || (hdr[2] != 0x01u && hdr[2] != 0x00u)) {
    Log::Fatal("FLC_DatasetCreateFromPlinkBed: invalid PLINK .bed magic/mode bytes in %s", bed_path);
  }
  const bool snp_major = (hdr[2] == 0x01u);
  const uint64_t payload_bytes = static_cast<uint64_t>(raw_file_size - 3);

  if (snp_major) {
    if (n_samples <= 0) {
      Log::Fatal("FLC_DatasetCreateFromPlinkBed: n_samples must be provided or inferred from .fam.");
    }
    const uint64_t bytes_per_snp = static_cast<uint64_t>(DenseSubByteBin<2>::PackedBytes(n_samples));
    if (n_variants <= 0) {
      if (bytes_per_snp == 0ULL || (payload_bytes % bytes_per_snp) != 0ULL) {
        Log::Fatal("FLC_DatasetCreateFromPlinkBed: bed payload size %" PRIu64 " not divisible by %" PRIu64 ".",
                   payload_bytes, bytes_per_snp);
      }
      const uint64_t inferred_variants = payload_bytes / bytes_per_snp;
      if (inferred_variants == 0ULL ||
          inferred_variants > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        Log::Fatal("FLC_DatasetCreateFromPlinkBed: invalid inferred variant count %" PRIu64 ".", inferred_variants);
      }
      n_variants = static_cast<int32_t>(inferred_variants);
    }
    if (bytes_per_snp == 0ULL || static_cast<uint64_t>(n_variants) > payload_bytes / bytes_per_snp) {
      Log::Fatal("FLC_DatasetCreateFromPlinkBed: truncated bed file (expected %" PRIu64 " bytes, got %" PRIu64 ").",
                 static_cast<uint64_t>(n_variants) * bytes_per_snp, payload_bytes);
    }
  } else {
    if (n_samples <= 0 || n_variants <= 0) {
      Log::Fatal("FLC_DatasetCreateFromPlinkBed: individual-major .bed requires both n_samples and n_variants.");
    }
    const uint64_t row_bytes = static_cast<uint64_t>(DenseSubByteBin<2>::PackedBytes(n_variants));
    if (row_bytes == 0ULL || static_cast<uint64_t>(n_samples) > payload_bytes / row_bytes) {
      Log::Fatal("FLC_DatasetCreateFromPlinkBed: truncated individual-major bed file "
                 "(expected %" PRIu64 " bytes, got %" PRIu64 ").",
                 static_cast<uint64_t>(n_samples) * row_bytes, payload_bytes);
    }
  }

  // Precompute 256-entry PLINK 2-bit -> Falcata 2-bit LUT (4 genotypes at once, zero byte expansion!).
  // PLINK 1 codes: 00 = homozygous A1, 01 = missing, 10 = heterozygous, 11 = homozygous A2.
  uint8_t plink_code[4];
  if (a1_dosage != 0) {
    plink_code[0] = 2u;  // 00 -> 2 copies of A1
    plink_code[1] = 3u;  // 01 -> NaN
    plink_code[2] = 1u;  // 10 -> 1 copy of A1
    plink_code[3] = 0u;  // 11 -> 0 copies of A1
  } else {
    plink_code[0] = 0u;  // 00 -> 0 copies of ALT/A2
    plink_code[1] = 3u;  // 01 -> NaN
    plink_code[2] = 1u;  // 10 -> 1 copy of ALT/A2
    plink_code[3] = 2u;  // 11 -> 2 copies of ALT/A2
  }
  std::array<uint8_t, 256> lut{};
  for (int b = 0; b < 256; ++b) {
    const uint8_t v0 = plink_code[b & 3];
    const uint8_t v1 = plink_code[(b >> 2) & 3];
    const uint8_t v2 = plink_code[(b >> 4) & 3];
    const uint8_t v3 = plink_code[(b >> 6) & 3];
    lut[static_cast<size_t>(b)] = static_cast<uint8_t>(v0 | (v1 << 2) | (v2 << 4) | (v3 << 6));
  }

  Config io_config;
  auto param_map = Config::Str2Map(parameters != nullptr ? parameters : "");
  io_config.Set(param_map);

  std::vector<std::unique_ptr<BinMapper>> mappers(static_cast<size_t>(n_variants));
  std::vector<std::unique_ptr<Bin>> bins(static_cast<size_t>(n_variants));

  const size_t col_bytes = DenseSubByteBin<2>::PackedBytes(n_samples);
  const int n_threads = OMP_NUM_THREADS();

  if (snp_major) {
    // Stream variants in compact packed chunks (never expand to bytes on host!).
    constexpr int32_t kChunkVariants = 4096;
    std::vector<uint8_t> chunk_buf(static_cast<size_t>(std::min(n_variants, kChunkVariants)) * col_bytes);
    for (int64_t v0 = 0; v0 < static_cast<int64_t>(n_variants);) {
      const int32_t v_cnt = static_cast<int32_t>(
          std::min<int64_t>(kChunkVariants, static_cast<int64_t>(n_variants) - v0));
      const size_t read_bytes = static_cast<size_t>(v_cnt) * col_bytes;
      fin.read(reinterpret_cast<char*>(chunk_buf.data()), static_cast<std::streamsize>(read_bytes));
      if (!fin) {
        Log::Fatal("FLC_DatasetCreateFromPlinkBed: I/O error reading bed payload.");
      }
      #pragma omp parallel for num_threads(n_threads) schedule(static)
      for (int32_t dv = 0; dv < v_cnt; ++dv) {
        const int32_t v = static_cast<int32_t>(v0) + dv;
        const uint8_t* src = chunk_buf.data() + static_cast<size_t>(dv) * col_bytes;
        auto bin = std::make_unique<DenseSubByteBin<2>>(n_samples, false);
        uint8_t* dst = reinterpret_cast<uint8_t*>(bin->get_data());
        for (size_t i = 0; i < col_bytes; ++i) {
          dst[i] = lut[src[i]];
        }
        const int rem = n_samples & 3;
        if (rem != 0) {
          dst[col_bytes - 1] &= static_cast<uint8_t>((1u << (rem << 1)) - 1u);
        }
        int64_t counts[4];
        Count2BitBytes(dst, n_samples, counts);
        mappers[static_cast<size_t>(v)] = Build2BitMapper(n_samples, counts[0], counts[1], counts[2], counts[3], true);
        if (mappers[static_cast<size_t>(v)]->is_trivial()) {
          bins[static_cast<size_t>(v)].reset();
        } else if (counts[2] == 0 && counts[3] == 0) {
          bins[static_cast<size_t>(v)] = Downpack2BitTo1Bit(dst, n_samples);
        } else {
          bins[static_cast<size_t>(v)] = std::move(bin);
        }
      }
      v0 += v_cnt;
    }
  } else {
    // Individual-major .bed: read compact packed payload and bit-transpose directly into 2-bit columns.
    const size_t row_bytes = DenseSubByteBin<2>::PackedBytes(n_variants);
    std::vector<uint8_t> raw(static_cast<size_t>(n_samples) * row_bytes);
    fin.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    if (!fin) {
      Log::Fatal("FLC_DatasetCreateFromPlinkBed: I/O error reading individual-major bed payload.");
    }
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int32_t v = 0; v < n_variants; ++v) {
      auto bin = std::make_unique<DenseSubByteBin<2>>(n_samples, false);
      uint8_t* dst = reinterpret_cast<uint8_t*>(bin->get_data());
      const size_t v_byte = static_cast<size_t>(v) >> 2;
      const int v_shift = (v & 3) << 1;
      for (size_t b = 0; b < col_bytes; ++b) {
        uint8_t packed = 0u;
        const int32_t base = static_cast<int32_t>(b << 2);
        for (int lane = 0; lane < 4 && (base + lane) < n_samples; ++lane) {
          const uint8_t raw_code = (raw[static_cast<size_t>(base + lane) * row_bytes + v_byte] >> v_shift) & 3u;
          packed = static_cast<uint8_t>(packed | (plink_code[raw_code] << (lane << 1)));
        }
        dst[b] = packed;
      }
      int64_t counts[4];
      Count2BitBytes(dst, n_samples, counts);
      mappers[static_cast<size_t>(v)] = Build2BitMapper(n_samples, counts[0], counts[1], counts[2], counts[3], true);
      if (counts[2] == 0 && counts[3] == 0 && !mappers[static_cast<size_t>(v)]->is_trivial()) {
        bins[static_cast<size_t>(v)] = Downpack2BitTo1Bit(dst, n_samples);
      } else {
        bins[static_cast<size_t>(v)] = std::move(bin);
      }
    }
  }

  auto ds = std::make_unique<Dataset>();
  ds->ConstructFromPreloadedSubByte(n_samples, n_variants, std::move(mappers), std::move(bins),
                                    variant_names, io_config);
  if (load_fam_label != 0 && static_cast<int32_t>(fam_pheno.size()) == n_samples) {
    bool any_valid = false;
    for (float v : fam_pheno) {
      if (std::isfinite(v)) {
        any_valid = true;
        break;
      }
    }
    if (any_valid) {
      ds->SetFloatField("label", fam_pheno.data(), n_samples);
    }
  }
  return ds;
}

inline void Set2BitInPacked(uint8_t* dst, int32_t row, uint8_t val2) {
  const size_t bi = static_cast<size_t>(row) >> 2;
  const int sh = (row & 3) << 1;
  dst[bi] = static_cast<uint8_t>((dst[bi] & ~(3u << sh)) | ((val2 & 3u) << sh));
}

inline uint8_t Get2BitInPacked(const uint8_t* src, int32_t row) {
  return static_cast<uint8_t>((src[static_cast<size_t>(row) >> 2] >> ((row & 3) << 1)) & 3u);
}

// Decode a PLINK 2 PGEN difflist record directly into a packed 2-bit destination column.
// Per PLINK 2 PGEN spec:
//   - varint count L (number of differing samples)
//   - if L > 0:
//     - group_ct = ceil(L / 64)
//     - group_first_sample_ids: group_ct * sample_id_bytes (uint8/16/24/32 LE)
//     - group_byte_lengths (except last group): (group_ct - 1) * 1 byte (or varint? spec: 1 byte for v10? actually varint deltas)
//     - Wait: per official PGEN spec (pgenlib_read.cc):
//       1) L = read_varint()
//       2) if L == 0: done
//       3) group_ct = (L + 63) / 64
//       4) first_sample_ids[group_ct] (each sample_id_byte_ct bytes LE, where sample_id_byte_ct = 1 if N<=256, 2 if N<=65536, 3 if N<=16777216, 4 else)
//       5) packed 2-bit values array: ceil(L / 4) bytes (for non-LD difflist: 2-bit replacement genotype; for LD difflist: 2-bit replacement genotype)
//       6) sample_id_deltas: for each group, L_g - 1 varints (delta from previous sample id in group)
// Validate (when dst == nullptr) or decode (when dst != nullptr) a PLINK 2 PGEN difflist record.
// Returns the number of differing samples.
inline uint32_t ApplyPgenDifflistTo2Bit(const uint8_t* rec, size_t rec_len,
                                        int32_t n_samples, uint8_t* dst) {
  size_t pos = 0;
  auto read_varint = [&]() -> uint32_t {
    uint32_t val = 0;
    for (int byte_idx = 0; byte_idx < 5; ++byte_idx) {
      if (pos >= rec_len) {
        Log::Fatal("PLINK 2 .pgen: truncated varint in difflist record.");
      }
      const uint8_t b = rec[pos++];
      if (byte_idx == 4 && (b & 0xf0u) != 0u) {
        Log::Fatal("PLINK 2 .pgen: malformed varint in difflist record (exceeds 32 bits).");
      }
      val |= static_cast<uint32_t>(b & 0x7fu) << (byte_idx * 7);
      if ((b & 0x80u) == 0u) {
        return val;
      }
    }
    Log::Fatal("PLINK 2 .pgen: malformed varint in difflist record (> 5 bytes).");
    return 0u;
  };
  const uint32_t diff_cnt = read_varint();
  if (diff_cnt == 0u) return 0u;
  if (diff_cnt > static_cast<uint32_t>(n_samples)) {
    Log::Fatal("PLINK 2 .pgen: difflist count %u exceeds n_samples %d.", diff_cnt, n_samples);
  }
  const int sample_id_bytes = (n_samples <= 256) ? 1 : ((n_samples <= 65536) ? 2 : ((n_samples <= 16777216) ? 3 : 4));
  const uint64_t group_ct64 = (static_cast<uint64_t>(diff_cnt) + 63ULL) / 64ULL;
  const uint64_t group_hdr_bytes = group_ct64 * static_cast<uint64_t>(sample_id_bytes);
  if (group_hdr_bytes > static_cast<uint64_t>(rec_len - pos)) {
    Log::Fatal("PLINK 2 .pgen: truncated difflist group header.");
  }
  const uint32_t group_ct = static_cast<uint32_t>(group_ct64);
  std::vector<uint32_t> group_first(static_cast<size_t>(group_ct));
  for (uint32_t g = 0; g < group_ct; ++g) {
    group_first[g] = static_cast<uint32_t>(ReadLittleEndianUInt(rec + pos, sample_id_bytes));
    pos += static_cast<size_t>(sample_id_bytes);
  }
  // Skip (group_ct - 1) byte-length entries (1 byte each) if present.
  if (group_ct > 1u) {
    const uint64_t glen_bytes = static_cast<uint64_t>(group_ct - 1u);
    if (glen_bytes > static_cast<uint64_t>(rec_len - pos)) {
      Log::Fatal("PLINK 2 .pgen: truncated difflist group lengths.");
    }
    pos += static_cast<size_t>(glen_bytes);
  }
  const uint64_t vals_bytes = (static_cast<uint64_t>(diff_cnt) + 3ULL) >> 2;
  if (vals_bytes > static_cast<uint64_t>(rec_len - pos)) {
    Log::Fatal("PLINK 2 .pgen: truncated difflist values.");
  }
  const uint8_t* diff_vals = rec + pos;
  pos += static_cast<size_t>(vals_bytes);

  const uint64_t n_samples_u64 = static_cast<uint64_t>(n_samples);
  uint32_t entry = 0;
  for (uint32_t g = 0; g < group_ct; ++g) {
    uint64_t sid = static_cast<uint64_t>(group_first[g]);
    const uint32_t g_lim = std::min<uint32_t>(diff_cnt, (g + 1u) * 64u);
    if (sid >= n_samples_u64) {
      Log::Fatal("PLINK 2 .pgen: difflist sample index %" PRIu64 " out of range [0, %d).", sid, n_samples);
    }
    if (dst != nullptr) {
      const uint8_t gv = static_cast<uint8_t>((diff_vals[entry >> 2] >> ((entry & 3u) << 1)) & 3u);
      Set2BitInPacked(dst, static_cast<int32_t>(sid), gv);
    }
    ++entry;
    while (entry < g_lim) {
      sid += static_cast<uint64_t>(read_varint());
      if (sid >= n_samples_u64) {
        Log::Fatal("PLINK 2 .pgen: difflist sample index %" PRIu64 " out of range [0, %d).", sid, n_samples);
      }
      if (dst != nullptr) {
        const uint8_t gv = static_cast<uint8_t>((diff_vals[entry >> 2] >> ((entry & 3u) << 1)) & 3u);
        Set2BitInPacked(dst, static_cast<int32_t>(sid), gv);
      }
      ++entry;
    }
  }
  return diff_cnt;
}

std::unique_ptr<Dataset> CreateFromPlinkPgenImpl(
    const char* pgen_path,
    const char* pvar_path,
    const char* psam_path,
    int32_t n_samples,
    int32_t n_variants,
    const char* parameters) {
  if (pgen_path == nullptr || pgen_path[0] == '\0') {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: pgen_path cannot be empty.");
  }
  std::vector<std::string> variant_names;
  if (pvar_path != nullptr && pvar_path[0] != '\0') {
    ReadLinesTokens(pvar_path, &variant_names, 2, true);
    if (variant_names.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      Log::Fatal("FLC_DatasetCreateFromPlinkPgen: pvar variant count exceeds int32 max.");
    }
    if (n_variants <= 0 && !variant_names.empty()) {
      n_variants = static_cast<int32_t>(variant_names.size());
    }
  }
  if (psam_path != nullptr && psam_path[0] != '\0' && n_samples <= 0) {
    std::vector<std::string> sample_ids;
    if (ReadLinesTokens(psam_path, &sample_ids, 0, true)) {
      if (sample_ids.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: psam sample count exceeds int32 max.");
      }
      n_samples = static_cast<int32_t>(sample_ids.size());
    }
  }

  std::ifstream fin(pgen_path, std::ios::binary | std::ios::ate);
  if (!fin.is_open()) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: failed to open pgen file: %s", pgen_path);
  }
  const std::streamoff raw_file_size = fin.tellg();
  if (raw_file_size < 3) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated pgen file (< 3 bytes): %s", pgen_path);
  }
  const uint64_t file_size = static_cast<uint64_t>(raw_file_size);
  fin.seekg(0, std::ios::beg);
  uint8_t magic[3] = {0, 0, 0};
  fin.read(reinterpret_cast<char*>(magic), 3);
  if (!fin) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: failed to read pgen header: %s", pgen_path);
  }
  if (magic[0] != 0x6Cu || magic[1] != 0x1Bu) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: invalid PLINK 2 .pgen magic bytes in %s", pgen_path);
  }
  const uint8_t mode = magic[2];

  Config io_config;
  auto param_map = Config::Str2Map(parameters != nullptr ? parameters : "");
  io_config.Set(param_map);

  if (mode == 0x02u || mode == 0x03u) {
    // Basic fixed-width 2-bit PGEN hardcall format (00=0, 01=1, 10=2, 11=NaN).
    if (mode == 0x03u) {
      if (file_size < 11ULL) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x03 header.");
      }
      uint8_t hdr8[8];
      fin.read(reinterpret_cast<char*>(hdr8), 8);
      if (!fin) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x03 header.");
      }
      const uint64_t raw_m = ReadLittleEndianUInt(hdr8, 4);
      const uint64_t raw_n = ReadLittleEndianUInt(hdr8 + 4, 4);
      if (raw_m == 0ULL || raw_m > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
          raw_n == 0ULL || raw_n > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: invalid mode-0x03 header dimensions M=%" PRIu64 ", N=%" PRIu64 ".",
                   raw_m, raw_n);
      }
      n_variants = static_cast<int32_t>(raw_m);
      n_samples = static_cast<int32_t>(raw_n);
    }
    if (n_samples <= 0 || n_variants <= 0) {
      Log::Fatal("FLC_DatasetCreateFromPlinkPgen: mode 0x02 requires n_samples and n_variants.");
    }
    const uint64_t header_bytes = (mode == 0x03u) ? 11ULL : 3ULL;
    const uint64_t payload_bytes = file_size - header_bytes;
    const size_t col_bytes = DenseSubByteBin<2>::PackedBytes(n_samples);
    if (col_bytes == 0 || static_cast<uint64_t>(n_variants) > payload_bytes / static_cast<uint64_t>(col_bytes)) {
      Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x%02x payload.", mode);
    }
    std::vector<std::unique_ptr<BinMapper>> mappers(static_cast<size_t>(n_variants));
    std::vector<std::unique_ptr<Bin>> bins(static_cast<size_t>(n_variants));
    constexpr int32_t kChunkVariants = 4096;
    std::vector<uint8_t> chunk_buf(static_cast<size_t>(std::min(n_variants, kChunkVariants)) * col_bytes);
    const int n_threads = OMP_NUM_THREADS();
    for (int64_t v0 = 0; v0 < static_cast<int64_t>(n_variants);) {
      const int32_t v_cnt = static_cast<int32_t>(
          std::min<int64_t>(kChunkVariants, static_cast<int64_t>(n_variants) - v0));
      fin.read(reinterpret_cast<char*>(chunk_buf.data()),
               static_cast<std::streamsize>(static_cast<size_t>(v_cnt) * col_bytes));
      if (!fin) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x%02x payload.", mode);
      }
      #pragma omp parallel for num_threads(n_threads) schedule(static)
      for (int32_t dv = 0; dv < v_cnt; ++dv) {
        const int32_t v = static_cast<int32_t>(v0) + dv;
        const uint8_t* src = chunk_buf.data() + static_cast<size_t>(dv) * col_bytes;
        auto bin = std::make_unique<DenseSubByteBin<2>>(n_samples, false);
        uint8_t* dst = reinterpret_cast<uint8_t*>(bin->get_data());
        std::memcpy(dst, src, col_bytes);
        const int rem = n_samples & 3;
        if (rem != 0) {
          dst[col_bytes - 1] &= static_cast<uint8_t>((1u << (rem << 1)) - 1u);
        }
        int64_t counts[4];
        Count2BitBytes(dst, n_samples, counts);
        mappers[static_cast<size_t>(v)] = Build2BitMapper(n_samples, counts[0], counts[1], counts[2], counts[3], true);
        if (mappers[static_cast<size_t>(v)]->is_trivial()) {
          bins[static_cast<size_t>(v)].reset();
        } else if (counts[2] == 0 && counts[3] == 0) {
          bins[static_cast<size_t>(v)] = Downpack2BitTo1Bit(dst, n_samples);
        } else {
          bins[static_cast<size_t>(v)] = std::move(bin);
        }
      }
      v0 += v_cnt;
    }
    auto ds = std::make_unique<Dataset>();
    ds->ConstructFromPreloadedSubByte(n_samples, n_variants, std::move(mappers), std::move(bins),
                                      variant_names, io_config);
    return ds;
  }

  if (mode != 0x10u) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: unsupported PGEN mode byte 0x%02x (supported: 0x02, 0x03, 0x10).",
               mode);
  }
  if (file_size < 12ULL) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x10 header.");
  }
  uint8_t hdr9[9];
  fin.read(reinterpret_cast<char*>(hdr9), 9);
  if (!fin) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x10 header.");
  }
  const uint64_t raw_variants = ReadLittleEndianUInt(hdr9, 4);
  const uint64_t raw_samples = ReadLittleEndianUInt(hdr9 + 4, 4);
  const uint8_t hdr_ctrl = hdr9[8];
  if (raw_variants == 0ULL || raw_variants > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
      raw_samples == 0ULL || raw_samples > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: invalid header dimensions M=%" PRIu64 ", N=%" PRIu64 ".",
               raw_variants, raw_samples);
  }
  n_variants = static_cast<int32_t>(raw_variants);
  n_samples = static_cast<int32_t>(raw_samples);

  // Decode header control byte (bits 0..3: variant-type & record-length storage).
  // Validate remaining file size BEFORE allocating metadata or variant buffers so damaged
  // headers cannot trigger multi-gigabyte allocations.
  const uint8_t fmt = hdr_ctrl & 0x0fu;
  const uint64_t remaining_after_hdr = file_size - 12ULL;
  const size_t col_bytes2 = DenseSubByteBin<2>::PackedBytes(n_samples);
  const size_t col_bytes1 = DenseSubByteBin<1>::PackedBytes(n_samples);

  std::vector<uint8_t> vtypes;
  std::vector<uint32_t> vlens;
  uint64_t payload_remaining = remaining_after_hdr;

  if (fmt == 0u) {
    // Fixed 2-bit hardcall payload right after header.
    if (col_bytes2 == 0 ||
        static_cast<uint64_t>(n_variants) > remaining_after_hdr / static_cast<uint64_t>(col_bytes2)) {
      Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x10 payload.");
    }
    vtypes.assign(static_cast<size_t>(n_variants), 0u);
    vlens.assign(static_cast<size_t>(n_variants), static_cast<uint32_t>(col_bytes2));
  } else {
    if (fmt > 8u) {
      Log::Fatal("FLC_DatasetCreateFromPlinkPgen: unsupported header control format 0x%02x.", hdr_ctrl);
    }
    const bool vtype_is_8bit = (fmt >= 5u);
    const int len_bytes = vtype_is_8bit ? static_cast<int>(fmt - 4u) : static_cast<int>(fmt);
    const uint64_t num_blocks = (static_cast<uint64_t>(n_variants) + 65535ULL) / 65536ULL;
    const uint64_t block_offsets_bytes = num_blocks * 8ULL;
    const uint64_t vt_bytes = vtype_is_8bit
                                  ? static_cast<uint64_t>(n_variants)
                                  : ((static_cast<uint64_t>(n_variants) + 1ULL) >> 1);
    const uint64_t vl_bytes = static_cast<uint64_t>(n_variants) * static_cast<uint64_t>(len_bytes);
    const uint64_t nonref_bytes =
        ((hdr_ctrl & 0xc0u) == 0xc0u) ? ((static_cast<uint64_t>(n_variants) + 7ULL) >> 3) : 0ULL;
    const uint64_t meta_bytes = block_offsets_bytes + vt_bytes + vl_bytes + nonref_bytes;
    if (meta_bytes > remaining_after_hdr) {
      Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x10 metadata arrays.");
    }
    payload_remaining = remaining_after_hdr - meta_bytes;

    vtypes.assign(static_cast<size_t>(n_variants), 0u);
    vlens.assign(static_cast<size_t>(n_variants), 0u);

    // Skip block file-offset array (8 bytes * num_blocks).
    fin.seekg(static_cast<std::streamoff>(block_offsets_bytes), std::ios::cur);
    // Read variant-type array.
    if (vtype_is_8bit) {
      fin.read(reinterpret_cast<char*>(vtypes.data()), static_cast<std::streamsize>(n_variants));
    } else {
      std::vector<uint8_t> vt_raw(static_cast<size_t>(vt_bytes));
      fin.read(reinterpret_cast<char*>(vt_raw.data()), static_cast<std::streamsize>(vt_bytes));
      for (int32_t v = 0; v < n_variants; ++v) {
        vtypes[static_cast<size_t>(v)] =
            static_cast<uint8_t>((vt_raw[static_cast<size_t>(v) >> 1] >> ((v & 1) << 2)) & 0x0fu);
      }
    }
    // Read record-length array.
    std::vector<uint8_t> vl_raw(static_cast<size_t>(vl_bytes));
    fin.read(reinterpret_cast<char*>(vl_raw.data()), static_cast<std::streamsize>(vl_bytes));
    for (int32_t v = 0; v < n_variants; ++v) {
      vlens[static_cast<size_t>(v)] = static_cast<uint32_t>(
          ReadLittleEndianUInt(vl_raw.data() + static_cast<size_t>(v) * static_cast<size_t>(len_bytes), len_bytes));
    }
    // Optional nonref flags bitvector (bits 6..7 == 0b11 -> explicit ceil(M/8) bytes).
    if (nonref_bytes > 0ULL) {
      fin.seekg(static_cast<std::streamoff>(nonref_bytes), std::ios::cur);
    }
    if (!fin) {
      Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x10 metadata arrays.");
    }
    // Validate that all variant record lengths fit in the remaining payload and that
    // uncompressed hardcall variants carry enough bytes BEFORE allocating output buffers.
    uint64_t total_rec_bytes = 0ULL;
    for (int32_t v = 0; v < n_variants; ++v) {
      const uint64_t rlen = static_cast<uint64_t>(vlens[static_cast<size_t>(v)]);
      const uint8_t vt = vtypes[static_cast<size_t>(v)] & 0x07u;
      if (vt == 0u && rlen < static_cast<uint64_t>(col_bytes2)) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated 2-bit record for variant %d.", v);
      }
      if (vt == 1u && rlen < static_cast<uint64_t>(col_bytes1)) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated 1-bit record for variant %d.", v);
      }
      if (rlen > payload_remaining - total_rec_bytes) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated variant %d record.", v);
      }
      total_rec_bytes += rlen;
    }
  }

  bool has_ld_variant = false;
  for (int32_t v = 0; v < n_variants; ++v) {
    const uint8_t vt = vtypes[static_cast<size_t>(v)] & 0x07u;
    if (vt == 2u || vt == 3u) {
      has_ld_variant = true;
      break;
    }
  }

  std::vector<std::unique_ptr<BinMapper>> mappers(static_cast<size_t>(n_variants));
  std::vector<std::unique_ptr<Bin>> bins(static_cast<size_t>(n_variants));
  std::vector<uint8_t> rec_buf;
  // Allocate prev_ref_2bit lazily only when the file contains LD-compressed variants (vt == 2/3)
  // and a preceding non-constant variant needs to be retained.
  std::vector<uint8_t> prev_ref_2bit;
  bool prev_ref_is_const = true;
  uint8_t prev_ref_const_val = 0u;
  const uint8_t maj_fill[4] = {0x00u, 0x55u, 0xAAu, 0xFFu};

  for (int32_t v = 0; v < n_variants; ++v) {
    const uint8_t vt = vtypes[static_cast<size_t>(v)] & 0x07u;
    const uint32_t rlen = vlens[static_cast<size_t>(v)];
    rec_buf.resize(rlen);
    if (rlen > 0) {
      fin.read(reinterpret_cast<char*>(rec_buf.data()), static_cast<std::streamsize>(rlen));
      if (!fin) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated variant %d record.", v);
      }
    }
    if (vt == 1u) {
      // 1-bit biallelic variant: copy directly into DenseSubByteBin<1>!
      auto bin1 = std::make_unique<DenseSubByteBin<1>>(n_samples, false);
      uint8_t* dst = reinterpret_cast<uint8_t*>(bin1->get_data());
      std::memset(dst, 0, col_bytes1);
      std::memcpy(dst, rec_buf.data(), std::min<size_t>(rlen, col_bytes1));
      const int rem = n_samples & 7;
      if (rem != 0) {
        dst[col_bytes1 - 1] &= static_cast<uint8_t>((1u << rem) - 1u);
      }
      int64_t c0 = 0, c1 = 0;
      Count1BitBytes(dst, n_samples, &c0, &c1);
      mappers[static_cast<size_t>(v)] = Build1BitMapper(n_samples, c0, c1);
      if (has_ld_variant) {
        if (c0 == n_samples || c1 == n_samples) {
          prev_ref_is_const = true;
          prev_ref_const_val = (c1 == n_samples) ? 1u : 0u;
        } else {
          prev_ref_2bit.assign(col_bytes2, 0u);
          for (int32_t r = 0; r < n_samples; ++r) {
            const uint8_t b1 = (dst[static_cast<size_t>(r) >> 3] >> (r & 7)) & 1u;
            if (b1 != 0u) Set2BitInPacked(prev_ref_2bit.data(), r, 1u);
          }
          prev_ref_is_const = false;
        }
      }
      if (!mappers[static_cast<size_t>(v)]->is_trivial()) {
        bins[static_cast<size_t>(v)] = std::move(bin1);
      }
    } else {
      if (vt >= 2u) {
        // Validate the difflist BEFORE allocating a full n_samples 2-bit column buffer so
        // malformed tiny records with huge header n_samples fail without allocating hundreds of MiB.
        const uint32_t diff_cnt = ApplyPgenDifflistTo2Bit(rec_buf.data(), rlen, n_samples, nullptr);
        if (vt >= 4u && diff_cnt == 0u) {
          const uint8_t maj = static_cast<uint8_t>(vt - 4u);
          int64_t counts[4] = {0, 0, 0, 0};
          counts[maj] = static_cast<int64_t>(n_samples);
          mappers[static_cast<size_t>(v)] =
              Build2BitMapper(n_samples, counts[0], counts[1], counts[2], counts[3], true);
          prev_ref_is_const = true;
          prev_ref_const_val = maj;
          continue;
        }
        if ((vt == 2u || vt == 3u) && diff_cnt == 0u && prev_ref_is_const) {
          const uint8_t base_val =
              (vt == 3u && (prev_ref_const_val == 0u || prev_ref_const_val == 2u))
                  ? static_cast<uint8_t>(2u - prev_ref_const_val)
                  : prev_ref_const_val;
          int64_t counts[4] = {0, 0, 0, 0};
          counts[base_val] = static_cast<int64_t>(n_samples);
          mappers[static_cast<size_t>(v)] =
              Build2BitMapper(n_samples, counts[0], counts[1], counts[2], counts[3], true);
          continue;
        }
      }
      auto bin2 = std::make_unique<DenseSubByteBin<2>>(n_samples, false);
      uint8_t* dst = reinterpret_cast<uint8_t*>(bin2->get_data());
      if (vt == 0u) {
        std::memset(dst, 0, col_bytes2);
        std::memcpy(dst, rec_buf.data(), std::min<size_t>(rlen, col_bytes2));
        if (has_ld_variant) {
          prev_ref_2bit.resize(col_bytes2);
          std::memcpy(prev_ref_2bit.data(), dst, col_bytes2);
          prev_ref_is_const = false;
        }
      } else if (vt == 2u || vt == 3u) {
        // LD-compressed relative to previous reference (vt == 3 inverts 0<->2 first).
        if (prev_ref_is_const) {
          const uint8_t base_val =
              (vt == 3u && (prev_ref_const_val == 0u || prev_ref_const_val == 2u))
                  ? static_cast<uint8_t>(2u - prev_ref_const_val)
                  : prev_ref_const_val;
          std::memset(dst, maj_fill[base_val], col_bytes2);
        } else if (vt == 2u) {
          std::memcpy(dst, prev_ref_2bit.data(), col_bytes2);
        } else {
          for (int32_t r = 0; r < n_samples; ++r) {
            const uint8_t g = Get2BitInPacked(prev_ref_2bit.data(), r);
            Set2BitInPacked(dst, r, (g == 0u) ? 2u : ((g == 2u) ? 0u : g));
          }
        }
        ApplyPgenDifflistTo2Bit(rec_buf.data(), rlen, n_samples, dst);
      } else {
        // vt in {4, 5, 6, 7}: sparse difflist with majority genotype (vt - 4).
        const uint8_t maj = static_cast<uint8_t>(vt - 4u);
        std::memset(dst, maj_fill[maj], col_bytes2);
        ApplyPgenDifflistTo2Bit(rec_buf.data(), rlen, n_samples, dst);
        if (has_ld_variant) {
          prev_ref_2bit.resize(col_bytes2);
          std::memcpy(prev_ref_2bit.data(), dst, col_bytes2);
          prev_ref_is_const = false;
        }
      }
      const int rem = n_samples & 3;
      if (rem != 0) {
        dst[col_bytes2 - 1] &= static_cast<uint8_t>((1u << (rem << 1)) - 1u);
      }
      int64_t counts[4];
      Count2BitBytes(dst, n_samples, counts);
      mappers[static_cast<size_t>(v)] = Build2BitMapper(n_samples, counts[0], counts[1], counts[2], counts[3], true);
      if (mappers[static_cast<size_t>(v)]->is_trivial()) {
        bins[static_cast<size_t>(v)].reset();
      } else if (counts[2] == 0 && counts[3] == 0) {
        bins[static_cast<size_t>(v)] = Downpack2BitTo1Bit(dst, n_samples);
      } else {
        bins[static_cast<size_t>(v)] = std::move(bin2);
      }
    }
  }

  auto ds = std::make_unique<Dataset>();
  ds->ConstructFromPreloadedSubByte(n_samples, n_variants, std::move(mappers), std::move(bins),
                                    variant_names, io_config);
  return ds;
}

}  // namespace

std::unique_ptr<Dataset> Dataset::CreateFromPackedBits(
    const uint8_t* data, int32_t nrow, int32_t ncol, int32_t bits_per_value,
    int32_t row_major, int32_t bitorder_msb, int32_t missing_code, const char* parameters) {
  return CreateFromPackedBitsImpl(data, nrow, ncol, bits_per_value, row_major,
                                  bitorder_msb, missing_code, parameters);
}

std::unique_ptr<Dataset> Dataset::CreateFromPlinkBed(
    const char* bed_path, const char* bim_path, const char* fam_path,
    int32_t n_samples, int32_t n_variants, int32_t a1_dosage,
    int32_t load_fam_label, const char* parameters) {
  return CreateFromPlinkBedImpl(bed_path, bim_path, fam_path, n_samples, n_variants,
                                a1_dosage, load_fam_label, parameters);
}

std::unique_ptr<Dataset> Dataset::CreateFromPlinkPgen(
    const char* pgen_path, const char* pvar_path, const char* psam_path,
    int32_t n_samples, int32_t n_variants, const char* parameters) {
  return CreateFromPlinkPgenImpl(pgen_path, pvar_path, psam_path, n_samples, n_variants, parameters);
}

}  // namespace Falcata
