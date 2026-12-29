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

// Read one column (and optionally a phenotype) of a PLINK text file. With plink2_header, lines that start with '#'
// are comments or the column header ("#CHROM", "#FID", "#IID"). The header moves target_col to its "ID" column, if
// it has one; without a header the columns are those of a .bim or .fam file.
inline bool ReadLinesTokens(const std::string& path,
                            std::vector<std::string>* out_col,
                            int target_col,
                            bool plink2_header,
                            std::vector<float>* out_pheno = nullptr,
                            int pheno_col = -1) {
  std::ifstream fin(path);
  if (!fin.is_open()) {
    return false;
  }
  std::string line;
  while (std::getline(fin, line)) {
    if (line.empty()) continue;
    if (plink2_header && line[0] == '#') {
      std::istringstream header(line);
      std::string name;
      header >> name;
      if (name == "#CHROM") {
        for (int col = 1; header >> name; ++col) {
          if (name == "ID") target_col = col;
        }
      }
      continue;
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

// PLINK 2 PGEN difflist layout (per official pgen_spec.tex):
//   1) diff_cnt (L): base-128 varint (L <= max_diff_cnt). If L == 0, end of list.
//   2) group_ct (G) = ceil(L / 64).
//   3) first_sample_ids[G]: each sample_id_bytes LE, where
//      sample_id_bytes = 1 if N < 256, 2 if N < 65536, 3 if N < 16777216, 4 else.
//   4) group_delta_byte_lens_minus_63[G - 1]: uint8 per non-final group (byte_len - 63).
//   5) packed 2-bit replacement genotype values: ceil(L / 4) bytes.
//   6) sample_id_deltas: L - G positive base-128 varints (sid[k] - sid[k-1] for k % 64 != 0).
// Validate (when dst == nullptr) or decode (when dst != nullptr) a PLINK 2 PGEN difflist record.
// forbidden_val_mask: 4-bit mask of genotype codes (0..3) forbidden in the difflist (0 to allow all).
// Returns the number of differing samples and writes the exact bytes consumed to *bytes_consumed.
inline uint32_t ApplyPgenDifflistTo2Bit(const uint8_t* rec, size_t rec_len,
                                        int32_t n_samples, uint8_t* dst,
                                        size_t* bytes_consumed = nullptr,
                                        uint32_t max_diff_cnt_override = std::numeric_limits<uint32_t>::max(),
                                        uint8_t forbidden_val_mask = 0u) {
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
  if (diff_cnt == 0u) {
    if (bytes_consumed != nullptr) {
      *bytes_consumed = pos;
    }
    return 0u;
  }
  if (diff_cnt > static_cast<uint32_t>(n_samples)) {
    Log::Fatal("PLINK 2 .pgen: difflist count %u exceeds n_samples %d.", diff_cnt, n_samples);
  }
  const uint32_t max_diff_cnt = std::min<uint32_t>(static_cast<uint32_t>(n_samples) / 8u, max_diff_cnt_override);
  if (diff_cnt > max_diff_cnt) {
    Log::Fatal("PLINK 2 .pgen: difflist count %u exceeds PLINK 2 limit %u for n_samples %d.",
               diff_cnt, max_diff_cnt, n_samples);
  }
  // Width is the number of bytes needed to represent N itself (e.g. N=256 requires 2 bytes).
  const int sample_id_bytes =
      (n_samples < 256) ? 1 : ((n_samples < 65536) ? 2 : ((n_samples < 16777216) ? 3 : 4));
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
  // (group_ct - 1) bytes storing (delta_byte_len - 63) for each non-final group.
  const uint8_t* group_len_m63 = nullptr;
  if (group_ct > 1u) {
    const uint64_t glen_bytes = static_cast<uint64_t>(group_ct - 1u);
    if (glen_bytes > static_cast<uint64_t>(rec_len - pos)) {
      Log::Fatal("PLINK 2 .pgen: truncated difflist group lengths.");
    }
    group_len_m63 = rec + pos;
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
  uint64_t prev_sid = 0;
  for (uint32_t g = 0; g < group_ct; ++g) {
    const size_t group_delta_start = pos;
    uint64_t sid = static_cast<uint64_t>(group_first[g]);
    const uint32_t g_lim = std::min<uint32_t>(diff_cnt, (g + 1u) * 64u);
    if (sid >= n_samples_u64) {
      Log::Fatal("PLINK 2 .pgen: difflist sample index %" PRIu64 " out of range [0, %d).", sid, n_samples);
    }
    if (g > 0u && sid <= prev_sid) {
      Log::Fatal("PLINK 2 .pgen: non-increasing difflist sample index %" PRIu64 " after %" PRIu64 ".", sid, prev_sid);
    }
    const uint8_t gv0 = static_cast<uint8_t>((diff_vals[entry >> 2] >> ((entry & 3u) << 1)) & 3u);
    if ((forbidden_val_mask & static_cast<uint8_t>(1u << gv0)) != 0u) {
      Log::Fatal("PLINK 2 .pgen: difflist entry %u carries forbidden genotype category %u.", entry, gv0);
    }
    if (dst != nullptr) {
      Set2BitInPacked(dst, static_cast<int32_t>(sid), gv0);
    }
    ++entry;
    while (entry < g_lim) {
      const uint32_t delta = read_varint();
      if (delta == 0u) {
        Log::Fatal("PLINK 2 .pgen: non-increasing difflist sample delta (0).");
      }
      sid += static_cast<uint64_t>(delta);
      if (sid >= n_samples_u64) {
        Log::Fatal("PLINK 2 .pgen: difflist sample index %" PRIu64 " out of range [0, %d).", sid, n_samples);
      }
      const uint8_t gv = static_cast<uint8_t>((diff_vals[entry >> 2] >> ((entry & 3u) << 1)) & 3u);
      if ((forbidden_val_mask & static_cast<uint8_t>(1u << gv)) != 0u) {
        Log::Fatal("PLINK 2 .pgen: difflist entry %u carries forbidden genotype category %u.", entry, gv);
      }
      if (dst != nullptr) {
        Set2BitInPacked(dst, static_cast<int32_t>(sid), gv);
      }
      ++entry;
    }
    prev_sid = sid;
    if (g + 1u < group_ct) {
      const size_t expected_gbytes = static_cast<size_t>(group_len_m63[g]) + 63u;
      if ((pos - group_delta_start) != expected_gbytes) {
        Log::Fatal("PLINK 2 .pgen: difflist group %u delta byte length mismatch (expected %zu, got %zu).",
                   g, expected_gbytes, pos - group_delta_start);
      }
    }
  }
  if (bytes_consumed != nullptr) {
    *bytes_consumed = pos;
  }
  return diff_cnt;
}

inline bool DecodePgenOneBitPair(uint8_t pair_code, uint8_t* lo, uint8_t* hi) {
  switch (pair_code) {
    case 1u: *lo = 0u; *hi = 1u; return true;
    case 2u: *lo = 0u; *hi = 2u; return true;
    case 3u: *lo = 0u; *hi = 3u; return true;
    case 5u: *lo = 1u; *hi = 2u; return true;
    case 6u: *lo = 1u; *hi = 3u; return true;
    case 9u: *lo = 2u; *hi = 3u; return true;
    default: return false;
  }
}

inline void Expand1BitTo2Bit(const uint8_t* src_bits, int32_t n_samples,
                             uint8_t lo, uint8_t hi, uint8_t* dst_2bit) {
  uint8_t lut[16];
  for (uint8_t nib = 0; nib < 16u; ++nib) {
    uint8_t out = 0u;
    for (int k = 0; k < 4; ++k) {
      const uint8_t val = ((nib >> k) & 1u) ? hi : lo;
      out |= static_cast<uint8_t>(val << (k << 1));
    }
    lut[nib] = out;
  }
  const size_t col_bytes1 = DenseSubByteBin<1>::PackedBytes(n_samples);
  const size_t col_bytes2 = DenseSubByteBin<2>::PackedBytes(n_samples);
  for (size_t i = 0; i < col_bytes1; ++i) {
    const uint8_t b = src_bits[i];
    dst_2bit[2 * i] = lut[b & 0x0fu];
    if (2 * i + 1 < col_bytes2) {
      dst_2bit[2 * i + 1] = lut[b >> 4];
    }
  }
  const int rem = n_samples & 3;
  if (rem != 0 && col_bytes2 > 0) {
    dst_2bit[col_bytes2 - 1] &= static_cast<uint8_t>((1u << (rem << 1)) - 1u);
  }
}

inline void Invert0And2In2Bit(uint8_t* dst, int32_t n_samples) {
  const size_t col_bytes2 = DenseSubByteBin<2>::PackedBytes(n_samples);
  for (size_t i = 0; i < col_bytes2; ++i) {
    dst[i] ^= static_cast<uint8_t>((~dst[i] & 0x55u) << 1);
  }
  const int rem = n_samples & 3;
  if (rem != 0 && col_bytes2 > 0) {
    dst[col_bytes2 - 1] &= static_cast<uint8_t>((1u << (rem << 1)) - 1u);
  }
}

inline std::string DescribeUnsupportedPgenAuxTracks(uint8_t full_vtype) {
  std::string out;
  auto add = [&](const char* name) {
    if (!out.empty()) out += ", ";
    out += name;
  };
  if ((full_vtype & 0x08u) != 0u) add("multiallelic hardcalls");
  if ((full_vtype & 0x10u) != 0u) add("phased hardcalls");
  if ((full_vtype & 0x60u) != 0u) add("dosages");
  if ((full_vtype & 0x80u) != 0u) add("phased dosages");
  return out;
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
    ReadLinesTokens(pvar_path, &variant_names, 1, true);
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

  if (mode == 0x01u) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: mode 0x01 is a PLINK 1 .bed file; use read_plink_bed() instead.");
  }
  if (mode == 0x03u || mode == 0x04u) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: fixed-width dosage PGEN mode 0x%02x is not supported "
               "(supported hardcall modes: 0x02, 0x10, 0x11).",
               mode);
  }
  if (mode != 0x02u && mode != 0x10u && mode != 0x11u) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: unsupported PGEN mode byte 0x%02x (supported: 0x02, 0x10, 0x11).",
               mode);
  }

  // Modes 0x02, 0x10, and 0x11 all begin with a 12-byte header:
  //   bytes 0..2: magic + mode
  //   bytes 3..6: uint32 M (n_variants)
  //   bytes 7..10: uint32 N (n_samples)
  //   byte 11: header control byte
  if (file_size < 12ULL) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x%02x header.", mode);
  }
  uint8_t hdr9[9];
  fin.read(reinterpret_cast<char*>(hdr9), 9);
  if (!fin) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x%02x header.", mode);
  }
  const uint64_t raw_variants = ReadLittleEndianUInt(hdr9, 4);
  const uint64_t raw_samples = ReadLittleEndianUInt(hdr9 + 4, 4);
  const uint8_t hdr_ctrl = hdr9[8];
  if (raw_variants == 0ULL || raw_variants > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
      raw_samples == 0ULL || raw_samples > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: invalid header dimensions M=%" PRIu64 ", N=%" PRIu64 ".",
               raw_variants, raw_samples);
  }
  if (n_variants > 0 && static_cast<uint64_t>(n_variants) != raw_variants) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: variant count mismatch (expected %d, header has %" PRIu64 ").",
               n_variants, raw_variants);
  }
  if (n_samples > 0 && static_cast<uint64_t>(n_samples) != raw_samples) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: sample count mismatch (expected %d, header has %" PRIu64 ").",
               n_samples, raw_samples);
  }
  if (!variant_names.empty() && static_cast<uint64_t>(variant_names.size()) != raw_variants) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: pvar variant count (%zu) does not match .pgen header (%" PRIu64 ").",
               variant_names.size(), raw_variants);
  }
  n_variants = static_cast<int32_t>(raw_variants);
  n_samples = static_cast<int32_t>(raw_samples);

  const uint64_t remaining_after_hdr = file_size - 12ULL;
  const size_t col_bytes2 = DenseSubByteBin<2>::PackedBytes(n_samples);
  const size_t col_bytes1 = DenseSubByteBin<1>::PackedBytes(n_samples);

  if (mode == 0x02u) {
    // Fixed-width PLINK 2 2-bit hardcall format (00=0, 01=1, 10=2, 11=NaN).
    if ((hdr_ctrl & 0x3fu) != 0u) {
      Log::Fatal("FLC_DatasetCreateFromPlinkPgen: invalid mode-0x02 header control byte 0x%02x "
                 "(bits 0..5 must be 0).",
                 hdr_ctrl);
    }
    const uint64_t nonref_bytes =
        ((hdr_ctrl & 0xc0u) == 0xc0u) ? ((static_cast<uint64_t>(n_variants) + 7ULL) >> 3) : 0ULL;
    if (nonref_bytes > remaining_after_hdr) {
      Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x02 header metadata.");
    }
    const uint64_t payload_bytes = remaining_after_hdr - nonref_bytes;
    if (col_bytes2 == 0 || static_cast<uint64_t>(n_variants) > payload_bytes / static_cast<uint64_t>(col_bytes2)) {
      Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x02 payload.");
    }
    const uint64_t expected_payload = static_cast<uint64_t>(n_variants) * static_cast<uint64_t>(col_bytes2);
    if (payload_bytes != expected_payload) {
      Log::Fatal("FLC_DatasetCreateFromPlinkPgen: unexpected mode-0x02 file size "
                 "(expected %" PRIu64 " bytes, got %" PRIu64 ").",
                 12ULL + nonref_bytes + expected_payload, file_size);
    }
    if (nonref_bytes > 0ULL) {
      fin.seekg(static_cast<std::streamoff>(nonref_bytes), std::ios::cur);
      if (!fin) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x02 header metadata.");
      }
    }
    std::vector<std::unique_ptr<BinMapper>> mappers(static_cast<size_t>(n_variants));
    std::vector<std::unique_ptr<Bin>> bins(static_cast<size_t>(n_variants));
    constexpr int32_t kChunkVariants = 4096;
    std::vector<uint8_t> chunk_buf(static_cast<size_t>(std::min(n_variants, kChunkVariants)) * col_bytes2);
    const int n_threads = OMP_NUM_THREADS();
    for (int64_t v0 = 0; v0 < static_cast<int64_t>(n_variants);) {
      const int32_t v_cnt = static_cast<int32_t>(
          std::min<int64_t>(kChunkVariants, static_cast<int64_t>(n_variants) - v0));
      fin.read(reinterpret_cast<char*>(chunk_buf.data()),
               static_cast<std::streamsize>(static_cast<size_t>(v_cnt) * col_bytes2));
      if (!fin) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x02 payload.");
      }
      #pragma omp parallel for num_threads(n_threads) schedule(static)
      for (int32_t dv = 0; dv < v_cnt; ++dv) {
        const int32_t v = static_cast<int32_t>(v0) + dv;
        const uint8_t* src = chunk_buf.data() + static_cast<size_t>(dv) * col_bytes2;
        auto bin = std::make_unique<DenseSubByteBin<2>>(n_samples, false);
        uint8_t* dst = reinterpret_cast<uint8_t*>(bin->get_data());
        std::memcpy(dst, src, col_bytes2);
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

  // Modes 0x10 and 0x11: variable-width PLINK 2 format.
  // Decode header control byte per official pgen_spec.tex:
  //   bits 0..3 (fmt):
  //     0..3 -> 4-bit vtypes, (fmt + 1)-byte vlens (1..4 bytes)
  //     4..7 -> 8-bit vtypes, (fmt - 3)-byte vlens (1..4 bytes)
  //     8    -> fused 1-bit per variant (0 => vt=5 len=0, 1 => vt=0 len=ceil(N/4))
  //     9..12, 14 -> fused 2/4-bit encodings (0 => vt=5, 1 => vt=0, >=2 => aux tracks)
  //     13, 15    -> reserved
  //   bits 4..5: allele_ct_bytes per variant (0..3)
  //   bits 6..7: provisional-REF flag mode (3 == 0xc0 => explicit per-block bitarray)
  const uint8_t fmt = hdr_ctrl & 0x0fu;
  if (fmt == 13u || fmt == 15u) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: unsupported header control format 0x%02x.", hdr_ctrl);
  }
  if ((fmt == 12u || fmt == 14u) && n_samples != 1) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: header control format 0x%02x requires n_samples == 1 (got %d).",
               hdr_ctrl, n_samples);
  }
  const bool is_fused = (fmt >= 8u);
  const bool vtype_is_8bit = (!is_fused && fmt >= 4u);
  const int len_bytes = is_fused ? 0 : static_cast<int>((fmt & 3u) + 1u);
  const uint64_t allele_ct_bytes = static_cast<uint64_t>((hdr_ctrl >> 4) & 0x03u);
  const bool nonref_stored = ((hdr_ctrl & 0xc0u) == 0xc0u);

  constexpr uint64_t kVblockSize = 65536ULL;
  const uint64_t num_blocks = (static_cast<uint64_t>(n_variants) + kVblockSize - 1ULL) / kVblockSize;
  const uint64_t block_offsets_bytes = num_blocks * 8ULL;

  auto block_vt_bytes = [&](uint64_t m_b) -> uint64_t {
    if (!is_fused) {
      return vtype_is_8bit ? m_b : ((m_b + 1ULL) >> 1);
    }
    if (fmt == 8u) {
      return (m_b + 7ULL) >> 3;
    }
    if (fmt == 11u || fmt == 14u) {
      return (m_b + 1ULL) >> 1;
    }
    return (m_b + 3ULL) >> 2;
  };

  // Validate total metadata size BEFORE allocating any per-variant or per-block vectors (#1511).
  if (block_offsets_bytes > remaining_after_hdr) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x%02x metadata arrays.", mode);
  }
  uint64_t total_meta_bytes = block_offsets_bytes;
  for (uint64_t blk = 0; blk < num_blocks; ++blk) {
    const uint64_t v_start = blk * kVblockSize;
    const uint64_t m_b = std::min<uint64_t>(kVblockSize, static_cast<uint64_t>(n_variants) - v_start);
    const uint64_t vt_b = block_vt_bytes(m_b);
    const uint64_t vl_b = m_b * static_cast<uint64_t>(len_bytes);
    const uint64_t ac_b = m_b * allele_ct_bytes;
    const uint64_t nr_b = nonref_stored ? ((m_b + 7ULL) >> 3) : 0ULL;
    const uint64_t blk_meta = vt_b + vl_b + ac_b + nr_b;
    if (blk_meta > remaining_after_hdr - total_meta_bytes) {
      Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x%02x metadata arrays.", mode);
    }
    total_meta_bytes += blk_meta;
  }

  std::vector<uint64_t> block_offsets(static_cast<size_t>(num_blocks), 0ULL);
  {
    std::vector<uint8_t> bo_raw(static_cast<size_t>(block_offsets_bytes));
    fin.read(reinterpret_cast<char*>(bo_raw.data()), static_cast<std::streamsize>(block_offsets_bytes));
    if (!fin) {
      Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x%02x metadata arrays.", mode);
    }
    for (uint64_t blk = 0; blk < num_blocks; ++blk) {
      block_offsets[static_cast<size_t>(blk)] = ReadLittleEndianUInt(bo_raw.data() + blk * 8ULL, 8);
    }
  }

  std::vector<uint8_t> vtypes(static_cast<size_t>(n_variants), 0u);
  std::vector<uint32_t> vlens(static_cast<size_t>(n_variants), 0u);
  std::vector<uint8_t> blk_buf;

  // Read interleaved per-65536-variant-block metadata: [vtypes][vlens][allele_cts][nonref_flags].
  for (uint64_t blk = 0; blk < num_blocks; ++blk) {
    const uint64_t v_start = blk * kVblockSize;
    const uint64_t m_b = std::min<uint64_t>(kVblockSize, static_cast<uint64_t>(n_variants) - v_start);
    const uint64_t vt_b = block_vt_bytes(m_b);
    blk_buf.resize(static_cast<size_t>(vt_b));
    fin.read(reinterpret_cast<char*>(blk_buf.data()), static_cast<std::streamsize>(vt_b));
    if (!fin) {
      Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x%02x metadata arrays.", mode);
    }
    if (!is_fused) {
      if (vtype_is_8bit) {
        std::memcpy(vtypes.data() + v_start, blk_buf.data(), static_cast<size_t>(m_b));
      } else {
        for (uint64_t i = 0; i < m_b; ++i) {
          vtypes[static_cast<size_t>(v_start + i)] =
              static_cast<uint8_t>((blk_buf[static_cast<size_t>(i >> 1)] >> ((i & 1u) << 2)) & 0x0fu);
        }
      }
      const uint64_t vl_b = m_b * static_cast<uint64_t>(len_bytes);
      blk_buf.resize(static_cast<size_t>(vl_b));
      fin.read(reinterpret_cast<char*>(blk_buf.data()), static_cast<std::streamsize>(vl_b));
      if (!fin) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x%02x metadata arrays.", mode);
      }
      for (uint64_t i = 0; i < m_b; ++i) {
        vlens[static_cast<size_t>(v_start + i)] = static_cast<uint32_t>(
            ReadLittleEndianUInt(blk_buf.data() + i * static_cast<uint64_t>(len_bytes), len_bytes));
      }
    } else {
      for (uint64_t i = 0; i < m_b; ++i) {
        uint8_t code = 0u;
        if (fmt == 8u) {
          code = static_cast<uint8_t>((blk_buf[static_cast<size_t>(i >> 3)] >> (i & 7u)) & 1u);
        } else if (fmt == 11u || fmt == 14u) {
          code = static_cast<uint8_t>((blk_buf[static_cast<size_t>(i >> 1)] >> ((i & 1u) << 2)) & 0x0fu);
        } else {
          code = static_cast<uint8_t>((blk_buf[static_cast<size_t>(i >> 2)] >> ((i & 3u) << 1)) & 0x03u);
        }
        const size_t v_idx = static_cast<size_t>(v_start + i);
        if (code == 0u) {
          vtypes[v_idx] = 5u;
          vlens[v_idx] = 0u;
        } else if (code == 1u) {
          vtypes[v_idx] = 0u;
          vlens[v_idx] = static_cast<uint32_t>(col_bytes2);
        } else {
          // Decode fused aux-track code to its canonical vtype (or reject invalid fused codes).
          uint8_t mapped_vt = 0u;
          if (fmt == 9u) {
            mapped_vt = 0x08u;
          } else if (fmt == 10u) {
            mapped_vt = 0x10u;
          } else if (fmt == 11u) {
            if (code == 8u) {
              Log::Fatal("FLC_DatasetCreateFromPlinkPgen: invalid fused entry %u for format 0x%02x at variant %zu.",
                         code, hdr_ctrl, v_idx);
            }
            mapped_vt = (code <= 7u) ? 0x08u : ((code == 9u) ? 0x10u : 0x18u);
          } else if (fmt == 12u) {
            mapped_vt = (code == 2u) ? 0x45u : 0x40u;
          } else {  // fmt == 14u
            switch (code) {
              case 3u: mapped_vt = 0x10u; break;
              case 4u: mapped_vt = 0x45u; break;
              case 5u: mapped_vt = 0x40u; break;
              case 12u: mapped_vt = 0xc5u; break;
              case 13u: mapped_vt = 0xc0u; break;
              case 15u: mapped_vt = 0xe0u; break;
              default:
                Log::Fatal("FLC_DatasetCreateFromPlinkPgen: invalid fused entry %u for format 0x%02x at variant %zu.",
                           code, hdr_ctrl, v_idx);
            }
          }
          vtypes[v_idx] = mapped_vt;
          vlens[v_idx] = 0u;
        }
      }
    }
    const uint64_t skip_b = m_b * allele_ct_bytes + (nonref_stored ? ((m_b + 7ULL) >> 3) : 0ULL);
    if (skip_b > 0ULL) {
      fin.seekg(static_cast<std::streamoff>(skip_b), std::ios::cur);
      if (!fin) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x%02x metadata arrays.", mode);
      }
    }
  }

  uint64_t data_start = 12ULL + total_meta_bytes;
  uint64_t data_end = file_size;
  if (mode == 0x11u) {
    // Parse and skip ignorable header extensions per pgen_spec.tex.
    auto read_ext_flag_varint = [&](uint32_t* out_set_bits) {
      uint32_t bit_count = 0u;
      for (int byte_idx = 0; byte_idx < 37; ++byte_idx) {
        if (data_start >= file_size) {
          Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x11 extension header.");
        }
        char ch = 0;
        fin.get(ch);
        if (!fin) {
          Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x11 extension header.");
        }
        ++data_start;
        const uint8_t b = static_cast<uint8_t>(ch);
        if (byte_idx == 36 && (b & 0xf0u) != 0u) {
          Log::Fatal("FLC_DatasetCreateFromPlinkPgen: malformed mode-0x11 extension flag varint.");
        }
        uint8_t low7 = b & 0x7fu;
        while (low7 != 0u) {
          bit_count += (low7 & 1u);
          low7 >>= 1;
        }
        if ((b & 0x80u) == 0u) {
          *out_set_bits = bit_count;
          return;
        }
      }
      Log::Fatal("FLC_DatasetCreateFromPlinkPgen: malformed mode-0x11 extension flag varint.");
    };
    auto read_ext_len_varint = [&](uint64_t* pos_ptr, uint64_t limit, const char* label) -> uint64_t {
      uint64_t val = 0ULL;
      for (int byte_idx = 0; byte_idx < 9; ++byte_idx) {
        if (*pos_ptr >= limit) {
          Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x11 %s extension length.", label);
        }
        char ch = 0;
        fin.get(ch);
        if (!fin) {
          Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x11 %s extension length.", label);
        }
        ++(*pos_ptr);
        const uint8_t b = static_cast<uint8_t>(ch);
        val |= static_cast<uint64_t>(b & 0x7fu) << (byte_idx * 7);
        if ((b & 0x80u) == 0u) {
          return val;
        }
      }
      Log::Fatal("FLC_DatasetCreateFromPlinkPgen: malformed mode-0x11 %s extension length varint.", label);
      return 0ULL;
    };
    uint32_t n_hdr_ext = 0u;
    uint32_t n_ftr_ext = 0u;
    read_ext_flag_varint(&n_hdr_ext);
    read_ext_flag_varint(&n_ftr_ext);
    if (n_ftr_ext > 0u) {
      if (8ULL > file_size - data_start) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x11 footer offset.");
      }
      uint8_t foff_raw[8];
      fin.read(reinterpret_cast<char*>(foff_raw), 8);
      if (!fin) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x11 footer offset.");
      }
      data_start += 8ULL;
      data_end = ReadLittleEndianUInt(foff_raw, 8);
      if (data_end < data_start || data_end > file_size) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: invalid mode-0x11 footer offset %" PRIu64
                   " (valid range [%" PRIu64 ", %" PRIu64 "]).",
                   data_end, data_start, file_size);
      }
    }
    uint64_t total_hdr_ext_bytes = 0ULL;
    for (uint32_t e = 0; e < n_hdr_ext; ++e) {
      const uint64_t elen = read_ext_len_varint(&data_start, data_end, "header");
      if (data_start > data_end || elen > (data_end - data_start) ||
          elen > (data_end - data_start) - total_hdr_ext_bytes) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x11 header extension body.");
      }
      total_hdr_ext_bytes += elen;
    }
    if (total_hdr_ext_bytes > 0ULL) {
      fin.seekg(static_cast<std::streamoff>(total_hdr_ext_bytes), std::ios::cur);
      if (!fin) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x11 header extension body.");
      }
      data_start += total_hdr_ext_bytes;
    }
    if (n_ftr_ext > 0u) {
      // Validate declared footer extension lengths and bodies fit up to EOF, then seek back to data_start.
      uint64_t ftr_pos = data_end;
      fin.seekg(static_cast<std::streamoff>(ftr_pos), std::ios::beg);
      if (!fin) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: failed to seek to mode-0x11 footer.");
      }
      uint64_t total_ftr_ext_bytes = 0ULL;
      for (uint32_t e = 0; e < n_ftr_ext; ++e) {
        const uint64_t flen = read_ext_len_varint(&ftr_pos, file_size, "footer");
        if (ftr_pos > file_size || flen > (file_size - ftr_pos) ||
            flen > (file_size - ftr_pos) - total_ftr_ext_bytes) {
          Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated mode-0x11 footer extension body.");
        }
        total_ftr_ext_bytes += flen;
      }
      if (ftr_pos + total_ftr_ext_bytes != file_size) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: unexpected trailing bytes after mode-0x11 footer "
                   "(expected %" PRIu64 " bytes, file is %" PRIu64 ").",
                   ftr_pos + total_ftr_ext_bytes, file_size);
      }
      fin.seekg(static_cast<std::streamoff>(data_start), std::ios::beg);
      if (!fin) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: failed to seek back to mode-0x11 variant records.");
      }
    }
  }
  if (data_start > data_end) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: invalid mode-0x%02x data section bounds.", mode);
  }

  // Validate block offsets, variant types, and record lengths BEFORE allocating output buffers (#1511).
  bool has_ld_variant = false;
  uint64_t cur_off = data_start;
  for (int32_t v = 0; v < n_variants; ++v) {
    if ((static_cast<uint64_t>(v) % kVblockSize) == 0ULL) {
      const uint64_t blk = static_cast<uint64_t>(v) / kVblockSize;
      if (block_offsets[static_cast<size_t>(blk)] != cur_off) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: block %" PRIu64 " offset mismatch "
                   "(header=%" PRIu64 ", expected=%" PRIu64 ").",
                   blk, block_offsets[static_cast<size_t>(blk)], cur_off);
      }
    }
    const uint8_t full_vt = vtypes[static_cast<size_t>(v)];
    if ((full_vt & 0xf8u) != 0u) {
      const std::string tracks = DescribeUnsupportedPgenAuxTracks(full_vt);
      Log::Fatal("FLC_DatasetCreateFromPlinkPgen: unsupported auxiliary track(s) (%s) in variant %d (vtype=0x%02x); "
                 "only unphased biallelic hardcall records are supported.",
                 tracks.c_str(), v, full_vt);
    }
    const uint8_t vt = full_vt & 0x07u;
    const uint64_t rlen = static_cast<uint64_t>(vlens[static_cast<size_t>(v)]);
    if (vt == 2u || vt == 3u) {
      if ((static_cast<uint64_t>(v) % kVblockSize) == 0ULL) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: variant %d is LD-compressed (vtype=%u) at start of variant block.",
                   v, vt);
      }
      has_ld_variant = true;
    }
    if (vt == 0u) {
      if (rlen < static_cast<uint64_t>(col_bytes2)) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated 2-bit record for variant %d.", v);
      }
      if (rlen != static_cast<uint64_t>(col_bytes2)) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: unexpected 2-bit record length %" PRIu64
                   " for variant %d (expected %zu).",
                   rlen, v, col_bytes2);
      }
    } else if (vt == 1u) {
      // 1-bit representation: 1-byte genotype pair code + ceil(N/8) bitarray + difflist (>= 1 byte).
      if (rlen < 2ULL + static_cast<uint64_t>(col_bytes1)) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated 1-bit record for variant %d.", v);
      }
    } else if (vt == 5u) {
      if (rlen != 0ULL) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: variant %d has vtype=5 (all-zero) with non-zero length %" PRIu64 ".",
                   v, rlen);
      }
    } else {
      // vt in {2, 3, 4, 6, 7}: difflist record (>= 1 byte varint).
      if (rlen == 0ULL) {
        Log::Fatal("PLINK 2 .pgen: truncated varint in difflist record.");
      }
    }
    if (rlen > data_end - cur_off) {
      Log::Fatal("FLC_DatasetCreateFromPlinkPgen: truncated variant %d record.", v);
    }
    cur_off += rlen;
  }
  if (cur_off != data_end) {
    Log::Fatal("FLC_DatasetCreateFromPlinkPgen: unexpected trailing bytes in mode-0x%02x payload "
               "(records end at %" PRIu64 ", expected %" PRIu64 ").",
               mode, cur_off, data_end);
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
    if (vt == 5u) {
      // All genotypes are category 0 (empty main data track); updates prev_ref as a non-LD variant.
      mappers[static_cast<size_t>(v)] = Build2BitMapper(n_samples, static_cast<int64_t>(n_samples), 0, 0, 0, true);
      prev_ref_is_const = true;
      prev_ref_const_val = 0u;
      continue;
    }

    if (vt == 1u) {
      // 1-bit representation: 1-byte common-category pair + ceil(N/8) bitarray + trailing difflist.
      uint8_t lo = 0u;
      uint8_t hi = 1u;
      if (!DecodePgenOneBitPair(rec_buf[0], &lo, &hi)) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: invalid 1-bit genotype pair code 0x%02x in variant %d.",
                   rec_buf[0], v);
      }
      const size_t diff_off = 1u + col_bytes1;
      const size_t diff_len = static_cast<size_t>(rlen) - diff_off;
      // Per pgen_spec.tex: if nonempty, a type-1 difflist must have length < floor(N / 16)
      // and every entry must name one of the two less common categories (outside {lo, hi}).
      const uint32_t max_type1_diff =
          (n_samples >= 16) ? (static_cast<uint32_t>(n_samples) / 16u - 1u) : 0u;
      const uint8_t forbidden_pair_mask =
          static_cast<uint8_t>((1u << lo) | (1u << hi));
      size_t consumed = 0;
      // Validate difflist BEFORE allocating a full n_samples 2-bit column buffer (#1511).
      ApplyPgenDifflistTo2Bit(rec_buf.data() + diff_off, diff_len, n_samples, nullptr, &consumed,
                              max_type1_diff, forbidden_pair_mask);
      if (consumed != diff_len) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: trailing bytes in 1-bit difflist for variant %d.", v);
      }
      auto bin2 = std::make_unique<DenseSubByteBin<2>>(n_samples, false);
      uint8_t* dst = reinterpret_cast<uint8_t*>(bin2->get_data());
      Expand1BitTo2Bit(rec_buf.data() + 1, n_samples, lo, hi, dst);
      ApplyPgenDifflistTo2Bit(rec_buf.data() + diff_off, diff_len, n_samples, dst, nullptr,
                              max_type1_diff, forbidden_pair_mask);
      const int rem = n_samples & 3;
      if (rem != 0) {
        dst[col_bytes2 - 1] &= static_cast<uint8_t>((1u << (rem << 1)) - 1u);
      }
      if (has_ld_variant) {
        prev_ref_2bit.resize(col_bytes2);
        std::memcpy(prev_ref_2bit.data(), dst, col_bytes2);
        prev_ref_is_const = false;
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
      continue;
    }

    if (vt >= 2u) {
      // Validate the difflist BEFORE allocating a full n_samples 2-bit column buffer (#1511).
      // For sparse types 4/6/7, every difflist entry must differ from the majority category (vt - 4).
      const uint8_t forbidden_maj_mask =
          (vt == 4u || vt == 6u || vt == 7u) ? static_cast<uint8_t>(1u << (vt - 4u)) : 0u;
      size_t consumed = 0;
      const uint32_t diff_cnt = ApplyPgenDifflistTo2Bit(
          rec_buf.data(), rlen, n_samples, nullptr, &consumed,
          std::numeric_limits<uint32_t>::max(), forbidden_maj_mask);
      if (consumed != static_cast<size_t>(rlen)) {
        Log::Fatal("FLC_DatasetCreateFromPlinkPgen: trailing bytes in difflist record for variant %d.", v);
      }
      if ((vt == 4u || vt == 6u || vt == 7u) && diff_cnt == 0u) {
        const uint8_t maj = static_cast<uint8_t>(vt - 4u);  // 4->0, 6->2, 7->3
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
      std::memcpy(dst, rec_buf.data(), col_bytes2);
      const int rem = n_samples & 3;
      if (rem != 0) {
        dst[col_bytes2 - 1] &= static_cast<uint8_t>((1u << (rem << 1)) - 1u);
      }
      if (has_ld_variant) {
        prev_ref_2bit.resize(col_bytes2);
        std::memcpy(prev_ref_2bit.data(), dst, col_bytes2);
        prev_ref_is_const = false;
      }
    } else if (vt == 2u || vt == 3u) {
      // LD-compressed relative to previous non-LD reference variant.
      // Per pgen_spec.tex, for vt == 3 the 0<->2 inversion is applied AFTER patching the difflist.
      if (prev_ref_is_const) {
        std::memset(dst, maj_fill[prev_ref_const_val], col_bytes2);
      } else {
        std::memcpy(dst, prev_ref_2bit.data(), col_bytes2);
      }
      ApplyPgenDifflistTo2Bit(rec_buf.data(), rlen, n_samples, dst);
      if (vt == 3u) {
        Invert0And2In2Bit(dst, n_samples);
      }
    } else {
      // vt in {4, 6, 7}: sparse difflist with majority genotype 0, 2, or 3 (vt - 4).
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
