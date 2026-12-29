/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 *
 * GPU-side dense matrix binning for device_type=cuda dataset construction:
 * replaces the host per-value binning + packing push loops. Row chunks are
 * streamed through a pinned staging ring (the raw matrix is never fully
 * device-resident), binned on device (per-column LUT for small-int/half
 * inputs, exact ValueToBin double binary search for float/double), and the
 * packed per-group column bins are copied back into the normal host DenseBin
 * storage so every downstream consumer works unchanged.
 *
 * The session state (encode tables, staging ring, scatter targets) lives in
 * CUDADenseBinnerCtx so the same machinery serves both the one-shot
 * Dataset::GPUBinDenseRows path (one BinChunk over the whole matrix) and the
 * chunked device builder (one BinChunk per caller chunk, each at its dataset
 * row offset, with the input buffer reusable as soon as the call returns).
 */
#ifdef USE_CUDA

#include <Falcata/dataset.h>
#include <Falcata/falcata_plan.h>

#include <Falcata/bin.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/feature_group.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__SSE2__) || (defined(_MSC_VER) && defined(_M_X64))
#include <emmintrin.h>
#define FALCATA_DENSE_BINNER_SSE2 1
#endif

#include "cuda_dense_binner.hpp"

namespace Falcata {

namespace {

// memcpy with non-temporal stores: the staging buffers are written once and
// consumed by the DMA engine (or much later), so bypassing the cache saves
// the read-for-ownership traffic that dominates these multi-GB copies
void StreamMemcpy(uint8_t* dst, const uint8_t* src, size_t len) {
#ifdef FALCATA_DENSE_BINNER_SSE2
  while (len > 0 && (reinterpret_cast<uintptr_t>(dst) & 15) != 0) {
    *dst++ = *src++;
    --len;
  }
  const size_t vec = len / 16;
  __m128i* vdst = reinterpret_cast<__m128i*>(dst);
  if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) {
    const __m128i* vsrc = reinterpret_cast<const __m128i*>(src);
    for (size_t i = 0; i < vec; ++i) {
      _mm_stream_si128(vdst + i, _mm_load_si128(vsrc + i));
    }
  } else {
    const __m128i* vsrc = reinterpret_cast<const __m128i*>(src);
    for (size_t i = 0; i < vec; ++i) {
      _mm_stream_si128(vdst + i, _mm_loadu_si128(vsrc + i));
    }
  }
  _mm_sfence();
  dst += vec * 16;
  src += vec * 16;
  len -= vec * 16;
  if (len > 0) {
    std::memcpy(dst, src, len);
  }
#else
  std::memcpy(dst, src, len);
#endif
}

int DTypeCode(Dataset::DenseBinnerDType dtype) {
  // kernel dtype codes; fp16 is binned through its uint16 bit patterns
  if (dtype == Dataset::DenseBinnerDType::kFloat16Bits) {
    return 5;
  }
  return static_cast<int>(dtype);
}

int64_t DTypeSize(Dataset::DenseBinnerDType dtype) {
  switch (dtype) {
    case Dataset::DenseBinnerDType::kFloat64:
      return 8;
    case Dataset::DenseBinnerDType::kFloat32:
      return 4;
    case Dataset::DenseBinnerDType::kInt16:
    case Dataset::DenseBinnerDType::kUInt16:
    case Dataset::DenseBinnerDType::kFloat16Bits:
      return 2;
    default:
      return 1;
  }
}

bool DTypeUsesLut(Dataset::DenseBinnerDType dtype) {
  return dtype != Dataset::DenseBinnerDType::kFloat32 &&
         dtype != Dataset::DenseBinnerDType::kFloat64;
}

int64_t DTypeLutSize(Dataset::DenseBinnerDType dtype) {
  return DTypeSize(dtype) == 2 ? 65536 : 256;
}

double LutIndexToValue(Dataset::DenseBinnerDType dtype, int64_t v) {
  switch (dtype) {
    case Dataset::DenseBinnerDType::kInt8:
      return static_cast<double>(static_cast<int8_t>(v - 128));
    case Dataset::DenseBinnerDType::kInt16:
      return static_cast<double>(static_cast<int16_t>(v - 32768));
    case Dataset::DenseBinnerDType::kFloat16Bits:
      return static_cast<double>(
          Common::HalfBitsToFloat(static_cast<uint16_t>(v)));
    default:  // kUInt8 / kUInt16 index the table directly
      return static_cast<double>(v);
  }
}

// float/double binning: the category->bin tables of all categorical columns
// together hold at most this many entries (one per category id below each
// column's largest; larger ids leave the dataset to the host path).
// Kept <= 2^24 so every column's cat_size is exactly representable in float32.
constexpr int64_t kMaxCategoryTableEntries = int64_t{1} << 24;
static_assert(kMaxCategoryTableEntries <= (int64_t{1} << 24),
              "DeviceCategoryToBinFloat requires cat_size <= 2^24 for exact float32 comparison");

// Largest float32 f such that for every non-NaN float32 x,
// (static_cast<double>(x) <= d) iff (x <= f).
// NaN maps to quiet_NaN so both comparisons remain false for all x.
float FloatThresholdBelow(double d) {
  if (std::isnan(d)) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  if (d == std::numeric_limits<double>::infinity()) {
    return std::numeric_limits<float>::infinity();
  }
  const double flt_max = static_cast<double>(std::numeric_limits<float>::max());
  if (d >= flt_max) {
    return std::numeric_limits<float>::max();
  }
  if (d < -flt_max) {
    return -std::numeric_limits<float>::infinity();
  }
  float f = static_cast<float>(d);
  if (static_cast<double>(f) > d) {
    f = std::nextafter(f, -std::numeric_limits<float>::infinity());
  }
  return f;
}

// bytes each value of a group's dense bin occupies; 0 means 4-bit packed
int GroupElemWidth(uint8_t bit_type) {
  switch (bit_type) {
    case 4:
      return 0;
    case 8:
      return 1;
    case 16:
      return 2;
    case 32:
      return 4;
    default:
      return -1;
  }
}

int64_t GroupBytesPerPair(int width) { return width == 0 ? 1 : 2 * width; }

// entries of a categorical column's category->bin table: every category id
// from 0 to the largest one the bin mapper knows (at least one entry)
int64_t CategoryTableSize(const BinMapper& mapper) {
  return std::max<int64_t>(1, static_cast<int64_t>(mapper.MaxCatValue()) + 1);
}

int64_t GroupTotalBytes(int width, data_size_t num_data) {
  return width == 0 ? (static_cast<int64_t>(num_data) + 1) / 2
                    : static_cast<int64_t>(width) * num_data;
}

// The binner's page-locked staging blocks, kept across constructs (cuda_plan
// key construct_staging_pool): page-locking and freeing the ring (2 input and
// 2 output blocks, ~1.5 GB on the Numerai split) cost ~0.35 s of host time per
// construct. Only allocations are reused, never contents: a chunk reads back
// only the bytes it wrote. Best fit; a request no free block fits frees the
// smallest free block before allocating, so the pool never
// holds more blocks than were in use at once. Never destroyed: at process exit
// the CUDA runtime may already be gone, and the driver releases the memory.
class PinnedStagingPool {
 public:
  static PinnedStagingPool& Get() {
    static PinnedStagingPool* pool = new PinnedStagingPool();
    return *pool;
  }

  // a page-locked block of at least `bytes`: from the pool if `pooled`, else a
  // new one that Release frees again. A pooled block serves only requests with
  // the unified_memory value it was allocated under (AllocatePinnedHost).
  uint8_t* Acquire(int64_t bytes, bool pooled, bool unified_memory) {
    std::lock_guard<std::mutex> lock(mu_);
    if (pooled) {
      size_t best = free_.size();
      size_t smallest = free_.size();
      for (size_t i = 0; i < free_.size(); ++i) {
        const Block& block = blocks_.at(free_[i]);
        if (block.unified_memory == unified_memory && block.bytes >= bytes &&
            (best == free_.size() || block.bytes < blocks_.at(free_[best]).bytes)) {
          best = i;
        }
        if (smallest == free_.size() || block.bytes < blocks_.at(free_[smallest]).bytes) {
          smallest = i;
        }
      }
      if (best < free_.size()) {
        uint8_t* ptr = free_[best];
        free_[best] = free_.back();
        free_.pop_back();
        return ptr;
      }
      if (smallest < free_.size()) {
        CUDASUCCESS_OR_FATAL(FreePinnedHost(free_[smallest]));
        blocks_.erase(free_[smallest]);
        free_[smallest] = free_.back();
        free_.pop_back();
      }
    }
    void* ptr = nullptr;
    CUDASUCCESS_OR_FATAL(AllocatePinnedHost(&ptr, static_cast<size_t>(bytes),
                                            cudaHostAllocDefault, unified_memory));
    if (pooled) {
      blocks_[static_cast<uint8_t*>(ptr)] = Block{bytes, unified_memory};
    }
    return static_cast<uint8_t*>(ptr);
  }

  // back to the pool if it came from there, else freed; the caller made sure
  // no copy still uses it
  void Release(uint8_t* ptr) {
    if (ptr == nullptr) {
      return;
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (blocks_.count(ptr) != 0) {
      free_.push_back(ptr);
    } else {
      CUDASUCCESS_OR_FATAL(FreePinnedHost(ptr));
    }
  }

  // No-throw release for destructors. When stream_drained is false, an async transfer may still
  // reference ptr, so quarantine the block rather than recycling or freeing it.
  void ReleaseNoThrow(uint8_t* ptr, bool stream_drained) noexcept {
    if (ptr == nullptr) {
      return;
    }
    bool should_free = false;
    try {
      std::lock_guard<std::mutex> lock(mu_);
      auto it = blocks_.find(ptr);
      if (it != blocks_.end()) {
        if (stream_drained) {
          try {
            free_.push_back(ptr);
          } catch (...) {
            // Recycling failed under host OOM; remove from pool and free directly.
            blocks_.erase(it);
            should_free = true;
          }
        } else {
          blocks_.erase(it);
        }
      } else if (stream_drained) {
        should_free = true;
      }
    } catch (...) {
      return;
    }
    if (should_free) {
      CUDA_CLEANUP_NOTHROW(FreePinnedHost(ptr));
    }
  }

 private:
  struct Block {
    int64_t bytes;
    bool unified_memory;
  };
  PinnedStagingPool() = default;
  std::mutex mu_;
  std::unordered_map<uint8_t*, Block> blocks_;  // every pooled block
  std::vector<uint8_t*> free_;                      // the idle ones
};

}  // anonymous namespace

CUDADenseBinnerCtx* Dataset::GPUDenseBinnerBegin(DenseBinnerDType dtype,
                                                 int ncol,
                                                 bool host_input_possible,
                                                 bool input_is_device,
                                                 double missing_sentinel,
                                                 const FalcataPlan* plan_override) {
  if (device_type_ != std::string("cuda")) {
    return nullptr;
  }
  const FalcataPlan& plan = plan_override != nullptr ? *plan_override : FalcataPlan::Get();
  if (!plan.gpu_construct) {
    return nullptr;
  }
  const bool verify = FalcataVerifyEnabled();
  const auto fallback = [verify](const char* reason) -> CUDADenseBinnerCtx* {
    if (verify) {
      Log::Warning("GPU construct: ineligible (%s), using the host path",
                   reason);
    } else {
      Log::Debug("GPU construct: ineligible (%s), using the host path",
                 reason);
    }
    return nullptr;
  };
  if (num_groups_ <= 0 || num_data_ <= 0 || ncol <= 0) {
    return fallback("empty dataset");
  }
  if (has_raw_) {
    return fallback("linear-tree raw data requested");
  }
  if (num_groups_ > 65535) {
    return fallback("too many feature groups for the kernel grid");
  }
  const bool use_lut = DTypeUsesLut(dtype);
  if (!use_lut && !std::isnan(missing_sentinel)) {
    // the float/double kernel bins raw values directly; only the LUT dtypes
    // can fold a sentinel-to-NaN rewrite into their encode tables
    return fallback("missing_sentinel on the float/double path");
  }
  // per-group storage layout
  std::vector<int> group_width(num_groups_, -1);
  int num_pending_efb = 0;
  for (int gid = 0; gid < num_groups_; ++gid) {
    if (feature_groups_[gid]->UseMultiBinForPush()) {
      return fallback("multi-val or staged EFB feature group");
    }
    if (feature_groups_[gid]->efb_verify_pending()) {
      ++num_pending_efb;
    }
    uint8_t bit_type = 0;
    bool is_sparse = false;
    BinIterator* bin_iterator = nullptr;
    GetColWiseData(gid, -1, &bit_type, &is_sparse, &bin_iterator);
    if (bin_iterator != nullptr) {
      delete bin_iterator;
    }
    if (is_sparse) {
      return fallback("sparse bin storage");
    }
    group_width[gid] = GroupElemWidth(bit_type);
    if (group_width[gid] < 0) {
      return fallback("unsupported bin bit type");
    }
  }
  // columns of each group in ascending column order (the host push order)
  std::vector<std::vector<std::pair<int, int>>> group_col_sub(num_groups_);
  int64_t category_table_entries = 0;
  for (int fidx = 0; fidx < num_features_; ++fidx) {
    const int col = real_feature_idx_[fidx];
    if (col >= ncol) {
      continue;  // never pushed by the host path either
    }
    if (!use_lut &&
        FeatureBinMapper(fidx)->bin_type() == BinType::CategoricalBin) {
      category_table_entries += CategoryTableSize(*FeatureBinMapper(fidx));
      if (category_table_entries > kMaxCategoryTableEntries) {
        return fallback("categorical values too large for the device category table");
      }
    }
    group_col_sub[feature2group_[fidx]].emplace_back(
        col, feature2subfeature_[fidx]);
  }
  for (auto& cols : group_col_sub) {
    std::sort(cols.begin(), cols.end());
  }
  const auto time_start = std::chrono::steady_clock::now();
  // flatten group->column lists and assign per-chunk output offsets;
  // wider groups first so every group segment stays element-aligned
  // (offsets are multiples of 8 pair-bytes ahead of any narrower group)
  std::vector<int> group_col_ptr(num_groups_ + 1, 0);
  std::vector<int> group_cols;
  for (int gid = 0; gid < num_groups_; ++gid) {
    for (const auto& cs : group_col_sub[gid]) {
      group_cols.push_back(cs.first);
    }
    group_col_ptr[gid + 1] = static_cast<int>(group_cols.size());
  }
  if (group_cols.empty()) {
    group_cols.push_back(0);  // keep the device upload well-defined
  }
  std::vector<int> group_order(num_groups_);
  for (int gid = 0; gid < num_groups_; ++gid) {
    group_order[gid] = gid;
  }
  std::stable_sort(group_order.begin(), group_order.end(),
                   [&group_width](int a, int b) {
                     return group_width[a] > group_width[b];
                   });
  std::vector<int64_t> group_pair_off(num_groups_, 0);
  int64_t bytes_per_pair_total = 0;
  for (int gid : group_order) {
    group_pair_off[gid] = bytes_per_pair_total;
    bytes_per_pair_total += GroupBytesPerPair(group_width[gid]);
  }
  std::vector<uint8_t> group_width_u8(num_groups_);
  for (int gid = 0; gid < num_groups_; ++gid) {
    group_width_u8[gid] = static_cast<uint8_t>(group_width[gid]);
  }
  // encoding tables
  std::vector<uint32_t> lut;
  std::vector<int64_t> col_lut_off;
  std::vector<double> bounds;
  std::vector<float> bounds_f32;
  std::vector<uint32_t> cat_bins;
  std::vector<CUDADenseBinnerColMeta> col_meta;
  // construct_tile_bin_f32 serves device-resident input (one choice per session, by its first chunk); host-resident
  // input only under
  // construct_tile_bin_f32_host, or where the kernel reads the host's memory in place, so that no copy bounds it
  const bool zero_copy = plan.unified_memory && GetCUDAHardware(gpu_device_id_).shares_host_memory;
  const bool tile_bin_f32 =
      plan.construct_tile_bin_f32 &&
      (input_is_device || zero_copy || plan.construct_tile_bin_f32_host);
  const bool use_f32_bounds = !use_lut &&
                              dtype == Dataset::DenseBinnerDType::kFloat32 &&
                              tile_bin_f32;
  const int64_t lut_size = DTypeLutSize(dtype);
  std::vector<std::pair<int, int>> used_cols;  // (column, feature index)
  for (int fidx = 0; fidx < num_features_; ++fidx) {
    if (real_feature_idx_[fidx] < ncol) {
      used_cols.emplace_back(real_feature_idx_[fidx], fidx);
    }
  }
  if (use_lut) {
    col_lut_off.resize(ncol, 0);
    lut.resize(static_cast<size_t>(used_cols.size()) * lut_size,
               Bin::kSkipBin);
    for (size_t i = 0; i < used_cols.size(); ++i) {
      col_lut_off[used_cols[i].first] = static_cast<int64_t>(i) * lut_size;
    }
    const int num_used_cols = static_cast<int>(used_cols.size());
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int i = 0; i < num_used_cols; ++i) {
      const int fidx = used_cols[i].second;
      const BinMapper* mapper = FeatureBinMapper(fidx);
      FeatureGroup* fg = feature_groups_[feature2group_[fidx]].get();
      const int sub = feature2subfeature_[fidx];
      uint32_t* col_lut = lut.data() + static_cast<int64_t>(i) * lut_size;
      for (int64_t v = 0; v < lut_size; ++v) {
        double value = LutIndexToValue(dtype, v);
        if (value == missing_sentinel) {
          // declared sentinel: bin exactly as the NaN the host path sees
          // after its sentinel-to-NaN conversion (never matches when the
          // sentinel is unset, i.e. NaN)
          value = std::numeric_limits<double>::quiet_NaN();
        }
        col_lut[v] = fg->EncodeBinForPush(sub, mapper->ValueToBin(value));
      }
    }
  } else {
    col_meta.resize(ncol);
    for (const auto& cf : used_cols) {
      const int fidx = cf.second;
      const BinMapper* mapper = FeatureBinMapper(fidx);
      CUDADenseBinnerColMeta meta;
      meta.bounds_offset = static_cast<int64_t>(
          use_f32_bounds ? bounds_f32.size() : bounds.size());
      meta.cat_offset = static_cast<int64_t>(cat_bins.size());
      meta.num_bin = mapper->num_bin();
      meta.cat_size = 0;
      meta.most_freq_bin = mapper->GetMostFreqBin();
      meta.sub_offset = feature_groups_[feature2group_[fidx]]
                            ->bin_offsets_[feature2subfeature_[fidx]];
      meta.missing_is_nan = mapper->missing_type() == MissingType::NaN;
      if (mapper->bin_type() == BinType::CategoricalBin) {
        // the host bin of every category id below the table end; the
        // eligibility check bounded the total size
        const int64_t size = CategoryTableSize(*mapper);
        meta.cat_size = static_cast<int>(size);
        // one hash lookup per id and up to 2^24 ids (kMaxCategoryTableEntries): fill the slots in parallel;
        // ValueToBin only reads the mapper
        const size_t table_start = cat_bins.size();
        cat_bins.resize(table_start + static_cast<size_t>(size));
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) if (size >= 65536)
        for (int64_t v = 0; v < size; ++v) {
          cat_bins[table_start + static_cast<size_t>(v)] = mapper->ValueToBin(static_cast<double>(v));
        }
      } else {
        const std::vector<double>& ub = mapper->bin_upper_bound();
        if (use_f32_bounds) {
          const size_t start = bounds_f32.size();
          bounds_f32.resize(start + ub.size());
          for (size_t k = 0; k < ub.size(); ++k) {
            bounds_f32[start + k] = FloatThresholdBelow(ub[k]);
          }
        } else {
          bounds.insert(bounds.end(), ub.begin(), ub.end());
        }
      }
      col_meta[cf.first] = meta;
    }
    // keep the device uploads well-defined
    if (use_f32_bounds) {
      if (bounds_f32.empty()) {
        bounds_f32.push_back(0.0f);
      }
    } else if (bounds.empty()) {
      bounds.push_back(0.0);
    }
    if (cat_bins.empty()) {
      cat_bins.push_back(0);
    }
  }
  // tile kernel eligibility (every group one column, and column-tile grid.y
  // fits CUDA's 65535 limit): int8/uint8 under construct_tile_bin, plus
  // float32 and int16/uint16/fp16 under construct_tile_bin && construct_tile_bin_f32
  const int dtype_code = DTypeCode(dtype);
  bool single_col_groups = true;
  for (const auto& cols : group_col_sub) {
    single_col_groups = single_col_groups && cols.size() == 1;
  }
  const bool is_tile_i8 = (dtype_code == 2 || dtype_code == 4);
  const bool is_tile_i16 = (dtype_code == 3 || dtype_code == 5);
  const bool is_tile_f32 = (dtype_code == 0);
  const int tile_cols = is_tile_i8
                            ? FalcataPlan::kConstructTileCols
                            : (is_tile_i16 ? kCUDADenseBinTileColsI16
                                           : kCUDADenseBinTileColsF32);
  const bool tile_grid_y_fits =
      (static_cast<int64_t>(ncol) + tile_cols - 1) / tile_cols <= 65535;
  const bool tiled =
      plan.construct_tile_bin && single_col_groups &&
      tile_grid_y_fits &&
      (is_tile_i8 ||
       (tile_bin_f32 && (is_tile_i16 || is_tile_f32)));
  // chunk sizing and device memory budget
  const int64_t elem_size = DTypeSize(dtype);
  const int64_t row_bytes = static_cast<int64_t>(ncol) * elem_size;
  const int64_t table_bytes =
      static_cast<int64_t>(lut.size() * sizeof(uint32_t)) +
      static_cast<int64_t>(col_lut_off.size() * sizeof(int64_t)) +
      static_cast<int64_t>(bounds.size() * sizeof(double)) +
      static_cast<int64_t>(bounds_f32.size() * sizeof(float)) +
      static_cast<int64_t>(cat_bins.size() * sizeof(uint32_t)) +
      static_cast<int64_t>(col_meta.size() * sizeof(CUDADenseBinnerColMeta)) +
      static_cast<int64_t>((group_cols.size() + group_col_ptr.size() +
                            group_pair_off.size()) * sizeof(int64_t)) +
      static_cast<int64_t>(group_width_u8.size()) +
      (num_pending_efb > 0
           ? static_cast<int64_t>(num_groups_) * static_cast<int64_t>(sizeof(uint32_t))
           : 0) +
      (tiled ? static_cast<int64_t>(ncol) * static_cast<int64_t>(sizeof(int))
             : 0);
  int resolved_gpu = gpu_device_id_;
  if (resolved_gpu >= 0) {
    SetCUDADevice(resolved_gpu, __FILE__, __LINE__);
  } else if (cudaGetDevice(&resolved_gpu) != cudaSuccess) {
    cudaGetLastError();
    resolved_gpu = -1;
  }
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&free_bytes, &total_bytes));
  const int64_t budget =
      static_cast<int64_t>(free_bytes) - table_bytes - (64LL << 20);
  data_size_t chunk_rows = static_cast<data_size_t>(std::min<int64_t>(
      std::max<int64_t>((512LL << 20) / std::max<int64_t>(row_bytes, 1), 2),
      static_cast<int64_t>(num_data_) + 1));
  chunk_rows = (chunk_rows + 1) / 2 * 2;  // keep row pairs within one chunk
  const auto chunk_footprint = [&](data_size_t rows) {
    const int64_t pairs = static_cast<int64_t>(rows) / 2 + 1;
    const int64_t in_bytes = host_input_possible ? rows * row_bytes : 0;
    return 2 * (in_bytes + pairs * bytes_per_pair_total);
  };
  while (chunk_rows > 2 && chunk_footprint(chunk_rows) > budget) {
    chunk_rows = (chunk_rows / 2 + 1) / 2 * 2;
  }
  if (chunk_footprint(chunk_rows) > budget) {
    return fallback("insufficient device memory");
  }
  // the session is eligible: build it
  CUDADenseBinnerCtx* ctx = new CUDADenseBinnerCtx();
  ctx->num_groups_ = num_groups_;
  ctx->num_data_ = num_data_;
  ctx->ncol_ = ncol;
  ctx->gpu_device_id_ = resolved_gpu;
  ctx->num_threads_ = OMP_NUM_THREADS();
  ctx->verify_ = verify;
  ctx->zero_copy_ = zero_copy;
  ctx->h2d_overlap_ = plan.construct_h2d_overlap;
  ctx->construct_staging_pool_ = plan.construct_staging_pool;
  ctx->unified_memory_ = plan.unified_memory;
  ctx->dtype_code_ = dtype_code;
  ctx->elem_size_ = elem_size;
  ctx->row_bytes_ = row_bytes;
  ctx->group_width_ = std::move(group_width);
  ctx->group_pair_off_ = std::move(group_pair_off);
  ctx->bytes_per_pair_total_ = bytes_per_pair_total;
  // upload tables
  InitCUDAMemoryFromHostMemory<int>(&ctx->d_group_col_ptr_,
                                    group_col_ptr.data(),
                                    group_col_ptr.size(), __FILE__, __LINE__);
  InitCUDAMemoryFromHostMemory<int>(&ctx->d_group_cols_, group_cols.data(),
                                    group_cols.size(), __FILE__, __LINE__);
  InitCUDAMemoryFromHostMemory<uint8_t>(&ctx->d_group_width_,
                                        group_width_u8.data(),
                                        group_width_u8.size(), __FILE__,
                                        __LINE__);
  InitCUDAMemoryFromHostMemory<int64_t>(&ctx->d_group_pair_off_,
                                        ctx->group_pair_off_.data(),
                                        ctx->group_pair_off_.size(), __FILE__,
                                        __LINE__);
  ctx->tiled_ = tiled;
  ctx->tile_bin_f32_ = use_f32_bounds || (tiled && is_tile_i16);
  if (ctx->tiled_) {
    ctx->tile_rows_ = plan.construct_tile_rows;
    ctx->tile_threads_ = plan.construct_tile_threads;
    std::vector<int> col_group(ncol, -1);
    for (int gid = 0; gid < num_groups_; ++gid) {
      col_group[group_col_sub[gid][0].first] = gid;
    }
    InitCUDAMemoryFromHostMemory<int>(&ctx->d_col_group_, col_group.data(),
                                      col_group.size(), __FILE__, __LINE__);
    ctx->tables_.col_group = ctx->d_col_group_;
  }
  if (use_lut) {
    InitCUDAMemoryFromHostMemory<uint32_t>(&ctx->d_lut_, lut.data(),
                                           lut.size(), __FILE__, __LINE__);
    InitCUDAMemoryFromHostMemory<int64_t>(&ctx->d_col_lut_off_,
                                          col_lut_off.data(),
                                          col_lut_off.size(), __FILE__,
                                          __LINE__);
  } else {
    if (use_f32_bounds) {
      InitCUDAMemoryFromHostMemory<float>(&ctx->d_bounds_f32_,
                                          bounds_f32.data(), bounds_f32.size(),
                                          __FILE__, __LINE__);
    } else {
      InitCUDAMemoryFromHostMemory<double>(&ctx->d_bounds_, bounds.data(),
                                           bounds.size(), __FILE__, __LINE__);
    }
    InitCUDAMemoryFromHostMemory<uint32_t>(&ctx->d_cat_bins_, cat_bins.data(),
                                           cat_bins.size(), __FILE__,
                                           __LINE__);
    InitCUDAMemoryFromHostMemory<CUDADenseBinnerColMeta>(
        &ctx->d_col_meta_, col_meta.data(), col_meta.size(), __FILE__,
        __LINE__);
  }
  ctx->tables_.group_col_ptr = ctx->d_group_col_ptr_;
  ctx->tables_.group_cols = ctx->d_group_cols_;
  ctx->tables_.group_width = ctx->d_group_width_;
  ctx->tables_.group_pair_off = ctx->d_group_pair_off_;
  ctx->tables_.lut = ctx->d_lut_;
  ctx->tables_.col_lut_off = ctx->d_col_lut_off_;
  ctx->tables_.bounds = ctx->d_bounds_;
  ctx->tables_.bounds_f32 = ctx->d_bounds_f32_;
  ctx->tables_.cat_bins = ctx->d_cat_bins_;
  ctx->tables_.col_meta = ctx->d_col_meta_;
  if (num_pending_efb > 0) {
    // Pending EFB bundles always have >1 column, so single_col_groups is false
    // and CUDADenseBinChunkKernel (which checks tables_.group_collided) runs.
    CHECK(!ctx->tiled_);
    AllocateCUDAMemory<uint32_t>(&ctx->d_group_collided_,
                                 static_cast<size_t>(num_groups_),
                                 __FILE__, __LINE__);
    SetCUDAMemory<uint32_t>(ctx->d_group_collided_, 0u,
                            static_cast<size_t>(num_groups_),
                            __FILE__, __LINE__);
    ctx->tables_.group_collided = ctx->d_group_collided_;
    ctx->pending_efb_groups_.reserve(static_cast<size_t>(num_pending_efb));
    for (int gid = 0; gid < num_groups_; ++gid) {
      if (feature_groups_[gid]->efb_verify_pending()) {
        ctx->pending_efb_groups_.push_back(feature_groups_[gid].get());
      }
    }
  }
  // staging ring: H2D on its own stream (construct_h2d_overlap; else on the
  // kernel's), the bin kernel on stream_, the bulk D2H on a third stream, so
  // the upload of chunk k, the kernel of chunk k-1 and the download of chunk
  // k-2 overlap; the host scatters chunk k-2 while the GPU works on chunk k-1.
  // Input staging (host sources only) is allocated lazily in
  // EnsureInputStaging, output staging in EnsureOutputStaging. With zero_copy_
  // host sources need no input staging, and output staging only serves chunks
  // that start at an odd row.
  ctx->chunk_rows_ = chunk_rows;
  ctx->chunk_in_bytes_ = static_cast<int64_t>(chunk_rows) * row_bytes;
  // +1 pair: a chunk starting at an odd dataset row spans one extra pair
  ctx->chunk_pairs_max_ = static_cast<int64_t>(chunk_rows) / 2 + 1;
  ctx->chunk_out_bytes_ = ctx->chunk_pairs_max_ * bytes_per_pair_total;
  ctx->stream_ = CUDACreateStreamOrFatal(__FILE__, __LINE__);
  ctx->d2h_stream_ = CUDACreateStreamOrFatal(__FILE__, __LINE__);
  ctx->h2d_stream_ = CUDACreateStreamOrFatal(__FILE__, __LINE__);
  for (int b = 0; b < 2; ++b) {
    ctx->kernel_done_[b] = CUDACreateEventWithFlagsOrFatal(
        cudaEventDisableTiming, __FILE__, __LINE__);
    ctx->d2h_done_[b] = CUDACreateEventWithFlagsOrFatal(
        cudaEventDisableTiming | cudaEventBlockingSync, __FILE__, __LINE__);
    ctx->h2d_done_[b] = CUDACreateEventWithFlagsOrFatal(
        cudaEventDisableTiming, __FILE__, __LINE__);
  }
  // scatter destinations: the live bin storage, or capture buffers in
  // verify mode (the host path then also runs and FinishLoad compares)
  ctx->group_dst_.assign(num_groups_, nullptr);
  ctx->group_bins_.assign(num_groups_, nullptr);
  if (verify) {
    gpu_bin_verify_data_.assign(num_groups_, std::vector<uint8_t>());
  }
  for (int gid = 0; gid < num_groups_; ++gid) {
    ctx->group_bins_[gid] = feature_groups_[gid]->bin_data_.get();
    const int64_t total = GroupTotalBytes(ctx->group_width_[gid], num_data_);
    if (verify) {
      gpu_bin_verify_data_[gid].resize(total, 0);
      ctx->group_dst_[gid] = gpu_bin_verify_data_[gid].data();
    } else {
      ctx->group_dst_[gid] =
          static_cast<uint8_t*>(feature_groups_[gid]->bin_data_->get_data());
    }
  }
  if (zero_copy) {
    InitCUDAMemoryFromHostMemory<uint8_t*>(&ctx->d_group_direct_, ctx->group_dst_.data(), ctx->group_dst_.size(),
                                           __FILE__, __LINE__);
  }
  ctx->seconds_ =
      std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                    time_start).count();
  return ctx;
}

void CUDADenseBinnerCtx::EnsureOutputStaging() {
  if (h_out_[0] != nullptr) {
    return;
  }
  for (int b = 0; b < 2; ++b) {
    h_out_[b] = PinnedStagingPool::Get().Acquire(
        chunk_out_bytes_, construct_staging_pool_, unified_memory_);
    AllocateCUDAMemory<uint8_t>(&d_out_[b],
                                static_cast<size_t>(chunk_out_bytes_),
                                __FILE__, __LINE__);
  }
}

void CUDADenseBinnerCtx::EnsureInputStaging() {
  if (h_in_[0] != nullptr) {
    return;
  }
  for (int b = 0; b < 2; ++b) {
    h_in_[b] = PinnedStagingPool::Get().Acquire(
        chunk_in_bytes_, construct_staging_pool_, unified_memory_);
    AllocateCUDAMemory<uint8_t>(&d_in_[b],
                                static_cast<size_t>(chunk_in_bytes_),
                                __FILE__, __LINE__);
  }
}

void CUDADenseBinnerCtx::Scatter(const ChunkDesc& desc,
                                 const uint8_t* src_buf) {
  const int num_groups = num_groups_;
  #pragma omp parallel for num_threads(num_threads_) schedule(dynamic)
  for (int gid = 0; gid < num_groups; ++gid) {
    const int width = group_width_[gid];
    const uint8_t* src = src_buf + group_pair_off_[gid] * desc.pairs;
    if (width == 0) {
      // (start_row - parity) is even by construction of parity
      uint8_t* dst = group_dst_[gid] + (desc.start_row - desc.parity) / 2;
      if (desc.parity != 0) {
        // the first byte is shared with the previous chunk's last row: its
        // low nibble is already in dst and this chunk's kernel left the low
        // slot zero, so an OR merges the two rows
        dst[0] = static_cast<uint8_t>(dst[0] | src[0]);
        StreamMemcpy(dst + 1, src + 1, static_cast<size_t>(desc.pairs - 1));
      } else {
        StreamMemcpy(dst, src, static_cast<size_t>(desc.pairs));
      }
    } else {
      uint8_t* dst =
          group_dst_[gid] + static_cast<int64_t>(width) * desc.start_row;
      // skip the unused leading element of an odd-start chunk
      StreamMemcpy(dst, src + static_cast<int64_t>(width) * desc.parity,
                   static_cast<size_t>(static_cast<int64_t>(width) *
                                       desc.rows));
    }
  }
}

void CUDADenseBinnerCtx::BinChunk(const void* data, data_size_t nrow,
                                  bool is_row_major, bool data_is_device,
                                  data_size_t start_row) {
  CHECK_GT(nrow, 0);
  CHECK_GE(start_row, 0);
  CHECK_LE(static_cast<int64_t>(start_row) + nrow,
           static_cast<int64_t>(num_data_));
  if (gpu_device_id_ >= 0) {
    SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
  }
  const auto time_start = std::chrono::steady_clock::now();
  // the kernels load whole elements: host input that is not aligned to them is staged, which copies bytes
  const bool host_in_place = zero_copy_ && reinterpret_cast<uintptr_t>(data) % static_cast<size_t>(elem_size_) == 0;
  const bool read_in_place = data_is_device || host_in_place;
  if (!read_in_place) {
    EnsureInputStaging();
  }
  // chunk_rows_ is even: every chunk of this call starts at a row of start_row's parity. An odd start shares its first
  // byte of a 4-bit group with the row before it, which Scatter merges
  const bool direct = zero_copy_ && (start_row & 1) == 0;
  if (!direct) {
    EnsureOutputStaging();
  }
  const int num_threads = num_threads_;
  const uint8_t* in_base = static_cast<const uint8_t*>(data);
  int64_t staged_output = 0;
  ChunkDesc pending[2];
  const data_size_t num_chunks = static_cast<data_size_t>(
      (static_cast<int64_t>(nrow) + chunk_rows_ - 1) / chunk_rows_);
  for (data_size_t k = 0; k < num_chunks; ++k) {
    const int b = static_cast<int>(k & 1);
    if (k >= 2 && !direct) {
      // chunk k-2 fully downloaded implies h_in[b]'s H2D finished too, so
      // both staging buffers of this ring slot are reusable after the sync
      CUDASUCCESS_OR_FATAL(cudaEventSynchronize(d2h_done_[b]));
      Scatter(pending[b], h_out_[b]);
      pending[b].valid = false;
    }
    ChunkDesc desc;
    const data_size_t local_start = k * chunk_rows_;
    desc.rows = std::min(chunk_rows_, nrow - local_start);
    desc.start_row = start_row + local_start;
    desc.parity = static_cast<int>(desc.start_row & 1);
    desc.pairs = (desc.rows + desc.parity + 1) / 2;
    const void* kernel_in;
    int64_t in_stride;
    if (read_in_place) {
      const int64_t elem_off = is_row_major
          ? static_cast<int64_t>(local_start) * ncol_
          : static_cast<int64_t>(local_start);
      kernel_in = in_base + elem_off * elem_size_;
      in_stride = is_row_major ? ncol_ : nrow;
    } else {
      if (is_row_major) {
        // one contiguous block; split the copy across threads for bandwidth
        const uint8_t* src = in_base + local_start * row_bytes_;
        const int64_t bytes = static_cast<int64_t>(desc.rows) * row_bytes_;
        const int64_t slice = (bytes + num_threads - 1) / num_threads;
        #pragma omp parallel for num_threads(num_threads) schedule(static)
        for (int t = 0; t < num_threads; ++t) {
          const int64_t lo = t * slice;
          const int64_t hi = std::min(bytes, lo + slice);
          if (lo < hi) {
            StreamMemcpy(h_in_[b] + lo, src + lo,
                         static_cast<size_t>(hi - lo));
          }
        }
      } else {
        const int64_t seg = static_cast<int64_t>(desc.rows) * elem_size_;
        const int ncol = ncol_;
        #pragma omp parallel for num_threads(num_threads) schedule(static)
        for (int c = 0; c < ncol; ++c) {
          StreamMemcpy(h_in_[b] + c * seg,
                       in_base + (static_cast<int64_t>(c) * nrow +
                                  local_start) * elem_size_,
                       static_cast<size_t>(seg));
        }
      }
      // with h2d_overlap_, the upload runs on its own stream and overlaps the
      // kernel of chunk k-1. h_in_[b] and d_in_[b] are free: the host waited
      // for chunk k-2's download, which waited for its kernel, which waited
      // for its upload (h2d_done_[b])
      cudaStream_t h2d_stream = h2d_overlap_ ? h2d_stream_ : stream_;
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
          d_in_[b], h_in_[b],
          static_cast<size_t>(static_cast<int64_t>(desc.rows) * row_bytes_),
          cudaMemcpyHostToDevice, h2d_stream));
      if (h2d_overlap_) {
        CUDASUCCESS_OR_FATAL(cudaEventRecord(h2d_done_[b], h2d_stream_));
        CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(stream_, h2d_done_[b], 0));
      }
      kernel_in = d_in_[b];
      in_stride = is_row_major ? ncol_ : desc.rows;
    }
    CUDADenseBinnerTables tables = tables_;
    if (direct) {
      tables.group_direct = d_group_direct_;
      tables.direct_first_pair = desc.start_row / 2;
    }
    if (tiled_ && is_row_major) {
      LaunchCUDADenseBinTileKernel(kernel_in, dtype_code_, in_stride, ncol_,
                                   desc.rows, desc.pairs, desc.parity,
                                   tile_rows_, tile_threads_, tables,
                                   d_out_[b], stream_);
    } else {
      LaunchCUDADenseBinChunkKernel(kernel_in, dtype_code_, is_row_major,
                                    in_stride, desc.rows, desc.pairs,
                                    desc.parity, num_groups_, tables,
                                    d_out_[b], stream_);
    }
    if (direct) {
      continue;  // the drain below waits for stream_
    }
    CUDASUCCESS_OR_FATAL(cudaEventRecord(kernel_done_[b], stream_));
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(d2h_stream_, kernel_done_[b],
                                             0));
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
        h_out_[b], d_out_[b],
        static_cast<size_t>(bytes_per_pair_total_ * desc.pairs),
        cudaMemcpyDeviceToHost, d2h_stream_));
    CUDASUCCESS_OR_FATAL(cudaEventRecord(d2h_done_[b], d2h_stream_));
    staged_output += bytes_per_pair_total_ * desc.pairs;
    pending[b] = desc;
    pending[b].valid = true;
  }
  // drain: the caller may free or reuse the input buffer once we return, so
  // everything reading it (H2D copies, in-place kernels) must be done too
  for (data_size_t k = std::max<data_size_t>(num_chunks - 2, 0);
       k < num_chunks; ++k) {
    const int b = static_cast<int>(k & 1);
    if (pending[b].valid) {
      CUDASUCCESS_OR_FATAL(cudaEventSynchronize(d2h_done_[b]));
      Scatter(pending[b], h_out_[b]);
      pending[b].valid = false;
    }
  }
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(h2d_stream_));
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream_));
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(d2h_stream_));
  const int64_t staged_input = read_in_place ? 0 : static_cast<int64_t>(nrow) * row_bytes_;
  Log::Debug("GPU construct route: start=%d direct_read_rows=%d direct_write_rows=%d "
             "staged_input_bytes=%zu staged_output_bytes=%zu",
             start_row, read_in_place ? nrow : 0, direct ? nrow : 0,
             static_cast<size_t>(staged_input), static_cast<size_t>(staged_output));
  rows_binned_ += nrow;
  seconds_ +=
      std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                    time_start).count();
}

void CUDADenseBinnerCtx::Finalize() {
  Log::Debug("GPU construct: binned %d x %d dense matrix on device in %.3fs "
             "(disable with FALCATA_GPU_CONSTRUCT=0)",
             rows_binned_, ncol_, seconds_);
  if (tile_bin_f32_) {
    Log::Debug("GPU construct: float32 / 16-bit tile binning (construct_tile_bin_f32)");
  }
  if (d_group_collided_ != nullptr) {
    if (gpu_device_id_ >= 0) {
      SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
    }
    collided_groups_.assign(static_cast<size_t>(num_groups_), 0u);
    CopyFromCUDADeviceToHost<uint32_t>(collided_groups_.data(), d_group_collided_,
                                       static_cast<size_t>(num_groups_),
                                       __FILE__, __LINE__);
    int num_collided = 0;
    for (uint32_t c : collided_groups_) {
      if (c != 0u) {
        ++num_collided;
      }
    }
    has_efb_collision_ = (num_collided > 0);
    if (has_efb_collision_) {
      Log::Debug("GPU construct detected out-of-sample EFB collision in %d of %zu "
                 "bundle(s) across %d rows; replaying on host for exact splitting.",
                 num_collided, pending_efb_groups_.size(), rows_binned_);
      return;
    }
    if (!verify_) {
      for (FeatureGroup* fg : pending_efb_groups_) {
        fg->ClearPendingEFBVerify();
      }
      Log::Debug("GPU construct verified %zu EFB bundle(s) across %d rows (0 collisions).",
                 pending_efb_groups_.size(), rows_binned_);
    }
  }
  if (verify_) {
    // the host path runs too; FinishLoad compares against the capture
    return;
  }
  for (int gid = 0; gid < num_groups_; ++gid) {
    group_bins_[gid]->SetLoadedFromRawData();
  }
}

CUDADenseBinnerCtx::~CUDADenseBinnerCtx() {
  // BinChunk returns with its streams idle, but one that threw may have left
  // copies in flight: a staging block goes back to the pool only once idle.
  bool streams_drained = true;
  for (cudaStream_t stream : {h2d_stream_, stream_, d2h_stream_}) {
    if (stream != nullptr) {
      const cudaError_t sync_err = cudaStreamSynchronize(stream);
      if (sync_err != cudaSuccess) {
        streams_drained = false;
        CUDA_CLEANUP_NOTHROW(sync_err);
      }
    }
  }
  for (int b = 0; b < 2; ++b) {
    PinnedStagingPool::Get().ReleaseNoThrow(h_in_[b], streams_drained);
    h_in_[b] = nullptr;
    PinnedStagingPool::Get().ReleaseNoThrow(h_out_[b], streams_drained);
    h_out_[b] = nullptr;
    if (d_in_[b] != nullptr) {
      DeallocateCUDAMemoryNoThrow<uint8_t>(&d_in_[b], __FILE__, __LINE__);
    }
    if (d_out_[b] != nullptr) {
      DeallocateCUDAMemoryNoThrow<uint8_t>(&d_out_[b], __FILE__, __LINE__);
    }
    if (kernel_done_[b] != nullptr) {
      CUDA_CLEANUP_NOTHROW(cudaEventDestroy(kernel_done_[b]));
      kernel_done_[b] = nullptr;
    }
    if (d2h_done_[b] != nullptr) {
      CUDA_CLEANUP_NOTHROW(cudaEventDestroy(d2h_done_[b]));
      d2h_done_[b] = nullptr;
    }
    if (h2d_done_[b] != nullptr) {
      CUDA_CLEANUP_NOTHROW(cudaEventDestroy(h2d_done_[b]));
      h2d_done_[b] = nullptr;
    }
  }
  if (h2d_stream_ != nullptr) {
    CUDA_CLEANUP_NOTHROW(cudaStreamDestroy(h2d_stream_));
    h2d_stream_ = nullptr;
  }
  if (stream_ != nullptr) {
    CUDA_CLEANUP_NOTHROW(cudaStreamDestroy(stream_));
    stream_ = nullptr;
  }
  if (d2h_stream_ != nullptr) {
    CUDA_CLEANUP_NOTHROW(cudaStreamDestroy(d2h_stream_));
    d2h_stream_ = nullptr;
  }
  DeallocateCUDAMemoryNoThrow<int>(&d_group_col_ptr_, __FILE__, __LINE__);
  DeallocateCUDAMemoryNoThrow<int>(&d_group_cols_, __FILE__, __LINE__);
  if (d_col_group_ != nullptr) {
    DeallocateCUDAMemoryNoThrow<int>(&d_col_group_, __FILE__, __LINE__);
  }
  DeallocateCUDAMemoryNoThrow<uint8_t>(&d_group_width_, __FILE__, __LINE__);
  DeallocateCUDAMemoryNoThrow<int64_t>(&d_group_pair_off_, __FILE__, __LINE__);
  DeallocateCUDAMemoryNoThrow<uint8_t*>(&d_group_direct_, __FILE__, __LINE__);
  if (d_group_collided_ != nullptr) {
    DeallocateCUDAMemoryNoThrow<uint32_t>(&d_group_collided_, __FILE__, __LINE__);
  }
  if (d_lut_ != nullptr) {
    DeallocateCUDAMemoryNoThrow<uint32_t>(&d_lut_, __FILE__, __LINE__);
  }
  if (d_col_lut_off_ != nullptr) {
    DeallocateCUDAMemoryNoThrow<int64_t>(&d_col_lut_off_, __FILE__, __LINE__);
  }
  if (d_bounds_ != nullptr) {
    DeallocateCUDAMemoryNoThrow<double>(&d_bounds_, __FILE__, __LINE__);
  }
  if (d_bounds_f32_ != nullptr) {
    DeallocateCUDAMemoryNoThrow<float>(&d_bounds_f32_, __FILE__, __LINE__);
  }
  if (d_cat_bins_ != nullptr) {
    DeallocateCUDAMemoryNoThrow<uint32_t>(&d_cat_bins_, __FILE__, __LINE__);
  }
  if (d_col_meta_ != nullptr) {
    DeallocateCUDAMemoryNoThrow<CUDADenseBinnerColMeta>(&d_col_meta_, __FILE__,
                                                        __LINE__);
  }
}

bool Dataset::GPUBinDenseRows(const void* data, DenseBinnerDType dtype,
                              data_size_t nrow, int ncol, bool is_row_major,
                              bool data_is_device, double missing_sentinel,
                              const FalcataPlan* plan_override) {
  if (nrow <= 0 || nrow != num_data_) {
    // partial-matrix push: only the chunked builder handles row subranges
    MaterializeStagedEFBForHostPush(nullptr, false);
    return false;
  }
  CUDADenseBinnerCtx* ctx = GPUDenseBinnerBegin(
      dtype, ncol, /*host_input_possible=*/!data_is_device,
      /*input_is_device=*/data_is_device, missing_sentinel, plan_override);
  if (ctx == nullptr) {
    MaterializeStagedEFBForHostPush(nullptr, false);
    return false;
  }
  ctx->BinChunk(data, nrow, is_row_major, data_is_device, 0);
  ctx->Finalize();
  const bool has_collision = ctx->HasEFBCollision();
  const bool verify = ctx->verify();
  if (has_collision) {
    MaterializeStagedEFBForHostPush(&ctx->collided_groups(), !verify);
  } else if (verify) {
    MaterializeStagedEFBForHostPush(nullptr, false);
  }
  delete ctx;
  return !verify && !has_collision;
}

}  // namespace Falcata

#endif  // USE_CUDA
