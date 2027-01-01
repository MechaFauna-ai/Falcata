/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_column_data.hpp>
#include <Falcata/cuda/vector_cudahost.h>
#include <Falcata/utils/threading.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace Falcata {

// Defined in cuda_column_data.cu: warms the lazy CUDA module load during
// Dataset construction so the first Train() call doesn't pay it (see there).
extern void WarmupCUDAKernelModule();

CUDAColumnData::CUDAColumnData(const data_size_t num_data, const int gpu_device_id) {
  num_threads_ = OMP_NUM_THREADS();
  num_data_ = num_data;
  gpu_device_id_ = gpu_device_id >= 0 ? gpu_device_id : 0;
  SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
  data_by_column_.clear();
}

CUDAColumnData::~CUDAColumnData() {
  if (source_view_count_ != nullptr) {
    source_view_count_->fetch_sub(1, std::memory_order_acq_rel);
  }
  score_node_staging_.Release();
}

uint8_t* CUDAColumnData::ScoreNodeStaging::AcquireHostSlot(
    const size_t bytes, const int gpu_device_id, int* out_slot, bool* out_pinned) {
  CHECK_GT(bytes, static_cast<size_t>(0));
  device_id = gpu_device_id;
  const int s = next_slot;
  next_slot = (next_slot + 1) % kNumSlots;
  if (event_pending[s] && events[s] != nullptr) {
    const cudaError_t q = cudaEventQuery(events[s]);
    if (q == cudaErrorNotReady) {
      CUDASUCCESS_OR_FATAL(cudaEventSynchronize(events[s]));
    } else {
      CUDASUCCESS_OR_FATAL(q);
    }
    event_pending[s] = false;
  }
  if (host_caps[s] < bytes) {
    const size_t new_cap = bytes > (size_t{1} << 20)
        ? bytes
        : std::max<size_t>(bytes, std::max<size_t>(4096, host_caps[s] * 2));
    if (host_slots[s] != nullptr) {
      if (host_pinned[s]) {
        CUDASUCCESS_OR_FATAL(FreePinnedHost(host_slots[s]));
      } else {
        ::operator delete[](host_slots[s], std::align_val_t{16});
      }
      host_slots[s] = nullptr;
      host_caps[s] = 0;
      host_pinned[s] = false;
    }
    bool can_async = (events[s] != nullptr);
    if (!can_async) {
      if (cudaEventCreateWithFlags(&events[s], cudaEventDisableTiming) == cudaSuccess) {
        can_async = true;
        any_allocated = true;
      } else {
        (void)cudaGetLastError();
        events[s] = nullptr;
      }
    }
    void* ptr = nullptr;
    if (can_async && AllocatePinnedHost(&ptr, new_cap) == cudaSuccess) {
      host_slots[s] = static_cast<uint8_t*>(ptr);
      host_caps[s] = new_cap;
      host_pinned[s] = true;
      any_allocated = true;
    } else {
      if (can_async) {
        (void)cudaGetLastError();
      }
      host_slots[s] = static_cast<uint8_t*>(::operator new[](new_cap, std::align_val_t{16}));
      host_caps[s] = new_cap;
      host_pinned[s] = false;
      any_allocated = true;
    }
  }
  *out_slot = s;
  *out_pinned = host_pinned[s];
  return host_slots[s];
}

uint8_t* CUDAColumnData::ScoreNodeStaging::UploadSlotToDevice(
    const int slot_idx, const size_t bytes, const bool pinned, cudaStream_t stream) {
  CHECK_GT(bytes, static_cast<size_t>(0));
  if (stream != nullptr) {
    used_custom_stream = true;
  }
  if (device_scratch.Size() < bytes) {
    if (stream != nullptr && device_scratch.Size() > 0) {
      CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
    }
    const size_t new_cap = bytes > (size_t{1} << 20)
        ? bytes
        : std::max<size_t>(bytes, std::max<size_t>(4096, device_scratch.Size() * 2));
    if (new_cap > bytes) {
      if (!device_scratch.TryResizeDiscard(new_cap)) {
        device_scratch.ResizeDiscard(bytes);
      }
    } else {
      device_scratch.ResizeDiscard(bytes);
    }
    any_allocated = true;
  }
  if (pinned && events[slot_idx] != nullptr) {
    CopyFromHostToCUDADeviceAsync<uint8_t>(
        device_scratch.RawData(), host_slots[slot_idx], bytes, stream, __FILE__, __LINE__);
    CUDASUCCESS_OR_FATAL(cudaEventRecord(events[slot_idx], stream));
    event_pending[slot_idx] = true;
  } else if (stream != nullptr) {
    CopyFromHostToCUDADeviceAsync<uint8_t>(
        device_scratch.RawData(), host_slots[slot_idx], bytes, stream, __FILE__, __LINE__);
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
  } else {
    CopyFromHostToCUDADevice<uint8_t>(
        device_scratch.RawData(), host_slots[slot_idx], bytes, __FILE__, __LINE__);
  }
  return device_scratch.RawData();
}

void CUDAColumnData::ScoreNodeStaging::Release() {
  if (!any_allocated && device_scratch.Size() == 0) {
    return;
  }
  int prev_device = -1;
  bool switched_device = false;
  bool drained = true;
  if (device_id >= 0) {
    const cudaError_t get_err = cudaGetDevice(&prev_device);
    if (get_err != cudaSuccess) {
      drained = false;
      CUDA_CLEANUP_NOTHROW(get_err);
    } else if (prev_device != device_id) {
      const cudaError_t set_err = cudaSetDevice(device_id);
      if (set_err == cudaSuccess) {
        switched_device = true;
      } else {
        drained = false;
        CUDA_CLEANUP_NOTHROW(set_err);
      }
    }
  }
  bool had_pending = false;
  for (int i = 0; i < kNumSlots; ++i) {
    if (event_pending[i] && events[i] != nullptr) {
      had_pending = true;
      const cudaError_t sync_err = cudaEventSynchronize(events[i]);
      if (sync_err != cudaSuccess) {
        drained = false;
        CUDA_CLEANUP_NOTHROW(sync_err);
      }
      event_pending[i] = false;
    }
  }
  if (device_scratch.Size() > 0 || had_pending) {
    const cudaError_t sync_err = used_custom_stream ? SynchronizeCUDADeviceNoThrow() : cudaStreamSynchronize(nullptr);
    if (sync_err != cudaSuccess) {
      drained = false;
      CUDA_CLEANUP_NOTHROW(sync_err);
    }
  }
  for (int i = 0; i < kNumSlots; ++i) {
    event_pending[i] = false;
    if (events[i] != nullptr) {
      CUDA_CLEANUP_NOTHROW(cudaEventDestroy(events[i]));
      events[i] = nullptr;
    }
    if (host_slots[i] != nullptr) {
      if (drained) {
        if (host_pinned[i]) {
          CUDA_CLEANUP_NOTHROW(FreePinnedHost(host_slots[i]));
        } else {
          ::operator delete[](host_slots[i], std::align_val_t{16});
        }
      }
      host_slots[i] = nullptr;
      host_caps[i] = 0;
      host_pinned[i] = false;
    }
  }
  device_scratch.ClearNoThrow();
  any_allocated = false;
  used_custom_stream = false;
  next_slot = 0;
  if (switched_device) {
    (void)cudaSetDevice(prev_device);
  }
}

template <bool IS_SPARSE, bool IS_4BIT, typename BIN_TYPE>
void CUDAColumnData::InitOneColumnData(const void* in_column_data, BinIterator* bin_iterator, CUDAVector<uint8_t>* out_column_data_pointer) {
  CUDAVector<BIN_TYPE> cuda_column_data;
  if (!IS_SPARSE) {
    if (IS_4BIT) {
      std::vector<BIN_TYPE> expanded_column_data(num_data_, 0);
      const BIN_TYPE* in_column_data_reintrepreted = reinterpret_cast<const BIN_TYPE*>(in_column_data);
      for (data_size_t i = 0; i < num_data_; ++i) {
        expanded_column_data[i] = static_cast<BIN_TYPE>((in_column_data_reintrepreted[i >> 1] >> ((i & 1) << 2)) & 0xf);
      }
      cuda_column_data.InitFromHostVector(expanded_column_data);
    } else {
      cuda_column_data.InitFromHostMemory(reinterpret_cast<const BIN_TYPE*>(in_column_data), static_cast<size_t>(num_data_));
    }
  } else {
    // need to iterate bin iterator
    std::vector<BIN_TYPE> expanded_column_data(num_data_, 0);
    for (data_size_t i = 0; i < num_data_; ++i) {
      expanded_column_data[i] = static_cast<BIN_TYPE>(bin_iterator->RawGet(i));
    }
    cuda_column_data.InitFromHostVector(expanded_column_data);
  }
  out_column_data_pointer->MoveFrom(cuda_column_data, sizeof(BIN_TYPE) * cuda_column_data.Size());
}

template <typename BIN_TYPE>
void CUDAColumnData::InitOneSparseColumnData(BinIterator* bin_iterator,
                                             CUDAVector<uint8_t>* out_column_data_pointer,
                                             uint8_t* out_bit_type,
                                             size_t* out_device_bytes,
                                             bool* out_compressed) {
  std::vector<uint32_t> rows;
  std::vector<uint32_t> vals;
  const bool extracted = (bin_iterator != nullptr) &&
                         bin_iterator->ExtractSparseEntries(&rows, &vals);
  if (!extracted) {
    // Fallback for custom iterators that do not expose sparse entries directly.
    std::vector<BIN_TYPE> expanded(static_cast<size_t>(num_data_), 0);
    for (data_size_t i = 0; i < num_data_; ++i) {
      expanded[static_cast<size_t>(i)] = static_cast<BIN_TYPE>(bin_iterator->RawGet(i));
    }
    CUDAVector<BIN_TYPE> cuda_column_data;
    cuda_column_data.InitFromHostVector(expanded);
    const size_t bytes = sizeof(BIN_TYPE) * cuda_column_data.Size();
    out_column_data_pointer->MoveFrom(cuda_column_data, bytes);
    *out_bit_type = static_cast<uint8_t>(sizeof(BIN_TYPE) * 8);
    *out_device_bytes = bytes;
    *out_compressed = false;
    return;
  }

  const size_t nnz = rows.size();
  const size_t sparse_bytes = 8u + nnz * (sizeof(uint32_t) + sizeof(BIN_TYPE));
  const size_t dense_bytes = static_cast<size_t>(num_data_) * sizeof(BIN_TYPE);

  // Store compressed sparse layout whenever it saves device memory over a dense column,
  // avoiding any num_data-length host or GPU allocation on sparse omics / single-cell matrices.
  if (sparse_bytes < dense_bytes) {
    std::vector<uint8_t> host_buf(sparse_bytes, 0);
    const uint32_t nnz_u32 = static_cast<uint32_t>(nnz);
    std::memcpy(host_buf.data(), &nnz_u32, sizeof(uint32_t));
    if (nnz > 0) {
      std::memcpy(host_buf.data() + 8u, rows.data(), nnz * sizeof(uint32_t));
      BIN_TYPE* val_dst = reinterpret_cast<BIN_TYPE*>(host_buf.data() + 8u + nnz * sizeof(uint32_t));
      for (size_t k = 0; k < nnz; ++k) {
        val_dst[k] = static_cast<BIN_TYPE>(vals[k]);
      }
    }
    CUDAVector<uint8_t> cuda_column_data;
    cuda_column_data.InitFromHostVector(host_buf);
    out_column_data_pointer->MoveFrom(cuda_column_data, sparse_bytes);
    if constexpr (sizeof(BIN_TYPE) == 1) {
      *out_bit_type = kSparse8ColumnBitType;
    } else if constexpr (sizeof(BIN_TYPE) == 2) {
      *out_bit_type = kSparse16ColumnBitType;
    } else {
      *out_bit_type = kSparse32ColumnBitType;
    }
    *out_device_bytes = sparse_bytes;
    *out_compressed = true;
  } else {
    // Column is too dense for compressed (row, val) to beat dense bytes: scatter O(nnz).
    std::vector<BIN_TYPE> expanded(static_cast<size_t>(num_data_), 0);
    for (size_t k = 0; k < nnz; ++k) {
      expanded[static_cast<size_t>(rows[k])] = static_cast<BIN_TYPE>(vals[k]);
    }
    CUDAVector<BIN_TYPE> cuda_column_data;
    cuda_column_data.InitFromHostVector(expanded);
    out_column_data_pointer->MoveFrom(cuda_column_data, dense_bytes);
    *out_bit_type = static_cast<uint8_t>(sizeof(BIN_TYPE) * 8);
    *out_device_bytes = dense_bytes;
    *out_compressed = false;
  }
}

void CUDAColumnData::InitOneSubByteColumnData(const void* in_column_data,
                                              uint8_t bits_per_val,
                                              CUDAVector<uint8_t>* out_column_data_pointer) {
  const size_t packed_bytes = (static_cast<size_t>(num_data_) * static_cast<size_t>(bits_per_val) + 7) / 8;
  CUDAVector<uint8_t> cuda_column_data;
  cuda_column_data.InitFromHostMemory(reinterpret_cast<const uint8_t*>(in_column_data), packed_bytes);
  out_column_data_pointer->MoveFrom(cuda_column_data, packed_bytes);
}

void CUDAColumnData::InitOneNibbleColumnData(const void* in_column_data,
                                             CUDAVector<uint8_t>* out_column_data_pointer) {
  InitOneSubByteColumnData(in_column_data, 4, out_column_data_pointer);
}

bool CUDAColumnData::TryInitDenseColumnBatches(const std::vector<const void*>& column_data,
                                               const std::vector<uint8_t>& alias_host) {
  SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
  // Coalesce non-aliased dense columns into <=64 MiB device slabs uploaded asynchronously on
  // a non-blocking stream. Already-pinned host columns (e.g. from CHAllocator)
  // issue direct cudaMemcpyAsync with zero host staging memcpy or cudaHostAlloc;
  // pageable or tiny (<64 KiB) columns pack into a double-buffered staging ring.
  // Where the device shares the host's memory, pageable columns copy directly too:
  // packing them first would move the same bytes through the same DRAM twice.
  constexpr size_t kBatchBytes = size_t{64} << 20;
  constexpr size_t kColumnAlignment = 256;  // preserve cudaMalloc alignment for each column
  constexpr size_t kMaxColumnBytes = kBatchBytes;
  constexpr size_t kDirectPinMinBytes = size_t{64} << 10;
  if (init_skipped_per_column_alloc_ || num_data_ <= 0) {
    return false;
  }

  // Collect non-aliased dense columns to batch; bail out if any non-aliased column is sparse or > 64 MiB.
  std::vector<int> dense_cols;
  dense_cols.reserve(num_columns_);
  int aliased_count = 0;
  for (int c = 0; c < num_columns_; ++c) {
    if (alias_host[c] != 0) {
      ++aliased_count;
      continue;
    }
    const uint8_t bit_type = column_bit_type_[c];
    if (column_data[c] == nullptr ||
        (bit_type != 1 && bit_type != 2 && bit_type != 4 && bit_type != 8 && bit_type != 16 && bit_type != 32)) {
      return false;
    }
    const size_t bytes = (static_cast<size_t>(num_data_) * bit_type + 7) / 8;
    if (bytes > kMaxColumnBytes) {
      return false;
    }
    dense_cols.push_back(c);
  }
  if (dense_cols.empty()) {
    // Every column is THP-backed host memory on a coherent UMA GPU: alias all zero-copy!
    for (int c = 0; c < num_columns_; ++c) {
      const uint8_t bit_type = column_bit_type_[c];
      const size_t bytes = (static_cast<size_t>(num_data_) * bit_type + 7) / 8;
      data_by_column_[c]->SetView(const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(column_data[c])), bytes);
    }
    num_aliased_host_columns_ = aliased_count;
    return true;
  }
  if (dense_cols.size() < 4) {
    return false;
  }

  const bool shares_host_memory = CUDADeviceSharesHostMemory(gpu_device_id_);
  const int num_dense = static_cast<int>(dense_cols.size());
  std::vector<size_t> column_bytes;
  std::vector<size_t> offsets(1, 0);
  std::vector<uint8_t> col_is_pinned(num_dense, 0);
  column_bytes.reserve(num_dense);
  offsets.reserve(static_cast<size_t>(num_dense) + 1);
  for (int i = 0; i < num_dense; ++i) {
    const int c = dense_cols[i];
    const uint8_t bit_type = column_bit_type_[c];
    const size_t bytes = (static_cast<size_t>(num_data_) * bit_type + 7) / 8;
    column_bytes.push_back(bytes);
    const size_t aligned_bytes = (bytes + kColumnAlignment - 1) / kColumnAlignment * kColumnAlignment;
    offsets.push_back(offsets.back() + aligned_bytes);
    cudaPointerAttributes attr;
    if (shares_host_memory) {
      col_is_pinned[i] = 1;
    } else if (cudaPointerGetAttributes(&attr, column_data[c]) == cudaSuccess) {
      if (attr.type == cudaMemoryTypeHost) {
        col_is_pinned[i] = 1;
      }
    } else {
      (void)cudaGetLastError();
    }
  }

  // On Jetson AGX Thor (ats_bandwidth_cliff), datasets with >= 4M rows and >= 24 MiB dense columns
  // arrive here after GPU construction and >= 16 MiB unpinned label H2D copies, which trigger Thor's
  // persistent ATS memory-bandwidth degradation (~1.1-1.6x slower random-access cudaMalloc kernels).
  // 4M rows is a conservative cutoff: unified_memory:on already beats unified_memory:off by 11-17%
  // at 1M x 200, 2M x 100 and 3M x 28, while >= 4M rows stage through a single >= 48 MiB
  // cudaHostAllocDefault buffer to avoid further unpinned H2D traffic and clear the ATS state.
  const bool force_hostalloc_stage = ShouldForceThorAtsStage(
      GetCUDAHardware(gpu_device_id_).ats_bandwidth_cliff,
      shares_host_memory,
      num_data_,
      offsets.back());

  std::vector<int> batch_ends;
  std::vector<uint8_t> batch_direct;
  std::vector<std::unique_ptr<CUDAVector<uint8_t>>> batches;
  size_t max_packed_batch_bytes = 0;
  size_t total_packed_bytes = 0;
  int num_packed_batches = 0;
  // If a larger allocation fails, discard the batches before trying the
  // original individual allocations. Publish the views only after all allocations succeed.
  int first = 0;
  while (first < num_dense) {
    int end = first + 1;
    while (end < num_dense && offsets[end + 1] - offsets[first] <= kBatchBytes) {
      ++end;
    }
    const size_t batch_bytes = offsets[end] - offsets[first];
    auto batch = std::make_unique<CUDAVector<uint8_t>>();
    if (!batch->TryResizeDiscard(batch_bytes)) {
      return false;
    }
    bool use_direct = !force_hostalloc_stage && (end - first == 1);
    if (!force_hostalloc_stage && !use_direct) {
      use_direct = true;
      for (int i = first; i < end; ++i) {
        if (!col_is_pinned[i] || column_bytes[i] < kDirectPinMinBytes) {
          use_direct = false;
          break;
        }
      }
    }
    if (!use_direct) {
      max_packed_batch_bytes = std::max(max_packed_batch_bytes, batch_bytes);
      total_packed_bytes += batch_bytes;
      ++num_packed_batches;
    }
    batches.push_back(std::move(batch));
    batch_ends.push_back(end);
    batch_direct.push_back(use_direct ? 1 : 0);
    first = end;
  }

  // RAII holder for async upload stream, events, and optional staging ring.
  struct AsyncUploadResources {
    cudaStream_t stream = nullptr;
    cudaEvent_t events[2] = {nullptr, nullptr};
    uint8_t* stage[2] = {nullptr, nullptr};
    bool pinned[2] = {false, false};
    int num_bufs = 0;
    ~AsyncUploadResources() {
      if (stream != nullptr) {
        (void)cudaStreamSynchronize(stream);
      }
      for (int b = 0; b < 2; ++b) {
        if (events[b] != nullptr) {
          (void)cudaEventDestroy(events[b]);
        }
        if (stage[b] != nullptr) {
          if (pinned[b]) {
            (void)FreePinnedHost(stage[b]);
          } else {
            delete[] stage[b];
          }
        }
      }
      if (stream != nullptr) {
        (void)cudaStreamDestroy(stream);
      }
    }
  } res;

  if (cudaStreamCreateWithFlags(&res.stream, cudaStreamNonBlocking) != cudaSuccess) {
    (void)cudaGetLastError();
    res.stream = nullptr;
    return false;
  }
  res.num_bufs = std::min(num_packed_batches, force_hostalloc_stage ? 1 : 2);
  if (res.num_bufs > 0) {
    for (int b = 0; b < res.num_bufs; ++b) {
      if (cudaEventCreateWithFlags(&res.events[b], cudaEventDisableTiming) != cudaSuccess) {
        (void)cudaGetLastError();
        res.events[b] = nullptr;
        return false;
      }
    }
    // Only pay cudaHostAlloc pinning overhead when staging >= 32 MiB total (or when clearing Thor's ATS cliff).
    const bool try_pin_stage = force_hostalloc_stage || (total_packed_bytes >= (size_t{32} << 20));
    const size_t stage_bytes = force_hostalloc_stage
        ? std::max(max_packed_batch_bytes, kThorAtsStageMinBufBytes)
        : max_packed_batch_bytes;
    const bool stage_unified_memory = !force_hostalloc_stage && shares_host_memory;
    for (int b = 0; b < res.num_bufs; ++b) {
      void* ptr = nullptr;
      if (try_pin_stage &&
          AllocatePinnedHost(&ptr, stage_bytes, cudaHostAllocDefault, stage_unified_memory) == cudaSuccess) {
        res.stage[b] = static_cast<uint8_t*>(ptr);
        res.pinned[b] = true;
      } else if (force_hostalloc_stage) {
        const cudaError_t err = cudaGetLastError();
        Log::Debug("CUDAColumnData: Thor ATS staging cudaHostAlloc(%zu MiB) failed (%s); falling back to direct H2D",
                   stage_bytes >> 20, cudaGetErrorString(err));
        std::fill(batch_direct.begin(), batch_direct.end(), static_cast<uint8_t>(1));
        break;
      } else {
        if (try_pin_stage) {
          (void)cudaGetLastError();  // clear sticky OOM from cudaHostAlloc
        }
        res.stage[b] = new (std::nothrow) uint8_t[max_packed_batch_bytes];
        if (res.stage[b] == nullptr) {
          return false;
        }
        res.pinned[b] = false;
      }
    }
  }

  first = 0;
  int packed_idx = 0;
  bool event_pending[2] = {false, false};
  for (size_t i = 0; i < batches.size(); ++i) {
    const int end = batch_ends[i];
    const size_t base = offsets[first];
    uint8_t* device = batches[i]->RawData();
    if (batch_direct[i]) {
      // Already-pinned (or single-column) batch: issue direct async DMA with zero host memcpy.
      for (int j = first; j < end; ++j) {
        const int c = dense_cols[j];
        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
            device + (offsets[j] - base), column_data[c], column_bytes[j],
            cudaMemcpyHostToDevice, res.stream));
      }
    } else {
      const int b = (res.num_bufs == 2) ? (packed_idx & 1) : 0;
      if (event_pending[b]) {
        CUDASUCCESS_OR_FATAL(cudaEventSynchronize(res.events[b]));
        event_pending[b] = false;
      }
      uint8_t* stage_buf = res.stage[b];
      Threading::For<int>(first, end, 8, [&](int, int start, int finish) {
        for (int j = start; j < finish; ++j) {
          const int c = dense_cols[j];
          uint8_t* dst = stage_buf + (offsets[j] - base);
          std::memcpy(dst, column_data[c], column_bytes[j]);
        }
      });
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
          device, stage_buf, offsets[end] - base, cudaMemcpyHostToDevice, res.stream));
      CUDASUCCESS_OR_FATAL(cudaEventRecord(res.events[b], res.stream));
      event_pending[b] = true;
      ++packed_idx;
    }
    for (int j = first; j < end; ++j) {
      const int c = dense_cols[j];
      data_by_column_[c]->SetView(device + (offsets[j] - base), column_bytes[j]);
      if (column_bit_type_[c] == 1) {
        column_bit_type_[c] = kBit1ColumnBitType;
      } else if (column_bit_type_[c] == 2) {
        column_bit_type_[c] = kBit2ColumnBitType;
      } else if (column_bit_type_[c] == 4) {
        column_bit_type_[c] = kNibbleColumnBitType;
      }
    }
    first = end;
  }
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(res.stream));
  for (int c = 0; c < num_columns_; ++c) {
    if (alias_host[c] != 0) {
      const uint8_t bit_type = column_bit_type_[c];
      const size_t bytes = (static_cast<size_t>(num_data_) * bit_type + 7) / 8;
      data_by_column_[c]->SetView(const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(column_data[c])), bytes);
    }
  }
  num_aliased_host_columns_ = aliased_count;
  dense_column_batches_ = std::move(batches);
  return true;
}

void CUDAColumnData::Init(const int num_columns,
                          const std::vector<const void*>& column_data,
                          const std::vector<BinIterator*>& column_bin_iterator,
                          const std::vector<uint8_t>& column_bit_type,
                          const std::vector<uint32_t>& feature_max_bin,
                          const std::vector<uint32_t>& feature_min_bin,
                          const std::vector<uint32_t>& feature_offset,
                          const std::vector<uint32_t>& feature_most_freq_bin,
                          const std::vector<uint32_t>& feature_default_bin,
                          const std::vector<uint8_t>& feature_missing_is_zero,
                          const std::vector<uint8_t>& feature_missing_is_na,
                          const std::vector<uint8_t>& feature_mfb_is_zero,
                          const std::vector<uint8_t>& feature_mfb_is_na,
                          const std::vector<int>& feature_to_column,
                          const bool allow_zero_copy_host_alias) {
  WarmupCUDAKernelModule();
  num_columns_ = num_columns;
  column_bit_type_ = column_bit_type;
  feature_max_bin_ = feature_max_bin;
  feature_min_bin_ = feature_min_bin;
  feature_offset_ = feature_offset;
  feature_most_freq_bin_ = feature_most_freq_bin;
  feature_default_bin_ = feature_default_bin;
  feature_missing_is_zero_ = feature_missing_is_zero;
  feature_missing_is_na_ = feature_missing_is_na;
  feature_mfb_is_zero_ = feature_mfb_is_zero;
  feature_mfb_is_na_ = feature_mfb_is_na;
  InitMissingFlagSnapshots();
  // On coherent UMA GPUs (CUDADeviceSharesHostMemory), dense 8/16/32-bit host columns backed by
  // transparent huge pages (CHAllocator / AllocatePinnedHost >= HostHugePageBytes) can be aliased
  // zero-copy directly without cudaMalloc or H2D copies when the caller enables allow_zero_copy_host_alias
  // and guarantees host buffer lifetime & immutability.
  const bool shares_host_memory = allow_zero_copy_host_alias && CUDADeviceSharesHostMemory(gpu_device_id_);
  const size_t huge_page_bytes = shares_host_memory ? HostHugePageBytes() : size_t{0};
  std::vector<uint8_t> alias_host(num_columns_, 0);
  if (shares_host_memory && huge_page_bytes > 0) {
    for (int c = 0; c < num_columns_; ++c) {
      if (CanAliasHostColumn(column_data[c], column_bit_type[c], num_data_, huge_page_bytes)) {
        alias_host[c] = 1;
      }
    }
  }
  // Decide whether to skip the per-column GPU allocation. With a 32 GB GPU and
  // a 17 GB row matrix on top, we can't afford another 17 GB of per-column data.
  // Skip when total size would exceed 8 GB; the caller (tree learner) will provide
  // a compact column view per tree via SetCompactColumnView.
  size_t expected_total_bytes = 0;
  bool has_subbyte_1_or_2 = false;
  for (int c = 0; c < num_columns_; ++c) {
    if (compress_sparse_columns_ && column_data[c] == nullptr) {
      continue;  // sparse columns are stored compressed on GPU without densifying
    }
    const int8_t bt = column_bit_type[c];
    if (bt == 1 || bt == 2) {
      has_subbyte_1_or_2 = true;
      expected_total_bytes += (static_cast<size_t>(num_data_) * static_cast<size_t>(bt) + 7) / 8;
      continue;
    }
    int bytes_per = (bt == 4 || bt == 8) ? 1 : (bt == 16 ? 2 : 4);
    expected_total_bytes += static_cast<size_t>(num_data_) * bytes_per;
  }
  size_t per_column_max_bytes = kCUDAPerColumnMaxBytes;
  if (has_subbyte_1_or_2) {
    // Sub-byte datasets skip allocating a duplicate row-major matrix in CUDARowData, so CUDAColumnData
    // is the sole device copy and can safely utilize up to 80% of free VRAM (e.g. ~12.8 GiB on a 16 GiB GPU).
    size_t free_vram = 0, total_vram = 0;
    if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
      per_column_max_bytes = std::max<size_t>(per_column_max_bytes, (free_vram * 4) / 5);
    } else {
      (void)cudaGetLastError();
    }
  }
  if (const char* env = std::getenv("FALCATA_TEST_PER_COLUMN_MAX_BYTES");
      env != nullptr && std::isdigit(static_cast<unsigned char>(env[0]))) {
    char* endptr = nullptr;
    const uint64_t parsed = static_cast<uint64_t>(std::strtoull(env, &endptr, 10));
    if (endptr != env && *endptr == '\0') {
      per_column_max_bytes = static_cast<size_t>(parsed);
    }
  }
  init_skipped_per_column_alloc_ = (expected_total_bytes > per_column_max_bytes);
  if (init_skipped_per_column_alloc_) {
    std::fill(alias_host.begin(), alias_host.end(), 0);
    Log::Warning("CUDAColumnData: skipping per-column allocation (would be %.2f GB). "
                 "Caller must invoke SetCompactColumnView per tree.", expected_total_bytes / 1e9);
    // Safety: ensure GetColumnData() has a valid (null-filled) host view until
    // SetCompactColumnView populates it for the first tree.
    compact_column_host_view_.assign(num_columns_, nullptr);
  }
  num_aliased_host_columns_ = 0;
  column_is_sparse_.assign(num_columns_, 0);
  has_compressed_sparse_columns_ = false;
  sparse_device_bytes_ = 0;
  std::vector<size_t> sparse_col_bytes(num_columns_, 0);
  std::vector<uint8_t> sparse_col_compressed(num_columns_, 0);
  for (int column_index = 0; column_index < num_columns_; ++column_index) {
    data_by_column_.emplace_back(new CUDAVector<uint8_t>());
  }
  if (!TryInitDenseColumnBatches(column_data, alias_host)) {
    std::atomic<int> aliased_atomic{0};
    OMP_INIT_EX();
    #pragma omp parallel num_threads(num_threads_)
    {
      SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
      #pragma omp for schedule(static)
      for (int column_index = 0; column_index < num_columns_; ++column_index) {
        OMP_LOOP_EX_BEGIN();
        const int8_t bit_type = column_bit_type[column_index];
        if (column_data[column_index] != nullptr) {
          // is dense column
          if (init_skipped_per_column_alloc_) {
            // (sparse columns take the other branch and are always materialized)
            if (bit_type == 1 || bit_type == 2 || bit_type == 4) {
              column_bit_type_[column_index] = 8;
            }
            data_by_column_[column_index] = nullptr;
          } else if (alias_host[column_index] != 0) {
            const size_t bytes = (static_cast<size_t>(num_data_) * static_cast<size_t>(bit_type) + 7) / 8;
            data_by_column_[column_index]->SetView(
                const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(column_data[column_index])), bytes);
            aliased_atomic.fetch_add(1, std::memory_order_relaxed);
          } else if (bit_type == 1) {
            column_bit_type_[column_index] = kBit1ColumnBitType;
            InitOneSubByteColumnData(column_data[column_index], 1, data_by_column_[column_index].get());
          } else if (bit_type == 2) {
            column_bit_type_[column_index] = kBit2ColumnBitType;
            InitOneSubByteColumnData(column_data[column_index], 2, data_by_column_[column_index].get());
          } else if (bit_type == 4) {
            column_bit_type_[column_index] = kNibbleColumnBitType;
            InitOneNibbleColumnData(column_data[column_index], data_by_column_[column_index].get());
          } else if (bit_type == 8) {
            InitOneColumnData<false, false, uint8_t>(column_data[column_index], nullptr, data_by_column_[column_index].get());
          } else if (bit_type == 16) {
            InitOneColumnData<false, false, uint16_t>(column_data[column_index], nullptr, data_by_column_[column_index].get());
          } else if (bit_type == 32) {
            InitOneColumnData<false, false, uint32_t>(column_data[column_index], nullptr, data_by_column_[column_index].get());
          } else {
            Log::Fatal("Unknown column bit type %d", bit_type);
          }
        } else {
          // Sparse column: the bin iterator yields 0 for every row sitting at the
          // feature's most-frequent bin, where the row-wise matrix carries that
          // bin's real index. The two encodings are not interchangeable, so this
          // buffer is built even in the skip-allocation path -- it is the only
          // correct source for the split-apply kernels, and there are few enough
          // sparse columns for the cost to be noise.
          column_is_sparse_[column_index] = 1;
          if (!compress_sparse_columns_) {
            if (bit_type == 8) {
              InitOneColumnData<true, false, uint8_t>(nullptr, column_bin_iterator[column_index], data_by_column_[column_index].get());
            } else if (bit_type == 16) {
              InitOneColumnData<true, false, uint16_t>(nullptr, column_bin_iterator[column_index], data_by_column_[column_index].get());
            } else if (bit_type == 32) {
              InitOneColumnData<true, false, uint32_t>(nullptr, column_bin_iterator[column_index], data_by_column_[column_index].get());
            } else {
              Log::Fatal("Unknown column bit type %d", bit_type);
            }
            continue;
          }
          // cuda_compressed_sparse_columns: sorted (row, value) entries, without
          // a num_data-length buffer on the host or the device.
          uint8_t out_bt = static_cast<uint8_t>(bit_type);
          size_t dev_bytes = 0;
          bool compressed = false;
          if (bit_type == 8) {
            InitOneSparseColumnData<uint8_t>(column_bin_iterator[column_index],
                                             data_by_column_[column_index].get(),
                                             &out_bt, &dev_bytes, &compressed);
          } else if (bit_type == 16) {
            InitOneSparseColumnData<uint16_t>(column_bin_iterator[column_index],
                                              data_by_column_[column_index].get(),
                                              &out_bt, &dev_bytes, &compressed);
          } else if (bit_type == 32) {
            InitOneSparseColumnData<uint32_t>(column_bin_iterator[column_index],
                                              data_by_column_[column_index].get(),
                                              &out_bt, &dev_bytes, &compressed);
          } else {
            Log::Fatal("Unknown column bit type %d", bit_type);
          }
          column_bit_type_[column_index] = out_bt;
          sparse_col_bytes[column_index] = dev_bytes;
          sparse_col_compressed[column_index] = compressed ? 1 : 0;
        }
        OMP_LOOP_EX_END();
      }
    }
    OMP_THROW_EX();
    num_aliased_host_columns_ = aliased_atomic.load(std::memory_order_relaxed);
    // Fallback upload path (sparse columns, >64 MiB single columns, or <4 dense columns):
    // individual InitFromHostMemory calls used unpinned H2D copies, so clear Thor's ATS cliff once
    // based on actual uploaded bytes (excluding aliased and skipped/null columns, while still
    // accounting for materialized sparse columns when dense per-column allocation was skipped).
    size_t uploaded_bytes = 0;
    for (int c = 0; c < num_columns_; ++c) {
      if (alias_host[c] == 0 && data_by_column_[c] != nullptr) {
        uploaded_bytes += data_by_column_[c]->Size();
      }
    }
    if (ShouldForceThorAtsStage(GetCUDAHardware(gpu_device_id_).ats_bandwidth_cliff,
                                CUDADeviceSharesHostMemory(gpu_device_id_),
                                num_data_,
                                uploaded_bytes)) {
      ClearThorAtsBandwidthCliff(gpu_device_id_);
    }
  }
  {
    // Sparse columns are the ones a per-tree compact view may not serve (their
    // encoding differs from the row matrix's), so how many there are decides
    // how much of the view's win is available on this dataset.
    int num_sparse = 0;
    int num_compressed = 0;
    size_t total_sparse_bytes = 0;
    size_t dense_equiv_bytes = 0;
    for (int c = 0; c < num_columns_; ++c) {
      if (column_is_sparse_[c] != 0) {
        ++num_sparse;
        total_sparse_bytes += sparse_col_bytes[c];
        const int8_t raw_bt = column_bit_type[c];
        dense_equiv_bytes += static_cast<size_t>(num_data_) * (raw_bt / 8);
        if (sparse_col_compressed[c] != 0) {
          ++num_compressed;
        }
      }
    }
    has_compressed_sparse_columns_ = (num_compressed > 0);
    sparse_device_bytes_ = total_sparse_bytes;
    if (num_compressed > 0) {
      Log::Info("CUDAColumnData: %d of %d sparse columns stored compressed on GPU "
                "(%.2f MiB vs %.2f MiB dense)",
                num_compressed, num_sparse,
                static_cast<double>(total_sparse_bytes) / static_cast<double>(1ULL << 20),
                static_cast<double>(dense_equiv_bytes) / static_cast<double>(1ULL << 20));
    } else {
      Log::Debug("CUDAColumnData: %d of %d columns are sparse-encoded, %d aliased zero-copy from host THP bins",
                 num_sparse, num_columns_, num_aliased_host_columns_);
    }
  }
  feature_to_column_ = feature_to_column;
  // What the ORIGINAL per-column buffers are. column_bit_type_ tracks whatever
  // is published right now, which a compact view changes.
  original_column_bit_type_ = column_bit_type_;
  cuda_data_by_column_.InitFromHostVector(GetDataByColumnPointers(data_by_column_));
  original_column_view_active_ = !init_skipped_per_column_alloc_;
  column_view_generation_ = NextColumnViewGeneration();
  InitColumnMetaInfo();
}

void CUDAColumnData::InitViewOf(const CUDAColumnData* source) {
  CHECK(source != nullptr);
  CHECK(source->view_source_ == nullptr);
  CHECK(data_by_column_.empty());
  view_source_ = source;
  source_view_count_ = source->active_view_count_;
  source_view_count_->fetch_add(1, std::memory_order_acq_rel);
  gpu_device_id_ = source->gpu_device_id_;
  num_threads_ = source->num_threads_;
  num_data_ = source->num_data_;
  num_columns_ = source->num_columns_;
  num_aliased_host_columns_ = source->num_aliased_host_columns_;
  // the original encodings: this view starts out publishing the original buffers, whatever source publishes now
  column_bit_type_ = source->original_column_bit_type_;
  original_column_bit_type_ = source->original_column_bit_type_;
  column_is_sparse_ = source->column_is_sparse_;
  has_compressed_sparse_columns_ = source->has_compressed_sparse_columns_;
  sparse_device_bytes_ = source->sparse_device_bytes_;
  feature_min_bin_ = source->feature_min_bin_;
  feature_max_bin_ = source->feature_max_bin_;
  feature_offset_ = source->feature_offset_;
  feature_most_freq_bin_ = source->feature_most_freq_bin_;
  feature_default_bin_ = source->feature_default_bin_;
  feature_missing_is_zero_ = source->feature_missing_is_zero_;
  feature_missing_is_na_ = source->feature_missing_is_na_;
  feature_mfb_is_zero_ = source->feature_mfb_is_zero_;
  feature_mfb_is_na_ = source->feature_mfb_is_na_;
  InitMissingFlagSnapshots();
  feature_to_column_ = source->feature_to_column_;
  init_skipped_per_column_alloc_ = source->init_skipped_per_column_alloc_;
  if (init_skipped_per_column_alloc_) {
    compact_column_host_view_.assign(num_columns_, nullptr);
  }
  SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
  cuda_data_by_column_.InitFromHostVector(OriginalColumnPointers());
  original_column_view_active_ = !init_skipped_per_column_alloc_;
  column_view_generation_ = NextColumnViewGeneration();
  InitColumnMetaInfo();
}

void CUDAColumnData::CopySubrow(
  const CUDAColumnData* full_set,
  const data_size_t* used_indices,
  const data_size_t num_used_indices) {
  num_threads_ = full_set->num_threads_;
  num_columns_ = full_set->num_columns_;
  // The subrow copy reads the full set's ORIGINAL per-column buffers (a compact
  // view is restored below before the kernel launches) and writes the subset's
  // own originals, so both encodings here are the original ones. Taking the
  // published column_bit_type_ instead would inherit a live compact view's
  // flipped-to-8 entries and make the kernel read nibble-packed source bytes
  // one row per byte.
  column_bit_type_ = full_set->original_column_bit_type_;
  original_column_bit_type_ = full_set->original_column_bit_type_;
  // as InitViewOf: SetCompactPackedColumnView reads one flag per column; a subset without them (cv folds, any
  // Dataset.subset trained on CUDA) read past an empty vector there (segfault in test_cv_works_with_init_model once
  // #613's 8-bit packed read sent every 8-bit dataset through it)
  column_is_sparse_ = full_set->column_is_sparse_;
  feature_min_bin_ = full_set->feature_min_bin_;
  feature_max_bin_ = full_set->feature_max_bin_;
  feature_offset_ = full_set->feature_offset_;
  feature_most_freq_bin_ = full_set->feature_most_freq_bin_;
  feature_default_bin_ = full_set->feature_default_bin_;
  feature_missing_is_zero_ = full_set->feature_missing_is_zero_;
  feature_missing_is_na_ = full_set->feature_missing_is_na_;
  feature_mfb_is_zero_ = full_set->feature_mfb_is_zero_;
  feature_mfb_is_na_ = full_set->feature_mfb_is_na_;
  InitMissingFlagSnapshots();
  feature_to_column_ = full_set->feature_to_column_;
  // Propagate the Tier-2 skip flag from the full set. Even when dense per-column
  // allocation is skipped (>8 GiB), sparse columns are still materialized (#630)
  // because compact per-tree views cannot reconstruct sparse column encodings.
  init_skipped_per_column_alloc_ = full_set->init_skipped_per_column_alloc_;
  bool has_sparse_columns = false;
  for (const uint8_t is_sparse : column_is_sparse_) {
    if (is_sparse != 0) {
      has_sparse_columns = true;
      break;
    }
  }
  if (!copy_subrow_initialized_) {
    // CopySubrow targets must be fresh (never overwrite an Init()-populated or aliased CUDAColumnData).
    CHECK(data_by_column_.empty());
    CHECK_EQ(num_aliased_host_columns_, 0);
    // initialize the subset cuda column data
    const size_t num_used_indices_size = static_cast<size_t>(num_used_indices);
    cuda_used_indices_.Resize(num_used_indices_size);
    for (int column_index = 0; column_index < num_columns_; ++column_index) {
      if (init_skipped_per_column_alloc_ && !column_is_sparse(column_index)) {
        data_by_column_.emplace_back(nullptr);
      } else {
        data_by_column_.emplace_back(new CUDAVector<uint8_t>());
      }
    }
    if (!init_skipped_per_column_alloc_ || has_sparse_columns) {
      OMP_INIT_EX();
      #pragma omp parallel num_threads(num_threads_)
      {
        SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
        #pragma omp for schedule(static)
        for (int column_index = 0; column_index < num_columns_; ++column_index) {
          OMP_LOOP_EX_BEGIN();
          if (init_skipped_per_column_alloc_ && !column_is_sparse(column_index)) {
            continue;
          }
          const uint8_t bit_type = column_bit_type_[column_index];
          if (bit_type == kBit1ColumnBitType) {
            CUDAVector<uint8_t> column_data;
            column_data.Resize((num_used_indices_size + 7) / 8);
            data_by_column_[column_index]->MoveFrom(column_data, column_data.Size());
          } else if (bit_type == kBit2ColumnBitType) {
            CUDAVector<uint8_t> column_data;
            column_data.Resize((num_used_indices_size + 3) / 4);
            data_by_column_[column_index]->MoveFrom(column_data, column_data.Size());
          } else if (bit_type == kNibbleColumnBitType) {
            CUDAVector<uint8_t> column_data;
            column_data.Resize((num_used_indices_size + 1) / 2);
            data_by_column_[column_index]->MoveFrom(column_data, column_data.Size());
          } else if (bit_type == 8) {
            CUDAVector<uint8_t> column_data;
            column_data.Resize(num_used_indices_size);
            data_by_column_[column_index]->MoveFrom(column_data, sizeof(uint8_t) * column_data.Size());
          } else if (bit_type == 16) {
            CUDAVector<uint16_t> column_data;
            column_data.Resize(num_used_indices_size);
            data_by_column_[column_index]->MoveFrom(column_data, sizeof(uint16_t) * column_data.Size());
          } else if (bit_type == 32) {
            CUDAVector<uint32_t> column_data;
            column_data.Resize(num_used_indices_size);
            data_by_column_[column_index]->MoveFrom(column_data, sizeof(uint32_t) * column_data.Size());
          }
          OMP_LOOP_EX_END();
        }
      }
      OMP_THROW_EX();
    }
    if (init_skipped_per_column_alloc_) {
      compact_column_host_view_.assign(num_columns_, nullptr);
    }
    cuda_data_by_column_.InitFromHostVector(GetDataByColumnPointers(data_by_column_));
    original_column_view_active_ = !init_skipped_per_column_alloc_;
    column_view_generation_ = NextColumnViewGeneration();
    InitColumnMetaInfo();
    cur_subset_buffer_size_ = num_used_indices;
    copy_subrow_initialized_ = true;
  } else {
    if (num_used_indices > cur_subset_buffer_size_) {
      ResizeWhenCopySubrow(num_used_indices);
      cur_subset_buffer_size_ = num_used_indices;
    } else if (!original_column_view_active_) {
      // Ensure cuda_data_by_column_ points at this subset's own buffers (not a
      // previous tree's compact view) before LaunchCopySubrowKernel writes to it.
      cuda_data_by_column_.InitFromHostVector(GetDataByColumnPointers(data_by_column_));
      if (init_skipped_per_column_alloc_) {
        compact_column_host_view_.assign(num_columns_, nullptr);
      } else {
        compact_column_host_view_.clear();
      }
      cuda_column_bit_type_.InitFromHostVector(column_bit_type_);
      packed_column_view_active_ = false;
      original_column_view_active_ = !init_skipped_per_column_alloc_;
      column_view_generation_ = NextColumnViewGeneration();
    }
  }
  cuda_used_indices_.InitFromHostMemory(used_indices, static_cast<size_t>(num_used_indices));
  num_used_indices_ = num_used_indices;
  num_data_ = num_used_indices;
  if (!init_skipped_per_column_alloc_) {
    // The kernel reads the full set's published pointer table, so it must be
    // the original one: a per-tree compact view left behind by the last tree
    // holds nulls for every column that tree did not sample.
    if (!full_set->original_column_view_active()) {
      const_cast<CUDAColumnData*>(full_set)->RestoreOriginalColumnView();
    }
    LaunchCopySubrowKernel(full_set->cuda_data_by_column());
  } else if (has_sparse_columns && num_used_indices > 0) {
    // In the skipped path, dense entries are null and only sparse columns are
    // materialized. Read the parent's original pointer table directly so any
    // compact view left active on full_set is bypassed; CopySubrowKernel skips
    // null dense entries. When num_used_indices == 0, sparse subset buffers are
    // legitimately empty (null) and there is nothing to copy.
    const std::vector<uint8_t*> full_orig_ptrs = full_set->OriginalColumnPointers();
    for (int c = 0; c < num_columns_; ++c) {
      if (column_is_sparse(c)) {
        CHECK_NOTNULL(full_orig_ptrs[c]);
        CHECK_NOTNULL(OriginalColumnPointer(c));
      }
    }
    CUDAVector<uint8_t*> cuda_full_orig_ptrs;
    cuda_full_orig_ptrs.InitFromHostVector(full_orig_ptrs);
    LaunchCopySubrowKernel(cuda_full_orig_ptrs.RawDataReadOnly());
  }
  SynchronizeCUDADevice(__FILE__, __LINE__);
}

void CUDAColumnData::SetCompactColumnView(const std::vector<int>& column_to_compact_slot,
                                          void* compact_buf,
                                          size_t bytes_per_col,
                                          cudaStream_t stream) {
  // Repoint cuda_data_by_column_ at the per-tree compact buffer. data_by_column_
  // (the owning unique_ptr<CUDAVector<uint8_t>>s) is left untouched; we only
  // override the GPU-side pointer table that kernels read.
  compact_column_host_view_.assign(num_columns_, nullptr);
  uint8_t* base = reinterpret_cast<uint8_t*>(compact_buf);
  for (int c = 0; c < num_columns_; ++c) {
    if (column_is_sparse(c)) {
      uint8_t* sparse_ptr = OriginalColumnPointer(c);
      CHECK_NOTNULL(sparse_ptr);
      compact_column_host_view_[c] = sparse_ptr;
      continue;
    }
    if (c < static_cast<int>(column_to_compact_slot.size()) && column_to_compact_slot[c] >= 0) {
      const size_t off = static_cast<size_t>(column_to_compact_slot[c]) * bytes_per_col;
      compact_column_host_view_[c] = base + off;
    }
  }
  for (int c = 0; c < num_columns_; ++c) {
    if (compact_column_host_view_[c] != nullptr && !column_is_sparse(c)) {
      column_bit_type_[c] = 8;
    }
  }
  if (stream != nullptr) {
    if (cuda_data_by_column_.Size() != compact_column_host_view_.size()) {
      cuda_data_by_column_.Resize(compact_column_host_view_.size());
    }
    CopyFromHostToCUDADeviceAsync<uint8_t*>(cuda_data_by_column_.RawData(), compact_column_host_view_.data(),
                                            compact_column_host_view_.size(), stream, __FILE__, __LINE__);
    if (cuda_column_bit_type_.Size() != column_bit_type_.size()) {
      cuda_column_bit_type_.Resize(column_bit_type_.size());
    }
    CopyFromHostToCUDADeviceAsync<uint8_t>(cuda_column_bit_type_.RawData(), column_bit_type_.data(),
                                           column_bit_type_.size(), stream, __FILE__, __LINE__);
  } else {
    cuda_data_by_column_.InitFromHostVector(compact_column_host_view_);
    cuda_column_bit_type_.InitFromHostVector(column_bit_type_);
  }
  packed_column_view_active_ = false;
  original_column_view_active_ = false;
  column_view_generation_ = NextColumnViewGeneration();
}

void CUDAColumnData::RestoreOriginalColumnView() {
  if (original_column_view_active_) {
    return;
  }
  CHECK(has_original_column_view());
  cuda_data_by_column_.InitFromHostVector(OriginalColumnPointers());
  // The host mirror only ever describes a compact view; with the originals back
  // in place GetColumnData reads data_by_column_ directly.
  compact_column_host_view_.clear();
  column_bit_type_ = original_column_bit_type_;
  cuda_column_bit_type_.InitFromHostVector(column_bit_type_);
  packed_column_view_active_ = false;
  original_column_view_active_ = true;
  column_view_generation_ = NextColumnViewGeneration();
}

void CUDAColumnData::SetCompactPackedColumnView(const std::vector<int>& column_to_compact_slot,
                                                const uint8_t* packed_buf,
                                                const std::vector<size_t>& slot_base_byte,
                                                const std::vector<int>& slot_row_stride,
                                                const std::vector<uint8_t>& slot_shift,
                                                const uint8_t* colmajor_buf,
                                                const size_t colmajor_pad,
                                                const bool source_is_8bit) {
  CHECK_EQ(column_is_sparse_.size(), static_cast<size_t>(num_columns_));
  packed_column_ptr_.assign(num_columns_, nullptr);
  packed_column_stride_.assign(num_columns_, 0);
  packed_column_shift_.assign(num_columns_, 0);
  packed_column_bit_type_.assign(num_columns_, 0);
  for (int c = 0; c < num_columns_; ++c) {
    if (c < static_cast<int>(column_to_compact_slot.size()) && column_to_compact_slot[c] >= 0) {
      const int slot = column_to_compact_slot[c];
      if (column_is_sparse_[c] != 0) {
        // A sparse-encoded column's own buffer spells the most-frequent bin as
        // 0 where the row matrix carries the real index, and the apply
        // descriptors' decision fields assume the former -- so this column is
        // served from its always-materialized buffer at its real width while
        // every other column keeps the packed nibble read.
        // This width is never kNibbleColumnBitType. 4-bit is a DenseBin-only
        // encoding (DenseBin<uint8_t, true>::GetColWiseData is the sole
        // reporter of bit_type 4, and it reports is_sparse false); every
        // SparseBin reports 8/16/32, Init Fatals on anything else, and nothing
        // flips a sparse column's published bit type. HybridLoadBin and the
        // packed traversal therefore only ever see 4/8/16/32 here.
        uint8_t* sparse_ptr = OriginalColumnPointer(c);
        CHECK_NOTNULL(sparse_ptr);
        packed_column_ptr_[c] = sparse_ptr;
        packed_column_bit_type_[c] = column_bit_type_[c];
      } else if (source_is_8bit) {
        // 8-bit row-major source (cuda_plan key split_packed_read8): one byte per row, rows a stride apart
        packed_column_ptr_[c] = packed_buf + slot_base_byte[slot];
        packed_column_stride_[c] = slot_row_stride[slot];
        packed_column_shift_[c] = 0;
        packed_column_bit_type_[c] = kStrided8ColumnBitType;
      } else if (colmajor_buf != nullptr) {
        // column-major nibble store of the bin matrix (cuda_plan key
        // colmajor_split): column c is the flat two-rows-per-byte run at
        // nibble c * colmajor_pad (pad even), holding the same nibbles as the
        // packed row matrix, so a row's bin costs a byte of a contiguous
        // column instead of a sector of the row matrix
        packed_column_ptr_[c] = colmajor_buf + static_cast<size_t>(c) * (colmajor_pad / 2);
        packed_column_bit_type_[c] = kNibbleColumnBitType;
      } else {
        packed_column_ptr_[c] = packed_buf + slot_base_byte[slot];
        packed_column_stride_[c] = slot_row_stride[slot];
        packed_column_shift_[c] = slot_shift[slot];
        packed_column_bit_type_[c] = 4;
      }
    }
  }
  // no per-column plain buffer exists this tree: null the host view so any
  // GetColumnData consumer fails loudly instead of reading last tree's bytes
  compact_column_host_view_.assign(num_columns_, nullptr);
  packed_column_view_active_ = true;
  original_column_view_active_ = false;
  column_view_generation_ = NextColumnViewGeneration();
}

void CUDAColumnData::EnsurePackedViewOnDevice() {
  CHECK(packed_column_view_active_);
  if (packed_view_device_generation_ == column_view_generation_ &&
      cuda_packed_column_ptr_.Size() > 0) {
    return;
  }
  cuda_packed_column_ptr_.InitFromHostVector(packed_column_ptr_);
  cuda_packed_column_stride_.InitFromHostVector(packed_column_stride_);
  cuda_packed_column_shift_.InitFromHostVector(packed_column_shift_);
  cuda_packed_column_bit_type_.InitFromHostVector(packed_column_bit_type_);
  packed_view_device_generation_ = column_view_generation_;
}

void CUDAColumnData::ResizeWhenCopySubrow(const data_size_t num_used_indices) {
  const size_t num_used_indices_size = static_cast<size_t>(num_used_indices);
  cuda_used_indices_.Resize(num_used_indices_size);
  OMP_INIT_EX();
  #pragma omp parallel num_threads(num_threads_)
  {
    SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
    #pragma omp for schedule(static)
    for (int column_index = 0; column_index < num_columns_; ++column_index) {
      OMP_LOOP_EX_BEGIN();
      if (init_skipped_per_column_alloc_ && !column_is_sparse(column_index)) {
        continue;
      }
      const uint8_t bit_type = column_bit_type_[column_index];
      if (bit_type == kBit1ColumnBitType) {
        data_by_column_[column_index]->Resize((num_used_indices_size + 7) / 8);
      } else if (bit_type == kBit2ColumnBitType) {
        data_by_column_[column_index]->Resize((num_used_indices_size + 3) / 4);
      } else if (bit_type == kNibbleColumnBitType) {
        data_by_column_[column_index]->Resize((num_used_indices_size + 1) / 2);
      } else if (bit_type == 8) {
        data_by_column_[column_index]->Resize(sizeof(uint8_t) * num_used_indices_size);
      } else if (bit_type == 16) {
        data_by_column_[column_index]->Resize(sizeof(uint16_t) * num_used_indices_size);
      } else if (bit_type == 32) {
        data_by_column_[column_index]->Resize(sizeof(uint32_t) * num_used_indices_size);
      }
      OMP_LOOP_EX_END();
    }
  }
  OMP_THROW_EX();
  cuda_data_by_column_.InitFromHostVector(GetDataByColumnPointers(data_by_column_));
  if (init_skipped_per_column_alloc_) {
    compact_column_host_view_.assign(num_columns_, nullptr);
  } else {
    compact_column_host_view_.clear();
  }
  cuda_column_bit_type_.InitFromHostVector(column_bit_type_);
  packed_column_view_active_ = false;
  original_column_view_active_ = !init_skipped_per_column_alloc_;
  column_view_generation_ = NextColumnViewGeneration();
}

void CUDAColumnData::InitMissingFlagSnapshots() {
  cuda_feature_missing_is_zero_.Set(feature_missing_is_zero_.data(), feature_missing_is_zero_.size(), gpu_device_id_);
  cuda_feature_missing_is_na_.Set(feature_missing_is_na_.data(), feature_missing_is_na_.size(), gpu_device_id_);
  cuda_feature_mfb_is_zero_.Set(feature_mfb_is_zero_.data(), feature_mfb_is_zero_.size(), gpu_device_id_);
  cuda_feature_mfb_is_na_.Set(feature_mfb_is_na_.data(), feature_mfb_is_na_.size(), gpu_device_id_);
}

void CUDAColumnData::InitColumnMetaInfo() {
  cuda_column_bit_type_.InitFromHostVector(column_bit_type_);
  cuda_feature_max_bin_.InitFromHostVector(feature_max_bin_);
  cuda_feature_min_bin_.InitFromHostVector(feature_min_bin_);
  cuda_feature_offset_.InitFromHostVector(feature_offset_);
  cuda_feature_most_freq_bin_.InitFromHostVector(feature_most_freq_bin_);
  cuda_feature_default_bin_.InitFromHostVector(feature_default_bin_);
  cuda_feature_to_column_.InitFromHostVector(feature_to_column_);
}

}  // namespace Falcata

#endif  // USE_CUDA
