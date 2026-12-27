/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "../feature_neutral.hpp"

namespace Falcata {

namespace {

// ---- Global feature neutralization kernels (atomic-free, deterministic, 100% coalesced) ----

template <bool USE_WEIGHT>
__global__ void FnGlobalScoreSumKernel(
    const data_size_t num_data,
    const double* __restrict__ scores,
    const label_t* __restrict__ weights,
    double* __restrict__ chunk_partials) {
  __shared__ double s_sum[FeatureNeutralizer::kBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t beg = static_cast<int64_t>(blockIdx.x) * FeatureNeutralizer::kChunkElems;
  const int64_t end = min(beg + static_cast<int64_t>(FeatureNeutralizer::kChunkElems),
                          static_cast<int64_t>(num_data));
  double acc = 0.0;
  for (int64_t i = beg + tid; i < end; i += FeatureNeutralizer::kBlockSize) {
    const double w = USE_WEIGHT ? static_cast<double>(__ldg(weights + i)) : 1.0;
    acc += w * scores[i];
  }
  s_sum[tid] = acc;
  __syncthreads();
  for (int off = FeatureNeutralizer::kBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) s_sum[tid] += s_sum[tid + off];
    __syncthreads();
  }
  if (tid == 0) {
    chunk_partials[blockIdx.x] = s_sum[0];
  }
}

__global__ void FnGlobalReduceMeanKernel(
    const int32_t num_chunks,
    const double inv_total_weight,
    const double* __restrict__ chunk_partials,
    double* __restrict__ out_smean) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    double acc = 0.0;
    for (int32_t c = 0; c < num_chunks; ++c) {
      acc += chunk_partials[c];
    }
    out_smean[0] = acc * inv_total_weight;
  }
}

template <bool USE_WEIGHT>
__global__ void FnGlobalDotChunkKernel(
    const data_size_t num_data,
    const int32_t num_features,
    const int32_t num_chunks,
    const float* __restrict__ x_hat,
    const double* __restrict__ scores,
    const double* __restrict__ smean_ptr,
    const label_t* __restrict__ weights,
    double* __restrict__ dot_partials) {
  __shared__ double s_dot[FeatureNeutralizer::kBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t chunk = static_cast<int32_t>(blockIdx.x);
  const int64_t beg = static_cast<int64_t>(chunk) * FeatureNeutralizer::kChunkElems;
  const int64_t end = min(beg + static_cast<int64_t>(FeatureNeutralizer::kChunkElems),
                          static_cast<int64_t>(num_data));
  const double sm = smean_ptr[0];

  for (int32_t j = static_cast<int32_t>(blockIdx.y); j < num_features;
       j += static_cast<int32_t>(gridDim.y)) {
    const float* col = x_hat + static_cast<size_t>(j) * static_cast<size_t>(num_data);
    double acc = 0.0;
    for (int64_t i = beg + tid; i < end; i += FeatureNeutralizer::kBlockSize) {
      const double w = USE_WEIGHT ? static_cast<double>(__ldg(weights + i)) : 1.0;
      acc += w * (scores[i] - sm) * static_cast<double>(col[i]);
    }
    s_dot[tid] = acc;
    __syncthreads();
    for (int off = FeatureNeutralizer::kBlockSize >> 1; off > 0; off >>= 1) {
      if (tid < off) s_dot[tid] += s_dot[tid + off];
      __syncthreads();
    }
    if (tid == 0) {
      dot_partials[static_cast<size_t>(j) * static_cast<size_t>(num_chunks) +
                   static_cast<size_t>(chunk)] = s_dot[0];
    }
    __syncthreads();
  }
}

__global__ void FnGlobalReduceAlphaKernel(
    const int32_t num_features,
    const int32_t num_chunks,
    const double scale,
    const double* __restrict__ dot_partials,
    double* __restrict__ out_alpha) {
  const int32_t j = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (j >= num_features) return;
  const double* row_p = dot_partials + static_cast<size_t>(j) * static_cast<size_t>(num_chunks);
  double acc = 0.0;
  for (int32_t c = 0; c < num_chunks; ++c) {
    acc += row_p[c];
  }
  out_alpha[j] = scale * acc;
}

template <bool USE_WEIGHT>
__global__ void FnGlobalApplyKernel(
    const data_size_t num_data,
    const int32_t num_features,
    const double lambda,
    const float* __restrict__ x_hat,
    const double* __restrict__ alpha,
    const label_t* __restrict__ weights,
    score_t* __restrict__ gradients,
    score_t* __restrict__ hessians) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * FeatureNeutralizer::kBlockSize +
                        static_cast<data_size_t>(threadIdx.x);
  if (i >= num_data) return;
  const double w = USE_WEIGHT ? static_cast<double>(__ldg(weights + i)) : 1.0;
  if (!(w > 0.0)) return;
  double acc = 0.0;
  const size_t stride = static_cast<size_t>(num_data);
  const size_t idx = static_cast<size_t>(i);
  for (int32_t j = 0; j < num_features; ++j) {
    acc += alpha[j] * static_cast<double>(x_hat[static_cast<size_t>(j) * stride + idx]);
  }
  gradients[i] += static_cast<score_t>(w * acc);
  hessians[i] += static_cast<score_t>(lambda * w);
}

// ---- Per-era feature neutralization kernels (atomic-free, deterministic, 100% coalesced) ----

template <bool USE_WEIGHT>
__global__ void FnEraScoreSumKernel(
    const data_size_t* __restrict__ era_rows,
    const data_size_t* __restrict__ block_starts,
    const data_size_t* __restrict__ block_ends,
    const double* __restrict__ scores,
    const label_t* __restrict__ weights,
    double* __restrict__ block_partials) {
  __shared__ double s_sum[FeatureNeutralizer::kBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t beg = static_cast<int64_t>(block_starts[blockIdx.x]);
  const int64_t end = static_cast<int64_t>(block_ends[blockIdx.x]);
  double acc = 0.0;
  for (int64_t p = beg + tid; p < end; p += FeatureNeutralizer::kBlockSize) {
    const data_size_t row = __ldg(era_rows + p);
    const double w = USE_WEIGHT ? static_cast<double>(__ldg(weights + row)) : 1.0;
    acc += w * scores[row];
  }
  s_sum[tid] = acc;
  __syncthreads();
  for (int off = FeatureNeutralizer::kBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) s_sum[tid] += s_sum[tid + off];
    __syncthreads();
  }
  if (tid == 0) {
    block_partials[blockIdx.x] = s_sum[0];
  }
}

__global__ void FnEraReduceMeanKernel(
    const int32_t num_eras,
    const uint8_t* __restrict__ era_valid,
    const int32_t* __restrict__ era_block_offsets,
    const double* __restrict__ era_wsum,
    const double* __restrict__ block_partials,
    double* __restrict__ out_era_smean) {
  const int32_t e = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (e >= num_eras) return;
  if (era_valid[e] == 0u) {
    out_era_smean[e] = 0.0;
    return;
  }
  const int32_t b_beg = era_block_offsets[e];
  const int32_t b_end = era_block_offsets[e + 1];
  double acc = 0.0;
  for (int32_t b = b_beg; b < b_end; ++b) {
    acc += block_partials[b];
  }
  out_era_smean[e] = acc / era_wsum[e];
}

template <bool USE_WEIGHT>
__global__ void FnEraDotBlockKernel(
    const data_size_t num_data,
    const int32_t num_features,
    const int32_t total_era_blocks,
    const data_size_t* __restrict__ era_rows,
    const data_size_t* __restrict__ block_starts,
    const data_size_t* __restrict__ block_ends,
    const int32_t* __restrict__ block_era,
    const uint8_t* __restrict__ era_valid,
    const double* __restrict__ era_smean,
    const float* __restrict__ x_hat,
    const double* __restrict__ scores,
    const label_t* __restrict__ weights,
    double* __restrict__ dot_partials) {
  __shared__ double s_dot[FeatureNeutralizer::kBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t e = block_era[b];
  if (era_valid[e] == 0u) {
    if (tid == 0) {
      for (int32_t j = static_cast<int32_t>(blockIdx.y); j < num_features;
           j += static_cast<int32_t>(gridDim.y)) {
        dot_partials[static_cast<size_t>(j) * static_cast<size_t>(total_era_blocks) +
                     static_cast<size_t>(b)] = 0.0;
      }
    }
    return;
  }
  const int64_t beg = static_cast<int64_t>(block_starts[b]);
  const int64_t end = static_cast<int64_t>(block_ends[b]);
  const double sm = era_smean[e];

  for (int32_t j = static_cast<int32_t>(blockIdx.y); j < num_features;
       j += static_cast<int32_t>(gridDim.y)) {
    const float* col = x_hat + static_cast<size_t>(j) * static_cast<size_t>(num_data);
    double acc = 0.0;
    for (int64_t p = beg + tid; p < end; p += FeatureNeutralizer::kBlockSize) {
      const data_size_t row = __ldg(era_rows + p);
      const double w = USE_WEIGHT ? static_cast<double>(__ldg(weights + row)) : 1.0;
      acc += w * (scores[row] - sm) * static_cast<double>(col[p]);
    }
    s_dot[tid] = acc;
    __syncthreads();
    for (int off = FeatureNeutralizer::kBlockSize >> 1; off > 0; off >>= 1) {
      if (tid < off) s_dot[tid] += s_dot[tid + off];
      __syncthreads();
    }
    if (tid == 0) {
      dot_partials[static_cast<size_t>(j) * static_cast<size_t>(total_era_blocks) +
                   static_cast<size_t>(b)] = s_dot[0];
    }
    __syncthreads();
  }
}

__global__ void FnEraReduceAlphaKernel(
    const int32_t num_eras,
    const int32_t num_features,
    const int32_t total_era_blocks,
    const double lambda,
    const uint8_t* __restrict__ era_valid,
    const int32_t* __restrict__ era_block_offsets,
    const double* __restrict__ era_wsum,
    const double* __restrict__ era_gamma,
    const double* __restrict__ dot_partials,
    double* __restrict__ out_alpha) {
  const int64_t total = static_cast<int64_t>(num_eras) * static_cast<int64_t>(num_features);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                     static_cast<int64_t>(threadIdx.x);
       idx < total; idx += stride) {
    const int32_t e = static_cast<int32_t>(idx / num_features);
    const int32_t j = static_cast<int32_t>(idx - static_cast<int64_t>(e) * num_features);
    if (era_valid[e] == 0u) {
      out_alpha[idx] = 0.0;
      continue;
    }
    const int32_t b_beg = era_block_offsets[e];
    const int32_t b_end = era_block_offsets[e + 1];
    const double* row_p = dot_partials + static_cast<size_t>(j) * static_cast<size_t>(total_era_blocks);
    double acc = 0.0;
    for (int32_t b = b_beg; b < b_end; ++b) {
      acc += row_p[b];
    }
    out_alpha[idx] = (lambda / (era_gamma[e] * era_wsum[e])) * acc;
  }
}

template <bool USE_WEIGHT>
__global__ void FnEraApplyKernel(
    const data_size_t num_data,
    const int32_t num_features,
    const double lambda,
    const data_size_t* __restrict__ era_rows,
    const int32_t* __restrict__ pos_era,
    const uint8_t* __restrict__ era_valid,
    const float* __restrict__ x_hat,
    const double* __restrict__ alpha,
    const label_t* __restrict__ weights,
    score_t* __restrict__ gradients,
    score_t* __restrict__ hessians) {
  const data_size_t p = static_cast<data_size_t>(blockIdx.x) * FeatureNeutralizer::kBlockSize +
                        static_cast<data_size_t>(threadIdx.x);
  if (p >= num_data) return;
  const int32_t e = __ldg(pos_era + p);
  if (era_valid[e] == 0u) return;
  const data_size_t row = __ldg(era_rows + p);
  const double w = USE_WEIGHT ? static_cast<double>(__ldg(weights + row)) : 1.0;
  if (!(w > 0.0)) return;
  const double* alpha_e = alpha + static_cast<size_t>(e) * static_cast<size_t>(num_features);
  double acc = 0.0;
  const size_t stride = static_cast<size_t>(num_data);
  const size_t pos = static_cast<size_t>(p);
  for (int32_t j = 0; j < num_features; ++j) {
    acc += alpha_e[j] * static_cast<double>(x_hat[static_cast<size_t>(j) * stride + pos]);
  }
  gradients[row] += static_cast<score_t>(w * acc);
  hessians[row] += static_cast<score_t>(lambda * w);
}

}  // namespace

void FeatureNeutralizer::UploadToCUDA(const Dataset* train_data) {
  cuda_weights_ = (train_data->metadata().cuda_metadata() != nullptr)
                      ? train_data->metadata().cuda_metadata()->cuda_weights()
                      : nullptr;
  if (weights_ != nullptr && cuda_weights_ == nullptr) {
    Log::Fatal("FeatureNeutralizer: host sample weights exist without synchronized CUDA metadata.");
  }
  cuda_x_hat_.InitFromHostVector(x_hat_);
  // Release host standardized matrix once resident on GPU to halve RAM footprint on large datasets.
  std::vector<float>().swap(x_hat_);
  if (!per_era_) {
    cuda_mean_partials_.Resize(static_cast<size_t>(std::max<int32_t>(1, num_global_chunks_)));
    cuda_smean_.Resize(1);
    cuda_dot_partials_.Resize(static_cast<size_t>(num_features_) *
                              static_cast<size_t>(std::max<int32_t>(1, num_global_chunks_)));
    cuda_alpha_.Resize(static_cast<size_t>(num_features_));
  } else {
    cuda_era_rows_.InitFromHostVector(era_rows_);
    cuda_pos_era_.InitFromHostVector(pos_era_);
    cuda_era_wsum_.InitFromHostVector(era_wsum_);
    cuda_era_gamma_.InitFromHostVector(era_gamma_);
    cuda_era_valid_.InitFromHostVector(era_valid_);
    cuda_block_starts_.InitFromHostVector(block_starts_);
    cuda_block_ends_.InitFromHostVector(block_ends_);
    cuda_block_era_.InitFromHostVector(block_era_);
    cuda_era_block_offsets_.InitFromHostVector(era_block_offsets_);
    cuda_mean_partials_.Resize(static_cast<size_t>(std::max<int32_t>(1, total_era_blocks_)));
    cuda_smean_.Resize(static_cast<size_t>(std::max<int32_t>(1, num_eras_)));
    cuda_dot_partials_.Resize(static_cast<size_t>(num_features_) *
                              static_cast<size_t>(std::max<int32_t>(1, total_era_blocks_)));
    cuda_alpha_.Resize(static_cast<size_t>(num_eras_) * static_cast<size_t>(num_features_));
  }
  cuda_ready_ = true;
}

void FeatureNeutralizer::ApplyCUDA(const double* scores, score_t* gradients, score_t* hessians) const {
  if (!active_ || !cuda_ready_ || !(lambda_ > 0.0) || scores == nullptr ||
      gradients == nullptr || hessians == nullptr) {
    return;
  }
  const bool has_w = (cuda_weights_ != nullptr);
  const uint32_t grid_y = static_cast<uint32_t>(std::min<int32_t>(num_features_, 65535));

  if (!per_era_) {
    // 1. Global score mean on GPU.
    if (num_global_chunks_ > 0) {
      if (has_w) {
        FnGlobalScoreSumKernel<true><<<num_global_chunks_, kBlockSize>>>(
            num_data_, scores, cuda_weights_, cuda_mean_partials_.RawData());
      } else {
        FnGlobalScoreSumKernel<false><<<num_global_chunks_, kBlockSize>>>(
            num_data_, scores, nullptr, cuda_mean_partials_.RawData());
      }
      CUDASUCCESS_OR_FATAL(cudaGetLastError());

      FnGlobalReduceMeanKernel<<<1, 1>>>(
          num_global_chunks_, 1.0 / total_weight_,
          cuda_mean_partials_.RawDataReadOnly(), cuda_smean_.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    } else {
      CUDASUCCESS_OR_FATAL(cudaMemset(cuda_smean_.RawData(), 0, sizeof(double)));
    }
#ifdef USE_NCCL
    if (nccl_comm_ != nullptr) {
      NCCLAllReduce<double>(cuda_smean_.RawDataReadOnly(), cuda_smean_.RawData(), 1,
                            ncclFloat64, ncclSum, nccl_comm_, nullptr);
    }
#endif  // USE_NCCL

    // 2. Per-feature exposure dots & alpha on GPU.
    if (num_global_chunks_ > 0) {
      dim3 dot_grid(static_cast<uint32_t>(num_global_chunks_), grid_y, 1u);
      if (has_w) {
        FnGlobalDotChunkKernel<true><<<dot_grid, kBlockSize>>>(
            num_data_, num_features_, num_global_chunks_, cuda_x_hat_.RawDataReadOnly(),
            scores, cuda_smean_.RawDataReadOnly(), cuda_weights_, cuda_dot_partials_.RawData());
      } else {
        FnGlobalDotChunkKernel<false><<<dot_grid, kBlockSize>>>(
            num_data_, num_features_, num_global_chunks_, cuda_x_hat_.RawDataReadOnly(),
            scores, cuda_smean_.RawDataReadOnly(), nullptr, cuda_dot_partials_.RawData());
      }
      CUDASUCCESS_OR_FATAL(cudaGetLastError());

      const uint32_t alpha_blocks = CUDABlockCount(num_features_, 128);
      FnGlobalReduceAlphaKernel<<<alpha_blocks, 128>>>(
          num_features_, num_global_chunks_, lambda_ / (global_gamma_ * total_weight_),
          cuda_dot_partials_.RawDataReadOnly(), cuda_alpha_.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    } else {
      CUDASUCCESS_OR_FATAL(cudaMemset(cuda_alpha_.RawData(), 0,
                                      static_cast<size_t>(num_features_) * sizeof(double)));
    }
#ifdef USE_NCCL
    if (nccl_comm_ != nullptr) {
      NCCLAllReduce<double>(cuda_alpha_.RawDataReadOnly(), cuda_alpha_.RawData(),
                            static_cast<size_t>(num_features_), ncclFloat64, ncclSum,
                            nccl_comm_, nullptr);
    }
#endif  // USE_NCCL

    // 3. Apply gradient & Hessian updates on GPU.
    if (num_data_ > 0) {
      const uint32_t apply_blocks = CUDABlockCount(num_data_, kBlockSize);
      if (has_w) {
        FnGlobalApplyKernel<true><<<apply_blocks, kBlockSize>>>(
            num_data_, num_features_, hess_lambda_, cuda_x_hat_.RawDataReadOnly(),
            cuda_alpha_.RawDataReadOnly(), cuda_weights_, gradients, hessians);
      } else {
        FnGlobalApplyKernel<false><<<apply_blocks, kBlockSize>>>(
            num_data_, num_features_, hess_lambda_, cuda_x_hat_.RawDataReadOnly(),
            cuda_alpha_.RawDataReadOnly(), nullptr, gradients, hessians);
      }
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    }
  } else {
#ifdef USE_NCCL
    const bool use_nccl = (nccl_comm_ != nullptr);
#else
    const bool use_nccl = false;
#endif  // USE_NCCL
    if (total_era_blocks_ <= 0 && !use_nccl) return;
    // 1. Per-era score mean on GPU.
    if (total_era_blocks_ > 0) {
      if (has_w) {
        FnEraScoreSumKernel<true><<<total_era_blocks_, kBlockSize>>>(
            cuda_era_rows_.RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
            cuda_block_ends_.RawDataReadOnly(), scores, cuda_weights_, cuda_mean_partials_.RawData());
      } else {
        FnEraScoreSumKernel<false><<<total_era_blocks_, kBlockSize>>>(
            cuda_era_rows_.RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
            cuda_block_ends_.RawDataReadOnly(), scores, nullptr, cuda_mean_partials_.RawData());
      }
      CUDASUCCESS_OR_FATAL(cudaGetLastError());

      const uint32_t mean_blocks = CUDABlockCount(num_eras_, 128);
      FnEraReduceMeanKernel<<<mean_blocks, 128>>>(
          num_eras_, cuda_era_valid_.RawDataReadOnly(), cuda_era_block_offsets_.RawDataReadOnly(),
          cuda_era_wsum_.RawDataReadOnly(), cuda_mean_partials_.RawDataReadOnly(), cuda_smean_.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    } else {
      CUDASUCCESS_OR_FATAL(cudaMemset(cuda_smean_.RawData(), 0,
                                      static_cast<size_t>(num_eras_) * sizeof(double)));
    }
#ifdef USE_NCCL
    if (nccl_comm_ != nullptr) {
      NCCLAllReduce<double>(cuda_smean_.RawDataReadOnly(), cuda_smean_.RawData(),
                            static_cast<size_t>(num_eras_), ncclFloat64, ncclSum,
                            nccl_comm_, nullptr);
    }
#endif  // USE_NCCL

    // 2. Per-era, per-feature exposure dots & alpha on GPU.
    if (total_era_blocks_ > 0) {
      dim3 dot_grid(static_cast<uint32_t>(total_era_blocks_), grid_y, 1u);
      if (has_w) {
        FnEraDotBlockKernel<true><<<dot_grid, kBlockSize>>>(
            num_data_, num_features_, total_era_blocks_, cuda_era_rows_.RawDataReadOnly(),
            cuda_block_starts_.RawDataReadOnly(), cuda_block_ends_.RawDataReadOnly(),
            cuda_block_era_.RawDataReadOnly(), cuda_era_valid_.RawDataReadOnly(),
            cuda_smean_.RawDataReadOnly(), cuda_x_hat_.RawDataReadOnly(), scores,
            cuda_weights_, cuda_dot_partials_.RawData());
      } else {
        FnEraDotBlockKernel<false><<<dot_grid, kBlockSize>>>(
            num_data_, num_features_, total_era_blocks_, cuda_era_rows_.RawDataReadOnly(),
            cuda_block_starts_.RawDataReadOnly(), cuda_block_ends_.RawDataReadOnly(),
            cuda_block_era_.RawDataReadOnly(), cuda_era_valid_.RawDataReadOnly(),
            cuda_smean_.RawDataReadOnly(), cuda_x_hat_.RawDataReadOnly(), scores,
            nullptr, cuda_dot_partials_.RawData());
      }
      CUDASUCCESS_OR_FATAL(cudaGetLastError());

      const int64_t total_alpha = static_cast<int64_t>(num_eras_) * static_cast<int64_t>(num_features_);
      const uint32_t alpha_blocks = static_cast<uint32_t>(
          std::min<int64_t>((total_alpha + 127) / 128, 65535));
      FnEraReduceAlphaKernel<<<alpha_blocks, 128>>>(
          num_eras_, num_features_, total_era_blocks_, lambda_,
          cuda_era_valid_.RawDataReadOnly(), cuda_era_block_offsets_.RawDataReadOnly(),
          cuda_era_wsum_.RawDataReadOnly(), cuda_era_gamma_.RawDataReadOnly(),
          cuda_dot_partials_.RawDataReadOnly(), cuda_alpha_.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    } else {
      CUDASUCCESS_OR_FATAL(cudaMemset(
          cuda_alpha_.RawData(), 0,
          static_cast<size_t>(num_eras_) * static_cast<size_t>(num_features_) * sizeof(double)));
    }
#ifdef USE_NCCL
    if (nccl_comm_ != nullptr) {
      NCCLAllReduce<double>(
          cuda_alpha_.RawDataReadOnly(), cuda_alpha_.RawData(),
          static_cast<size_t>(num_eras_) * static_cast<size_t>(num_features_),
          ncclFloat64, ncclSum, nccl_comm_, nullptr);
    }
#endif  // USE_NCCL

    // 3. Apply per-era gradient & Hessian updates on GPU.
    if (num_data_ > 0) {
      const uint32_t apply_blocks = CUDABlockCount(num_data_, kBlockSize);
      if (has_w) {
        FnEraApplyKernel<true><<<apply_blocks, kBlockSize>>>(
            num_data_, num_features_, hess_lambda_, cuda_era_rows_.RawDataReadOnly(),
            cuda_pos_era_.RawDataReadOnly(), cuda_era_valid_.RawDataReadOnly(),
            cuda_x_hat_.RawDataReadOnly(), cuda_alpha_.RawDataReadOnly(),
            cuda_weights_, gradients, hessians);
      } else {
        FnEraApplyKernel<false><<<apply_blocks, kBlockSize>>>(
            num_data_, num_features_, hess_lambda_, cuda_era_rows_.RawDataReadOnly(),
            cuda_pos_era_.RawDataReadOnly(), cuda_era_valid_.RawDataReadOnly(),
            cuda_x_hat_.RawDataReadOnly(), cuda_alpha_.RawDataReadOnly(),
            nullptr, gradients, hessians);
      }
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    }
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
