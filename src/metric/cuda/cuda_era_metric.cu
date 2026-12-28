/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include "cuda_era_metric.hpp"

#include <Falcata/objective_function.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace Falcata {

namespace {

template <bool USE_WEIGHT>
__global__ void EraMetricSumPass1Kernel(
    const data_size_t* __restrict__ era_rows,
    const data_size_t* __restrict__ block_starts,
    const data_size_t* __restrict__ block_ends,
    const int32_t* __restrict__ block_era,
    const data_size_t* __restrict__ era_ref_row,
    const double* __restrict__ scores,
    const label_t* __restrict__ weights,
    double* __restrict__ block_partials) {
  __shared__ double s_sum[CUDAEraMetricBase::kStatsBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t beg = static_cast<int64_t>(block_starts[blockIdx.x]);
  const int64_t end = static_cast<int64_t>(block_ends[blockIdx.x]);
  const double s_ref = scores[__ldg(era_ref_row + block_era[blockIdx.x])];
  double acc = 0.0;
  for (int64_t p = beg + tid; p < end; p += CUDAEraMetricBase::kStatsBlockSize) {
    const data_size_t row = __ldg(era_rows + p);
    const double w = USE_WEIGHT ? static_cast<double>(__ldg(weights + row)) : 1.0;
    acc += w * (scores[row] - s_ref);
  }
  s_sum[tid] = acc;
  __syncthreads();
  for (int off = CUDAEraMetricBase::kStatsBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) s_sum[tid] += s_sum[tid + off];
    __syncthreads();
  }
  if (tid == 0) {
    block_partials[blockIdx.x] = s_sum[0];
  }
}

template <bool USE_WEIGHT>
__global__ void EraMetricCenteredPass2Kernel(
    const data_size_t* __restrict__ era_rows,
    const data_size_t* __restrict__ block_starts,
    const data_size_t* __restrict__ block_ends,
    const int32_t* __restrict__ block_era,
    const data_size_t* __restrict__ era_ref_row,
    const double* __restrict__ era_sdelta_mean,
    const double* __restrict__ scores,
    const double* __restrict__ y_hat,
    const label_t* __restrict__ weights,
    double* __restrict__ block_partials) {
  __shared__ double s_ds2[CUDAEraMetricBase::kStatsBlockSize];
  __shared__ double s_dsy[CUDAEraMetricBase::kStatsBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t beg = static_cast<int64_t>(block_starts[blockIdx.x]);
  const int64_t end = static_cast<int64_t>(block_ends[blockIdx.x]);
  const int32_t e = block_era[blockIdx.x];
  const double s_ref = scores[__ldg(era_ref_row + e)];
  const double dsm = era_sdelta_mean[e];
  double acc_ds2 = 0.0;
  double acc_dsy = 0.0;
  for (int64_t p = beg + tid; p < end; p += CUDAEraMetricBase::kStatsBlockSize) {
    const data_size_t row = __ldg(era_rows + p);
    const double w = USE_WEIGHT ? static_cast<double>(__ldg(weights + row)) : 1.0;
    const double ds = (scores[row] - s_ref) - dsm;
    acc_ds2 += w * ds * ds;
    acc_dsy += w * ds * y_hat[row];
  }
  s_ds2[tid] = acc_ds2;
  s_dsy[tid] = acc_dsy;
  __syncthreads();
  for (int off = CUDAEraMetricBase::kStatsBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      s_ds2[tid] += s_ds2[tid + off];
      s_dsy[tid] += s_dsy[tid + off];
    }
    __syncthreads();
  }
  if (tid == 0) {
    block_partials[static_cast<size_t>(blockIdx.x) * 2 + 0] = s_ds2[0];
    block_partials[static_cast<size_t>(blockIdx.x) * 2 + 1] = s_dsy[0];
  }
}

}  // namespace

CUDAEraMetricBase::CUDAEraMetricBase(const Config& config, Kind kind, const char* name)
    : CUDAMetricInterface<EraMetricBase>(config) {
  kind_ = kind;
  name_.assign(1, name);
  gpu_device_id_ = config.gpu_device_id;
}

CUDAEraMetricBase::~CUDAEraMetricBase() {}

std::unique_ptr<EraMetricBase> CUDAEraMetricBase::NewTarget() const {
  Config config;
  config.gpu_device_id = gpu_device_id_;
  return std::unique_ptr<EraMetricBase>(new CUDAEraMetricBase(config, kind_, name_[0].c_str()));
}

void CUDAEraMetricBase::InitTarget(const Metadata& metadata, data_size_t num_data, int target, bool allow_missing,
                                   const EraMetricBase* first) {
  EraMetricBase::InitTarget(metadata, num_data, target, allow_missing, first);
  cuda_weights_ = (metadata.cuda_metadata() != nullptr) ? metadata.cuda_metadata()->cuda_weights() : nullptr;
  if (!masked_weights_.empty()) {
    cuda_masked_weights_.InitFromHostVector(masked_weights_);
    cuda_weights_ = cuda_masked_weights_.RawData();
  }
  std::vector<data_size_t> block_starts;
  std::vector<data_size_t> block_ends;
  std::vector<int32_t> block_era;
  era_block_offsets_.assign(static_cast<size_t>(num_eras_) + 1, 0);
  const int64_t chunk_elems = static_cast<int64_t>(kStatsBlockSize) * 4;
  for (int32_t e = 0; e < num_eras_; ++e) {
    const int64_t beg = static_cast<int64_t>(era_offsets_[static_cast<size_t>(e)]);
    const int64_t end = static_cast<int64_t>(era_offsets_[static_cast<size_t>(e) + 1]);
    era_block_offsets_[static_cast<size_t>(e)] = static_cast<int32_t>(block_starts.size());
    for (int64_t pos = beg; pos < end; pos += chunk_elems) {
      block_starts.push_back(static_cast<data_size_t>(pos));
      block_ends.push_back(static_cast<data_size_t>(std::min<int64_t>(pos + chunk_elems, end)));
      block_era.push_back(e);
    }
  }
  era_block_offsets_[static_cast<size_t>(num_eras_)] = static_cast<int32_t>(block_starts.size());
  total_stats_blocks_ = static_cast<int32_t>(block_starts.size());

  if (first != nullptr) {
    cuda_era_rows_ = static_cast<const CUDAEraMetricBase*>(first)->cuda_era_rows_;
  } else {
    cuda_era_rows_ = std::make_shared<CUDAVector<data_size_t>>();
    cuda_era_rows_->InitFromHostVector(*era_rows_);
  }
  cuda_block_starts_.InitFromHostVector(block_starts);
  cuda_block_ends_.InitFromHostVector(block_ends);
  cuda_block_era_.InitFromHostVector(block_era);
  cuda_era_ref_row_.InitFromHostVector(era_ref_row_);
  cuda_y_hat_.InitFromHostVector(y_hat_);

  cuda_block_partials_.Resize(static_cast<size_t>(std::max<int32_t>(1, total_stats_blocks_)) * 2);
  cuda_era_smean_.Resize(static_cast<size_t>(std::max<int32_t>(1, num_eras_)));
}

std::vector<double> CUDAEraMetricBase::Eval(
    const double* score, const ObjectiveFunction* objective) const {
  if (num_target_ > 1) {
    return EvalTargets(score);
  }
  if (num_data_ <= 0 || total_stats_blocks_ <= 0) {
    return {0.0};
  }
  const double* vals = score;
  if (objective != nullptr) {
    if (objective->IsCUDAObjective() && objective->NeedConvertOutputCUDA()) {
      if (cuda_converted_scores_.Size() < static_cast<size_t>(num_data_)) {
        cuda_converted_scores_.Resize(static_cast<size_t>(num_data_));
      }
      vals = objective->ConvertOutputCUDA(num_data_, score, cuda_converted_scores_.RawData());
    } else if (objective->DescribeOutputTransform().kind != ObjectiveFunction::OutputTransformKind::kNone) {
      // Fallback to host evaluation when the objective has an output transform without a device kernel.
      std::vector<double> host_scores(static_cast<size_t>(num_data_));
      CopyFromCUDADeviceToHost<double>(host_scores.data(), score, host_scores.size(), __FILE__, __LINE__);
      return EraMetricBase::Eval(host_scores.data(), objective);
    }
  }
  const bool has_w = (cuda_weights_ != nullptr);
  if (has_w) {
    EraMetricSumPass1Kernel<true><<<total_stats_blocks_, kStatsBlockSize>>>(
        cuda_era_rows_->RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
        cuda_block_ends_.RawDataReadOnly(), cuda_block_era_.RawDataReadOnly(),
        cuda_era_ref_row_.RawDataReadOnly(), vals, cuda_weights_, cuda_block_partials_.RawData());
  } else {
    EraMetricSumPass1Kernel<false><<<total_stats_blocks_, kStatsBlockSize>>>(
        cuda_era_rows_->RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
        cuda_block_ends_.RawDataReadOnly(), cuda_block_era_.RawDataReadOnly(),
        cuda_era_ref_row_.RawDataReadOnly(), vals, nullptr, cuda_block_partials_.RawData());
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  std::vector<double> h_part1(static_cast<size_t>(total_stats_blocks_));
  CopyFromCUDADeviceToHost<double>(h_part1.data(), cuda_block_partials_.RawDataReadOnly(),
                                   h_part1.size(), __FILE__, __LINE__);

  std::vector<double> era_sdelta_mean(static_cast<size_t>(num_eras_), 0.0);
  for (int32_t e = 0; e < num_eras_; ++e) {
    if (era_valid_[static_cast<size_t>(e)] == 0u) continue;
    double acc = 0.0;
    for (int32_t b = era_block_offsets_[static_cast<size_t>(e)];
         b < era_block_offsets_[static_cast<size_t>(e) + 1]; ++b) {
      acc += h_part1[static_cast<size_t>(b)];
    }
    era_sdelta_mean[static_cast<size_t>(e)] = acc / era_wsum_[static_cast<size_t>(e)];
  }
  CopyFromHostToCUDADevice<double>(cuda_era_smean_.RawData(), era_sdelta_mean.data(),
                                   era_sdelta_mean.size(), __FILE__, __LINE__);

  if (has_w) {
    EraMetricCenteredPass2Kernel<true><<<total_stats_blocks_, kStatsBlockSize>>>(
        cuda_era_rows_->RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
        cuda_block_ends_.RawDataReadOnly(), cuda_block_era_.RawDataReadOnly(),
        cuda_era_ref_row_.RawDataReadOnly(), cuda_era_smean_.RawDataReadOnly(), vals,
        cuda_y_hat_.RawDataReadOnly(), cuda_weights_, cuda_block_partials_.RawData());
  } else {
    EraMetricCenteredPass2Kernel<false><<<total_stats_blocks_, kStatsBlockSize>>>(
        cuda_era_rows_->RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
        cuda_block_ends_.RawDataReadOnly(), cuda_block_era_.RawDataReadOnly(),
        cuda_era_ref_row_.RawDataReadOnly(), cuda_era_smean_.RawDataReadOnly(), vals,
        cuda_y_hat_.RawDataReadOnly(), nullptr, cuda_block_partials_.RawData());
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  std::vector<double> h_part2(static_cast<size_t>(total_stats_blocks_) * 2);
  CopyFromCUDADeviceToHost<double>(h_part2.data(), cuda_block_partials_.RawDataReadOnly(),
                                   h_part2.size(), __FILE__, __LINE__);

  std::vector<double> corrs;
  corrs.reserve(static_cast<size_t>(num_eras_));
  for (int32_t e = 0; e < num_eras_; ++e) {
    if (era_valid_[static_cast<size_t>(e)] == 0u) continue;
    double acc_ds2 = 0.0;
    double acc_dsy = 0.0;
    for (int32_t b = era_block_offsets_[static_cast<size_t>(e)];
         b < era_block_offsets_[static_cast<size_t>(e) + 1]; ++b) {
      acc_ds2 += h_part2[static_cast<size_t>(b) * 2 + 0];
      acc_dsy += h_part2[static_cast<size_t>(b) * 2 + 1];
    }
    const double inv_we = 1.0 / era_wsum_[static_cast<size_t>(e)];
    const double sstd = std::sqrt(std::max<double>(0.0, acc_ds2 * inv_we));
    const double r = (sstd > 0.0 && std::isfinite(sstd))
                         ? std::max<double>(-1.0, std::min<double>(1.0, (acc_dsy * inv_we) / sstd))
                         : 0.0;
    corrs.push_back(r);
  }

  return {ComputeScoreFromEraCorrs(corrs)};
}

}  // namespace Falcata

#endif  // USE_CUDA
