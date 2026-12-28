/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_metadata.hpp>

#include <vector>

namespace Falcata {

namespace {

class ScopedCUDAMetadataDevice {
 public:
  explicit ScopedCUDAMetadataDevice(int target_device) : prev_device_(-1), switched_(false) {
    int cur_device = -1;
    if (cudaGetDevice(&cur_device) == cudaSuccess && cur_device != target_device) {
      prev_device_ = cur_device;
      SetCUDADevice(target_device, __FILE__, __LINE__);
      switched_ = true;
    } else if (cur_device < 0) {
      SetCUDADevice(target_device, __FILE__, __LINE__);
    }
  }
  ~ScopedCUDAMetadataDevice() noexcept {
    if (switched_ && prev_device_ >= 0) {
      (void)cudaSetDevice(prev_device_);
    }
  }

 private:
  int prev_device_;
  bool switched_;
};

}  // namespace

CUDAMetadata::CUDAMetadata(const int gpu_device_id)
  : gpu_device_id_(gpu_device_id >= 0 ? gpu_device_id : 0) {
  SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
}

CUDAMetadata::~CUDAMetadata() {}

void CUDAMetadata::Init(const std::vector<label_t>& label,
                        const std::vector<label_t>& weight,
                        const std::vector<data_size_t>& query_boundaries,
                        const std::vector<label_t>& query_weights,
                        const std::vector<double>& /*init_score*/,
                        const std::vector<data_size_t>& positions,
                        const std::vector<label_t>& label_upper_bound,
                        const std::vector<data_size_t>& eras,
                        const std::vector<data_size_t>& constraint_groups) {
  ScopedCUDAMetadataDevice guard(gpu_device_id_);
  if (label.size() == 0) {
    cuda_label_.Clear();
  } else {
    cuda_label_.InitFromHostVector(label);
  }
  if (label_upper_bound.size() == 0) {
    cuda_label_upper_bound_.Clear();
  } else {
    cuda_label_upper_bound_.InitFromHostVector(label_upper_bound);
  }
  if (weight.size() == 0) {
    cuda_weights_.Clear();
  } else {
    cuda_weights_.InitFromHostVector(weight);
  }
  if (query_boundaries.size() == 0) {
    cuda_query_boundaries_.Clear();
  } else {
    cuda_query_boundaries_.InitFromHostVector(query_boundaries);
  }
  if (positions.size() == 0) {
    cuda_positions_.Clear();
  } else {
    cuda_positions_.InitFromHostVector(positions);
  }
  if (eras.size() == 0) {
    cuda_eras_.Clear();
  } else {
    cuda_eras_.InitFromHostVector(eras);
  }
  if (constraint_groups.size() == 0) {
    cuda_constraint_groups_.Clear();
  } else {
    cuda_constraint_groups_.InitFromHostVector(constraint_groups);
  }
  cuda_query_weights_.Set(query_weights.data(), query_weights.size(), gpu_device_id_);
  SynchronizeCUDADevice(__FILE__, __LINE__);
}

void CUDAMetadata::SetLabel(const label_t* label, data_size_t len) {
  ScopedCUDAMetadataDevice guard(gpu_device_id_);
  cuda_label_.InitFromHostMemory(label, static_cast<size_t>(len));
}

void CUDAMetadata::SetLabelMissing(const std::vector<uint32_t>& label_missing) {
  ScopedCUDAMetadataDevice guard(gpu_device_id_);
  if (label_missing.empty()) {
    cuda_label_missing_.Clear();
    return;
  }
  cuda_label_missing_.InitFromHostVector(label_missing);
}

void CUDAMetadata::SetLabelUpperBound(const label_t* label_upper_bound, data_size_t len) {
  ScopedCUDAMetadataDevice guard(gpu_device_id_);
  if (label_upper_bound == nullptr || len == 0) {
    cuda_label_upper_bound_.Clear();
    return;
  }
  cuda_label_upper_bound_.InitFromHostMemory(label_upper_bound, static_cast<size_t>(len));
}

void CUDAMetadata::SetWeights(const label_t* weights, data_size_t len) {
  ScopedCUDAMetadataDevice guard(gpu_device_id_);
  if (weights == nullptr || len == 0) {
    // no weights: a null device pointer is how the CUDA objectives and metrics tell unweighted data
    cuda_weights_.Clear();
    return;
  }
  cuda_weights_.InitFromHostMemory(weights, static_cast<size_t>(len));
}

void CUDAMetadata::SetQuery(const data_size_t* query_boundaries, const label_t* query_weights, data_size_t num_queries) {
  ScopedCUDAMetadataDevice guard(gpu_device_id_);
  if (num_queries == 0 && query_boundaries == nullptr) {
    cuda_query_boundaries_.Clear();
  } else {
    cuda_query_boundaries_.InitFromHostMemory(query_boundaries, static_cast<size_t>(num_queries) + 1);
  }
  SetQueryWeights(query_weights, num_queries);
}

void CUDAMetadata::SetQueryWeights(const label_t* query_weights, data_size_t num_queries) {
  ScopedCUDAMetadataDevice guard(gpu_device_id_);
  // A null weight pointer clears a previous weighted ranking snapshot.
  cuda_query_weights_.Set(query_weights, query_weights != nullptr ? static_cast<size_t>(num_queries) : 0,
                          gpu_device_id_);
}

void CUDAMetadata::SetPosition(const data_size_t* positions, data_size_t len) {
  ScopedCUDAMetadataDevice guard(gpu_device_id_);
  if (positions == nullptr || len == 0) {
    cuda_positions_.Clear();
    return;
  }
  cuda_positions_.InitFromHostMemory(positions, static_cast<size_t>(len));
}

void CUDAMetadata::SetEra(const data_size_t* eras, data_size_t len) {
  ScopedCUDAMetadataDevice guard(gpu_device_id_);
  if (eras == nullptr || len == 0) {
    cuda_eras_.Clear();
    return;
  }
  cuda_eras_.InitFromHostMemory(eras, static_cast<size_t>(len));
}

void CUDAMetadata::SetConstraintGroup(const data_size_t* constraint_groups, data_size_t len) {
  ScopedCUDAMetadataDevice guard(gpu_device_id_);
  if (constraint_groups == nullptr || len == 0) {
    cuda_constraint_groups_.Clear();
    return;
  }
  cuda_constraint_groups_.InitFromHostMemory(constraint_groups, static_cast<size_t>(len));
}

void CUDAMetadata::SetInitScore(const double* /*init_score*/, data_size_t /*len*/) {}

}  // namespace Falcata

#endif  // USE_CUDA
