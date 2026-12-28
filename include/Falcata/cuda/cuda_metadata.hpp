/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifndef FALCATA_INCLUDE_FALCATA_CUDA_CUDA_METADATA_HPP_
#define FALCATA_INCLUDE_FALCATA_CUDA_CUDA_METADATA_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_lazy_vector.hpp>
#include <Falcata/meta.h>

#include <vector>

namespace Falcata {

class CUDAMetadata {
 public:
  // Owns device allocations; copying/moving would invalidate their ownership.
  explicit CUDAMetadata(const int gpu_device_id);
  CUDAMetadata(const CUDAMetadata&) = delete;
  CUDAMetadata& operator=(const CUDAMetadata&) = delete;
  CUDAMetadata(CUDAMetadata&&) = delete;
  CUDAMetadata& operator=(CUDAMetadata&&) = delete;

  ~CUDAMetadata();

  void Init(const std::vector<label_t>& label,
            const std::vector<label_t>& weight,
            const std::vector<data_size_t>& query_boundaries,
            const std::vector<label_t>& query_weights,
            const std::vector<double>& init_score,
            const std::vector<data_size_t>& positions = {},
            const std::vector<label_t>& label_upper_bound = {},
            const std::vector<data_size_t>& eras = {},
            const std::vector<data_size_t>& constraint_groups = {});

  void SetLabel(const label_t* label, data_size_t len);

  /*! \brief Exchange the device storage of the label and of the missing-label bitmask with other vectors */
  void SwapLabel(CUDAVector<label_t>* label, CUDAVector<uint32_t>* label_missing) {
    cuda_label_.Swap(label);
    cuda_label_missing_.Swap(label_missing);
  }

  /*! \brief Upload the missing-label bitmask (Metadata::label_missing); an empty mask clears it */
  void SetLabelMissing(const std::vector<uint32_t>& label_missing);

  void SetLabelUpperBound(const label_t* label_upper_bound, data_size_t len);

  void SetWeights(const label_t* weights, data_size_t len);

  void SetQuery(const data_size_t* query_boundaries, const label_t* query_weights, data_size_t num_queries);

  void SetQueryWeights(const label_t* query_weights, data_size_t num_queries);

  void SetPosition(const data_size_t* positions, data_size_t len);

  void SetEra(const data_size_t* eras, data_size_t len);

  void SetConstraintGroup(const data_size_t* constraint_groups, data_size_t len);

  // Compatibility no-op: score updaters initialize directly from host Metadata.
  void SetInitScore(const double* init_score, data_size_t len);

  const label_t* cuda_label() const { return cuda_label_.RawData(); }

  /*! \brief Device copy of Metadata::label_missing(), or nullptr if no label is missing */
  const uint32_t* cuda_label_missing() const { return cuda_label_missing_.RawData(); }

  const label_t* cuda_label_upper_bound() const { return cuda_label_upper_bound_.RawData(); }

  const label_t* cuda_weights() const { return cuda_weights_.RawData(); }

  const data_size_t* cuda_query_boundaries() const { return cuda_query_boundaries_.RawData(); }

  const data_size_t* cuda_positions() const { return cuda_positions_.RawData(); }

  const data_size_t* cuda_eras() const { return cuda_eras_.RawData(); }

  const data_size_t* cuda_constraint_groups() const { return cuda_constraint_groups_.RawData(); }

  // Lazy owned snapshot; stable until Init/SetQuery or destruction. A null
  // query_weights argument to SetQuery clears this snapshot.
  const label_t* cuda_query_weights() const { return cuda_query_weights_.Get(); }

 private:
  CUDAVector<label_t> cuda_label_;
  CUDAVector<uint32_t> cuda_label_missing_;
  CUDAVector<label_t> cuda_label_upper_bound_;
  CUDAVector<label_t> cuda_weights_;
  CUDAVector<data_size_t> cuda_query_boundaries_;
  CUDAVector<data_size_t> cuda_positions_;
  CUDAVector<data_size_t> cuda_eras_;
  CUDAVector<data_size_t> cuda_constraint_groups_;
  CUDALazyVector<label_t> cuda_query_weights_;
  int gpu_device_id_;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_INCLUDE_FALCATA_CUDA_CUDA_METADATA_HPP_
