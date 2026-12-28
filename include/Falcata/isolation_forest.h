/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_ISOLATION_FOREST_H_
#define FALCATA_INCLUDE_FALCATA_ISOLATION_FOREST_H_

#include <Falcata/meta.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace Falcata {

constexpr int32_t kIsolationSplitAxisAligned = 0;
constexpr int32_t kIsolationSplitSparseOblique = 1;
constexpr int32_t kIsolationMaxObliqueFeatures = 8;
// Threshold below which CUDA IsolationForest uses the on-chip shared-memory cooperative fit kernel;
// larger effective_samples transparently use a batched global-memory workspace kernel.
constexpr int32_t kIsolationMaxSharedSamples = 1024;
constexpr int32_t kIsolationMaxDepth = 30;

inline double IsolationAvgPathLength(int64_t n) {
  if (n <= 1) {
    return 0.0;
  }
  if (n == 2) {
    return 1.0;
  }
  const double dn = static_cast<double>(n);
  return 2.0 * (std::log(dn - 1.0) + 0.5772156649015328606) - 2.0 * (dn - 1.0) / dn;
}

#ifdef USE_CUDA
struct CUDADeviceIsolationForest;
struct CUDADeviceIsolationForestDeleter {
  void operator()(CUDADeviceIsolationForest* ptr) const noexcept;
};
#endif  // USE_CUDA

#ifdef USE_METAL
struct MetalDeviceIsolationForest;
struct MetalDeviceIsolationForestDeleter {
  void operator()(MetalDeviceIsolationForest* ptr) const noexcept;
};
#endif  // USE_METAL

struct IsolationForestModel {
  int32_t num_trees = 0;
  int32_t max_samples = 256;
  int32_t effective_samples = 256;
  int32_t max_depth = 8;
  int32_t min_samples_leaf = 1;
  int32_t split_axis = kIsolationSplitAxisAligned;
  int32_t oblique_num_features = 0;
  int32_t num_features = 0;
  int32_t stride_nodes = 0;
  int32_t device_id = 0;
  bool trained_on_cuda = false;
#ifdef USE_METAL
  bool trained_on_metal = false;
#endif  // USE_METAL
  uint64_t seed = 42;
  double avg_path_length_psi = 1.0;

  // Guards lazy host/device synchronization for concurrent read-only scoring.
  mutable std::mutex sync_mutex;

  // Flat host tree buffers: size = num_trees * stride_nodes (populated on CPU fit or synced lazily from GPU).
  mutable bool host_synced = false;
  mutable std::vector<int32_t> left_child;
  mutable std::vector<int32_t> right_child;
  mutable std::vector<int32_t> split_feature;
  mutable std::vector<double> threshold;
  mutable std::vector<double> leaf_depth;
  mutable std::vector<uint8_t> missing_go_left;

  // Oblique projection buffers: size = num_trees * stride_nodes * oblique_num_features when split_axis == sparse_oblique.
  mutable std::vector<int32_t> proj_cols;
  mutable std::vector<double> proj_weights;
  mutable std::vector<double> proj_impute;

#ifdef USE_CUDA
  mutable std::unique_ptr<CUDADeviceIsolationForest, CUDADeviceIsolationForestDeleter> device_forest;
#endif  // USE_CUDA
#ifdef USE_METAL
  mutable std::unique_ptr<MetalDeviceIsolationForest, MetalDeviceIsolationForestDeleter> metal_forest;
#endif  // USE_METAL

  ~IsolationForestModel();
};

void FitIsolationForest(const float* data_row_major,
                        int64_t nrow,
                        int32_t ncol,
                        int32_t num_trees,
                        int32_t max_samples,
                        int32_t max_depth,
                        int32_t min_samples_leaf,
                        int32_t split_axis,
                        int32_t oblique_num_features,
                        int32_t use_cuda,
                        int32_t gpu_device_id,
                        uint64_t seed,
                        int32_t num_threads,
                        std::unique_ptr<IsolationForestModel>* out_model);

void FitIsolationForestEx(const float* data_row_major,
                          int64_t nrow,
                          int32_t ncol,
                          int32_t num_trees,
                          int32_t max_samples,
                          int32_t max_depth,
                          int32_t min_samples_leaf,
                          int32_t split_axis,
                          int32_t oblique_num_features,
                          int32_t max_features,
                          int32_t bootstrap,
                          int32_t use_cuda,
                          int32_t gpu_device_id,
                          uint64_t seed,
                          int32_t num_threads,
                          std::unique_ptr<IsolationForestModel>* out_model);

void ScoreIsolationForest(const IsolationForestModel& model,
                          const float* data_row_major,
                          int64_t nrow,
                          int32_t ncol,
                          int32_t use_cuda,
                          int32_t num_threads,
                          double* out_scores);

/*!
 * \brief Compute the scikit-learn decision offset from anomaly scores and contamination rate.
 *
 * Returns the ``100 * contamination`` percentile of negated anomaly scores ``-scores`` using
 * linear interpolation, matching ``np.percentile(-scores, 100 * contamination)``.
 */
double ComputeIsolationForestOffset(const double* anomaly_scores,
                                    int64_t nrow,
                                    double contamination);

/*!
 * \brief Compute the exact byte length of the native FLIF binary representation for \p model.
 */
size_t ComputeIsolationForestSerializedBytes(const IsolationForestModel& model);

/*!
 * \brief Serialize a fitted IsolationForestModel and its decision offset into the native FLIF binary format.
 */
void SerializeIsolationForest(const IsolationForestModel& model,
                              double offset,
                              std::string* out_bytes);

/*!
 * \brief Deserialize an IsolationForestModel and its decision offset from a native FLIF binary buffer.
 *        All header fields, array bounds, finite values, and tree DAG acyclicity are strictly validated.
 */
void DeserializeIsolationForest(const char* buffer,
                                size_t buffer_len,
                                int32_t gpu_device_id,
                                std::unique_ptr<IsolationForestModel>* out_model,
                                double* out_offset);

/*! \brief Save a fitted IsolationForestModel and decision offset to a native FLIF binary file. */
void SaveIsolationForestToFile(const IsolationForestModel& model,
                               double offset,
                               const char* filename);

/*! \brief Load an IsolationForestModel and decision offset from a native FLIF binary file. */
void LoadIsolationForestFromFile(const char* filename,
                                 int32_t gpu_device_id,
                                 std::unique_ptr<IsolationForestModel>* out_model,
                                 double* out_offset);

#ifdef USE_CUDA
void FitIsolationForestCUDA(const float* data_row_major,
                            int64_t nrow,
                            const int32_t* sample_rows,
                            const int32_t* tree_features,
                            int32_t eff_max_features,
                            IsolationForestModel* model);

void SyncIsolationForestToHostCUDA(const IsolationForestModel& model);

void ScoreIsolationForestCUDA(const IsolationForestModel& model,
                              const float* data_row_major,
                              int64_t nrow,
                              double* out_scores);
#endif  // USE_CUDA

#ifdef USE_METAL
bool CanFitIsolationForestMetal(int64_t nrow,
                                int32_t ncol,
                                int32_t num_trees,
                                int32_t stride_nodes,
                                int32_t effective_samples,
                                int32_t max_depth,
                                int32_t split_axis,
                                int32_t oblique_num_features);

void FitIsolationForestMetal(const float* data_row_major,
                             int64_t nrow,
                             const int32_t* sample_rows,
                             const int32_t* tree_features,
                             int32_t eff_max_features,
                             int32_t num_threads,
                             IsolationForestModel* model);

void SyncIsolationForestToHostMetal(const IsolationForestModel& model);

void UploadIsolationForestMetal(const IsolationForestModel& model);

void ScoreIsolationForestMetal(const IsolationForestModel& model,
                               const float* data_row_major,
                               int64_t nrow,
                               double* out_scores);
#endif  // USE_METAL

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_ISOLATION_FOREST_H_
