/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Native Model Compilers for Falcata (#876):
 *   1. Native C codegen (Treelite / TL2cgen style) compiled via gcc/clang -O3 -march=native
 *   2. Direct LLVM IR codegen (lleaves style) compiled via clang -O3 -march=native -x ir
 *   3. Tensor/GEMM compilation (Hummingbird style, CPU BLAS & GPU CUDA)
 *   4. GPU Forest Inference Library (cuML FIL style, compact BFS nodes + smem row cache + warp-coop CUDA)
 */
#ifndef FALCATA_SRC_COMPRESSOR_COMPILERS_HPP_
#define FALCATA_SRC_COMPRESSOR_COMPILERS_HPP_

#include <cstdint>
#include <memory>
#ifdef USE_CUDA
#include <mutex>
#include "embedded_transform.hpp"
#endif
#include <string>
#include <vector>

namespace Falcata {

class GBDT;
class ObjectiveFunction;

namespace Compressor {

struct CodegenStats {
  int original_num_trees = 0;
  int original_num_nodes = 0;
  int original_num_leaves = 0;
  int original_max_depth = 0;
  int num_features = 0;
  int64_t source_bytes = 0;
  double emit_time_s = 0.0;
};

/*!
 * \brief Emit Treelite/TL2cgen-style optimized C source code for a GBDT Booster.
 */
std::string EmitTreeliteCSource(const GBDT& gbdt, CodegenStats* out_stats = nullptr);

/*!
 * \brief Emit lleaves-style direct SSA LLVM IR (.ll) for a GBDT Booster.
 */
std::string EmitLleavesLlvmIr(const GBDT& gbdt, CodegenStats* out_stats = nullptr);

/*!
 * \brief Export exact Hummingbird GEMM matrices (A feature gather, B thresholds,
 *        C path matrix, D bias thresholds, E leaf values) per tree block.
 */
struct HummingbirdBlock {
  int num_trees = 0;
  int num_internal = 0;
  int num_leaves = 0;
  std::vector<int32_t> feat_idx;      // [num_internal]
  std::vector<float> thresholds;      // [num_internal]
  std::vector<uint8_t> default_left;  // [num_internal]
  std::vector<float> c_matrix;        // [num_internal * num_leaves] row-major (+1 left, -1 right, 0 none)
  std::vector<float> d_bias;          // [num_leaves]
  std::vector<double> leaf_values;    // [num_leaves]
};

struct HummingbirdModelData {
  int num_features = 0;
  double average_divisor = 1.0;
  double constant_bias = 0.0;
  int32_t output_transform_kind = 0;  // ObjectiveFunction::OutputTransformKind
  double output_transform_param = 1.0;
  std::string objective_str;
  std::vector<HummingbirdBlock> blocks;
  CodegenStats stats;
};

HummingbirdModelData ExtractHummingbirdGemm(const GBDT& gbdt, int max_leaves_per_block = 1024);

struct TensorStats {
  int original_num_trees = 0;
  int original_num_nodes = 0;
  int original_num_leaves = 0;
  int original_max_depth = 0;
  int num_features = 0;
  int num_blocks = 0;
  int64_t matrix_bytes = 0;
  double compress_time_s = 0.0;
};

class TensorModel {
 public:
  TensorModel() = default;
  ~TensorModel() = default;

  void PredictFloat32(const float* data,
                      int64_t num_rows,
                      int num_cols,
                      bool raw_score,
                      int num_threads,
                      double* out) const;

  std::string Serialize() const;
  static std::unique_ptr<TensorModel> Deserialize(const char* data, size_t len, int batch_size = 4096);

  const TensorStats& stats() const { return stats_; }

 private:
  friend std::unique_ptr<TensorModel> CompileTensorModel(const GBDT& gbdt,
                                                         int max_leaves_per_block,
                                                         int batch_size,
                                                         TensorStats* out_stats);
  void BuildExecutionIndex();

  struct SparseBlockIndex {
    uint8_t has_zero_missing = 0;
    std::vector<int32_t> pos_offsets;  // [num_internal + 1]
    std::vector<int32_t> pos_cols;
    std::vector<int32_t> neg_offsets;  // [num_internal + 1]
    std::vector<int32_t> neg_cols;
  };

  HummingbirdModelData data_;
  std::vector<SparseBlockIndex> sparse_blocks_;
  int max_block_leaves_ = 0;
  int batch_size_ = 4096;
  TensorStats stats_;
};

std::unique_ptr<TensorModel> CompileTensorModel(const GBDT& gbdt,
                                                int max_leaves_per_block = 1024,
                                                int batch_size = 4096,
                                                TensorStats* out_stats = nullptr);

enum class NativeCompilerKind : int {
  kC = 0,
  kLlvm = 1,
};

struct NativeCompileStats {
  int original_num_trees = 0;
  int original_num_nodes = 0;
  int original_num_leaves = 0;
  int original_max_depth = 0;
  int num_features = 0;
  int64_t source_bytes = 0;
  int64_t so_bytes = 0;
  double emit_time_s = 0.0;
  double compile_time_s = 0.0;
  double total_time_s = 0.0;
  std::string compiler_used;
};

class CompiledNativeModel {
 public:
  CompiledNativeModel() = default;
  ~CompiledNativeModel();

  CompiledNativeModel(const CompiledNativeModel&) = delete;
  CompiledNativeModel& operator=(const CompiledNativeModel&) = delete;

  void PredictFloat32(const float* data,
                      int64_t num_rows,
                      int num_cols,
                      bool raw_score,
                      int num_threads,
                      double* out) const;

  const NativeCompileStats& stats() const { return stats_; }

 private:
  friend std::unique_ptr<CompiledNativeModel> CompileNativeModel(const GBDT& gbdt,
                                                                 NativeCompilerKind kind,
                                                                 int opt_level,
                                                                 const char* compiler_override,
                                                                 NativeCompileStats* out_stats);

  NativeCompilerKind kind_ = NativeCompilerKind::kC;
  int num_features_ = 0;
  void* dl_handle_ = nullptr;
  void* fn_ptr_ = nullptr;
  std::string temp_dir_;
  std::string src_path_;
  std::string so_path_;
  NativeCompileStats stats_;
};

std::unique_ptr<CompiledNativeModel> CompileNativeModel(const GBDT& gbdt,
                                                        NativeCompilerKind kind,
                                                        int opt_level = 2,
                                                        const char* compiler_override = nullptr,
                                                        NativeCompileStats* out_stats = nullptr);

// Compact 16-byte GPU FIL node (4 nodes per 64-byte cache line, BFS-ordered).
struct alignas(16) FilNode16 {
  float threshold;       // FloatThresholdBelow(double) for internal node
  uint32_t feat_and_fl;  // bit 31 = is_leaf, bit 0 = default_left, bits [2:1] = missing_type, bits [30:3] = feature
  int32_t child[2];      // internal: child[0]=right, child[1]=left; leaf: child[0]=leaf_idx
};
static_assert(sizeof(FilNode16) == 16, "FilNode16 must be 16 bytes");

struct FilStats {
  int original_num_trees = 0;
  int original_num_nodes = 0;
  int original_num_leaves = 0;
  int original_max_depth = 0;
  int num_features = 0;
  int64_t gpu_bytes = 0;
  double compress_time_s = 0.0;
};

class FilGpuModel {
 public:
  FilGpuModel();
  ~FilGpuModel();

  void PredictFloat32(const float* host_data,
                      int64_t num_rows,
                      int num_cols,
                      bool raw_score,
                      double* host_out) const;

  // Device-resident inference benchmark helper (zero H2D/D2H per call when data is already on GPU).
  double BenchmarkDeviceKernelMs(const float* host_data,
                                 int64_t num_rows,
                                 int num_cols,
                                 bool raw_score,
                                 int repeats,
                                 double* host_out) const;

  const FilStats& stats() const { return stats_; }

 private:
  friend std::unique_ptr<FilGpuModel> CompileFilGpu(const GBDT& gbdt, FilStats* out_stats);

  FilStats stats_;

#ifdef USE_CUDA
  int device_id_ = 0;
  int num_features_ = 0;
  int num_trees_ = 0;
  double average_divisor_ = 1.0;
  double constant_bias_ = 0.0;
  double sigmoid_scale_ = 0.0;  // > 0 for binary sigmoid
  std::string objective_str_;
  std::unique_ptr<ObjectiveFunction> objective_;
  EmbeddedFeatureTransform embedded_transform_;

  // Opaque device buffers (managed in fil_cuda.cu when USE_CUDA is defined).
  FilNode16* d_nodes_ = nullptr;
  int32_t* d_roots_ = nullptr;
  double* d_leaves_ = nullptr;
  // Reusable scratch device buffers guarded by predict_mu_ for thread-safe inference.
  mutable std::mutex predict_mu_;
  mutable float* d_in_ = nullptr;
  mutable size_t d_in_cap_ = 0;
  mutable double* d_out_ = nullptr;
  mutable size_t d_out_cap_ = 0;
#endif
};

std::unique_ptr<FilGpuModel> CompileFilGpu(const GBDT& gbdt, FilStats* out_stats = nullptr);

// Parallel OpenMP dispatch helper for LLVM-compiled range function pointers.
void RunLlvmRangeParallel(void* fn_ptr,
                          const float* data,
                          int64_t num_rows,
                          int num_cols,
                          int raw_score,
                          int num_threads,
                          double* out);

}  // namespace Compressor
}  // namespace Falcata

#endif  // FALCATA_SRC_COMPRESSOR_COMPILERS_HPP_
