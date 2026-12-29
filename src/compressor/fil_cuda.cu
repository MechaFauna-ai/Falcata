/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * cuML FIL-style GPU Forest Inference Compiler:
 *   - 16-byte BFS-ordered cache-aligned GPU nodes (4 nodes / 64B cache line)
 *   - Shared-memory feature row caching per threadblock (eliminates repeated global X reads)
 *   - Adaptive dispatch: warp-cooperative multi-thread-per-row for small batches (latency),
 *     1-thread-per-row with 4-tree ILP unrolling for large batches (throughput)
 */
#ifdef USE_CUDA

#include <cuda_runtime.h>

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/objective_function.h>
#include <Falcata/tree.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "../boosting/gbdt.h"
#include "compilers.hpp"
#include "tree_access.hpp"

namespace Falcata {
namespace Compressor {

namespace {

constexpr uint32_t kFilLeafFlag = 0x80000000u;

inline float FloatThresholdBelowHost(double t) {
  if (std::isnan(t)) return std::numeric_limits<float>::quiet_NaN();
  if (t >= static_cast<double>(std::numeric_limits<float>::max())) {
    return std::numeric_limits<float>::infinity();
  }
  if (t < static_cast<double>(-std::numeric_limits<float>::max())) {
    return -std::numeric_limits<float>::infinity();
  }
  float f = static_cast<float>(t);
  if (static_cast<double>(f) > t) {
    f = std::nextafter(f, -std::numeric_limits<float>::infinity());
  }
  return f;
}

inline void CudaCheck(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    Log::Fatal("FIL CUDA error (%s): %s", msg, cudaGetErrorString(err));
  }
}

struct ScopedCudaDevice {
  int prev_device = -1;
  bool switched = false;

  ScopedCudaDevice(int target_device, bool fatal_on_err) {
    const cudaError_t gerr = cudaGetDevice(&prev_device);
    if (gerr != cudaSuccess) {
      prev_device = -1;
      if (fatal_on_err) {
        CudaCheck(gerr, "cudaGetDevice");
      }
      return;
    }
    if (prev_device != target_device) {
      const cudaError_t serr = cudaSetDevice(target_device);
      if (serr != cudaSuccess) {
        if (fatal_on_err) {
          CudaCheck(serr, "cudaSetDevice");
        }
        return;
      }
      switched = true;
    }
  }

  ~ScopedCudaDevice() {
    if (switched && prev_device >= 0) {
      cudaSetDevice(prev_device);
    }
  }
};

__device__ __forceinline__ double TraverseFilTree(const FilNode16* __restrict__ nodes,
                                                  const double* __restrict__ leaves,
                                                  int32_t idx,
                                                  const float* __restrict__ row) {
  for (;;) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(nodes + idx));
    const uint32_t feat_and_fl = raw.y;
    if (feat_and_fl & kFilLeafFlag) {
      return __ldg(leaves + static_cast<int32_t>(raw.z));
    }
    const float threshold = __uint_as_float(raw.x);
    const uint32_t feat = (feat_and_fl & ~kFilLeafFlag) >> 3;
    const uint32_t mt = (feat_and_fl >> 1) & 3u;
    const uint32_t dl = feat_and_fl & 1u;
    const float v = row[feat];
    int go_left;
    if (mt == 1u) {
      // MissingType::Zero: NaN or |v| <= kZeroThreshold (meta.h: kZeroThreshold = 1e-35f, exact in float32).
      constexpr float kZeroThresholdF32 = static_cast<float>(kZeroThreshold);
      static_assert(static_cast<double>(kZeroThresholdF32) == kZeroThreshold,
                    "kZeroThreshold must be exactly representable in float32");
      if (isnan(v) || (v >= -kZeroThresholdF32 && v <= kZeroThresholdF32)) {
        go_left = static_cast<int>(dl);
      } else {
        go_left = (v <= threshold) ? 1 : 0;
      }
    } else {
      // MissingType::NaN (and MissingType::None with effective dl folded at compile time).
      go_left = dl ? (!(v > threshold)) : (v <= threshold);
    }
    idx = go_left ? static_cast<int32_t>(raw.w) : static_cast<int32_t>(raw.z);
  }
}

// Throughput kernel: 1 thread per row with optional __shared__ row cache and 4-tree unrolling.
template <bool kUseSmem>
__global__ void FilThroughputKernel(const FilNode16* __restrict__ nodes,
                                    const int32_t* __restrict__ roots,
                                    const double* __restrict__ leaves,
                                    int num_trees,
                                    const float* __restrict__ X,
                                    int64_t num_rows,
                                    int num_cols,
                                    int num_features,
                                    double bias,
                                    double inv_avg,
                                    double sig_scale,
                                    int raw_score,
                                    double* __restrict__ out) {
  extern __shared__ float smem_x[];
  const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= num_rows) return;

  const float* g_row = X + r * static_cast<int64_t>(num_cols);
  const float* row = g_row;
  if (kUseSmem) {
    float* s_row = smem_x + threadIdx.x * num_features;
    for (int f = 0; f < num_features; ++f) {
      s_row[f] = g_row[f];
    }
    row = s_row;
  }

  double sum = bias;
  int t = 0;
  for (; t + 4 <= num_trees; t += 4) {
    int32_t i0 = __ldg(roots + t);
    int32_t i1 = __ldg(roots + t + 1);
    int32_t i2 = __ldg(roots + t + 2);
    int32_t i3 = __ldg(roots + t + 3);
    sum += TraverseFilTree(nodes, leaves, i0, row);
    sum += TraverseFilTree(nodes, leaves, i1, row);
    sum += TraverseFilTree(nodes, leaves, i2, row);
    sum += TraverseFilTree(nodes, leaves, i3, row);
  }
  for (; t < num_trees; ++t) {
    sum += TraverseFilTree(nodes, leaves, __ldg(roots + t), row);
  }

  if (!raw_score) {
    sum *= inv_avg;
    if (sig_scale > 0.0) {
      sum = 1.0 / (1.0 + exp(-sig_scale * sum));
    }
  }
  out[r] = sum;
}

// Low-latency warp-cooperative kernel (cuML FIL GROVE_PER_THREAD style):
// One 32-thread warp cooperates on a single row across all trees, reducing via __shfl_down_sync.
__global__ void FilLatencyWarpKernel(const FilNode16* __restrict__ nodes,
                                     const int32_t* __restrict__ roots,
                                     const double* __restrict__ leaves,
                                     int num_trees,
                                     const float* __restrict__ X,
                                     int64_t num_rows,
                                     int num_cols,
                                     double bias,
                                     double inv_avg,
                                     double sig_scale,
                                     int raw_score,
                                     double* __restrict__ out) {
  const int lane = threadIdx.x & 31;
  const int warp_in_block = threadIdx.x >> 5;
  const int warps_per_block = blockDim.x >> 5;
  const int64_t r = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;
  if (r >= num_rows) return;

  const float* row = X + r * static_cast<int64_t>(num_cols);
  double partial = 0.0;
  for (int t = lane; t < num_trees; t += 32) {
    partial += TraverseFilTree(nodes, leaves, __ldg(roots + t), row);
  }
  // Warp reduction
  for (int offset = 16; offset > 0; offset >>= 1) {
    partial += __shfl_down_sync(0xFFFFFFFFu, partial, offset);
  }
  if (lane == 0) {
    double sum = partial + bias;
    if (!raw_score) {
      sum *= inv_avg;
      if (sig_scale > 0.0) {
        sum = 1.0 / (1.0 + exp(-sig_scale * sum));
      }
    }
    out[r] = sum;
  }
}

void LaunchFilKernel(const FilNode16* d_nodes,
                     const int32_t* d_roots,
                     const double* d_leaves,
                     int num_trees,
                     const float* d_in,
                     int64_t num_rows,
                     int num_cols,
                     int num_features,
                     double bias,
                     double inv_avg,
                     double sig_scale,
                     int raw_score,
                     double* d_out) {
  if (num_rows <= 2048 && num_trees >= 32) {
    // Low-latency warp-cooperative mode: 1 warp (32 threads) per row, 4 warps/block.
    const int threads = 128;
    const int warps_per_block = threads / 32;
    const int blocks = static_cast<int>((num_rows + warps_per_block - 1) / warps_per_block);
    FilLatencyWarpKernel<<<blocks, threads>>>(
        d_nodes, d_roots, d_leaves, num_trees, d_in, num_rows, num_cols,
        bias, inv_avg, sig_scale, raw_score, d_out);
  } else {
    const int threads = 128;
    const int blocks = static_cast<int>((num_rows + threads - 1) / threads);
    const size_t smem_bytes = static_cast<size_t>(threads) * static_cast<size_t>(num_features) * sizeof(float);
    if (num_features > 0 && smem_bytes <= 32768) {
      FilThroughputKernel<true><<<blocks, threads, smem_bytes>>>(
          d_nodes, d_roots, d_leaves, num_trees, d_in, num_rows, num_cols, num_features,
          bias, inv_avg, sig_scale, raw_score, d_out);
    } else {
      FilThroughputKernel<false><<<blocks, threads>>>(
          d_nodes, d_roots, d_leaves, num_trees, d_in, num_rows, num_cols, num_features,
          bias, inv_avg, sig_scale, raw_score, d_out);
    }
  }
}

}  // namespace

FilGpuModel::FilGpuModel() = default;

FilGpuModel::~FilGpuModel() {
  if (d_nodes_ != nullptr || d_roots_ != nullptr || d_leaves_ != nullptr ||
      d_in_ != nullptr || d_out_ != nullptr) {
    ScopedCudaDevice dev_guard(device_id_, false);
    if (d_nodes_ != nullptr) cudaFree(d_nodes_);
    if (d_roots_ != nullptr) cudaFree(d_roots_);
    if (d_leaves_ != nullptr) cudaFree(d_leaves_);
    if (d_in_ != nullptr) cudaFree(d_in_);
    if (d_out_ != nullptr) cudaFree(d_out_);
  }
}

std::unique_ptr<FilGpuModel> CompileFilGpu(const GBDT& gbdt, FilStats* out_stats) {
  const auto t0 = std::chrono::steady_clock::now();
  if (GBDTAccess::IsLinear(gbdt)) {
    Log::Fatal("FIL GPU compiler does not support linear_tree models.");
  }
  if (GBDTAccess::NumTreePerIteration(gbdt) != 1 || GBDTAccess::LeafValueDim(gbdt) != 1) {
    Log::Fatal("FIL GPU compiler currently supports single-output scalar models.");
  }

  const auto& models = GBDTAccess::Models(gbdt);
  const int T = static_cast<int>(models.size());
  const int num_features = std::max(0, GBDTAccess::MaxFeatureIdx(gbdt) + 1);

  auto model = std::unique_ptr<FilGpuModel>(new FilGpuModel());
  CudaCheck(cudaGetDevice(&model->device_id_), "cudaGetDevice");
  model->num_features_ = num_features;
  model->embedded_transform_.InitFromBoosting(gbdt, num_features);
  model->average_divisor_ = (GBDTAccess::AverageOutput(gbdt) && T > 0) ? static_cast<double>(T) : 1.0;
  if (GBDTAccess::Objective(gbdt) != nullptr) {
    model->objective_str_ = GBDTAccess::Objective(gbdt)->ToString();
    model->objective_.reset(ObjectiveFunction::CreateObjectiveFunction(model->objective_str_));
    const auto desc = model->objective_->DescribeOutputTransform();
    if (desc.kind == ObjectiveFunction::OutputTransformKind::kSigmoid) {
      model->sigmoid_scale_ = desc.param;
    }
  }

  FilStats stats;
  stats.original_num_trees = T;
  stats.num_features = num_features;

  std::vector<FilNode16> h_nodes;
  std::vector<int32_t> h_roots;
  std::vector<double> h_leaves;

  for (int t = 0; t < T; ++t) {
    const Tree& tree = *models[static_cast<size_t>(t)];
    if (TreeAccess::NumCat(tree) > 0 || TreeAccess::NumOblique(tree) > 0) {
      Log::Fatal("FIL GPU compiler does not support categorical or oblique splits (tree %d).", t);
    }
    const int nl = TreeAccess::NumLeaves(tree);
    const int ni = std::max(0, nl - 1);
    stats.original_num_leaves += nl;
    stats.original_num_nodes += nl + ni;
    stats.original_max_depth = std::max(stats.original_max_depth, TreeAccess::ComputeTreeDepth(tree));

    if (nl <= 1) {
      model->constant_bias_ += TreeAccess::LeafValues(tree)[0];
      continue;
    }

    // BFS-ordered layout so upper tree levels sit in GPU L1/L2 cache lines.
    const int32_t base_node = static_cast<int32_t>(h_nodes.size());
    h_roots.push_back(base_node);
    std::vector<int> queue;
    queue.push_back(0);
    for (size_t qi = 0; qi < queue.size(); ++qi) {
      const int nid = queue[qi];
      FilNode16 fn;
      if (nid < 0) {
        const int32_t lidx = static_cast<int32_t>(h_leaves.size());
        h_leaves.push_back(TreeAccess::LeafValues(tree)[static_cast<size_t>(~nid)]);
        fn.threshold = 0.0f;
        fn.feat_and_fl = kFilLeafFlag;
        fn.child[0] = lidx;
        fn.child[1] = lidx;
      } else {
        const int f = TreeAccess::SplitFeature(tree)[static_cast<size_t>(nid)];
        if (f < 0 || f >= (1 << 28)) {
          Log::Fatal("FIL GPU compiler: feature index %d out of range.", f);
        }
        const double thr_f64 = TreeAccess::Threshold(tree)[static_cast<size_t>(nid)];
        const int8_t dt = TreeAccess::DecisionType(tree)[static_cast<size_t>(nid)];
        const uint8_t mt = Tree::GetMissingType(dt);
        const bool def_left = (dt & kDefaultLeftMask) != 0;
        const uint32_t packed_mt = (mt == MissingType::Zero) ? 1u : 2u;
        const uint32_t eff_dl =
            ((mt == MissingType::None) ? (0.0 <= thr_f64) : def_left) ? 1u : 0u;
        fn.threshold = FloatThresholdBelowHost(thr_f64);
        fn.feat_and_fl = (static_cast<uint32_t>(f) << 3) | (packed_mt << 1) | eff_dl;
        const int32_t lc_pos = base_node + static_cast<int32_t>(queue.size());
        queue.push_back(TreeAccess::LeftChild(tree)[static_cast<size_t>(nid)]);
        const int32_t rc_pos = base_node + static_cast<int32_t>(queue.size());
        queue.push_back(TreeAccess::RightChild(tree)[static_cast<size_t>(nid)]);
        fn.child[0] = rc_pos;
        fn.child[1] = lc_pos;
      }
      h_nodes.push_back(fn);
    }
  }

  model->num_trees_ = static_cast<int>(h_roots.size());
  const size_t nodes_bytes = std::max<size_t>(1, h_nodes.size()) * sizeof(FilNode16);
  const size_t roots_bytes = std::max<size_t>(1, h_roots.size()) * sizeof(int32_t);
  const size_t leaves_bytes = std::max<size_t>(1, h_leaves.size()) * sizeof(double);

  CudaCheck(cudaMalloc(&model->d_nodes_, nodes_bytes), "malloc d_nodes");
  CudaCheck(cudaMalloc(&model->d_roots_, roots_bytes), "malloc d_roots");
  CudaCheck(cudaMalloc(&model->d_leaves_, leaves_bytes), "malloc d_leaves");
  if (!h_nodes.empty()) {
    CudaCheck(cudaMemcpy(model->d_nodes_, h_nodes.data(), h_nodes.size() * sizeof(FilNode16),
                         cudaMemcpyHostToDevice),
              "copy d_nodes");
  }
  if (!h_roots.empty()) {
    CudaCheck(cudaMemcpy(model->d_roots_, h_roots.data(), h_roots.size() * sizeof(int32_t),
                         cudaMemcpyHostToDevice),
              "copy d_roots");
  }
  if (!h_leaves.empty()) {
    CudaCheck(cudaMemcpy(model->d_leaves_, h_leaves.data(), h_leaves.size() * sizeof(double),
                         cudaMemcpyHostToDevice),
              "copy d_leaves");
  }

  stats.gpu_bytes = static_cast<int64_t>(nodes_bytes + roots_bytes + leaves_bytes);
  stats.compress_time_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  model->stats_ = stats;
  if (out_stats != nullptr) *out_stats = stats;
  return model;
}

void FilGpuModel::PredictFloat32(const float* host_data,
                                 int64_t num_rows,
                                 int num_cols,
                                 bool raw_score,
                                 double* host_out) const {
  if (num_rows <= 0) return;
  std::vector<float> expanded;
  if (embedded_transform_.ResolveAndValidate(num_cols, "FIL GPU predict")) {
    embedded_transform_.ExpandMatrixFloat(host_data, num_rows, num_cols, 0, &expanded);
    host_data = expanded.data();
    num_cols = num_features_;
  }
  std::lock_guard<std::mutex> lock(predict_mu_);
  ScopedCudaDevice dev_guard(device_id_, true);
  const size_t in_elems = static_cast<size_t>(num_rows) * static_cast<size_t>(num_cols);
  if (in_elems > d_in_cap_) {
    if (d_in_ != nullptr) {
      cudaFree(d_in_);
      d_in_ = nullptr;
      d_in_cap_ = 0;
    }
    CudaCheck(cudaMalloc(&d_in_, in_elems * sizeof(float)), "malloc d_in");
    d_in_cap_ = in_elems;
  }
  if (static_cast<size_t>(num_rows) > d_out_cap_) {
    if (d_out_ != nullptr) {
      cudaFree(d_out_);
      d_out_ = nullptr;
      d_out_cap_ = 0;
    }
    CudaCheck(cudaMalloc(&d_out_, static_cast<size_t>(num_rows) * sizeof(double)), "malloc d_out");
    d_out_cap_ = static_cast<size_t>(num_rows);
  }
  CudaCheck(cudaMemcpy(d_in_, host_data, in_elems * sizeof(float), cudaMemcpyHostToDevice), "H2D X");
  const bool need_host_obj =
      (!raw_score && objective_ != nullptr && sigmoid_scale_ == 0.0);
  LaunchFilKernel(d_nodes_, d_roots_, d_leaves_, num_trees_, d_in_, num_rows, num_cols,
                  num_features_, constant_bias_, 1.0 / average_divisor_, sigmoid_scale_,
                  (raw_score || need_host_obj) ? 1 : 0, d_out_);
  CudaCheck(cudaGetLastError(), "FIL kernel launch");
  CudaCheck(cudaMemcpy(host_out, d_out_, static_cast<size_t>(num_rows) * sizeof(double),
                       cudaMemcpyDeviceToHost),
            "D2H out");
  if (need_host_obj) {
    const double inv_avg = 1.0 / average_divisor_;
    for (int64_t r = 0; r < num_rows; ++r) {
      double s = host_out[r] * inv_avg;
      double c = 0.0;
      objective_->ConvertOutput(&s, &c);
      host_out[r] = c;
    }
  }
}

double FilGpuModel::BenchmarkDeviceKernelMs(const float* host_data,
                                            int64_t num_rows,
                                            int num_cols,
                                            bool raw_score,
                                            int repeats,
                                            double* host_out) const {
  if (num_rows <= 0) return 0.0;
  std::vector<float> expanded;
  if (embedded_transform_.ResolveAndValidate(num_cols, "FIL GPU benchmark")) {
    embedded_transform_.ExpandMatrixFloat(host_data, num_rows, num_cols, 0, &expanded);
    host_data = expanded.data();
    num_cols = num_features_;
  }
  std::lock_guard<std::mutex> lock(predict_mu_);
  ScopedCudaDevice dev_guard(device_id_, true);
  const size_t in_elems = static_cast<size_t>(num_rows) * static_cast<size_t>(num_cols);
  if (in_elems > d_in_cap_) {
    if (d_in_ != nullptr) {
      cudaFree(d_in_);
      d_in_ = nullptr;
      d_in_cap_ = 0;
    }
    CudaCheck(cudaMalloc(&d_in_, in_elems * sizeof(float)), "malloc d_in");
    d_in_cap_ = in_elems;
  }
  if (static_cast<size_t>(num_rows) > d_out_cap_) {
    if (d_out_ != nullptr) {
      cudaFree(d_out_);
      d_out_ = nullptr;
      d_out_cap_ = 0;
    }
    CudaCheck(cudaMalloc(&d_out_, static_cast<size_t>(num_rows) * sizeof(double)), "malloc d_out");
    d_out_cap_ = static_cast<size_t>(num_rows);
  }
  CudaCheck(cudaMemcpy(d_in_, host_data, in_elems * sizeof(float), cudaMemcpyHostToDevice), "H2D X");
  const bool need_host_obj =
      (!raw_score && objective_ != nullptr && sigmoid_scale_ == 0.0);
  const int kernel_raw = (raw_score || need_host_obj) ? 1 : 0;
  // Warmup
  for (int w = 0; w < 3; ++w) {
    LaunchFilKernel(d_nodes_, d_roots_, d_leaves_, num_trees_, d_in_, num_rows, num_cols,
                    num_features_, constant_bias_, 1.0 / average_divisor_, sigmoid_scale_,
                    kernel_raw, d_out_);
  }
  CudaCheck(Falcata::SynchronizeCUDADeviceNoThrow(), "warmup sync");

  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  cudaEventRecord(ev0);
  const int nrep = std::max(1, repeats);
  for (int i = 0; i < nrep; ++i) {
    LaunchFilKernel(d_nodes_, d_roots_, d_leaves_, num_trees_, d_in_, num_rows, num_cols,
                    num_features_, constant_bias_, 1.0 / average_divisor_, sigmoid_scale_,
                    kernel_raw, d_out_);
  }
  cudaEventRecord(ev1);
  cudaEventSynchronize(ev1);
  float total_ms = 0.0f;
  cudaEventElapsedTime(&total_ms, ev0, ev1);
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);

  if (host_out != nullptr) {
    CudaCheck(cudaMemcpy(host_out, d_out_, static_cast<size_t>(num_rows) * sizeof(double),
                         cudaMemcpyDeviceToHost),
              "D2H out");
    if (need_host_obj) {
      const double inv_avg = 1.0 / average_divisor_;
      for (int64_t r = 0; r < num_rows; ++r) {
        double s = host_out[r] * inv_avg;
        double c = 0.0;
        objective_->ConvertOutput(&s, &c);
        host_out[r] = c;
      }
    }
  }
  return static_cast<double>(total_ms) / static_cast<double>(nrep);
}

}  // namespace Compressor
}  // namespace Falcata

#endif  // USE_CUDA
