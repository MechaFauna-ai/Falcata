/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_PREDICT_DEVICE_ROUTER_HPP_
#define FALCATA_SRC_BOOSTING_PREDICT_DEVICE_ROUTER_HPP_

#include <Falcata/c_api.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_set>

namespace Falcata {

struct AutoCudaCostParams {
  double cpu_s_per_split = 11e-9;
  double cpu_s_per_value = 3e-9;
  double gpu_load_s = 0.07;
  double gpu_pack_s_per_tree = 10e-6;
  double gpu_call_s = 0.003;
  double gpu_copy_bytes_per_s = 10e9;
  double gpu_splits_per_s = 1e11;
  double margin = 1.3;
  double max_buffer_bytes = static_cast<double>(256 << 20);
  double max_free_fraction = 0.1;

  static AutoCudaCostParams FromArrayOrDefault(const double* overrides) {
    AutoCudaCostParams p;
    if (overrides != nullptr) {
      for (int i = 0; i < 10; ++i) {
        if (std::isnan(overrides[i])) {
          Log::Fatal("FLC_BoosterChoosePredictDevice: cost_overrides[%d] must not be NaN", i);
        }
      }
      p.cpu_s_per_split = overrides[0];
      p.cpu_s_per_value = overrides[1];
      p.gpu_load_s = overrides[2];
      p.gpu_pack_s_per_tree = overrides[3];
      p.gpu_call_s = overrides[4];
      p.gpu_copy_bytes_per_s = overrides[5];
      p.gpu_splits_per_s = overrides[6];
      p.margin = overrides[7];
      p.max_buffer_bytes = overrides[8];
      p.max_free_fraction = overrides[9];
      if (!std::isfinite(p.cpu_s_per_split) || p.cpu_s_per_split < 0.0 ||
          !std::isfinite(p.cpu_s_per_value) || p.cpu_s_per_value < 0.0 ||
          !std::isfinite(p.gpu_load_s) || p.gpu_load_s < 0.0 ||
          !std::isfinite(p.gpu_pack_s_per_tree) || p.gpu_pack_s_per_tree < 0.0 ||
          !std::isfinite(p.gpu_call_s) || p.gpu_call_s < 0.0) {
        Log::Fatal("FLC_BoosterChoosePredictDevice: cost time constants must be finite and >= 0");
      }
      if (!std::isfinite(p.gpu_copy_bytes_per_s) || p.gpu_copy_bytes_per_s <= 0.0 ||
          !std::isfinite(p.gpu_splits_per_s) || p.gpu_splits_per_s <= 0.0) {
        Log::Fatal("FLC_BoosterChoosePredictDevice: GPU throughput constants must be finite and > 0");
      }
      if (p.margin < 0.0 || p.max_buffer_bytes < 0.0 || p.max_free_fraction < 0.0) {
        Log::Fatal("FLC_BoosterChoosePredictDevice: margin, max_buffer_bytes, and max_free_fraction must be >= 0");
      }
    }
    return p;
  }
};

inline int ResolveEffectiveCpuPredictThreads(int requested_threads) {
  int threads = 1;
  if (requested_threads > 0) {
    threads = requested_threads;
  } else {
#ifdef _OPENMP
    threads = omp_get_max_threads();
#else
    threads = 1;
#endif
  }
  if (FLC_MAX_NUM_THREADS > 0 && threads > FLC_MAX_NUM_THREADS) {
    threads = FLC_MAX_NUM_THREADS;
  }
  return std::max(1, threads);
}

struct AutoCudaEstimate {
  bool use_cuda = false;
  double cpu_s = 0.0;
  double cuda_s = 0.0;
  double buffer_bytes = 0.0;
  double free_device_bytes = -1.0;
  bool fits = false;
  int probe_stage = 0;  // 0 = buffer cap, 1 = host splits only, 2 = CUDA device queried
};

inline AutoCudaEstimate EvaluateAutoCudaCost(int64_t nrow,
                                             int32_t ncol,
                                             int in_itemsize,
                                             int64_t out_bytes_per_row,
                                             double splits_per_row,
                                             double free_device_bytes,
                                             int32_t num_trees,
                                             bool packed,
                                             bool loaded,
                                             int threads,
                                             const AutoCudaCostParams& c) {
  AutoCudaEstimate est;
  const double nrows_d = static_cast<double>(nrow);
  const double splits = nrows_d * splits_per_row;
  const int eff_threads = std::max(1, static_cast<int>(std::min<int64_t>(threads, nrow)));
  est.cpu_s = (splits * c.cpu_s_per_split + nrows_d * static_cast<double>(ncol) * c.cpu_s_per_value) /
              static_cast<double>(eff_threads);
  est.buffer_bytes = nrows_d * (static_cast<double>(ncol) * static_cast<double>(in_itemsize) +
                                static_cast<double>(out_bytes_per_row));
  est.cuda_s = (loaded ? 0.0 : c.gpu_load_s) +
               (packed ? 0.0 : static_cast<double>(num_trees) * c.gpu_pack_s_per_tree) +
               c.gpu_call_s +
               est.buffer_bytes / c.gpu_copy_bytes_per_s +
               splits / c.gpu_splits_per_s;
  est.free_device_bytes = free_device_bytes;
  est.fits = (est.buffer_bytes <= c.max_buffer_bytes) &&
             (est.buffer_bytes <= c.max_free_fraction * free_device_bytes);
  const bool faster = (est.cuda_s * c.margin) < est.cpu_s;
  est.use_cuda = est.fits && faster;
  return est;
}

class CudaPredictorLoadedTracker {
 public:
  static CudaPredictorLoadedTracker& Instance() {
    static auto* inst = new CudaPredictorLoadedTracker();
    return *inst;
  }

  bool IsLoaded(int gpu_device_id) {
    std::lock_guard<std::mutex> lock(mu_);
    return loaded_.find(gpu_device_id) != loaded_.end();
  }

  void MarkLoaded(int raw_device_id, int active_device_id = -1) {
    std::lock_guard<std::mutex> lock(mu_);
    loaded_.insert(raw_device_id);
    if (active_device_id >= 0) {
      if (raw_device_id < 0) {
        loaded_.insert(active_device_id);
        loaded_.insert(-1);
      } else if (raw_device_id == active_device_id) {
        loaded_.insert(-1);
      }
    }
  }

 private:
  std::mutex mu_;
  std::unordered_set<int> loaded_;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_PREDICT_DEVICE_ROUTER_HPP_
