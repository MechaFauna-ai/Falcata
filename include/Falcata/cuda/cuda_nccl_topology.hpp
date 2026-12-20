/*!
 * Copyright (c) 2023-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2023-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifndef FALCATA_INCLUDE_FALCATA_CUDA_CUDA_NCCL_TOPOLOGY_HPP_
#define FALCATA_INCLUDE_FALCATA_CUDA_CUDA_NCCL_TOPOLOGY_HPP_

#ifdef USE_CUDA

#include <nccl.h>

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/network.h>
#include <Falcata/utils/common.h>

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <Falcata/cuda/nccl_shim.hpp>

namespace Falcata {

class NCCLTopology {
 public:
  // the gpu_device_id default: no master was requested, so this class picks one
  static constexpr int kNoMasterGPUChosen = -1;

  NCCLTopology(const int master_gpu_device_id, const int num_gpu, const std::string& gpu_device_id_list, const data_size_t global_num_data) {
    num_gpu_ = num_gpu;
    master_gpu_device_id_ = master_gpu_device_id;
    global_num_data_ = global_num_data;
    int max_num_gpu = 0;
    CUDASUCCESS_OR_FATAL(cudaGetDeviceCount(&max_num_gpu));
    if (gpu_device_id_list != std::string("")) {
      std::set<int> gpu_id_set;
      std::vector<std::string> gpu_list_str = Common::Split(gpu_device_id_list.c_str(), ",");
      for (const auto& gpu_str : gpu_list_str) {
        int gpu_id = 0;
        Common::Atoi<int>(gpu_str.c_str(), &gpu_id);
        if (gpu_id < 0 || gpu_id >= max_num_gpu) {
          Log::Warning("Invalid GPU device ID %d in gpu_device_list is ignored.", gpu_id);
        } else {
          gpu_id_set.insert(gpu_id);
        }
      }
      for (const int gpu_id : gpu_id_set) {
        gpu_list_.push_back(gpu_id);
      }
    }
    if (!gpu_list_.empty() && num_gpu_ != static_cast<int>(gpu_list_.size())) {
      Log::Warning("num_gpu = %d is different from the number of valid device IDs in gpu_device_list (%d), using %d GPUs instead.", \
                  num_gpu_, static_cast<int>(gpu_list_.size()), static_cast<int>(gpu_list_.size()));
      num_gpu_ = static_cast<int>(gpu_list_.size());
    }

    if (!gpu_list_.empty()) {
      bool check_master_gpu = false;
      for (int i = 0; i < static_cast<int>(gpu_list_.size()); ++i) {
        const int gpu_id = gpu_list_[i];
        if (gpu_id == master_gpu_device_id_) {
          check_master_gpu = true;
          master_gpu_index_ = i;
          break;
        }
      }
      if (!check_master_gpu) {
        // gpu_device_id is -1 unless the user picks a master: then the first
        // listed device is the master, and that is not worth a warning. Only
        // an explicitly chosen device missing from the list is.
        if (master_gpu_device_id_ != kNoMasterGPUChosen) {
          Log::Warning("Master GPU index not in gpu_device_list. Using %d as the master GPU instead.", gpu_list_[0]);
        }
        master_gpu_device_id_ = gpu_list_[0];
        master_gpu_index_ = 0;
      }
    } else {
      if (num_gpu_ <= 0) {
        num_gpu_ = 1;
      } else if (num_gpu_ > max_num_gpu) {
        Log::Warning("Only %d GPUs available, using num_gpu = %d.", max_num_gpu, max_num_gpu);
        num_gpu_ = max_num_gpu;
      }
      if (master_gpu_device_id_ == kNoMasterGPUChosen) {
        // the documented default: "the default device", i.e. device 0.
        master_gpu_device_id_ = 0;
        master_gpu_index_ = 0;
      } else if (master_gpu_device_id_ < 0 || master_gpu_device_id_ >= num_gpu_) {
        Log::Warning("Invalid gpu_device_id = %d for master GPU index, using gpu_device_id = 0 instead.", master_gpu_device_id_);
        master_gpu_device_id_ = 0;
        master_gpu_index_ = 0;
      } else {
        master_gpu_index_ = master_gpu_device_id_;
      }
      for (int i = 0; i < num_gpu_; ++i) {
        gpu_list_.push_back(i);
      }
    }
    CHECK_GE(master_gpu_index_, 0);
    CHECK_LT(master_gpu_index_, num_gpu_);
    CHECK_EQ(gpu_list_[static_cast<size_t>(master_gpu_index_)], master_gpu_device_id_);

    Log::Info("Using GPU devices %s, and local master GPU device %d.", Common::Join<int>(gpu_list_, ",").c_str(), master_gpu_device_id_);

    const int num_threads = OMP_NUM_THREADS();
    if (num_gpu_ > num_threads) {
      Log::Fatal("Number of GPUs %d is greater than the number of threads %d. Please use more threads.", num_gpu_, num_threads);
    }
  }

  NCCLTopology(const NCCLTopology&) = delete;
  NCCLTopology& operator=(const NCCLTopology&) = delete;

  ~NCCLTopology() {
    StopWorkers();
  }

  void InitNCCL() {
    // NCCL's P2P/direct-pointer transport previously deadlocked this trainer
    // on 2x A100-SXM4 with two ranks driven as threads of one process (while
    // NCCL_P2P_DISABLE=1 and non-P2P GeForce pairs trained fine). The
    // blocking-stream, stream-0, and ephemeral-stream NCCL root causes have
    // since been fixed (persistent non-blocking streams + explicit cross-stream
    // events), so NCCL_P2P_DISABLE=0 is ready for 2xGPU re-verification; keep
    // the safe default guard until 2xGPU P2P hardware verification completes.
    if (std::getenv("NCCL_P2P_DISABLE") == nullptr) {
      Log::Warning(
          "multi-GPU: setting NCCL_P2P_DISABLE=1 by default until 2xGPU P2P "
          "transport is re-verified; host-staged transport is correct and is "
          "what the verified runs use. Export NCCL_P2P_DISABLE=0 to override.");
      // 0 = do not overwrite an existing value
      setenv("NCCL_P2P_DISABLE", "1", 0);
    }
    nccl_gpu_rank_.resize(num_gpu_, -1);
    nccl_communicators_.resize(num_gpu_);
    ncclUniqueId nccl_unique_id;
    if (Network::num_machines() == 1 || Network::rank() == 0) {
      NCCLCHECK(ncclGetUniqueId(&nccl_unique_id));
    }
    if (Network::num_machines() > 1) {
      std::vector<ncclUniqueId> output_buffer(Network::num_machines());
      Network::Allgather(
        reinterpret_cast<char*>(&nccl_unique_id),
        sizeof(ncclUniqueId) / sizeof(char),
        reinterpret_cast<char*>(output_buffer.data()));
      if (Network::rank() > 0) {
        nccl_unique_id = output_buffer[0];
      }
    }

    if (Network::num_machines() > 1) {
      node_rank_offset_.resize(Network::num_machines() + 1, 0);
      Network::Allgather(
        reinterpret_cast<char*>(&num_gpu_),
        sizeof(int) / sizeof(char),
        reinterpret_cast<char*>(node_rank_offset_.data() + 1));
      for (int rank = 1; rank < Network::num_machines() + 1; ++rank) {
        node_rank_offset_[rank] += node_rank_offset_[rank - 1];
      }
      CHECK_EQ(node_rank_offset_[Network::rank() + 1] - node_rank_offset_[Network::rank()], num_gpu_);
      NCCLCHECK(ncclGroupStart());
      for (int gpu_index = 0; gpu_index < num_gpu_; ++gpu_index) {
        SetCUDADevice(gpu_list_[gpu_index], __FILE__, __LINE__);
        nccl_gpu_rank_[gpu_index] = gpu_index + node_rank_offset_[Network::rank()];
        NCCLCHECK(ncclCommInitRank(&nccl_communicators_[gpu_index], node_rank_offset_.back(), nccl_unique_id, nccl_gpu_rank_[gpu_index]));
      }
      NCCLCHECK(ncclGroupEnd());
    } else {
      NCCLCHECK(ncclGroupStart());
      for (int gpu_index = 0; gpu_index < num_gpu_; ++gpu_index) {
        SetCUDADevice(gpu_list_[gpu_index], __FILE__, __LINE__);
        nccl_gpu_rank_[gpu_index] = gpu_index;
        NCCLCHECK(ncclCommInitRank(&nccl_communicators_[gpu_index], num_gpu_, nccl_unique_id, gpu_index));
      }
      NCCLCHECK(ncclGroupEnd());
    }

    // return to master gpu device
    CUDASUCCESS_OR_FATAL(cudaSetDevice(master_gpu_device_id_));
  }

  template <typename ARG_T, typename RET_T>
  void RunPerDevice(const std::vector<std::unique_ptr<ARG_T>>& objs, const std::function<RET_T(ARG_T*)>& func) {
    #pragma omp parallel for schedule(static) num_threads(num_gpu_)
    for (int i = 0; i < num_gpu_; ++i) {
      CUDASUCCESS_OR_FATAL(cudaSetDevice(gpu_list_[i]));
      func(objs[i].get());
    }
    CUDASUCCESS_OR_FATAL(cudaSetDevice(master_gpu_device_id_));
  }

  template <typename RET_T>
  void InitPerDevice(std::vector<std::unique_ptr<RET_T>>* vec) {
    vec->resize(num_gpu_);
    #pragma omp parallel for schedule(static) num_threads(num_gpu_)
    for (int i = 0; i < num_gpu_; ++i) {
      CUDASUCCESS_OR_FATAL(cudaSetDevice(gpu_list_[i]));
      RET_T* nccl_info = new RET_T();
      nccl_info->SetNCCLInfo(nccl_communicators_[i], nccl_gpu_rank_[i], i, gpu_list_[i], global_num_data_);
      vec->operator[](i).reset(nccl_info);
    }
    CUDASUCCESS_OR_FATAL(cudaSetDevice(master_gpu_device_id_));
  }

  template <typename ARG_T>
  void DispatchPerDevice(std::vector<std::unique_ptr<ARG_T>>* objs, const std::function<void(ARG_T*)>& func) {
    CHECK_NOTNULL(objs);
    CHECK_GE(static_cast<int>(objs->size()), num_gpu_);
    if (num_gpu_ <= 0) {
      return;
    }
    if (ActiveWorkerTopology() == this) {
      Log::Fatal("NCCLTopology::DispatchPerDevice cannot be called reentrantly from a worker thread.");
    }
    if (nccl_aborted_) {
      Log::Fatal("NCCLTopology: communicators were aborted after a prior worker error; cannot dispatch further work.");
    }
    EnsureWorkersStarted();
    struct TaskCtx {
      std::vector<std::unique_ptr<ARG_T>>* objs;
      const std::function<void(ARG_T*)>* func;
    };
    TaskCtx ctx{objs, &func};
    auto trampoline = [](void* raw_ctx, int rank_idx) {
      TaskCtx* task_ctx = static_cast<TaskCtx*>(raw_ctx);
      (*task_ctx->func)(task_ctx->objs->operator[](rank_idx).get());
    };

    {
      std::unique_lock<std::mutex> lock(worker_mutex_);
      std::fill(worker_exceptions_.begin(), worker_exceptions_.end(), nullptr);
      current_task_fn_ = trampoline;
      current_task_ctx_ = &ctx;
      workers_remaining_ = num_gpu_;
      ++worker_generation_;
      worker_cv_.notify_all();
      caller_cv_.wait(lock, [this]() { return workers_remaining_ == 0; });
      current_task_fn_ = nullptr;
      current_task_ctx_ = nullptr;
    }

    std::exception_ptr first_exception = nullptr;
    for (int i = 0; i < num_gpu_; ++i) {
      if (worker_exceptions_[i] != nullptr) {
        first_exception = worker_exceptions_[i];
        break;
      }
    }
    if (first_exception != nullptr) {
      // Best-effort restore of caller's master device without masking the worker exception.
      (void)cudaSetDevice(master_gpu_device_id_);
      std::rethrow_exception(first_exception);
    }
    CUDASUCCESS_OR_FATAL(cudaSetDevice(master_gpu_device_id_));
  }

  template <typename ARG_T, typename RET_T>
  void RunOnMasterDevice(const std::vector<std::unique_ptr<ARG_T>>& objs, const std::function<RET_T(ARG_T*)>& func) {
    CUDASUCCESS_OR_FATAL(cudaSetDevice(master_gpu_device_id_));
    func(objs[master_gpu_index_].get());
  }

  template <typename ARG_T, typename RET_T>
  void RunOnNonMasterDevice(const std::vector<std::unique_ptr<ARG_T>>& objs, const std::function<RET_T(ARG_T*)>& func) {
    for (int i = 0; i < num_gpu_; ++i) {
      if (i != master_gpu_index_) {
        CUDASUCCESS_OR_FATAL(cudaSetDevice(gpu_list_[i]));
        func(objs[i].get());
      }
    }
    CUDASUCCESS_OR_FATAL(cudaSetDevice(master_gpu_device_id_));
  }

  void SetErrorCallback(std::function<void()> cb) {
    std::lock_guard<std::mutex> lock(worker_mutex_);
    on_worker_error_ = std::move(cb);
  }

  int num_gpu() const { return num_gpu_; }

  int master_gpu_device_id() const { return master_gpu_device_id_; }

  const std::vector<int>& gpu_list() const { return gpu_list_; }

  ncclComm_t nccl_communicator(const int gpu_index) const {
    return nccl_communicators_[gpu_index];
  }

  bool nccl_aborted() const { return nccl_aborted_; }

 private:
  static const NCCLTopology*& ActiveWorkerTopology() {
    thread_local const NCCLTopology* active = nullptr;
    return active;
  }

  void AbortCommunicatorsOnce() noexcept {
    std::call_once(nccl_abort_once_, [this]() {
      for (ncclComm_t comm : nccl_communicators_) {
        if (comm != nullptr) {
          (void)ncclCommAbort(comm);
        }
      }
    });
  }
  void EnsureWorkersStarted() {
    if (!host_threads_.empty() || num_gpu_ <= 0) {
      return;
    }
    worker_stop_ = false;
    worker_generation_ = 0;
    workers_remaining_ = 0;
    worker_exceptions_.assign(static_cast<size_t>(num_gpu_), nullptr);
    host_threads_.reserve(static_cast<size_t>(num_gpu_));
    try {
      for (int i = 0; i < num_gpu_; ++i) {
        host_threads_.emplace_back(&NCCLTopology::WorkerLoop, this, i);
      }
    } catch (...) {
      StopWorkers();
      throw;
    }
  }

  void StopWorkers() {
    if (host_threads_.empty()) {
      return;
    }
    {
      std::lock_guard<std::mutex> lock(worker_mutex_);
      worker_stop_ = true;
      worker_cv_.notify_all();
    }
    for (auto& t : host_threads_) {
      if (t.joinable()) {
        t.join();
      }
    }
    host_threads_.clear();
  }

  void WorkerLoop(const int rank_idx) {
    const int device_id = gpu_list_[rank_idx];
    const cudaError_t init_err = cudaSetDevice(device_id);
    uint64_t last_generation = 0;
    while (true) {
      void (*task_fn)(void*, int) = nullptr;
      void* task_ctx = nullptr;
      {
        std::unique_lock<std::mutex> lock(worker_mutex_);
        worker_cv_.wait(lock, [this, last_generation]() {
          return worker_stop_ || worker_generation_ != last_generation;
        });
        if (worker_stop_) {
          return;
        }
        last_generation = worker_generation_;
        task_fn = current_task_fn_;
        task_ctx = current_task_ctx_;
      }

      std::exception_ptr ex = nullptr;
      try {
        if (init_err != cudaSuccess) {
          CUDASUCCESS_OR_FATAL(init_err);
        }
        int cur_device = -1;
        CUDASUCCESS_OR_FATAL(cudaGetDevice(&cur_device));
        if (cur_device != device_id) {
          CUDASUCCESS_OR_FATAL(cudaSetDevice(device_id));
        }
        struct ActiveTopologyGuard {
          const NCCLTopology* prev;
          explicit ActiveTopologyGuard(const NCCLTopology* cur) : prev(ActiveWorkerTopology()) {
            ActiveWorkerTopology() = cur;
          }
          ~ActiveTopologyGuard() { ActiveWorkerTopology() = prev; }
        } active_guard(this);
        task_fn(task_ctx, rank_idx);
      } catch (...) {
        ex = std::current_exception();
      }

      bool should_abort_nccl = false;
      std::function<void()> error_cb;
      {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        if (ex != nullptr) {
          worker_exceptions_[rank_idx] = ex;
          error_cb = on_worker_error_;
          if (!nccl_communicators_.empty()) {
            nccl_aborted_ = true;
            should_abort_nccl = true;
          }
        }
      }
      if (error_cb) {
        error_cb();
      }
      if (should_abort_nccl) {
        // Unblock peer ranks that may be waiting in an NCCL collective before
        // signaling completion so the caller cannot hang on workers_remaining_.
        AbortCommunicatorsOnce();
      }
      {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        if (--workers_remaining_ == 0) {
          caller_cv_.notify_one();
        }
      }
    }
  }

  int num_gpu_;
  int master_gpu_index_;
  int master_gpu_device_id_;
  std::vector<int> gpu_list_;
  data_size_t global_num_data_;

  std::vector<int> node_rank_offset_;
  std::vector<int> nccl_gpu_rank_;
  std::vector<ncclComm_t> nccl_communicators_;
  std::vector<std::thread> host_threads_;
  std::function<void()> on_worker_error_;

  std::mutex worker_mutex_;
  std::condition_variable worker_cv_;
  std::condition_variable caller_cv_;
  uint64_t worker_generation_ = 0;
  int workers_remaining_ = 0;
  bool worker_stop_ = false;
  bool nccl_aborted_ = false;
  std::once_flag nccl_abort_once_;
  void (*current_task_fn_)(void*, int) = nullptr;
  void* current_task_ctx_ = nullptr;
  std::vector<std::exception_ptr> worker_exceptions_;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_INCLUDE_FALCATA_CUDA_CUDA_NCCL_TOPOLOGY_HPP_
