/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_multiclass_trainer.hpp"

#include <Falcata/cuda/cuda_tree.hpp>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/falcata_plan.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "../../boosting/score_updater.hpp"
#include "../col_sampler.hpp"

namespace Falcata {

CUDAMulticlassTrainer::CUDAMulticlassTrainer(const Config* config, const Dataset* train_data,
                                             const bool is_constant_hessian, const bool boosting_on_gpu,
                                             TreeLearner* main_learner)
    : config_(config),
      train_data_(train_data),
      is_constant_hessian_(is_constant_hessian),
      boosting_on_gpu_(boosting_on_gpu) {
  CHECK(Supports(main_learner));
  CUDASingleGPUTreeLearner* main = static_cast<CUDASingleGPUTreeLearner*>(main_learner);
  SetCUDADevice(main->gpu_device_id(), __FILE__, __LINE__);
  main->PresizeLevelBuffers();
  main->EnableMulticlassStream();
  slots_.push_back(main);
  slot_trained_.push_back(true);
  slot_score_staging_.emplace_back();
  CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&grad_ready_event_, cudaEventDisableTiming));
  cudaEvent_t ev = nullptr;
  CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
  score_done_events_.push_back(ev);
}

CUDAMulticlassTrainer::~CUDAMulticlassTrainer() {
  if (!slots_.empty() && slots_[0] != nullptr) {
    const int target_device = slots_[0]->gpu_device_id();
    int cur_device = -1;
    bool on_target_device = false;
    const cudaError_t get_err = cudaGetDevice(&cur_device);
    if (get_err != cudaSuccess) {
      CUDA_CLEANUP_NOTHROW(get_err);
    } else if (cur_device == target_device) {
      on_target_device = true;
    } else {
      const cudaError_t set_err = cudaSetDevice(target_device);
      if (set_err == cudaSuccess) {
        on_target_device = true;
      } else {
        CUDA_CLEANUP_NOTHROW(set_err);
      }
    }
    if (on_target_device) {
      (void)SynchronizeCUDADeviceNoThrow();
    }
    for (auto& staging : slot_score_staging_) {
      staging.Release();
    }
    for (CUDASingleGPUTreeLearner* slot : slots_) {
      if (slot != nullptr) {
        slot->DisableMulticlassStreamNoThrow();
      }
    }
  }
  for (cudaEvent_t ev : score_done_events_) {
    if (ev != nullptr) {
      cudaEventDestroy(ev);
    }
  }
  if (grad_ready_event_ != nullptr) {
    cudaEventDestroy(grad_ready_event_);
  }
}

bool CUDAMulticlassTrainer::Supports(TreeLearner* learner) {
  auto* single = dynamic_cast<CUDASingleGPUTreeLearner*>(learner);
  return single != nullptr && single->MulticlassConcurrentSupported();
}

size_t CUDAMulticlassTrainer::Reserve(const size_t total) const {
  return std::max({size_t{1} << 30, total / 8, 2 * slot_tree_bytes_});
}

int CUDAMulticlassTrainer::EnsureSlots(const int wanted, const size_t extra_per_slot_bytes) {
  const int capped = std::min(wanted, kMaxConcurrentStreams);
  SetCUDADevice(slots_[0]->gpu_device_id(), __FILE__, __LINE__);
  const size_t est_slot_bytes = slots_[0]->EstimateMulticlassSlotBytes();
  while (num_slots() < capped && !memory_bound_) {
    size_t avail_before = 0, free_before = 0, total = 0;
    CUDASUCCESS_OR_FATAL(QueryAvailableGPUMemory(&avail_before, &total, &free_before));
    const size_t reserve = Reserve(total);
    const size_t init_est = slot_init_bytes_ > 0 ? slot_init_bytes_ : est_slot_bytes;
    const size_t tree_bytes = slot_tree_bytes_ > 0 ? slot_tree_bytes_ : init_est;
    size_t pending = 0;
    for (const bool trained : slot_trained_) {
      pending += trained ? 0 : tree_bytes;
    }
    const size_t next_slot_total = init_est + tree_bytes + extra_per_slot_bytes;
    if (avail_before < reserve + pending + next_slot_total) {
      memory_bound_ = true;
      break;
    }
    try {
      std::unique_ptr<TreeLearner> created(
          TreeLearner::CreateTreeLearner(config_->tree_learner, config_->device_type, config_, boosting_on_gpu_));
      CUDASingleGPUTreeLearner* slot = dynamic_cast<CUDASingleGPUTreeLearner*>(created.get());
      CHECK(slot != nullptr);
      slot->EnableMulticlassSlot(true, slots_[0]);
      const auto init_start = std::chrono::steady_clock::now();
      slot->Init(train_data_, is_constant_hessian_);
      slot->PresizeLevelBuffers();
      slot->EnableMulticlassStream();
      if (slots_[0]->mutable_col_sampler()->has_allowed_features()) {
        slot->SetAllowedFeatures(slots_[0]->mutable_col_sampler()->allowed_raw_mask());
      }
      size_t free_after = 0;
      CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&free_after, &total));
      const size_t init_bytes = free_before > free_after ? free_before - free_after : size_t{0};
      slot_init_bytes_ = std::max(slot_init_bytes_, init_bytes);
      if (FalcataDebug().diag) {
        fprintf(stderr, "[multiclass-diag] slot %d init %.1f ms, %.0f MiB, %.0f MiB free after\n", num_slots(),
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - init_start).count(),
                init_bytes / 1048576.0, free_after / 1048576.0);
      }
      cudaEvent_t ev = nullptr;
      CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
      score_done_events_.push_back(ev);
      slot_score_staging_.emplace_back();
      slots_.push_back(slot);
      slot_trained_.push_back(false);
      owned_.push_back(std::move(created));
    } catch (const std::exception&) {
      // Clear any sticky OOM status and cap concurrency at the slots already created.
      cudaGetLastError();
      memory_bound_ = true;
      break;
    }
  }
  return num_slots();
}

int CUDAMulticlassTrainer::EnsureDecoupledGradBuffers(const int needed_slots) {
  const size_t n_data = static_cast<size_t>(train_data_->num_data());
  const size_t pair_bytes = n_data * sizeof(score_t) * 2;
  int ready = 0;
  for (int w = 0; w < needed_slots; ++w) {
    if (w < static_cast<int>(slot_grads_.size()) &&
        slot_grads_[static_cast<size_t>(w)].Size() >= n_data &&
        slot_hess_[static_cast<size_t>(w)].Size() >= n_data) {
      ready = w + 1;
      continue;
    }
    size_t avail_before = 0, total = 0;
    CUDASUCCESS_OR_FATAL(QueryAvailableGPUMemory(&avail_before, &total));
    if (avail_before < Reserve(total) + pair_bytes) {
      memory_bound_ = true;
      break;
    }
    try {
      while (static_cast<int>(slot_grads_.size()) <= w) {
        slot_grads_.emplace_back();
        slot_hess_.emplace_back();
        slot_const_hess_inited_.push_back(false);
      }
      if (slot_grads_[static_cast<size_t>(w)].Size() < n_data) {
        slot_grads_[static_cast<size_t>(w)].ResizeDiscard(n_data);
      }
      if (slot_hess_[static_cast<size_t>(w)].Size() < n_data) {
        slot_hess_[static_cast<size_t>(w)].ResizeDiscard(n_data);
        slot_const_hess_inited_[static_cast<size_t>(w)] = false;
      }
      ready = w + 1;
    } catch (const std::exception&) {
      cudaGetLastError();
      if (w < static_cast<int>(slot_grads_.size())) {
        slot_grads_[static_cast<size_t>(w)].Clear();
        slot_hess_[static_cast<size_t>(w)].Clear();
        slot_const_hess_inited_[static_cast<size_t>(w)] = false;
      }
      memory_bound_ = true;
      break;
    }
  }
  decoupled_grad_slots_ = std::max(decoupled_grad_slots_, ready);
  return std::min(needed_slots, ready);
}

int CUDAMulticlassTrainer::PrepareDecoupledSlots(const int num_classes) {
  CUDASingleGPUTreeLearner* const main = slots_[0];
  SetCUDADevice(main->gpu_device_id(), __FILE__, __LINE__);
  const size_t n_data = static_cast<size_t>(train_data_->num_data());
  const size_t extra_per_slot = n_data * sizeof(score_t) * 2;
  const int S = EnsureSlots(num_classes, extra_per_slot);
  return EnsureDecoupledGradBuffers(S);
}

void CUDAMulticlassTrainer::ResetConfig(const Config* config) {
  config_ = config;
  for (int slot = 1; slot < num_slots(); ++slot) {
    slots_[slot]->ResetConfig(config);
  }
}

void CUDAMulticlassTrainer::SetAllowedFeatures(const std::vector<uint8_t>& allowed_raw_mask) {
  for (int slot = 1; slot < num_slots(); ++slot) {
    slots_[slot]->SetAllowedFeatures(allowed_raw_mask);
  }
}

void CUDAMulticlassTrainer::TrainRound(
    const score_t* gradients, const score_t* hessians,
    const std::vector<bool>& class_need_train, const bool is_first_iter,
    const double shrinkage_rate, const std::vector<double>& init_scores,
    const bool apply_bias_on_stream, ScoreUpdater* train_score_updater,
    std::vector<std::unique_ptr<Tree>>* out_trees,
    const data_size_t* bag_indices_dev,
    const data_size_t bag_data_cnt,
    const std::vector<std::unique_ptr<ScoreUpdater>>* valid_score_updaters) {
  const int num_classes = static_cast<int>(class_need_train.size());
  out_trees->clear();
  out_trees->resize(num_classes);

  std::vector<int> active_classes;
  active_classes.reserve(num_classes);
  for (int c = 0; c < num_classes; ++c) {
    if (class_need_train[c]) {
      active_classes.push_back(c);
    }
  }
  const int num_active = static_cast<int>(active_classes.size());
  if (num_active == 0) {
    return;
  }

  CUDASingleGPUTreeLearner* const main = slots_[0];
  SetCUDADevice(main->gpu_device_id(), __FILE__, __LINE__);
  const int S = EnsureSlots(num_active);
  if (FalcataDebug().diag && !diag_logged_) {
    diag_logged_ = true;
    fprintf(stderr, "[multiclass-diag] multiclass_concurrent: active=%d slots=%d\n", num_active, S);
  }
  const data_size_t num_data = train_data_->num_data();
  const bool has_bag = (bag_indices_dev != nullptr && bag_data_cnt > 0 && bag_data_cnt < num_data);

  // Record completion of GBDT::Boosting() + Bagging() (on stream 0) BEFORE any slot stream copies
  // bag indices or reads gradients, so every slot stream waits on stream 0 safely.
  CUDASUCCESS_OR_FATAL(cudaEventRecord(grad_ready_event_, nullptr));
  for (int w = 0; w < S; ++w) {
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(slots_[w]->multiclass_exec_stream(), grad_ready_event_, 0));
  }

  // Propagate current iteration's immutable bag/row_mult device pointer to slots 1..S-1
  // (slot 0 already received it from BaggingSampleStrategy::Bagging).
  for (int w = 1; w < S; ++w) {
    if (has_bag) {
      slots_[w]->SetBaggingData(nullptr, bag_indices_dev, bag_data_cnt);
    } else {
      slots_[w]->SetBaggingData(nullptr, nullptr, num_data);
    }
  }

  // Strict serial pre-pass in class order 0..C-1: preserve exact RNG draw sequence & counters.
  const CUDASingleGPUTreeLearner::TreeCounters base = main->tree_counters();
  ColSampler* const sampler = main->mutable_col_sampler();
  const bool need_bytree = sampler->need_reset_bytree();
  std::vector<CUDASingleGPUTreeLearner::TreeCounters> class_counters(num_active);
  std::vector<std::vector<int>> class_samples(need_bytree ? num_active : 0);
  const uint64_t bynode_step = main->bynode_keyed() ? 1ULL : 0ULL;
  const uint32_t extra_step =
      (config_->extra_trees || config_->cat_random_search > 0 ||
       config_->missing_value_policy == "random_local_imputation") ? 1u : 0u;
  const uint64_t oblivious_step = (config_->tree_growth == std::string("oblivious")) ? 1ULL : 0ULL;
  const uint64_t honest_step = config_->honest ? 1ULL : 0ULL;
  const uint64_t oblique_step = (config_->split_axis == "sparse_oblique") ? 1ULL : 0ULL;
  for (int idx = 0; idx < num_active; ++idx) {
    class_counters[idx].trees = base.trees + static_cast<uint64_t>(idx);
    class_counters[idx].bynode = base.bynode + bynode_step * static_cast<uint64_t>(idx);
    class_counters[idx].discretizer = base.discretizer + idx;
    class_counters[idx].extra_trees = base.extra_trees + extra_step * static_cast<uint32_t>(idx);
    class_counters[idx].oblivious = base.oblivious + oblivious_step * static_cast<uint64_t>(idx);
    class_counters[idx].honest = base.honest + honest_step * static_cast<uint64_t>(idx);
    class_counters[idx].sparse_oblique = base.sparse_oblique + oblique_step * static_cast<uint64_t>(idx);
    if (need_bytree) {
      if (idx == 0 && main->ConsumePredrawnTreeSample(&class_samples[idx])) {
        // Consumed the column sample already drawn by a prior serial tree's compact_prefill.
      } else {
        sampler->ResetByTree();
        class_samples[idx] = sampler->used_feature_indices();
      }
    }
  }

  std::vector<bool> slot_updated_score(S, false);
  const size_t retained_size = static_cast<size_t>(std::max(1, config_->num_leaves));
  double* const train_scores_dev = train_score_updater->mutable_cuda_score();

  // Process active classes in waves of S slots.
  // Class at index `idx` maps deterministically to `slot = idx % S` across rounds,
  // preserving per-class error-feedback residuals (quant_ef) even when C > S.
  for (int wave_start = 0; wave_start < num_active; wave_start += S) {
    const int wave_len = std::min(S, num_active - wave_start);

    // Measure first-tree memory footprint for newly initialized slots in this wave.
    int first_trees = 0;
    for (int w = 0; w < wave_len; ++w) {
      if (w > 0 && !slot_trained_[w]) {
        ++first_trees;
      }
    }
    size_t free_before = 0, total = 0;
    if (first_trees > 0) {
      CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&free_before, &total));
    }

    // Sub-allocate retained leaf values from each slot's chunked CUDATreeLeafArena (zero hot-loop cudaMalloc).
    for (int w = 0; w < wave_len; ++w) {
      slots_[w]->EnsureLeafArenaCapacity(retained_size);
    }

    std::vector<CUDASingleGPUTreeLearner::AsyncTrainState> states(wave_len);
    std::vector<bool> active_step(wave_len, false);

    // 1. Launch all W classes in this wave back-to-back on their private non-blocking streams.
    for (int w = 0; w < wave_len; ++w) {
      const int idx = wave_start + w;
      const int class_id = active_classes[idx];
      CUDASingleGPUTreeLearner* const slot = slots_[w];
      slot->SetTreeCounters(class_counters[idx]);
      if (need_bytree) {
        slot->SetNextTreeSample(class_samples[idx]);
      }
      CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(slot->multiclass_exec_stream(), grad_ready_event_, 0));
      const size_t offset = static_cast<size_t>(class_id) * static_cast<size_t>(num_data);
      // The class's own quant_ef residuals, as sequential training: the discretizer counter skips empty classes, so
      // counter % num_class would hand this class the residuals of another one.
      slot->SetNextQuantEfSlot(class_id);
      slot->StartTrainAsync(gradients + offset, hessians + offset, is_first_iter, nullptr, 0, &states[w]);
      active_step[w] = (states[w].phase != CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kWholeDeviceTree &&
                        states[w].phase != CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kWholeDeviceOblivious &&
                        states[w].phase != CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kDoneSync &&
                        states[w].phase != CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kSelectiveReadyFinalize);
    }

    // 2. Step any multi-wave (selective) trees in lockstep across the wave until all are ready to finalize.
    bool any_stepping = true;
    while (any_stepping) {
      any_stepping = false;
      for (int w = 0; w < wave_len; ++w) {
        if (!active_step[w]) {
          continue;
        }
        active_step[w] = slots_[w]->StepTrainAsync(&states[w]);
        if (active_step[w]) {
          any_stepping = true;
        }
      }
    }

    // 3. Finalize trees as their streams complete (overlapping host tree extraction + score update launch
    //    of finished classes with GPU execution of remaining classes).
    std::vector<bool> finalized(wave_len, false);
    int remaining = wave_len;
    const auto finalize_one = [&](const int w) {
      const int idx = wave_start + w;
      const int class_id = active_classes[idx];
      CUDASingleGPUTreeLearner* const slot = slots_[w];
      cudaStream_t exec_stream = slot->multiclass_exec_stream();
      std::unique_ptr<Tree> tree(slot->FinalizeTrainAsync(&states[w]));
      if (tree->num_leaves() > 1 && tree->is_cuda_tree()) {
        CUDATree* cuda_tree = static_cast<CUDATree*>(tree.get());
        cuda_tree->ShrinkageOnStream(shrinkage_rate, exec_stream);
        train_score_updater->AddScore(slot, cuda_tree, class_id);
        if (has_bag && train_scores_dev != nullptr) {
          const data_size_t oob_cnt = num_data - bag_data_cnt;
          const size_t offset = static_cast<size_t>(class_id) * static_cast<size_t>(num_data);
          cuda_tree->AddPredictionToScoreOnStream(
              train_data_, bag_indices_dev + bag_data_cnt, oob_cnt,
              train_scores_dev + offset, exec_stream, &slot_score_staging_[static_cast<size_t>(w)]);
        }
        // Score all validation datasets directly on this slot's stream BEFORE AddBiasOnStream
        // (matching GBDT::TrainOneIter order while running validation updates concurrently across slots).
        if (valid_score_updaters != nullptr) {
          for (const auto& vsu : *valid_score_updaters) {
            double* v_scores = vsu->mutable_cuda_score();
            if (v_scores != nullptr && vsu->data() != nullptr && vsu->num_data() > 0) {
              const size_t v_off = static_cast<size_t>(class_id) * static_cast<size_t>(vsu->num_data());
              cuda_tree->AddPredictionToScoreOnStream(
                  vsu->data(), nullptr, vsu->num_data(),
                  v_scores + v_off, exec_stream, &slot_score_staging_[static_cast<size_t>(w)]);
            }
          }
        }
        if (apply_bias_on_stream && std::fabs(init_scores[class_id]) > kEpsilon) {
          cuda_tree->AddBiasOnStream(init_scores[class_id], exec_stream);
        }
      }
      // Record unconditionally (including 1-leaf stumps) so stream 0 (e.g. AsConstantTree)
      // always waits for ShrinkHostVectorsAndReleaseDevice(exec_stream) D2D copies to complete.
      CUDASUCCESS_OR_FATAL(cudaEventRecord(score_done_events_[w], exec_stream));
      slot_updated_score[w] = true;
      (*out_trees)[class_id] = std::move(tree);
      finalized[w] = true;
      --remaining;
    };

    // FinalizeTrainAsync prints a tree's [hybrid-diag] lines, which readers pair with the model's trees by position:
    // with diagnostics on, finalize in class order instead of completion order.
    if (FalcataDebug().diag) {
      for (int w = 0; w < wave_len; ++w) {
        finalize_one(w);
      }
    }

    while (remaining > 0) {
      bool progressed = false;
      for (int w = 0; w < wave_len; ++w) {
        if (finalized[w]) {
          continue;
        }
        const auto phase = states[w].phase;
        if (phase == CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kDoneSync ||
            phase == CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kSelectiveReadyFinalize) {
          finalize_one(w);
          progressed = true;
          continue;
        }
        const cudaError_t q = cudaEventQuery(slots_[w]->multiclass_done_event());
        if (q == cudaSuccess) {
          finalize_one(w);
          progressed = true;
        } else if (q != cudaErrorNotReady) {
          CUDASUCCESS_OR_FATAL(q);
        }
      }
      if (!progressed) {
        for (int w = 0; w < wave_len; ++w) {
          if (!finalized[w]) {
            finalize_one(w);
            break;
          }
        }
      }
    }

    if (first_trees > 0) {
      size_t free_after = 0;
      CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&free_after, &total));
      const size_t per_tree = free_before > free_after ? (free_before - free_after) / first_trees : size_t{0};
      slot_tree_bytes_ = std::max(slot_tree_bytes_, per_tree);
      for (int w = 0; w < wave_len; ++w) {
        slot_trained_[w] = true;
      }
    }
  }

  // Advance slot 0's tree counters to match serial execution (base + num_active).
  CUDASingleGPUTreeLearner::TreeCounters next;
  next.trees = base.trees + static_cast<uint64_t>(num_active);
  next.bynode = base.bynode + bynode_step * static_cast<uint64_t>(num_active);
  next.discretizer = base.discretizer + num_active;
  next.extra_trees = base.extra_trees + extra_step * static_cast<uint32_t>(num_active);
  next.oblivious = base.oblivious + oblivious_step * static_cast<uint64_t>(num_active);
  next.honest = base.honest + honest_step * static_cast<uint64_t>(num_active);
  next.sparse_oblique = base.sparse_oblique + oblique_step * static_cast<uint64_t>(num_active);
  main->SetTreeCounters(next);

  // Order stream 0 (next round's GetGradients / validation scoring / metric eval) behind every slot's score update.
  for (int w = 0; w < S; ++w) {
    if (slot_updated_score[w]) {
      CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(nullptr, score_done_events_[w], 0));
    }
  }
}

void CUDAMulticlassTrainer::TrainDecoupledRounds(
    const int num_iters,
    const int num_classes,
    const ObjectiveFunction* objective,
    const bool is_first_iter_overall,
    const double shrinkage_rate,
    const std::vector<double>& init_scores,
    ScoreUpdater* train_score_updater,
    const std::vector<std::unique_ptr<ScoreUpdater>>* valid_score_updaters,
    std::vector<std::vector<std::unique_ptr<Tree>>>* out_trees_by_iter) {
  CHECK_GT(num_iters, 0);
  CHECK_GT(num_classes, 1);
  CHECK_NOTNULL(objective);
  CHECK(objective->SupportsSingleTargetCUDAGradient());
  CHECK_NOTNULL(train_score_updater);
  double* const train_scores_dev = train_score_updater->mutable_cuda_score();
  CHECK_NOTNULL(train_scores_dev);

  out_trees_by_iter->clear();
  out_trees_by_iter->resize(static_cast<size_t>(num_iters));
  for (int r = 0; r < num_iters; ++r) {
    (*out_trees_by_iter)[static_cast<size_t>(r)].resize(static_cast<size_t>(num_classes));
  }

  CUDASingleGPUTreeLearner* const main = slots_[0];
  SetCUDADevice(main->gpu_device_id(), __FILE__, __LINE__);
  const int S = PrepareDecoupledSlots(num_classes);
  CHECK_GT(S, 0);
  const data_size_t num_data = train_data_->num_data();
  const size_t retained_size = static_cast<size_t>(std::max(1, config_->num_leaves));

  // RAII unwind guard: if any CUDA error or exception escapes mid-flight, drain all active
  // slot streams so no in-flight kernel continues reading/writing after stack unwind.
  struct DecoupledStreamDrainGuard {
    const std::vector<CUDASingleGPUTreeLearner*>& slots;
    int num_active_slots;
    bool completed = false;
    ~DecoupledStreamDrainGuard() noexcept {
      if (!completed) {
        for (int w = 0; w < num_active_slots; ++w) {
          (void)cudaStreamSynchronize(slots[w]->multiclass_exec_stream());
        }
      }
    }
  } stream_drain_guard{slots_, S, false};

  // Clear bagging on all slots (decoupled multi-round mode runs on full rows).
  CUDASUCCESS_OR_FATAL(cudaEventRecord(grad_ready_event_, nullptr));
  for (int w = 0; w < S; ++w) {
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(slots_[w]->multiclass_exec_stream(), grad_ready_event_, 0));
    slots_[w]->SetBaggingData(nullptr, nullptr, num_data);
    slots_[w]->EnsureLeafArenaCapacity(retained_size);
    slots_[w]->SetPrecomputedGradMinMax(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0);
  }

  // Strict serial RNG pre-pass in exact [r = 0..num_iters-1][c = 0..num_classes-1] order
  // so every (r, c) tree is bit-identical to serial TrainOneIter() regardless of slot work-stealing order.
  const CUDASingleGPUTreeLearner::TreeCounters base = main->tree_counters();
  ColSampler* const sampler = main->mutable_col_sampler();
  const bool need_bytree = sampler->need_reset_bytree();
  const uint64_t bynode_step = main->bynode_keyed() ? 1ULL : 0ULL;
  const uint32_t extra_step =
      (config_->extra_trees || config_->cat_random_search > 0 ||
       config_->missing_value_policy == "random_local_imputation") ? 1u : 0u;
  const uint64_t oblivious_step = (config_->tree_growth == std::string("oblivious")) ? 1ULL : 0ULL;
  const uint64_t honest_step = config_->honest ? 1ULL : 0ULL;
  const uint64_t oblique_step = (config_->split_axis == "sparse_oblique") ? 1ULL : 0ULL;

  const size_t total_trees = static_cast<size_t>(num_iters) * static_cast<size_t>(num_classes);
  std::vector<CUDASingleGPUTreeLearner::TreeCounters> all_counters(total_trees);
  std::vector<std::vector<int>> all_samples(need_bytree ? total_trees : 0);
  for (int r = 0; r < num_iters; ++r) {
    for (int c = 0; c < num_classes; ++c) {
      const size_t flat = static_cast<size_t>(r) * static_cast<size_t>(num_classes) + static_cast<size_t>(c);
      all_counters[flat].trees = base.trees + static_cast<uint64_t>(flat);
      all_counters[flat].bynode = base.bynode + bynode_step * static_cast<uint64_t>(flat);
      all_counters[flat].discretizer = base.discretizer + static_cast<int>(flat);
      all_counters[flat].extra_trees = base.extra_trees + extra_step * static_cast<uint32_t>(flat);
      all_counters[flat].oblivious = base.oblivious + oblivious_step * static_cast<uint64_t>(flat);
      all_counters[flat].honest = base.honest + honest_step * static_cast<uint64_t>(flat);
      all_counters[flat].sparse_oblique = base.sparse_oblique + oblique_step * static_cast<uint64_t>(flat);
      if (need_bytree) {
        if (flat == 0 && main->ConsumePredrawnTreeSample(&all_samples[0])) {
          // Consumed predrawn sample.
        } else {
          sampler->ResetByTree();
          all_samples[flat] = sampler->used_feature_indices();
        }
      }
    }
  }

  // Per-slot autonomous state machine: each slot owns one target c and runs it across all
  // r = 0..num_iters-1 back-to-back on its private stream (L2-hot scores/labels/grads, zero barriers),
  // then steals the next unstarted target c_next until all num_classes targets finish.
  struct SlotJob {
    int target_id = -1;
    int round = 0;
    bool active = false;
    bool stepping = false;
    CUDASingleGPUTreeLearner::AsyncTrainState state;
  };
  std::vector<SlotJob> jobs(static_cast<size_t>(S));
  std::vector<bool> slot_used(static_cast<size_t>(S), false);
  int next_target = 0;
  int active_slots = 0;

  const auto launch_slot_round = [&](const int w) {
    SlotJob& job = jobs[static_cast<size_t>(w)];
    CUDASingleGPUTreeLearner* const slot = slots_[w];
    cudaStream_t exec_stream = slot->multiclass_exec_stream();
    const int c = job.target_id;
    const int r = job.round;
    const size_t flat = static_cast<size_t>(r) * static_cast<size_t>(num_classes) + static_cast<size_t>(c);
    slot->SetTreeCounters(all_counters[flat]);
    if (need_bytree) {
      slot->SetNextTreeSample(all_samples[flat]);
    }
    slot->EnsureLeafArenaCapacity(retained_size);
    const size_t score_off = static_cast<size_t>(c) * static_cast<size_t>(num_data);
    score_t* g_buf = slot_grads_[static_cast<size_t>(w)].RawData();
    score_t* h_buf = slot_hess_[static_cast<size_t>(w)].RawData();
    const bool write_hess = !is_constant_hessian_ || !slot_const_hess_inited_[static_cast<size_t>(w)];
    objective->LaunchSingleTargetCUDAGradient(
        c, train_scores_dev + score_off, g_buf, h_buf, write_hess, static_cast<void*>(exec_stream));
    if (is_constant_hessian_ && write_hess) {
      slot_const_hess_inited_[static_cast<size_t>(w)] = true;
    }
    const bool is_first_tree = is_first_iter_overall && (r == 0);
    slot->SetNextQuantEfSlot(c);
    slot->StartTrainAsync(g_buf, h_buf, is_first_tree, nullptr, 0, &job.state);
    job.stepping =
        (job.state.phase != CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kWholeDeviceTree &&
         job.state.phase != CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kWholeDeviceOblivious &&
         job.state.phase != CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kDoneSync &&
         job.state.phase != CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kSelectiveReadyFinalize);
    slot_used[static_cast<size_t>(w)] = true;
  };

  // Seed all S slots with initial targets 0..S-1 at round 0.
  for (int w = 0; w < S && next_target < num_classes; ++w) {
    jobs[static_cast<size_t>(w)].target_id = next_target++;
    jobs[static_cast<size_t>(w)].round = 0;
    jobs[static_cast<size_t>(w)].active = true;
    ++active_slots;
    launch_slot_round(w);
  }

  const auto finalize_and_advance = [&](const int w) {
    SlotJob& job = jobs[static_cast<size_t>(w)];
    CUDASingleGPUTreeLearner* const slot = slots_[w];
    cudaStream_t exec_stream = slot->multiclass_exec_stream();
    const int c = job.target_id;
    const int r = job.round;
    std::unique_ptr<Tree> tree(slot->FinalizeTrainAsync(&job.state));
    if (tree->num_leaves() > 1 && tree->is_cuda_tree()) {
      CUDATree* cuda_tree = static_cast<CUDATree*>(tree.get());
      cuda_tree->ShrinkageOnStream(shrinkage_rate, exec_stream);
      train_score_updater->AddScore(slot, cuda_tree, c);
      if (valid_score_updaters != nullptr) {
        for (const auto& vsu : *valid_score_updaters) {
          double* v_scores = vsu->mutable_cuda_score();
          if (v_scores != nullptr && vsu->data() != nullptr && vsu->num_data() > 0) {
            const size_t v_off = static_cast<size_t>(c) * static_cast<size_t>(vsu->num_data());
            cuda_tree->AddPredictionToScoreOnStream(
                vsu->data(), nullptr, vsu->num_data(),
                v_scores + v_off, exec_stream, &slot_score_staging_[static_cast<size_t>(w)]);
          }
        }
      }
      if (is_first_iter_overall && r == 0 && std::fabs(init_scores[static_cast<size_t>(c)]) > kEpsilon) {
        cuda_tree->AddBiasOnStream(init_scores[static_cast<size_t>(c)], exec_stream);
      }
    }
    (*out_trees_by_iter)[static_cast<size_t>(r)][static_cast<size_t>(c)] = std::move(tree);
    slot_trained_[w] = true;

    // Advance immediately to next round of this target (L2-hot!) or steal next waiting target.
    if (r + 1 < num_iters) {
      job.round = r + 1;
      launch_slot_round(w);
    } else if (next_target < num_classes) {
      job.target_id = next_target++;
      job.round = 0;
      launch_slot_round(w);
    } else {
      CUDASUCCESS_OR_FATAL(cudaEventRecord(score_done_events_[w], exec_stream));
      job.active = false;
      job.stepping = false;
      --active_slots;
    }
  };

  while (active_slots > 0) {
    bool progressed = false;
    for (int w = 0; w < S; ++w) {
      SlotJob& job = jobs[static_cast<size_t>(w)];
      if (!job.active) continue;
      if (job.stepping) {
        const cudaError_t q = cudaEventQuery(slots_[w]->multiclass_done_event());
        if (q == cudaSuccess) {
          job.stepping = slots_[w]->StepTrainAsync(&job.state);
          progressed = true;
        } else if (q != cudaErrorNotReady) {
          CUDASUCCESS_OR_FATAL(q);
        }
        continue;
      }
      const auto phase = job.state.phase;
      if (phase == CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kDoneSync ||
          phase == CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kSelectiveReadyFinalize) {
        finalize_and_advance(w);
        progressed = true;
        continue;
      }
      const cudaError_t q = cudaEventQuery(slots_[w]->multiclass_done_event());
      if (q == cudaSuccess) {
        finalize_and_advance(w);
        progressed = true;
      } else if (q != cudaErrorNotReady) {
        CUDASUCCESS_OR_FATAL(q);
      }
    }
    if (!progressed) {
      // Wait synchronously on the first active slot (prefer stepping slot so selective trees never stall).
      bool waited = false;
      for (int w = 0; w < S; ++w) {
        SlotJob& job = jobs[static_cast<size_t>(w)];
        if (!job.active) continue;
        if (job.stepping) {
          job.stepping = slots_[w]->StepTrainAsync(&job.state);
          waited = true;
          break;
        }
      }
      if (!waited) {
        for (int w = 0; w < S; ++w) {
          if (jobs[static_cast<size_t>(w)].active) {
            finalize_and_advance(w);
            break;
          }
        }
      }
    }
  }

  // Advance slot 0's tree counters to match exact serial execution over total_trees.
  CUDASingleGPUTreeLearner::TreeCounters next;
  next.trees = base.trees + static_cast<uint64_t>(total_trees);
  next.bynode = base.bynode + bynode_step * static_cast<uint64_t>(total_trees);
  next.discretizer = base.discretizer + static_cast<int>(total_trees);
  next.extra_trees = base.extra_trees + extra_step * static_cast<uint32_t>(total_trees);
  next.oblivious = base.oblivious + oblivious_step * static_cast<uint64_t>(total_trees);
  next.honest = base.honest + honest_step * static_cast<uint64_t>(total_trees);
  next.sparse_oblique = base.sparse_oblique + oblique_step * static_cast<uint64_t>(total_trees);
  main->SetTreeCounters(next);

  // Order stream 0 behind every active slot's final score update so metrics/predict see final scores.
  for (int w = 0; w < S; ++w) {
    if (slot_used[static_cast<size_t>(w)]) {
      CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(nullptr, score_done_events_[w], 0));
    }
  }
  stream_drain_guard.completed = true;
}

}  // namespace Falcata

#endif  // USE_CUDA
