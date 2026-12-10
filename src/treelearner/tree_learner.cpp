/*!
 * Copyright (c) 2016 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/tree_learner.h>

#include <functional>
#include <string>
#include <unordered_map>

#include "linear_tree_learner.h"
#include "parallel_tree_learner.h"
#include "serial_tree_learner.h"
#include "cuda/cuda_single_gpu_tree_learner.hpp"
#ifdef USE_METAL
#include "metal/metal_tree_learner.hpp"
#endif  // USE_METAL

namespace Falcata {

namespace {

// Build the standard serial / parallel / linear family on top of a given base
// learner.
template <typename Base>
TreeLearner* MakeSerialFamily(const std::string& learner_type, const Config* config) {
  if (learner_type == std::string("serial")) {
    if (config->linear_tree) {
      return new LinearTreeLearner<Base>(config);
    }
    return new Base(config);
  } else if (learner_type == std::string("feature")) {
    return new FeatureParallelTreeLearner<Base>(config);
  } else if (learner_type == std::string("data")) {
    return new DataParallelTreeLearner<Base>(config);
  } else if (learner_type == std::string("voting")) {
    return new VotingParallelTreeLearner<Base>(config);
  }
  return nullptr;
}

}  // namespace

TreeLearner* TreeLearner::CreateTreeLearner(const std::string& learner_type, const std::string& device_type,
                                            const Config* config, const bool boosting_on_cuda) {
  // Raw C++ callers can bypass Config::Set; host learners require float gradients.
  if (device_type == "cpu" && config->use_quantized_grad) {
    Log::Fatal("Quantized training requires device_type=cuda in Falcata; "
               "use quant_mode=none for CPU training.");
  }
  // Backend SPI. Each entry maps a device_type to a factory that produces a
  // TreeLearner (the backend interface). Adding a new backend is a one-line
  // registration here plus an implementation of the TreeLearner interface --
  // no other call site needs to change.
  using Factory = std::function<TreeLearner*(const std::string& /*learner_type*/,
                                             const Config* /*config*/, bool /*boosting_on_cuda*/)>;
  static const std::unordered_map<std::string, Factory> registry = {
    {"cpu", [](const std::string& lt, const Config* c, bool) {
      return MakeSerialFamily<SerialTreeLearner>(lt, c);
    }},
    // linear_tree is handled inside CUDASingleGPUTreeLearner (InitLinearTreeCUDA), not via LinearTreeLearner
    {"cuda", [](const std::string& lt, const Config* c, bool on_cuda) -> TreeLearner* {
      if (lt == std::string("serial") ||
          (lt == std::string("feature") && c->num_gpu > 1)) {
        // tree_learner=feature + num_gpu>1 selects the feature-parallel
        // multi-GPU strategy, orchestrated by NCCLGBDT; the learner class is
        // the same (each rank runs the single-GPU flow on a feature stripe)
        return new CUDASingleGPUTreeLearner(c, on_cuda);
      }
      Log::Fatal("Currently cuda version only supports training on a single machine. "
                 "Supported learners: tree_learner=serial, or tree_learner=feature with num_gpu>1 "
                 "(got tree_learner=%s, num_gpu=%d, num_machines=%d).",
                 lt.c_str(), c->num_gpu, c->num_machines);
      return nullptr;
    }},
    {"metal", [](const std::string& lt, const Config* c, bool) -> TreeLearner* {
      if (lt == std::string("serial")) {
#ifdef USE_METAL
        return new MetalTreeLearner(c);
#else
        (void)c;
        Log::Fatal("Metal TreeLearner is not enabled in this build. "
                   "Please recompile on macOS with CMake option -DUSE_METAL=ON.");
        return nullptr;
#endif  // USE_METAL
      }
      Log::Fatal("Currently metal version only supports tree_learner=serial on a single machine "
                 "(got tree_learner=%s, num_machines=%d).",
                 lt.c_str(), c->num_machines);
      return nullptr;
    }},
  };
  const auto it = registry.find(device_type);
  if (it == registry.end()) {
    return nullptr;
  }
  return it->second(learner_type, config, boosting_on_cuda);
}

}  // namespace Falcata
