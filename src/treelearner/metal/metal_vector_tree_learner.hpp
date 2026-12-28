/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_METAL_METAL_VECTOR_TREE_LEARNER_HPP_
#define FALCATA_SRC_TREELEARNER_METAL_METAL_VECTOR_TREE_LEARNER_HPP_

#include <Falcata/dataset.h>
#include <Falcata/tree.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "../serial_tree_learner.h"

namespace Falcata {

#ifdef USE_METAL
namespace metal {
class MetalLeafOps;
}  // namespace metal
#endif  // USE_METAL

#ifdef USE_METAL

/*!
 * \brief Apple Silicon Metal GPU-accelerated multi-target vector-leaf tree learner
 *        (tree_mode="vector_leaf", num_class > 1).
 *
 * Inherits SerialTreeLearner to share col_sampler_, data_partition_ (for wide-feature /
 * oversized-tree fallback), and CPU quantized gradient discretization while executing
 * multi-target histogram construction, sibling subtraction, numerical & categorical split
 * finding, and row partitioning on Metal unified memory in a single MTLCommandBuffer
 * per tree.
 */
class MetalVectorTreeLearner : public SerialTreeLearner {
 public:
  explicit MetalVectorTreeLearner(const Config* config);
  ~MetalVectorTreeLearner() override;

  void Init(const Dataset* train_data, bool is_constant_hessian) override;

  void ResetIsConstantHessian(bool is_constant_hessian) override;

  void ResetTrainingData(const Dataset* train_data,
                         bool is_constant_hessian) override;

  void ResetTrainingDataInner(const Dataset* train_data,
                              bool is_constant_hessian,
                              bool reset_multi_val_bin) override;

  void ResetConfig(const Config* config) override;

  Tree* Train(const score_t* gradients, const score_t* hessians, bool is_first_tree) override;

  void SetBaggingData(const Dataset* subset, const data_size_t* used_indices,
                      data_size_t num_data) override;

  void AddPredictionToScore(const Tree* tree, double* out_score) const override;

  void RenewTreeOutputVector(Tree* tree, const ObjectiveFunction* obj,
                             const double* train_score) const override;

 private:
  struct MetalBuffers;
  std::unique_ptr<MetalBuffers> metal_;
  mutable std::unique_ptr<metal::MetalLeafOps> leaf_ops_;

  bool is_constant_hessian_ = false;
  uint32_t gpu_num_features_ = 0;
  uint32_t n_pad_ = 0;
  bool has_wide_features_ = false;

  std::vector<int32_t> feat_to_gpu_;
  std::vector<int32_t> gpu_to_feat_;

  const data_size_t* used_data_indices_ = nullptr;
  data_size_t used_data_count_ = 0;

  mutable std::vector<data_size_t> leaf_begin_;
  mutable std::vector<data_size_t> leaf_count_;
  mutable bool root_implicit_iota_ = false;
  bool last_tree_used_cpu_fallback_ = false;
  bool warned_cpu_fallback_ = false;

  void ExtractDatasetToMetal();
  void EnsureRootIndicesMaterialized() const;
  void RefitFullVectorLeavesMetal(Tree* tree,
                                  const score_t* full_gradients,
                                  const score_t* full_hessians,
                                  int full_targets) const;
};

#endif  // USE_METAL

}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_METAL_METAL_VECTOR_TREE_LEARNER_HPP_
