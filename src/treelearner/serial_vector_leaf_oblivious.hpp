/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * The CPU grower of oblivious (symmetric) multi-target vector-leaf trees. CUDAObliviousVectorTrainer is its CUDA twin.
 */
#ifndef FALCATA_SRC_TREELEARNER_SERIAL_VECTOR_LEAF_OBLIVIOUS_HPP_
#define FALCATA_SRC_TREELEARNER_SERIAL_VECTOR_LEAF_OBLIVIOUS_HPP_

#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/meta.h>
#include <Falcata/tree.h>

#include <cstdint>
#include <vector>

#include "col_sampler.hpp"
#include "data_partition.hpp"
#include "vector_leaf_histogram.hpp"
#include "vector_leaf_reg.hpp"

namespace Falcata {

namespace vector_leaf_cpu {

/*! \brief The inputs of GrowObliviousVectorTree besides the learner's objects: one tree's gradients and options */
struct ObliviousVectorInput {
  const std::vector<int>* features;      // sampled for the tree, more than one bin each
  const std::vector<size_t>* bin_offsets;
  const score_t* grad;                   // [plane][row]
  const score_t* hess;                   // [row]
  int num_planes;
  ObliviousPlaneRegs regs;
  double lambda_l2;                      // with the quantized hessian ridge
  bool set_outputs;                      // the planes are the targets, and the leaves are not refitted
  uint64_t tree_index;
  uint64_t root_key;
  int num_threads;
};

/*! \brief Grow the levels of `tree` from its root: every leaf of a level is split by the level's one best split */
void GrowObliviousVectorTree(const ObliviousVectorInput& in, const Dataset* train_data, const Config* config,
                             ColSampler* col_sampler, DataPartition* partition, VectorHistogramBuilder* builder,
                             const std::vector<double>& root_grad, double root_hess, data_size_t root_count,
                             Tree* tree);

}  // namespace vector_leaf_cpu

}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_SERIAL_VECTOR_LEAF_OBLIVIOUS_HPP_
