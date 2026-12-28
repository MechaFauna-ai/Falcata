/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_REFIT_LEAVES_H_
#define FALCATA_INCLUDE_FALCATA_REFIT_LEAVES_H_

#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace Falcata {

/*!
 * \brief The leaf of every refit row in every tree, shared by the refits of one model to several targets
 *
 * On the host the leaves are stored by tree: a refit reads the leaves of one tree at a time, and in the row-major
 * matrix that leaf prediction returns, that is one cache miss per row and tree. Leaves that the CUDA predictor
 * wrote for a CUDA refit exist in device memory only.
 */
struct RefitLeaves {
  /*! \brief Leaves without storage: set device_leaves */
  RefitLeaves(size_t nrow, size_t ncol) : num_data(nrow), num_trees(ncol) {}

  RefitLeaves(const int32_t* row_major, size_t nrow, size_t ncol) : num_data(nrow), num_trees(ncol), columns(ncol) {
    const int64_t kBlock = 32;  // trees written at once
    const int64_t num_blocks = (static_cast<int64_t>(ncol) + kBlock - 1) / kBlock;
    OMP_INIT_EX();
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int64_t block = 0; block < num_blocks; ++block) {
      OMP_LOOP_EX_BEGIN();
      const size_t begin = static_cast<size_t>(block * kBlock);
      const size_t end = std::min(ncol, begin + static_cast<size_t>(kBlock));
      for (size_t tree = begin; tree < end; ++tree) {
        columns[tree].resize(nrow);
      }
      for (size_t row = 0; row < nrow; ++row) {
        const int32_t* leaves = row_major + row * ncol;
        for (size_t tree = begin; tree < end; ++tree) {
          columns[tree][row] = leaves[tree];
        }
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }

  size_t num_data;
  size_t num_trees;
  /*! \brief Leaves on the host, [tree][row]; empty if they are on the device only */
  std::vector<std::vector<int>> columns;
  /*! \brief Whether the leaves are known to be leaves of the trees; every refit starts from the same trees */
  bool checked = false;

  /*! \brief Leaves on the device (null: none): row r of tree t is at t * device_tree_stride + r * device_row_stride */
  std::shared_ptr<void> device_owner;
  int* device_leaves = nullptr;
  size_t device_tree_stride = 0;
  size_t device_row_stride = 0;
  /*! \brief Per tree, whether its host column was uploaded; empty if all leaves are on the device */
  std::vector<char> uploaded;
  bool device_decided = false;
};

#ifdef USE_CUDA
/*!
 * \brief Whether the current device can hold num_values leaves beside a refit; false: they go through the host
 *
 * Ask while a refit Booster exists: its training data and histograms are the largest part of the device memory.
 */
bool RefitLeavesFitOnDevice(size_t num_values);
#endif  // USE_CUDA

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_REFIT_LEAVES_H_
