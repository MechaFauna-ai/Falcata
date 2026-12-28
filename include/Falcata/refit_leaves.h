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
 * \brief The leaf of every refit row in every tree, stored by tree and shared by the refits of one model to several
 *        targets
 *
 * A refit reads the leaves of one tree at a time. In the row-major matrix that leaf prediction returns, that is one
 * cache miss per row and tree.
 */
struct RefitLeaves {
  RefitLeaves(const int32_t* row_major, size_t nrow, size_t ncol) : num_data(nrow), columns(ncol) {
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
  /*! \brief [tree][row] */
  std::vector<std::vector<int>> columns;
  /*! \brief Whether the leaves were checked against the trees; every refit starts from the same trees */
  bool checked = false;

  /*! \brief Device copy of the columns, one after the other, filled as the CUDA learner reads them (null: none) */
  std::shared_ptr<void> device_columns;
  std::vector<char> on_device;
  bool device_decided = false;
};

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_REFIT_LEAVES_H_
