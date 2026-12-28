/*!
 * Copyright (c) 2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_ACTIVE_TARGETS_HPP_
#define FALCATA_SRC_OBJECTIVE_ACTIVE_TARGETS_HPP_

#include <vector>

namespace Falcata {

/*! \brief The targets of a multi-target objective that still train (ObjectiveFunction::SetActiveTargets) */
class ActiveTargets {
 public:
  /*! \brief active empty: every target trains. Returns whether anything changed */
  bool Set(const std::vector<bool>& active) {
    if (active == active_) {
      return false;
    }
    active_ = active;
    return true;
  }

  bool operator()(int target) const { return active_.empty() || active_[static_cast<size_t>(target)]; }

  /*! \brief Calls run(first, count) for every run of consecutive active targets */
  template <typename FUNC>
  void ForEachRun(int num_target, const FUNC& run) const {
    for (int k = 0; k < num_target;) {
      int end = k;
      while (end < num_target && (*this)(end)) {
        ++end;
      }
      if (end > k) {
        run(k, end - k);
      }
      k = end + 1;
    }
  }

 private:
  /*! \brief empty: every target trains */
  std::vector<bool> active_;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_OBJECTIVE_ACTIVE_TARGETS_HPP_
