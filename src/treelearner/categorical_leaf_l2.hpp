/*!
 * Copyright (c) 2027 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_CATEGORICAL_LEAF_L2_HPP_
#define FALCATA_SRC_TREELEARNER_CATEGORICAL_LEAF_L2_HPP_

#include <Falcata/config.h>
#include <Falcata/dataset.h>

namespace Falcata {

/*! \brief The L2 term that a leaf-wise split on this feature adds to lambda_l2 in its gain and its two outputs: cat_l2
 *  for a categorical feature that is not searched one category at a time, else 0. Whoever computes such an output
 *  again later (quant_train_renew_leaf) has to add it too. inner_feature is -1 for the root. */
inline double CategoricalSplitL2(const Dataset* train_data, const Config* config, const int inner_feature) {
  if (inner_feature < 0 || train_data->FeatureBinMapper(inner_feature)->bin_type() != BinType::CategoricalBin ||
      train_data->FeatureNumBin(inner_feature) <= config->max_cat_to_onehot) {
    return 0.0;
  }
  return config->cat_l2;
}

}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_CATEGORICAL_LEAF_L2_HPP_
