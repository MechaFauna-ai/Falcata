/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "../../src/objective/binary_objective.hpp"
#include "../../src/objective/multiclass_objective.hpp"

TEST(BinaryObjective, LoadedObjectiveCanInitializeForTraining) {
  Falcata::Config config;
  config.sigmoid = 1.5;
  const Falcata::label_t labels[] = {0, 1, 1, 0};
  const Falcata::label_t weights[] = {1, 2, 3, 4};
  const double scores[] = {-2, -0.5, 0.5, 2};
  for (bool weighted : {false, true}) {
    Falcata::Metadata metadata;
    metadata.Init(4, -1, -1);
    metadata.SetLabel(labels, 4);
    if (weighted) metadata.SetWeights(weights, 4);
    Falcata::BinaryLogloss reference(config);
    Falcata::BinaryLogloss loaded(std::vector<std::string>{"binary", "sigmoid:1.5"});
    reference.Init(metadata, 4);
    loaded.Init(metadata, 4);
    EXPECT_EQ(reference.BoostFromScore(0), loaded.BoostFromScore(0));
    EXPECT_EQ(reference.NumPositiveData(), loaded.NumPositiveData());
    std::vector<Falcata::score_t> expected_g(4), expected_h(4), actual_g(4), actual_h(4);
    reference.GetGradients(scores, expected_g.data(), expected_h.data());
    loaded.GetGradients(scores, actual_g.data(), actual_h.data());
    EXPECT_EQ(expected_g, actual_g);
    EXPECT_EQ(expected_h, actual_h);
  }
}

// The model text names the sigmoid. It must read back exactly, and a short value must stay short: the text is part of
// the model fingerprints, and 17 fixed digits would turn 0.3 into 0.29999999999999999.
TEST(BinaryObjective, SigmoidTextIsShortAndReadsBackExactly) {
  Falcata::Config config;
  config.num_class = 3;
  for (const auto& [sigmoid, text] : std::vector<std::pair<double, std::string>>{
           {1.0, "1"}, {0.3, "0.3"}, {1.5, "1.5"}, {2.0, "2"}, {1e-5, "1e-05"}, {0.1234567, "0.1234567"}}) {
    config.sigmoid = sigmoid;
    EXPECT_EQ("binary sigmoid:" + text, Falcata::BinaryLogloss(config).ToString());
    EXPECT_EQ("multiclassova num_class:3 sigmoid:" + text, Falcata::MulticlassOVA(config).ToString());
  }
  for (const double sigmoid : {1.0 / 3.0, 0.1 + 0.2, std::nextafter(0.3, 1.0), 1e-300, 12345678.901234567}) {
    double parsed = 0.0;
    Falcata::Common::AtofPrecise(Falcata::CommonC::DoubleToRoundTripString(sigmoid).c_str(), &parsed);
    EXPECT_EQ(sigmoid, parsed);
  }
}

// A sigmoid that needs more than 6 digits must survive saving and loading: the loaded objective converts raw scores to
// the same bits as the one that wrote the model.
TEST(BinaryObjective, HighPrecisionSigmoidSurvivesReload) {
  Falcata::Config config;
  config.num_class = 3;
  const double raw[3] = {-1.7, 0.25, 3.9};
  for (const double sigmoid : {1.0 / 3.0, 0.1 + 0.2, std::nextafter(0.3, 1.0), 1.2345678901234567}) {
    config.sigmoid = sigmoid;

    const Falcata::BinaryLogloss binary(config);
    const Falcata::BinaryLogloss loaded_binary(Falcata::Common::Split(binary.ToString().c_str(), ' '));
    EXPECT_EQ(binary.ToString(), loaded_binary.ToString());
    double expected = 0.0;
    double actual = 0.0;
    binary.ConvertOutput(raw, &expected);
    loaded_binary.ConvertOutput(raw, &actual);
    EXPECT_EQ(expected, actual);

    const Falcata::MulticlassOVA ova(config);
    const Falcata::MulticlassOVA loaded_ova(Falcata::Common::Split(ova.ToString().c_str(), ' '));
    EXPECT_EQ(ova.ToString(), loaded_ova.ToString());
    double expected_ova[3] = {};
    double actual_ova[3] = {};
    ova.ConvertOutput(raw, expected_ova);
    loaded_ova.ConvertOutput(raw, actual_ova);
    for (int k = 0; k < 3; ++k) {
      EXPECT_EQ(expected_ova[k], actual_ova[k]);
    }
  }
}
