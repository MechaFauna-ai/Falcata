/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_IO_WORKER_SAMPLE_CHECK_HPP_
#define FALCATA_SRC_IO_WORKER_SAMPLE_CHECK_HPP_

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace Falcata {

/*!
 * \brief Warning for distributed training whose machines hold differently distributed rows.
 *
 * Distributed bin finding gives each machine a block of features and builds the bins of a
 * feature from the sample of that one machine. When the rows were sorted or grouped before they
 * were divided among the machines, those bins miss most of the range of the other machines' rows.
 * Each machine sends a summary of its sample of every feature to all others; every machine
 * compares them and logs one warning naming the features that differ strongly. Bins and models
 * are not changed.
 *
 * The test is a rule of thumb for strong differences, not a significance test with a stated error
 * rate: a machine's distribution of a feature must differ from the average of the others by at
 * least kMinDistance and by more than a Kolmogorov-Smirnov-type margin that grows with the number
 * of features and machines and shrinks with the evidence the samples give; for values it also
 * allows for the rounding of the summaries to quantiles. The margin is approximate (the samples
 * are summaries, with weights); benchmarks/worker_sample_check_rates.py measures the false alarm
 * rate.
 */
namespace worker_sample {

/*! \brief Quantile levels in the summary of one sample: (j + 0.5) / kLevels. */
constexpr int kLevels = 16;
/*! \brief At most this many values of a sample enter its summary. */
constexpr int kMaxPoints = 192;
/*! \brief Doubles of the summary of one sample of one feature, see Summarize. */
constexpr int kRecordDoubles = 3 + kLevels;
/*!
 * \brief Smallest difference reported: the Kolmogorov-Smirnov distance between one machine's
 *        distribution and the average of the others', 0 for alike, 1 for no overlap.
 */
constexpr double kMinDistance = 0.25;
/*! \brief Level of the margin, shared by all features, machines and both tests (values, missing). */
constexpr double kFamilyLevel = 1e-3;
/*! \brief A machine with fewer effective values than this is left out of the comparison of a feature. */
constexpr double kMinEffective = 30.0;

/*!
 * \brief Summary of one machine's sample of one feature.
 * \param values The sample values of the feature: the entries that are not zero, in sample order
 * \param num_values Number of values; the other `total_sample_size - num_values` sampled rows are zero
 * \param total_sample_size Number of rows in the sample
 * \param seed Seed of the choice of the values that enter the summary
 * \param record Output of kRecordDoubles doubles: the share of missing values among the rows, the
 *        effective number of rows behind it, the effective number of non-missing values, then the
 *        kLevels quantiles of the non-missing values (zeros included)
 */
void Summarize(const double* values, int num_values, size_t total_sample_size, uint64_t seed, double* record);

/*! \brief A feature whose samples differ strongly between the machines. */
struct SkewedFeature {
  int feature;
  /*! \brief Largest difference between one machine's distribution and the average of the others. */
  double distance;
  /*! \brief The machine that differs most. */
  int machine;
  /*! \brief The share of missing values differs, not the values. */
  bool missing;
};

/*!
 * \brief Compares the summaries of all machines.
 * \param gathered The summaries of `num_features` features from `num_machines` machines, machine after machine
 * \param num_machines Number of machines
 * \param num_features Number of features in `gathered`
 * \param first_feature Index of the first of them
 * \param num_tests Number of features times machines in the whole construction
 * \param skewed Output: the features that differ strongly are appended
 */
void FindSkewed(const double* gathered, int num_machines, int num_features, int first_feature, double num_tests,
                std::vector<SkewedFeature>* skewed);

/*! \brief The text of the warning. */
std::string Describe(const std::vector<SkewedFeature>& skewed, const std::vector<std::string>& feature_names);

/*!
 * \brief Collective call of all machines before distributed bin finding: logs one warning when the
 *        samples of some features differ strongly between the machines.
 * \param sample_values Per feature, the sample values that are not zero
 * \param num_per_col Number of those values per feature
 * \param num_col Number of features with a sample on this machine
 * \param num_total_features Number of features of the data on all machines
 * \param total_sample_size Number of rows in this machine's sample
 * \param ignore_features Features without bins
 * \param feature_names Names of the features, may hold fewer than `num_total_features`
 * \param seed Seed of the choice of the values that enter the summaries
 */
void WarnOnSkewedSamples(double* const* sample_values, const int* num_per_col, int num_col, int num_total_features,
                         size_t total_sample_size, const std::unordered_set<int>& ignore_features,
                         const std::vector<std::string>& feature_names, uint64_t seed);

}  // namespace worker_sample

}  // namespace Falcata

#endif  // FALCATA_SRC_IO_WORKER_SAMPLE_CHECK_HPP_
