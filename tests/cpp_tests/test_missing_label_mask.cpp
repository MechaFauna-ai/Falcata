/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/dataset.h>
#include <Falcata/utils/file_io.h>
#include <Falcata/utils/label_mask.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Falcata::data_size_t;
using Falcata::label_t;
using Falcata::Metadata;

struct MemWriter : Falcata::BinaryWriter {
  std::vector<char> data;
  size_t Write(const void* ptr, size_t bytes) override {
    const char* c = reinterpret_cast<const char*>(ptr);
    data.insert(data.end(), c, c + bytes);
    return bytes;
  }
};

// labels [target * num_data + row]
std::vector<label_t> RandomLabels(std::mt19937* rng, data_size_t num_data, int num_targets, double missing_rate) {
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  std::vector<label_t> labels(static_cast<size_t>(num_data) * num_targets);
  for (label_t& label : labels) {
    label = uniform(*rng) < missing_rate ? std::numeric_limits<label_t>::quiet_NaN()
                                         : static_cast<label_t>(uniform(*rng));
  }
  return labels;
}

// every reader of the mask against the labels themselves
void ExpectTracks(const Metadata& meta, const data_size_t num_data, const std::vector<label_t>& labels) {
  data_size_t first = -1;
  for (size_t i = 0; i < labels.size(); ++i) {
    const bool missing = std::isnan(labels[i]);
    ASSERT_EQ(Falcata::IsLabelMissing(meta.label_missing(), i), missing) << "label " << i;
    ASSERT_EQ(meta.label()[i], missing ? 0.0f : labels[i]) << "label " << i;
    const data_size_t row = static_cast<data_size_t>(i % static_cast<size_t>(num_data));
    if (missing && (first < 0 || row < first)) {
      first = row;
    }
  }
  EXPECT_EQ(meta.first_nan_label_row(), first);
  EXPECT_EQ(meta.has_nan_label(), first >= 0);
}

}  // namespace

TEST(MissingLabelMask, FollowsLabelsThroughSubsetsPartitionAndStash) {
  std::mt19937 rng(7);
  for (const data_size_t num_data : {1, 31, 32, 33, 100, 257}) {
    for (const int num_targets : {1, 2, 5}) {
      for (const double rate : {0.0, 0.02, 0.6, 1.0}) {
        SCOPED_TRACE(::testing::Message() << num_data << " rows, " << num_targets << " targets, rate " << rate);
        const std::vector<label_t> labels = RandomLabels(&rng, num_data, num_targets, rate);
        Metadata meta;
        meta.Init(num_data, -1, -1);
        meta.SetLabel(labels.data(), static_cast<data_size_t>(labels.size()));
        ExpectTracks(meta, num_data, labels);

        std::vector<data_size_t> rows;
        for (data_size_t i = 0; i < num_data; ++i) {
          if (rng() % 3 != 0) {
            rows.push_back(i);
          }
        }
        if (!rows.empty()) {
          const data_size_t num_rows = static_cast<data_size_t>(rows.size());
          Metadata subset;
          subset.Init(meta, rows.data(), num_rows);
          std::vector<label_t> expected;
          for (int t = 0; t < num_targets; ++t) {
            for (const data_size_t row : rows) {
              expected.push_back(labels[static_cast<size_t>(t) * num_data + row]);
            }
          }
          ExpectTracks(subset, num_rows, expected);
          subset.DropEmptyLabelMask();
          ExpectTracks(subset, num_rows, expected);
          EXPECT_EQ(subset.label_missing() != nullptr, subset.has_nan_label());

          if (num_targets == 1) {
            Metadata part;
            part.Init(num_data, -1, -1);
            part.SetLabel(labels.data(), num_data);
            part.PartitionLabel(rows);
            ExpectTracks(part, num_rows, expected);
          }
        }

        const uint32_t* const mask = meta.label_missing();
        const std::vector<label_t> other = RandomLabels(&rng, num_data, 1, 0.5);
        Metadata::StashedLabel stash;
        meta.StashLabel(&stash);
        EXPECT_EQ(meta.first_nan_label_row(), -1);
        EXPECT_EQ(meta.label_missing(), nullptr);
        meta.SetLabel(other.data(), num_data);
        ExpectTracks(meta, num_data, other);
        meta.RestoreLabel(&stash);
        ExpectTracks(meta, num_data, labels);
        EXPECT_EQ(meta.label_missing(), mask);  // objectives keep pointers to it
      }
    }
  }
}

TEST(MissingLabelMask, BinaryFileRoundTripsAllTargetsAndMasks) {
  std::mt19937 rng(11);
  for (const data_size_t num_data : {1, 31, 32, 33, 100}) {
    for (const int num_targets : {1, 2, 3}) {
      for (const double rate : {0.0, 0.1, 1.0}) {
        SCOPED_TRACE(::testing::Message() << num_data << " rows, " << num_targets << " targets, rate " << rate);
        // multi-target labels share 32-bit mask words across target boundaries
        std::vector<label_t> labels = RandomLabels(&rng, num_data, num_targets, rate);
        if (num_targets >= 2) {
          std::fill(labels.begin() + num_data, labels.begin() + 2 * num_data,
                    std::numeric_limits<label_t>::quiet_NaN());
        }
        Metadata meta;
        meta.Init(num_data, -1, -1);
        meta.SetLabel(labels.data(), static_cast<data_size_t>(labels.size()));
        MemWriter writer;
        meta.SaveBinaryToFile(&writer);
        ASSERT_EQ(writer.data.size(), meta.SizesInByte());
        Metadata loaded;
        loaded.LoadFromMemory(writer.data.data(), writer.data.size());
        ASSERT_EQ(loaded.label_size(), labels.size());
        ExpectTracks(loaded, num_data, labels);
        MemWriter again;
        loaded.SaveBinaryToFile(&again);
        EXPECT_EQ(writer.data, again.data);
      }
    }
  }
}

TEST(MissingLabelMask, RefusesTheRowBitmapOfDevelopmentBuilds) {
  const uint64_t magic = 0x464C434D45544131ULL;
  std::vector<label_t> labels(40, 1.0f);
  labels[7] = std::numeric_limits<label_t>::quiet_NaN();
  Metadata meta;
  meta.Init(40, -1, -1);
  meta.SetLabel(labels.data(), 40);
  MemWriter writer;
  meta.SaveBinaryToFile(&writer);
  char pattern[sizeof(magic)];
  std::memcpy(pattern, &magic, sizeof(magic));
  const auto found = std::search(writer.data.begin(), writer.data.end(), pattern, pattern + sizeof(magic));
  ASSERT_NE(found, writer.data.end());
  char* const flags_at = &*found + sizeof(magic);
  uint32_t flags = 0;
  std::memcpy(&flags, flags_at, sizeof(flags));
  EXPECT_EQ(flags, 16u | 64u);  // non-finite label, missing-label mask
  flags = 16u | 128u;
  std::memcpy(flags_at, &flags, sizeof(flags));
  Metadata loaded;
  try {
    loaded.LoadFromMemory(writer.data.data(), writer.data.size());
    FAIL() << "the row bitmap was accepted";
  } catch (const std::runtime_error& err) {
    EXPECT_NE(std::string(err.what()).find("development build"), std::string::npos) << err.what();
  }
}
