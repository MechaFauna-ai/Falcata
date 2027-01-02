/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Training from memory through the C API, for tests that compare the models of two settings or check which route
 * the engine took.
 */
#ifndef FALCATA_TESTS_CPP_TESTS_TRAIN_HARNESS_HPP_
#define FALCATA_TESTS_CPP_TESTS_TRAIN_HARNESS_HPP_

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/falcata_plan.h>
#include <Falcata/utils/log.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace train_harness {

/*! \brief A dense row-major matrix of small integers and a label that depends on the first columns. */
struct Data {
  int32_t rows;
  int32_t cols;
  std::vector<float> x;    // empty for int8 data
  std::vector<int8_t> x8;  // for matrices too large to hold as float
  std::vector<float> y;
  std::vector<float> weight = {};  // empty: unweighted
};

inline Data RandomData(int32_t rows, int32_t cols, int values, uint32_t seed, bool int8 = false) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> value(0, values - 1);
  std::normal_distribution<float> noise(0.0f, 1.0f);
  Data data{rows, cols, {}, {}, std::vector<float>(rows)};
  const size_t size = static_cast<size_t>(rows) * cols;
  if (int8) {
    data.x8.resize(size);
  } else {
    data.x.resize(size);
  }
  for (int32_t r = 0; r < rows; ++r) {
    data.y[r] = noise(rng);
    for (int32_t c = 0; c < cols; ++c) {
      const int v = value(rng);
      const size_t i = static_cast<size_t>(r) * cols + c;
      if (int8) {
        data.x8[i] = static_cast<int8_t>(v);
      } else {
        data.x[i] = static_cast<float>(v);
      }
      if (c < 5) {
        data.y[r] += static_cast<float>(v) / (c + 1);
      }
    }
  }
  return data;
}

/*! \brief Row i holds the low `bits` bits of i; the label weighs bit b with b + 1. */
inline Data BitData(int32_t rows, int bits) {
  Data data{rows, bits, std::vector<float>(static_cast<size_t>(rows) * bits), {}, std::vector<float>(rows)};
  for (int32_t r = 0; r < rows; ++r) {
    for (int b = 0; b < bits; ++b) {
      const float bit = static_cast<float>((static_cast<uint32_t>(r) >> b) & 1u);
      data.x[static_cast<size_t>(r) * bits + b] = bit;
      data.y[r] += bit * static_cast<float>(b + 1);
    }
  }
  return data;
}

/*! \brief Writes a unique temporary fixture file under gtest's temp dir and removes it on scope exit. */
struct TempFile {
  std::string path;
  explicit TempFile(const std::string& name, const std::string& contents) {
    static std::atomic<uint64_t> counter{0};
    std::random_device rd;
    std::ostringstream fname;
    fname << testing::TempDir() << "/" << rd() << "_" << counter.fetch_add(1) << "_" << name;
    path = fname.str();
    std::ofstream out(path);
    out << contents;
    out.flush();
    EXPECT_TRUE(out.good()) << "failed to write temp fixture " << path;
  }
  ~TempFile() { std::remove(path.c_str()); }
  TempFile(const TempFile&) = delete;
  TempFile& operator=(const TempFile&) = delete;
};

/*! \brief The model text without the line that echoes the plan string, which differs between compared settings. */
inline std::string WithoutPlanEcho(const std::string& model) {
  std::istringstream lines(model);
  std::string out;
  for (std::string line; std::getline(lines, line);) {
    if (line.rfind("[cuda_plan: ", 0) != 0) {
      out += line + '\n';
    }
  }
  return out;
}

/*!
 * \brief A Dataset of `data`; `reference` gives it another Dataset's bin mappers. When it cannot be created, the
 * constructor throws with the engine's message, which stops the test there.
 */
class Dataset {
 public:
  Dataset(const Data& data, const std::string& params, const Dataset* reference = nullptr) {
    const bool int8 = !data.x8.empty();
    const void* values = int8 ? static_cast<const void*>(data.x8.data()) : static_cast<const void*>(data.x.data());
    if (FLC_DatasetCreateFromMat(values, int8 ? C_API_DTYPE_INT8 : C_API_DTYPE_FLOAT32, data.rows, data.cols, 1,
                                 params.c_str(), reference != nullptr ? reference->handle_ : nullptr, &handle_) != 0) {
      throw std::runtime_error(std::string("FLC_DatasetCreateFromMat failed: ") + FLC_GetLastError());
    }
    if (FLC_DatasetSetField(handle_, "label", data.y.data(), data.rows, C_API_DTYPE_FLOAT32) != 0) {
      const std::string error = FLC_GetLastError();
      FLC_DatasetFree(handle_);
      throw std::runtime_error("FLC_DatasetSetField failed: " + error);
    }
    if (!data.weight.empty() &&
        FLC_DatasetSetField(handle_, "weight", data.weight.data(), data.rows, C_API_DTYPE_FLOAT32) != 0) {
      const std::string error = FLC_GetLastError();
      FLC_DatasetFree(handle_);
      throw std::runtime_error("FLC_DatasetSetField failed: " + error);
    }
  }
  ~Dataset() {
    if (handle_ != nullptr) {
      EXPECT_EQ(FLC_DatasetFree(handle_), 0) << FLC_GetLastError();
    }
  }
  Dataset(const Dataset&) = delete;
  Dataset& operator=(const Dataset&) = delete;

 private:
  friend class Booster;
  DatasetHandle handle_ = nullptr;
};

/*!
 * \brief A booster on a Dataset, which has to outlive it. When it cannot be created, the constructor throws with the
 * engine's message; any other failing C API call fails the test.
 */
class Booster {
 public:
  Booster(const Dataset& train, const std::string& params) {
    if (FLC_BoosterCreate(train.handle_, params.c_str(), &handle_) != 0) {
      throw std::runtime_error(std::string("FLC_BoosterCreate failed: ") + FLC_GetLastError());
    }
  }
  ~Booster() {
    if (handle_ != nullptr) {
      EXPECT_EQ(FLC_BoosterFree(handle_), 0) << FLC_GetLastError();
    }
  }
  Booster(const Booster&) = delete;
  Booster& operator=(const Booster&) = delete;

  /*! \brief Trains `rounds` iterations; returns whether the last one found nothing to split. */
  bool Update(int rounds) {
    int finished = 0;
    for (int i = 0; i < rounds; ++i) {
      EXPECT_EQ(FLC_BoosterUpdateOneIter(handle_, &finished), 0) << FLC_GetLastError();
    }
    return finished != 0;
  }
  /*! \brief The scores the booster holds for its training rows. */
  std::vector<double> TrainScores() const {
    int64_t length = 0;
    EXPECT_EQ(FLC_BoosterGetNumPredict(handle_, 0, &length), 0) << FLC_GetLastError();
    std::vector<double> scores(static_cast<size_t>(length));
    EXPECT_EQ(FLC_BoosterGetPredict(handle_, 0, &length, scores.data()), 0) << FLC_GetLastError();
    return scores;
  }
  /*! \brief Predicts float rows on the host; `type` is one of C_API_PREDICT_*. */
  std::vector<double> Predict(const Data& data, int type, const std::string& params = "") const {
    int64_t length = 0;
    EXPECT_EQ(FLC_BoosterCalcNumPredict(handle_, data.rows, type, 0, -1, &length), 0) << FLC_GetLastError();
    std::vector<double> out(static_cast<size_t>(length));
    EXPECT_EQ(FLC_BoosterPredictForMat(handle_, data.x.data(), C_API_DTYPE_FLOAT32, data.rows, data.cols, 1, type, 0,
                                       -1, params.c_str(), &length, out.data()), 0) << FLC_GetLastError();
    return out;
  }
  /*! \brief The number of weak sub-models held by the booster. */
  int NumTrees() const {
    int count = 0;
    EXPECT_EQ(FLC_BoosterNumberOfTotalModel(handle_, &count), 0) << FLC_GetLastError();
    return count;
  }
  /*! \brief The model as the JSON of FLC_BoosterDumpModel. */
  std::string Dump() const {
    int64_t length = 0;
    EXPECT_EQ(FLC_BoosterDumpModel(handle_, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, 0, &length, nullptr), 0)
        << FLC_GetLastError();
    std::vector<char> text(static_cast<size_t>(length) + 1, '\0');
    EXPECT_EQ(FLC_BoosterDumpModel(handle_, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, length, &length, text.data()), 0)
        << FLC_GetLastError();
    return text.data();
  }
  /*! \brief Takes over `other`'s trees and refits their leaf values on this booster's data, as Booster.refit does. */
  void MergeAndRefit(const Booster& other, const std::vector<double>& leaves, int32_t rows) {
    EXPECT_EQ(FLC_BoosterMerge(handle_, other.handle_), 0) << FLC_GetLastError();
    const std::vector<int32_t> indices(leaves.begin(), leaves.end());
    const int32_t trees = static_cast<int32_t>(indices.size() / static_cast<size_t>(rows));
    EXPECT_EQ(FLC_BoosterRefit(handle_, indices.data(), rows, trees), 0) << FLC_GetLastError();
  }
  void ResetTrainingData(const Dataset& train) {
    EXPECT_EQ(FLC_BoosterResetTrainingData(handle_, train.handle_), 0) << FLC_GetLastError();
  }
  void ResetParameter(const std::string& params) {
    EXPECT_EQ(FLC_BoosterResetParameter(handle_, params.c_str()), 0) << FLC_GetLastError();
  }
  /*! \brief The model text, without the plan echo (see WithoutPlanEcho). */
  std::string Model() const {
    std::string model;
    const auto save = [&]() {
      int64_t length = 0;
      ASSERT_EQ(FLC_BoosterSaveModelToString(handle_, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, 0, &length, nullptr), 0)
          << FLC_GetLastError();
      std::vector<char> text(static_cast<size_t>(length));
      ASSERT_EQ(FLC_BoosterSaveModelToString(handle_, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, length, &length,
                                             text.data()), 0) << FLC_GetLastError();
      model = WithoutPlanEcho(text.data());
    };
    save();
    return model;
  }

 private:
  BoosterHandle handle_ = nullptr;
};

/*! \brief Trains `rounds` iterations and returns the model text. */
inline std::string Train(const Data& data, const std::string& params, int rounds) {
  const Dataset train(data, params);
  Booster booster(train, params);
  booster.Update(rounds);
  return booster.Model();
}

/*!
 * \brief Collects what the library logs on this thread while it lives. Info lines, which carry the FALCATA_DEBUG
 * diagnostics, need verbosity >= 1 in the parameters.
 */
class LogCapture {
 public:
  LogCapture() : previous_(Falcata::Log::CurrentCallBack()) {
    Text().clear();
    Falcata::Log::ResetCallBack(&Append);
  }
  ~LogCapture() { Falcata::Log::ResetCallBack(previous_); }
  LogCapture(const LogCapture&) = delete;
  LogCapture& operator=(const LogCapture&) = delete;

  const std::string& text() const { return Text(); }

  /*! \brief Puts a line of the test's own between the logged ones. */
  void Mark(const std::string& line) { Text() += line + '\n'; }

 private:
  static std::string& Text() {
    static std::string text;
    return text;
  }
  static void Append(const char* message) { Text() += message; }

  Falcata::Log::Callback previous_;
};

/*!
 * \brief Collects what the process writes to stderr while it lives (the engine's [hybrid-diag] lines go there).
 * Take() ends the capture and returns the text.
 */
class StderrCapture {
 public:
  StderrCapture() { testing::internal::CaptureStderr(); }
  ~StderrCapture() {
    if (!taken_) {
      testing::internal::GetCapturedStderr();
    }
  }
  StderrCapture(const StderrCapture&) = delete;
  StderrCapture& operator=(const StderrCapture&) = delete;

  std::string Take() {
    taken_ = true;
    return testing::internal::GetCapturedStderr();
  }

 private:
  bool taken_ = false;
};

/*! \brief Sets FALCATA_DEBUG or FALCATA_VERIFY for as long as it lives, and has the library read them again. */
class ScopedSwitch {
 public:
  ScopedSwitch(const char* name, const char* value) : name_(name) {
    if (const char* old = std::getenv(name)) {
      previous_ = old;
    }
    Set(value);
  }
  ~ScopedSwitch() { Set(previous_ ? previous_->c_str() : nullptr); }
  ScopedSwitch(const ScopedSwitch&) = delete;
  ScopedSwitch& operator=(const ScopedSwitch&) = delete;

 private:
  void Set(const char* value) {
#ifdef _WIN32
    _putenv_s(name_.c_str(), value != nullptr ? value : "");
#else
    if (value != nullptr) {
      setenv(name_.c_str(), value, 1);
    } else {
      unsetenv(name_.c_str());
    }
#endif
    Falcata::FalcataReloadSwitchesForTesting();
  }

  std::string name_;
  std::optional<std::string> previous_;
};

}  // namespace train_harness

#endif  // FALCATA_TESTS_CPP_TESTS_TRAIN_HARNESS_HPP_
