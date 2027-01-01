/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/dataset_loader.h>
#include <Falcata/falcata_plan.h>
#ifdef USE_CUDA
#include <Falcata/cuda/vector_cudahost.h>
#endif  // USE_CUDA

#include <Falcata/network.h>
#include <Falcata/utils/array_args.h>
#include <Falcata/utils/bounded_reader.h>
#include <Falcata/utils/json11.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "init_score_layout.hpp"
#include "parser.hpp"
#include "worker_sample_check.hpp"

namespace Falcata {

namespace {

#if !defined(_WIN32)
struct ScopedFd {
  int fd = -1;
  ScopedFd() = default;
  explicit ScopedFd(int f) : fd(f) {}
  ~ScopedFd() {
    if (fd >= 0) {
      ::close(fd);
    }
  }
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;
  bool valid() const { return fd >= 0; }
};

size_t PreadExact(int fd, void* dst, size_t bytes, size_t offset) {
  char* out = static_cast<char*>(dst);
  size_t total = 0;
  while (total < bytes) {
    if (offset > static_cast<size_t>(std::numeric_limits<off_t>::max()) ||
        total > static_cast<size_t>(std::numeric_limits<off_t>::max()) - offset) {
      break;
    }
    // Cap each pread to 1 GiB (Linux read/pread caps a single call at 0x7ffff000).
    const size_t chunk = std::min<size_t>(bytes - total, size_t{1} << 30);
    const ssize_t n = ::pread(fd, out + total, chunk, static_cast<off_t>(offset + total));
    if (n > 0) {
      total += static_cast<size_t>(n);
    } else if (n == 0) {
      break;
    } else if (errno == EINTR) {
      continue;
    } else {
      break;
    }
  }
  return total;
}
#endif  // !defined(_WIN32)

// Uninitialized growable byte buffer for staging binary reads without
// zero-filling bytes that pread / VirtualFileReader::Read immediately overwrites.
struct StagingByteBuffer {
  std::unique_ptr<char[]> data;
  size_t capacity = 0;

  StagingByteBuffer() = default;
  StagingByteBuffer(const StagingByteBuffer&) = delete;
  StagingByteBuffer& operator=(const StagingByteBuffer&) = delete;
  StagingByteBuffer(StagingByteBuffer&& other) noexcept
      : data(std::move(other.data)), capacity(other.capacity) {
    other.capacity = 0;
  }
  StagingByteBuffer& operator=(StagingByteBuffer&& other) noexcept {
    if (this != &other) {
      data = std::move(other.data);
      capacity = other.capacity;
      other.capacity = 0;
    }
    return *this;
  }

  char* EnsureCapacity(size_t need, size_t preserve_bytes = 0) {
    if (need > capacity) {
      size_t new_cap = need;
      // Only use geometric growth when appending (preserving existing bytes)
      // so single-item staging buffers never over-allocate by up to 2x.
      if (preserve_bytes > 0 && capacity > 0) {
        new_cap = capacity;
        while (new_cap < need) {
          if (new_cap > std::numeric_limits<size_t>::max() / 2) {
            new_cap = need;
            break;
          }
          new_cap *= 2;
        }
      }
      std::unique_ptr<char[]> next(new char[new_cap]);
      if (preserve_bytes > 0) {
        std::memcpy(next.get(), data.get(), preserve_bytes);
      }
      data = std::move(next);
      capacity = new_cap;
    }
    return data.get();
  }
};

struct FeatureGroupSlice {
  int group_idx;
  size_t offset;
  size_t size;
};

struct FeatureGroupChunk {
  StagingByteBuffer buf;
  std::vector<FeatureGroupSlice> slices;
  size_t total_bytes = 0;
};

inline size_t AlignUp64(size_t n) {
  constexpr size_t kAlign = 64;
  if (n > std::numeric_limits<size_t>::max() - (kAlign - 1)) {
    Log::Fatal("Binary dataset feature group staging offset overflow");
  }
  return (n + (kAlign - 1)) & ~(kAlign - 1);
}

// Race-free exception capture for OpenMP group-deserialization loops.
// Unlike ThreadExceptionHelper (OMP_INIT_EX), this uses std::atomic for the
// fast skip check, avoids per-thread Log::Warning spam, and deterministically
// preserves the exception from the lowest group index (matching serial order).
class ParallelErrorState {
 public:
  bool ShouldSkip(int idx) const {
    return idx >= first_idx_.load(std::memory_order_relaxed);
  }

  void Capture(int idx, std::exception_ptr err) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (idx < first_idx_.load(std::memory_order_relaxed)) {
      first_idx_.store(idx, std::memory_order_relaxed);
      first_err_ = std::move(err);
    }
  }

  // Must only be called on the main thread after the parallel region exits.
  void RethrowIfAny() {
    if (first_err_ != nullptr) {
      std::exception_ptr err = std::move(first_err_);
      first_err_ = nullptr;
      std::rethrow_exception(err);
    }
  }

 private:
  std::atomic<int> first_idx_{std::numeric_limits<int>::max()};
  std::mutex mutex_;
  std::exception_ptr first_err_;
};

// max_bin_by_feature used to be checked with CHECK_*, whose message ("Check failed: (static_cast<size_t>(num_col)) ==
// (config_.max_bin_by_feature.size()) at <file>") named neither the parameter's length nor the feature count
void CheckMaxBinByFeature(const std::vector<int32_t>& max_bin_by_feature, int num_features) {
  if (max_bin_by_feature.size() != static_cast<size_t>(num_features)) {
    Log::Fatal("max_bin_by_feature has %zu values, but the data has %d features; give one per feature",
               max_bin_by_feature.size(), num_features);
  }
  for (size_t i = 0; i < max_bin_by_feature.size(); ++i) {
    if (max_bin_by_feature[i] <= 1) {
      Log::Fatal("max_bin_by_feature must be greater than 1 for every feature, got %d for feature %zu",
                 max_bin_by_feature[i], i);
    }
  }
}
}  // namespace

using json11_internal_lightgbm::Json;

DatasetLoader::DatasetLoader(const Config& io_config, const PredictFunction& predict_fun, int num_class, const char* filename)
  :config_(io_config), random_(config_.data_random_seed), predict_fun_(predict_fun), num_class_(num_class) {
  // Resolve the CUDA execution plan for the ingestion phase (EFB precheck,
  // fast row data, GPU construct, ...). Training re-resolves the same string
  // in the CUDA tree learner Init, so both phases see one consistent plan.
  FalcataPlan::ResolveFromConfig(io_config);
  label_idx_ = 0;
  weight_idx_ = NO_SPECIFIC;
  group_idx_ = NO_SPECIFIC;
  SetHeader(filename);
  store_raw_ = false;
  if (io_config.linear_tree || io_config.split_axis == std::string("sparse_oblique")) {
    store_raw_ = true;
  }
}

DatasetLoader::~DatasetLoader() {
}

void DatasetLoader::SetHeader(const char* filename) {
  std::unordered_map<std::string, int> name2idx;
  std::string name_prefix("name:");
  if (filename != nullptr && CheckCanLoadFromBin(filename) == "") {
    TextReader<data_size_t> text_reader(filename, config_.header);

    // get column names
    if (config_.header) {
      std::string first_line = text_reader.first_line();
      // Common::Split drops empty fields, so an empty column name (pandas' to_csv writes one for the index column:
      // ",a,b,c") moved every later name onto the wrong column and the load died on an internal size CHECK
      for (size_t i = 0, start = 0, column = 0; i <= first_line.size(); ++i) {
        if (i == first_line.size() || first_line[i] == ',' || first_line[i] == '\t') {
          if (Common::Trim(first_line.substr(start, i - start)).empty()) {
            Log::Fatal("The header line of %s has an empty name for column %zu; give every column a name", filename,
                       column);
          }
          start = i + 1;
          ++column;
        }
      }
      feature_names_ = Common::Split(first_line.c_str(), "\t,");
    } else if (!config_.parser_config_file.empty()) {
      // support to get header from parser config, so could utilize following label name to id mapping logic.
      TextReader<data_size_t> parser_config_reader(config_.parser_config_file.c_str(), false);
      parser_config_reader.ReadAllLines();
      std::string parser_config_str = parser_config_reader.JoinedLines();
      if (!parser_config_str.empty()) {
        std::string header_in_parser_config = Common::GetFromParserConfig(parser_config_str, "header");
        if (!header_in_parser_config.empty()) {
          Log::Info("Get raw column names from parser config.");
          feature_names_ = Common::Split(header_in_parser_config.c_str(), "\t,");
        }
      }
    }

    // load label idx first
    if (config_.label_column.size() > 0) {
      if (Common::StartsWith(config_.label_column, name_prefix)) {
        std::string name = config_.label_column.substr(name_prefix.size());
        label_idx_ = -1;
        for (int i = 0; i < static_cast<int>(feature_names_.size()); ++i) {
          if (name == feature_names_[i]) {
            label_idx_ = i;
            break;
          }
        }
        if (label_idx_ >= 0) {
          Log::Info("Using column %s as label", name.c_str());
        } else {
          Log::Fatal("Could not find label column %s in data file \n"
                     "or data file doesn't contain header", name.c_str());
        }
      } else {
        if (!Common::AtoiAndCheck(config_.label_column.c_str(), &label_idx_)) {
          Log::Fatal("label_column is not a number,\n"
                     "if you want to use a column name,\n"
                     "please add the prefix \"name:\" to the column name");
        }
        Log::Info("Using column number %d as label", label_idx_);
      }
    }

    if (!config_.parser_config_file.empty()) {
      // if parser config file exists, feature names may be changed after customized parser applied.
      // clear here so could use default filled feature names during dataset construction.
      // may improve by saving real feature names defined in parser in the future.
      if (!feature_names_.empty()) {
        feature_names_.clear();
      }
    }

    if (!feature_names_.empty()) {
      if (label_idx_ < 0 || label_idx_ >= static_cast<int>(feature_names_.size())) {
        Log::Fatal("label_column %d is out of range: the header has %d columns", label_idx_,
                   static_cast<int>(feature_names_.size()));
      }
      // erase label column name
      feature_names_.erase(feature_names_.begin() + label_idx_);
      for (size_t i = 0; i < feature_names_.size(); ++i) {
        name2idx[feature_names_[i]] = static_cast<int>(i);
      }
    }

    // load ignore columns
    if (config_.ignore_column.size() > 0) {
      if (Common::StartsWith(config_.ignore_column, name_prefix)) {
        std::string names = config_.ignore_column.substr(name_prefix.size());
        for (auto name : Common::Split(names.c_str(), ',')) {
          if (name2idx.count(name) > 0) {
            int tmp = name2idx[name];
            ignore_features_.emplace(tmp);
          } else {
            Log::Fatal("Could not find ignore column %s in data file", name.c_str());
          }
        }
      } else {
        for (auto token : Common::Split(config_.ignore_column.c_str(), ',')) {
          int tmp = 0;
          if (!Common::AtoiAndCheck(token.c_str(), &tmp)) {
            Log::Fatal("ignore_column is not a number,\n"
                       "if you want to use a column name,\n"
                       "please add the prefix \"name:\" to the column name");
          }
          ignore_features_.emplace(tmp);
        }
      }
    }
    // load weight idx
    if (config_.weight_column.size() > 0) {
      if (Common::StartsWith(config_.weight_column, name_prefix)) {
        std::string name = config_.weight_column.substr(name_prefix.size());
        if (name2idx.count(name) > 0) {
          weight_idx_ = name2idx[name];
          Log::Info("Using column %s as weight", name.c_str());
        } else {
          Log::Fatal("Could not find weight column %s in data file", name.c_str());
        }
      } else {
        if (!Common::AtoiAndCheck(config_.weight_column.c_str(), &weight_idx_)) {
          Log::Fatal("weight_column is not a number,\n"
                     "if you want to use a column name,\n"
                     "please add the prefix \"name:\" to the column name");
        }
        Log::Info("Using column number %d as weight", weight_idx_);
      }
      ignore_features_.emplace(weight_idx_);
    }
    // load group idx
    if (config_.group_column.size() > 0) {
      if (Common::StartsWith(config_.group_column, name_prefix)) {
        std::string name = config_.group_column.substr(name_prefix.size());
        if (name2idx.count(name) > 0) {
          group_idx_ = name2idx[name];
          Log::Info("Using column %s as group/query id", name.c_str());
        } else {
          Log::Fatal("Could not find group/query column %s in data file", name.c_str());
        }
      } else {
        if (!Common::AtoiAndCheck(config_.group_column.c_str(), &group_idx_)) {
          Log::Fatal("group_column is not a number,\n"
                     "if you want to use a column name,\n"
                     "please add the prefix \"name:\" to the column name");
        }
        Log::Info("Using column number %d as group/query id", group_idx_);
      }
      ignore_features_.emplace(group_idx_);
    }
  }
  // A binary dataset file carries its own categorical bin mappers (an index list is ignored
  // there too) and has no header to resolve "name:" against: training from the .bin that
  // save_binary wrote, with the same config, failed with "Could not find categorical_feature".
  const bool binary_file = filename != nullptr && !CheckCanLoadFromBin(filename).empty();
  if (config_.categorical_feature.size() > 0 && !binary_file) {
    if (Common::StartsWith(config_.categorical_feature, name_prefix)) {
      std::string names = config_.categorical_feature.substr(name_prefix.size());
      for (auto name : Common::Split(names.c_str(), ',')) {
        if (name2idx.count(name) > 0) {
          int tmp = name2idx[name];
          categorical_features_.emplace(tmp);
        } else {
          Log::Fatal("Could not find categorical_feature %s in data file", name.c_str());
        }
      }
    } else {
      for (auto token : Common::Split(config_.categorical_feature.c_str(), ',')) {
        int tmp = 0;
        if (!Common::AtoiAndCheck(token.c_str(), &tmp)) {
          Log::Fatal("categorical_feature is not a number,\n"
                     "if you want to use a column name,\n"
                     "please add the prefix \"name:\" to the column name");
        }
        categorical_features_.emplace(tmp);
      }
    }
  }
}

void DatasetLoader::CheckNotMonotoneCategorical(int feature_idx) const {
  // every bin-mapper construction path (sampled, text, distributed) applies
  // this; the text-file paths used to skip it and silently accept the config
  if (feature_idx < static_cast<int>(config_.monotone_constraints.size()) &&
      config_.monotone_constraints[feature_idx] != 0) {
    Log::Fatal("The output cannot be monotone with respect to categorical features");
  }
}

void CheckSampleSize(size_t sample_cnt, size_t num_data) {
  if (num_data == 0) {
    return;
  }
  if (static_cast<double>(sample_cnt) / num_data < 0.2f &&
      sample_cnt < 100000) {
    Log::Warning(
        "Using too small ``bin_construct_sample_cnt`` may encounter "
        "unexpected "
        "errors and poor accuracy.");
  }
}

Dataset* DatasetLoader::LoadFromFile(const char* filename, int rank, int num_machines) {
  // don't support query id in data file when using distributed training
  if (num_machines > 1 && !config_.pre_partition) {
    if (group_idx_ >= 0) {
      Log::Fatal("Using a query id without pre-partitioning the data file is not supported for distributed training.\n"
                 "Please use an additional query file or pre-partition the data");
    }
  }
  auto dataset = std::unique_ptr<Dataset>(new Dataset());
  if (store_raw_) {
    dataset->SetHasRaw(true);
    if (config_.split_axis == std::string("sparse_oblique")) {
      dataset->SetHasRawDouble(true);
    }
  }
  data_size_t num_global_data = 0;
  std::vector<data_size_t> used_data_indices;
  auto bin_filename = CheckCanLoadFromBin(filename);
  bool is_load_from_binary = false;
  if (bin_filename.size() == 0) {
    dataset->parser_config_str_ = Parser::GenerateParserConfigStr(filename, config_.parser_config_file.c_str(), config_.header, label_idx_);
    auto parser = std::unique_ptr<Parser>(Parser::CreateParser(filename, config_.header, 0, label_idx_,
                                                               config_.precise_float_parser, dataset->parser_config_str_));
    if (parser == nullptr) {
      Log::Fatal("Could not recognize data format of %s", filename);
    }
    dataset->data_filename_ = filename;
    dataset->label_idx_ = label_idx_;
    dataset->file_label_idx_ = label_idx_;
    dataset->metadata_.Init(filename);
    if (!config_.two_round) {
      // read data to memory
      auto text_data = LoadTextDataToMemory(filename, dataset->metadata_, rank, num_machines, &num_global_data, &used_data_indices);
      dataset->num_data_ = static_cast<data_size_t>(text_data.size());
      // sample data
      auto sample_data = SampleTextDataFromMemory(text_data);
      CheckSampleSize(sample_data.size(),
                      static_cast<size_t>(dataset->num_data_));
      // construct feature bin mappers & clear sample data
      ConstructBinMappersFromTextData(rank, num_machines, sample_data, parser.get(), dataset.get());
      std::vector<std::string>().swap(sample_data);
      if (dataset->has_raw()) {
        dataset->ResizeRaw(dataset->num_data_);
      }
      // initialize label
      dataset->metadata_.Init(dataset->num_data_, weight_idx_, group_idx_);
      // extract features
      ExtractFeaturesFromMemory(&text_data, parser.get(), dataset.get());
      text_data.clear();
    } else {
      // sample data from file
      auto sample_data = SampleTextDataFromFile(filename, dataset->metadata_, rank, num_machines, &num_global_data, &used_data_indices);
      if (used_data_indices.size() > 0) {
        dataset->num_data_ = static_cast<data_size_t>(used_data_indices.size());
      } else {
        dataset->num_data_ = num_global_data;
      }
      CheckSampleSize(sample_data.size(),
                      static_cast<size_t>(dataset->num_data_));
      // construct feature bin mappers & clear sample data
      ConstructBinMappersFromTextData(rank, num_machines, sample_data, parser.get(), dataset.get());
      std::vector<std::string>().swap(sample_data);
      if (dataset->has_raw()) {
        dataset->ResizeRaw(dataset->num_data_);
      }
      // initialize label
      dataset->metadata_.Init(dataset->num_data_, weight_idx_, group_idx_);
      Log::Info("Making second pass...");
      // extract features
      ExtractFeaturesFromFile(filename, parser.get(), used_data_indices, dataset.get());
    }
  } else {
    // load data from binary file
    is_load_from_binary = true;
    Log::Info("Load from binary file %s", bin_filename.c_str());
    dataset.reset(LoadFromBinFile(filename, bin_filename.c_str(), rank, num_machines, &num_global_data, &used_data_indices));

    // checks whether there's a initial score file when loaded from binary data files
    // the initial score file should with suffix ".bin.init"
    dataset->metadata_.LoadInitialScore(bin_filename);

    dataset->device_type_ = config_.device_type;
    dataset->gpu_device_id_ = config_.gpu_device_id;
    dataset->cuda_compressed_sparse_columns_ = config_.cuda_compressed_sparse_columns;
    {
      const FalcataPlan plan = FalcataPlan::FromConfig(config_);
      dataset->cuda_zerocopy_cols_ = plan.zerocopy_cols_explicit ? plan.zerocopy_cols : -1;
    }
    #ifdef USE_CUDA
    // Columns upload on first use, not at load, so a dataset loaded only
    // to be subset or predicted from on the host stays off the card. See
    // Dataset::EnsureCUDAColumnData.
    dataset->ReleaseCUDAColumnData();
    if (config_.device_type == std::string("cuda")) {
      dataset->metadata_.CreateCUDAMetadata(dataset->gpu_device_id_);
    }
    #endif  // USE_CUDA
  }
  // check meta data
  dataset->metadata_.CheckOrPartition(num_global_data, used_data_indices);
  // need to check training data
  CheckDataset(dataset.get(), is_load_from_binary);

  return dataset.release();
}

Dataset* DatasetLoader::LoadFromFileAlignWithOtherDataset(const char* filename, const Dataset* train_data) {
  // validation data is read by position into the training data's bins: a header naming the training file's columns in
  // another order silently scrambled them (and with them the validation metrics and early stopping). Both headers are
  // read from the files themselves: the CLI reuses the training data's loader (and its feature_names_) for every
  // validation file, and user-set feature names need not describe the training file. Headers naming other columns
  // entirely, and training data that did not come from a text file with a header, are read by position as before.
  // each file drops its own label column (with label_column=name:... the two can sit at different positions)
  const auto header_names = [this](const std::string& path, int label_index) {
    std::vector<std::string> names;
    // existence first: CheckCanLoadFromBin is fatal for a missing file, and the training file may be gone by now
    if (!path.empty() && VirtualFileReader::Make(path)->Init() && CheckCanLoadFromBin(path.c_str()).empty()) {
      TextReader<data_size_t> header_reader(path.c_str(), true);
      names = Common::Split(header_reader.first_line().c_str(), "\t,");
      if (label_index >= 0 && label_index < static_cast<int>(names.size())) {
        names.erase(names.begin() + label_index);
      }
    }
    return names;
  };
  if (config_.header && train_data->parser_config_str_.empty()) {
    const auto valid_names = header_names(filename, label_idx_);
    const auto train_names = valid_names.empty() ? std::vector<std::string>()
                                                 : header_names(train_data->data_filename_, train_data->label_idx_);
    std::unordered_map<std::string, int> train_position;
    for (int i = 0; i < static_cast<int>(train_names.size()); ++i) {
      train_position[train_names[i]] = i;
    }
    for (int j = 0; j < static_cast<int>(valid_names.size()) && !train_position.empty(); ++j) {
      const auto it = train_position.find(valid_names[j]);
      if (it != train_position.end() && it->second != j) {
        Log::Fatal("Column \"%s\" is feature %d of %s but feature %d of the training data; validation data is read "
                   "by position, so give it the training data's column order", valid_names[j].c_str(), j, filename,
                   it->second);
      }
    }
  }
  data_size_t num_global_data = 0;
  std::vector<data_size_t> used_data_indices;
  auto dataset = std::unique_ptr<Dataset>(new Dataset());
  if (store_raw_) {
    dataset->SetHasRaw(true);
    if (config_.split_axis == std::string("sparse_oblique")) {
      dataset->SetHasRawDouble(true);
    }
  }
  auto bin_filename = CheckCanLoadFromBin(filename);
  if (bin_filename.size() == 0) {
    auto parser = std::unique_ptr<Parser>(Parser::CreateParser(filename, config_.header, 0, label_idx_,
                                                               config_.precise_float_parser, train_data->parser_config_str_));
    if (parser == nullptr) {
      Log::Fatal("Could not recognize data format of %s", filename);
    }
    // a CSV/TSV validation file is read by position: an extra column was dropped and a missing one read as 0, without
    // a word. (A LibSVM file may leave out trailing features; a custom parser defines its own columns.)
    if (train_data->parser_config_str_.empty() && dynamic_cast<const LibSVMParser*>(parser.get()) == nullptr &&
        parser->NumFeatures() != train_data->num_total_features()) {
      Log::Fatal("%s has %d feature columns, but the training data has %d", filename, parser->NumFeatures(),
                 train_data->num_total_features());
    }
    dataset->data_filename_ = filename;
    dataset->label_idx_ = label_idx_;
    dataset->file_label_idx_ = label_idx_;
    dataset->metadata_.Init(filename);
    if (!config_.two_round) {
      // read data in memory
      auto text_data = LoadTextDataToMemory(filename, dataset->metadata_, 0, 1, &num_global_data, &used_data_indices);
      dataset->num_data_ = static_cast<data_size_t>(text_data.size());
      // initialize label
      dataset->metadata_.Init(dataset->num_data_, weight_idx_, group_idx_);
      const FalcataPlan valid_plan = FalcataPlan::FromConfig(config_);
      dataset->CreateValid(train_data, /*force_dense=*/false,
                           valid_plan.zerocopy_cols_explicit ? valid_plan.zerocopy_cols : -1);
      if (dataset->has_raw()) {
        dataset->ResizeRaw(dataset->num_data_);
      }
      // extract features
      ExtractFeaturesFromMemory(&text_data, parser.get(), dataset.get());
      text_data.clear();
    } else {
      TextReader<data_size_t> text_reader(filename, config_.header);
      // Get number of lines of data file
      dataset->num_data_ = static_cast<data_size_t>(text_reader.CountLine());
      num_global_data = dataset->num_data_;
      // initialize label
      dataset->metadata_.Init(dataset->num_data_, weight_idx_, group_idx_);
      const FalcataPlan valid_plan = FalcataPlan::FromConfig(config_);
      dataset->CreateValid(train_data, /*force_dense=*/false,
                           valid_plan.zerocopy_cols_explicit ? valid_plan.zerocopy_cols : -1);
      if (dataset->has_raw()) {
        dataset->ResizeRaw(dataset->num_data_);
      }
      // extract features
      ExtractFeaturesFromFile(filename, parser.get(), used_data_indices, dataset.get());
    }
  } else {
    // load data from binary file
    dataset.reset(LoadFromBinFile(filename, bin_filename.c_str(), 0, 1, &num_global_data, &used_data_indices));
    // checks whether there's a initial score file when loaded from binary data files
    // the initial score file should with suffix ".bin.init"
    dataset->metadata_.LoadInitialScore(bin_filename);
    // the text branch gets these from CreateValid(train_data) and FinishLoad;
    // a binary validation set needs them too, or a CUDA booster evaluates it
    // without device metadata
    dataset->device_type_ = train_data->device_type_;
    dataset->gpu_device_id_ = train_data->gpu_device_id_;
    dataset->cuda_compressed_sparse_columns_ = train_data->cuda_compressed_sparse_columns_;
    {
      const FalcataPlan valid_plan = FalcataPlan::FromConfig(config_);
      dataset->cuda_zerocopy_cols_ =
          valid_plan.zerocopy_cols_explicit ? valid_plan.zerocopy_cols : train_data->cuda_zerocopy_cols_;
    }
    #ifdef USE_CUDA
    dataset->ReleaseCUDAColumnData();
    if (dataset->device_type_ == std::string("cuda")) {
      dataset->metadata_.CreateCUDAMetadata(dataset->gpu_device_id_);
    }
    #endif  // USE_CUDA
  }
  // not need to check validation data
  // check meta data
  dataset->metadata_.CheckOrPartition(num_global_data, used_data_indices);
  return dataset.release();
}

Dataset* DatasetLoader::LoadFromSerializedReference(const char* binary_data, size_t buffer_size, data_size_t num_data, int32_t num_classes) {
  auto dataset = std::unique_ptr<Dataset>(new Dataset(num_data));

  auto mem_ptr = binary_data;

  // check token
  const size_t size_of_token = std::strlen(Dataset::binary_serialized_reference_token);
  size_t size_of_token_in_input = VirtualFileWriter::AlignedSize(sizeof(char) * size_of_token);
  if (buffer_size < size_of_token_in_input) {
    Log::Fatal("Binary definition file error: token has the wrong size");
  }
  if (std::string(mem_ptr, size_of_token) != std::string(Dataset::binary_serialized_reference_token)) {
    Log::Fatal("Input file is not Falcata binary reference file");
  }
  mem_ptr += size_of_token_in_input;

  // every section below must lie inside the buffer: a truncated or corrupt
  // reference would otherwise be read past its end
  const char* const buffer_end = binary_data + buffer_size;
  auto require = [&mem_ptr, buffer_end](size_t bytes, const char* what) {
    if (bytes > static_cast<size_t>(buffer_end - mem_ptr)) {
      Log::Fatal("Serialized reference is truncated or corrupt: %s does not fit in the buffer", what);
    }
  };

  size_t size_of_version = VirtualFileWriter::AlignedSize(Dataset::kSerializedReferenceVersionLength);
  require(size_of_version, "version");
  std::string version(mem_ptr, Dataset::kSerializedReferenceVersionLength);
  if (version != std::string(Dataset::serialized_reference_version)) {
    Log::Fatal("Unexpected version of serialized binary data: %s", version.c_str());
  }
  mem_ptr += size_of_version;

  require(sizeof(size_t), "header size");
  size_t size_of_header;
  std::memcpy(&size_of_header, mem_ptr, sizeof(size_of_header));  // mem_ptr need not be aligned
  mem_ptr += sizeof(size_t);

  require(size_of_header, "header");
  LoadHeaderFromMemory(dataset.get(), mem_ptr, size_of_header);
  dataset->num_data_ = num_data;  // update to the given num_data
  mem_ptr += size_of_header;

  // Pre-scan feature group byte spans sequentially so every section bounds
  // check runs identically before allocating or deserializing groups in parallel.
  const int num_groups = dataset->num_groups_;
  std::vector<const char*> group_ptrs(static_cast<size_t>(num_groups));
  std::vector<size_t> group_sizes(static_cast<size_t>(num_groups));
  for (int i = 0; i < num_groups; ++i) {
    require(sizeof(size_t), "feature group size");
    size_t size_of_feature;
    std::memcpy(&size_of_feature, mem_ptr, sizeof(size_of_feature));
    mem_ptr += sizeof(size_t);
    require(size_of_feature, "feature group");
    group_ptrs[static_cast<size_t>(i)] = mem_ptr;
    group_sizes[static_cast<size_t>(i)] = size_of_feature;
    mem_ptr += size_of_feature;
  }

  dataset->feature_groups_.resize(static_cast<size_t>(num_groups));
  if (num_groups > 0) {
    const int num_threads = OMP_NUM_THREADS();
#ifdef USE_CUDA
    const bool pin_host_bins =
        (config_.device_type == std::string("cuda")) &&
        (FLC_config_::current_device == lgbm_device_cuda) &&
        FLC_config_::EffectivePinHostAllocs();
#else
    constexpr bool pin_host_bins = false;
#endif  // USE_CUDA
    constexpr uint64_t kMinParallelCells = 65536;
    const uint64_t total_cells =
        static_cast<uint64_t>(num_groups) * static_cast<uint64_t>(std::max<data_size_t>(num_data, 0));
    const bool use_parallel =
        (num_threads > 1) && (num_groups > 1) && !pin_host_bins && (total_cells >= kMinParallelCells);

    auto build_group = [&](int i) {
      std::unique_ptr<FeatureGroup> fg(new FeatureGroup(
          group_ptrs[static_cast<size_t>(i)], group_sizes[static_cast<size_t>(i)], num_data, i));
      fg->CheckAgainstHeader(
          i, dataset->group_feature_cnt_[i],
          dataset->group_bin_boundaries_[i + 1] - dataset->group_bin_boundaries_[i]);
      fg->ReservePushThreads(num_threads);
      dataset->feature_groups_[static_cast<size_t>(i)] = std::move(fg);
    };

    if (use_parallel) {
      ParallelErrorState err_state;
      #pragma omp parallel num_threads(num_threads)
      {
#ifdef USE_CUDA
        FLC_config_::ScopedPinHostAllocs pin_guard(pin_host_bins);
#endif  // USE_CUDA
        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < num_groups; ++i) {
          if (err_state.ShouldSkip(i)) {
            continue;
          }
          try {
            build_group(i);
          } catch (...) {
            err_state.Capture(i, std::current_exception());
          }
        }
      }
      err_state.RethrowIfAny();
    } else {
#ifdef USE_CUDA
      FLC_config_::ScopedPinHostAllocs pin_guard(pin_host_bins);
#endif  // USE_CUDA
      for (int i = 0; i < num_groups; ++i) {
        build_group(i);
      }
    }
  }
  dataset->feature_groups_.shrink_to_fit();

  dataset->numeric_feature_map_ = std::vector<int>(dataset->num_features_, false);
  dataset->num_numeric_features_ = 0;
  for (int i = 0; i < dataset->num_features_; ++i) {
    if (dataset->FeatureBinMapper(i)->bin_type() == BinType::CategoricalBin) {
      dataset->numeric_feature_map_[i] = -1;
    } else {
      dataset->numeric_feature_map_[i] = dataset->num_numeric_features_;
      ++dataset->num_numeric_features_;
    }
  }

  int has_weights = config_.weight_column.size() > 0;
  int has_init_scores = num_classes > 0;
  int has_queries = config_.group_column.size() > 0;
  dataset->metadata_.Init(num_data, has_weights, has_init_scores, has_queries, num_classes);

  Log::Info("Loaded reference dataset: %d features, %d num_data", dataset->num_features_, num_data);

  return dataset.release();
}

Dataset* DatasetLoader::LoadFromBinFile(const char* data_filename, const char* bin_filename,
                                        int rank, int num_machines, int* num_global_data,
                                        std::vector<data_size_t>* used_data_indices) {
  auto dataset = std::unique_ptr<Dataset>(new Dataset());
  dataset->data_filename_ = data_filename;

  // On POSIX regular local files, use a single read-only fd + pread() so all
  // OpenMP threads can read, deserialize, and validate feature groups directly
  // into L2-hot per-thread buffers in parallel without a shared sequential
  // reader bottleneck or cross-core staging traffic. Fall back to
  // VirtualFileReader on non-regular files or Windows.
  size_t file_bytes_left = std::numeric_limits<size_t>::max();
  std::unique_ptr<VirtualFileReader> reader;
#if !defined(_WIN32)
  size_t cur_off = 0;
  ScopedFd local_fd;
  {
#if defined(O_CLOEXEC)
    const int open_flags = O_RDONLY | O_CLOEXEC;
#else
    const int open_flags = O_RDONLY;
#endif
    const int fd = ::open(bin_filename, open_flags);
    if (fd >= 0) {
      struct stat st;
      if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0) {
        local_fd.fd = fd;
        file_bytes_left = static_cast<size_t>(st.st_size);
      } else {
        ::close(fd);
      }
    }
  }
  if (!local_fd.valid()) {
#endif  // !defined(_WIN32)
    reader = VirtualFileReader::Make(bin_filename);
    if (!reader->Init()) {
      Log::Fatal("Could not read binary data from %s", bin_filename);
    }
#if defined(_WIN32)
    // Section sizes come from the file: never allocate more than the file can
    // hold, so a corrupt size fails cleanly instead of exhausting memory. The
    // size is only known for local files; other readers keep the short-read
    // checks below.
    std::ifstream probe(bin_filename, std::ios::binary | std::ios::ate);
    if (probe) {
      file_bytes_left = static_cast<size_t>(probe.tellg());
    }
#endif  // defined(_WIN32)
#if !defined(_WIN32)
  }
#endif  // !defined(_WIN32)

  auto read_seq = [&](void* dst, size_t bytes) -> size_t {
#if !defined(_WIN32)
    if (local_fd.valid()) {
      const size_t n = PreadExact(local_fd.fd, dst, bytes, cur_off);
      cur_off += n;
      return n;
    }
#endif  // !defined(_WIN32)
    return reader->Read(dst, bytes);
  };

  auto consume = [&file_bytes_left, bin_filename](size_t bytes, const char* what) {
    if (bytes > file_bytes_left) {
      Log::Fatal("Binary file %s is truncated or corrupt: %s claims %zu bytes, %zu left",
                 bin_filename, what, bytes, file_bytes_left);
    }
    if (file_bytes_left != std::numeric_limits<size_t>::max()) {
      file_bytes_left -= bytes;
    }
  };

  // Staging buffer for binary file reads (grows on demand so small files avoid
  // allocating/touching a multi-megabyte buffer).
  StagingByteBuffer staging_buf;

  // check token
  size_t size_of_token = std::strlen(Dataset::binary_file_token);
  const size_t aligned_token_size = VirtualFileWriter::AlignedSize(sizeof(char) * size_of_token);
  char* buf_ptr = staging_buf.EnsureCapacity(std::max<size_t>(aligned_token_size, sizeof(size_t)));
  size_t read_cnt = read_seq(buf_ptr, aligned_token_size);
  if (read_cnt < sizeof(char) * size_of_token) {
    Log::Fatal("Binary file error: token has the wrong size");
  }
  if (std::string(buf_ptr, size_of_token) != std::string(Dataset::binary_file_token)) {
    Log::Fatal("Input file is not Falcata binary file");
  }
  consume(read_cnt, "the token");

  // read size of header
  size_t size_of_head = 0;
  read_cnt = read_seq(&size_of_head, sizeof(size_t));

  if (read_cnt != sizeof(size_t)) {
    Log::Fatal("Binary file error: header has the wrong size");
  }
  consume(sizeof(size_t), "the header size");
  consume(size_of_head, "the header");

  buf_ptr = staging_buf.EnsureCapacity(std::max<size_t>(1, size_of_head));
  // read header
  if (size_of_head > 0) {
    read_cnt = read_seq(buf_ptr, size_of_head);
    if (read_cnt != size_of_head) {
      Log::Fatal("Binary file error: header is incorrect");
    }
  }
  // get header
  LoadHeaderFromMemory(dataset.get(), buf_ptr, size_of_head);

  // read size of meta data
  size_t size_of_metadata = 0;
  read_cnt = read_seq(&size_of_metadata, sizeof(size_t));

  if (read_cnt != sizeof(size_t)) {
    Log::Fatal("Binary file error: meta data has the wrong size");
  }
  consume(sizeof(size_t), "the metadata size");
  consume(size_of_metadata, "the metadata");

  buf_ptr = staging_buf.EnsureCapacity(std::max<size_t>(1, size_of_metadata));
  // read meta data
  if (size_of_metadata > 0) {
    read_cnt = read_seq(buf_ptr, size_of_metadata);
    if (read_cnt != size_of_metadata) {
      Log::Fatal("Binary file error: meta data is incorrect");
    }
  }
  // load meta data
  dataset->metadata_.LoadFromMemory(buf_ptr, size_of_metadata);
  if (dataset->metadata_.num_data() != dataset->num_data_ ||
      (dataset->num_data_ == 0
           ? dataset->metadata_.label_size() != 0
           : (dataset->metadata_.label_size() == 0 ||
              dataset->metadata_.label_size() % static_cast<size_t>(dataset->num_data_) != 0))) {
    Log::Fatal("Binary file %s is corrupt: the header has %d rows, the metadata %d rows (%zu labels)",
               bin_filename, dataset->num_data_, dataset->metadata_.num_data(), dataset->metadata_.label_size());
  }

  *num_global_data = dataset->num_data_;
  used_data_indices->clear();
  // sample local used data if need to partition
  if (num_machines > 1 && !config_.pre_partition) {
    const data_size_t* query_boundaries = dataset->metadata_.query_boundaries();
    if (query_boundaries == nullptr) {
      // if not contain query file, minimal sample unit is one record
      for (data_size_t i = 0; i < dataset->num_data_; ++i) {
        if (random_.NextShort(0, num_machines) == rank) {
          used_data_indices->push_back(i);
        }
      }
    } else {
      // if contain query file, minimal sample unit is one query
      data_size_t num_queries = dataset->metadata_.num_queries();
      data_size_t qid = -1;
      bool is_query_used = false;
      for (data_size_t i = 0; i < dataset->num_data_; ++i) {
        if (qid >= num_queries) {
          Log::Fatal("Current query exceeds the range of the query file,\n"
                     "please ensure the query file is correct");
        }
        if (i >= query_boundaries[qid + 1]) {
          // if is new query
          is_query_used = false;
          if (random_.NextShort(0, num_machines) == rank) {
            is_query_used = true;
          }
          ++qid;
        }
        if (is_query_used) {
          used_data_indices->push_back(i);
        }
      }
    }
    dataset->num_data_ = static_cast<data_size_t>((*used_data_indices).size());
  }
  dataset->metadata_.PartitionLabel(*used_data_indices);

  // Read, deserialize, validate (CheckLoadedBins / MaxStoredBin), and build
  // sparse fast indices for feature groups in parallel across OpenMP threads.
  const int num_groups = dataset->num_groups_;
  dataset->feature_groups_.resize(static_cast<size_t>(num_groups));
  if (num_groups > 0) {
    const int num_threads = OMP_NUM_THREADS();
#ifdef USE_CUDA
    const bool pin_host_bins =
        (config_.device_type == std::string("cuda")) &&
        (FLC_config_::current_device == lgbm_device_cuda) &&
        FLC_config_::EffectivePinHostAllocs();
#else
    constexpr bool pin_host_bins = false;
#endif  // USE_CUDA
    int max_group_features = 0;
    for (int g = 0; g < num_groups; ++g) {
      if (dataset->group_feature_cnt_[g] > max_group_features) {
        max_group_features = dataset->group_feature_cnt_[g];
      }
    }
    // When there are fewer groups than threads and a multi-value group has more
    // sub-features than there are groups (e.g., sparse EFB bundles), let
    // FeatureGroup parallelize across sub-features with all threads instead of
    // leaving most threads idle at the outer group level.
    const bool prefer_inner_parallel = (num_groups < num_threads) && (max_group_features > num_groups);
    const bool allow_parallel =
        (num_threads > 1) && (num_groups > 1) && !pin_host_bins && !prefer_inner_parallel;
    constexpr size_t kMinParallelBytes = 256 * 1024;  // avoid OpenMP overhead on tiny files

    auto deserialize_group = [&](const char* data_ptr, size_t size_of_feature, int g) {
      std::unique_ptr<FeatureGroup> fg(new FeatureGroup(
          data_ptr, size_of_feature, *num_global_data, *used_data_indices, g));
      fg->CheckAgainstHeader(
          g,
          dataset->group_feature_cnt_[g],
          dataset->group_bin_boundaries_[g + 1] - dataset->group_bin_boundaries_[g]);
      fg->ReservePushThreads(num_threads);
      dataset->feature_groups_[static_cast<size_t>(g)] = std::move(fg);
    };

#if !defined(_WIN32)
    if (local_fd.valid()) {
      // Pre-scan group (offset, size) pairs sequentially via 8-byte preads so
      // every size check runs identically before any parallel allocation/I/O.
      std::vector<size_t> group_offsets(static_cast<size_t>(num_groups));
      std::vector<size_t> group_sizes(static_cast<size_t>(num_groups));
      size_t total_group_bytes = 0;
      size_t max_group_size = 0;
      for (int g = 0; g < num_groups; ++g) {
        size_t size_of_feature = 0;
        const size_t sz_read = PreadExact(local_fd.fd, &size_of_feature, sizeof(size_t), cur_off);
        if (sz_read != sizeof(size_t)) {
          Log::Fatal("Binary file error: feature %d has the wrong size", g);
        }
        consume(sizeof(size_t), "a feature group size");
        consume(size_of_feature, "a feature group");
        cur_off += sizeof(size_t);
        group_offsets[static_cast<size_t>(g)] = cur_off;
        group_sizes[static_cast<size_t>(g)] = size_of_feature;
        if (size_of_feature > std::numeric_limits<size_t>::max() - cur_off) {
          Log::Fatal("Binary file error: feature %d offset overflow", g);
        }
        cur_off += size_of_feature;
        total_group_bytes += size_of_feature;
        if (size_of_feature > max_group_size) {
          max_group_size = size_of_feature;
        }
      }

      // Bound aggregate per-thread staging RSS to ~128 MiB so very tall
      // datasets (e.g., 200M rows = ~200 MiB/group) do not multiply transient
      // staging memory by the thread count.
      constexpr size_t kMaxParallelStagingBytes = 128 * 1024 * 1024;
      int io_threads = num_threads;
      if (max_group_size > 0) {
        const size_t budget_threads = std::max<size_t>(1, kMaxParallelStagingBytes / max_group_size);
        io_threads = static_cast<int>(std::min<size_t>(static_cast<size_t>(num_threads), budget_threads));
      }

      if (allow_parallel && io_threads > 1 && total_group_bytes >= kMinParallelBytes) {
        ParallelErrorState err_state;
        #pragma omp parallel num_threads(io_threads)
        {
#ifdef USE_CUDA
          FLC_config_::ScopedPinHostAllocs pin_guard(pin_host_bins);
#endif  // USE_CUDA
          StagingByteBuffer thread_buf;
          #pragma omp for schedule(static, 1)
          for (int g = 0; g < num_groups; ++g) {
            if (err_state.ShouldSkip(g)) {
              continue;
            }
            try {
              const size_t sz = group_sizes[static_cast<size_t>(g)];
              char* dst = thread_buf.EnsureCapacity(std::max<size_t>(1, sz));
              if (sz > 0) {
                const size_t n = PreadExact(local_fd.fd, dst, sz, group_offsets[static_cast<size_t>(g)]);
                if (n != sz) {
                  Log::Fatal("Binary file error: feature %d is incorrect, read count: %zu", g, n);
                }
              }
              deserialize_group(dst, sz, g);
            } catch (...) {
              err_state.Capture(g, std::current_exception());
            }
          }
        }
        err_state.RethrowIfAny();
      } else {
#ifdef USE_CUDA
        FLC_config_::ScopedPinHostAllocs pin_guard(pin_host_bins);
#endif  // USE_CUDA
        constexpr size_t kStripeBytes = 2 * 1024 * 1024;
        for (int g = 0; g < num_groups; ++g) {
          const size_t sz = group_sizes[static_cast<size_t>(g)];
          const size_t off = group_offsets[static_cast<size_t>(g)];
          char* dst = staging_buf.EnsureCapacity(std::max<size_t>(1, sz));
          if (sz > 0) {
            if (!pin_host_bins && num_threads > 1 && sz >= 2 * kStripeBytes) {
              const int num_stripes = static_cast<int>((sz + kStripeBytes - 1) / kStripeBytes);
              [[maybe_unused]] const int io_threads = std::min(num_threads, num_stripes);
              std::atomic<size_t> total_read(0);
              #pragma omp parallel for num_threads(io_threads) schedule(static)
              for (int s = 0; s < num_stripes; ++s) {
                const size_t rel = static_cast<size_t>(s) * kStripeBytes;
                const size_t len = std::min(kStripeBytes, sz - rel);
                const size_t n = PreadExact(local_fd.fd, dst + rel, len, off + rel);
                total_read.fetch_add(n, std::memory_order_relaxed);
              }
              const size_t n = total_read.load(std::memory_order_relaxed);
              if (n != sz) {
                Log::Fatal("Binary file error: feature %d is incorrect, read count: %zu", g, n);
              }
            } else {
              const size_t n = PreadExact(local_fd.fd, dst, sz, off);
              if (n != sz) {
                Log::Fatal("Binary file error: feature %d is incorrect, read count: %zu", g, n);
              }
            }
          }
          deserialize_group(dst, sz, g);
        }
      }
    } else {
#else  // defined(_WIN32)
    {
#endif  // !defined(_WIN32)
      // Fallback for non-regular files / Windows: chunked sequential reads from
      // VirtualFileReader followed by parallel OpenMP deserialization per chunk.
      constexpr size_t kChunkTargetBytes = 16 * 1024 * 1024;
      constexpr size_t kChunkMaxGroups = 256;
      FeatureGroupChunk chunk;
      chunk.buf = std::move(staging_buf);
      int next_group = 0;
      while (next_group < num_groups) {
        chunk.slices.clear();
        chunk.total_bytes = 0;
        size_t used = 0;
        while (next_group < num_groups) {
          if (!chunk.slices.empty() &&
              (used >= kChunkTargetBytes || chunk.slices.size() >= kChunkMaxGroups)) {
            break;
          }
          const int g = next_group;
          size_t size_of_feature = 0;
          const size_t sz_read = reader->Read(&size_of_feature, sizeof(size_t));
          if (sz_read != sizeof(size_t)) {
            Log::Fatal("Binary file error: feature %d has the wrong size", g);
          }
          consume(sizeof(size_t), "a feature group size");
          consume(size_of_feature, "a feature group");

          const size_t offset = AlignUp64(used);
          if (size_of_feature > std::numeric_limits<size_t>::max() - offset) {
            Log::Fatal("Binary file error: feature %d size overflow", g);
          }
          const size_t end = offset + size_of_feature;
          char* dst = chunk.buf.EnsureCapacity(std::max<size_t>(1, end), used);
          if (size_of_feature > 0) {
            const size_t data_read = reader->Read(dst + offset, size_of_feature);
            if (data_read != size_of_feature) {
              Log::Fatal("Binary file error: feature %d is incorrect, read count: %zu", g, data_read);
            }
          }
          chunk.slices.push_back(FeatureGroupSlice{g, offset, size_of_feature});
          chunk.total_bytes += size_of_feature;
          used = end;
          ++next_group;
        }

        const int count = static_cast<int>(chunk.slices.size());
        if (allow_parallel && count > 1 && chunk.total_bytes >= kMinParallelBytes) {
          ParallelErrorState err_state;
          #pragma omp parallel num_threads(num_threads)
          {
#ifdef USE_CUDA
            FLC_config_::ScopedPinHostAllocs pin_guard(pin_host_bins);
#endif  // USE_CUDA
            #pragma omp for schedule(dynamic, 1)
            for (int bi = 0; bi < count; ++bi) {
              const FeatureGroupSlice& s = chunk.slices[static_cast<size_t>(bi)];
              if (err_state.ShouldSkip(s.group_idx)) {
                continue;
              }
              try {
                deserialize_group(chunk.buf.data.get() + s.offset, s.size, s.group_idx);
              } catch (...) {
                err_state.Capture(s.group_idx, std::current_exception());
              }
            }
          }
          err_state.RethrowIfAny();
        } else {
#ifdef USE_CUDA
          FLC_config_::ScopedPinHostAllocs pin_guard(pin_host_bins);
#endif  // USE_CUDA
          for (int bi = 0; bi < count; ++bi) {
            const FeatureGroupSlice& s = chunk.slices[static_cast<size_t>(bi)];
            deserialize_group(chunk.buf.data.get() + s.offset, s.size, s.group_idx);
          }
        }
      }
    }
  }
  dataset->feature_groups_.shrink_to_fit();

  // raw data
  dataset->numeric_feature_map_ = std::vector<int>(dataset->num_features_, false);
  dataset->num_numeric_features_ = 0;
  for (int i = 0; i < dataset->num_features_; ++i) {
    if (dataset->FeatureBinMapper(i)->bin_type() == BinType::CategoricalBin) {
      dataset->numeric_feature_map_[i] = -1;
    } else {
      dataset->numeric_feature_map_[i] = dataset->num_numeric_features_;
      ++dataset->num_numeric_features_;
    }
  }
  if (dataset->has_raw()) {
    dataset->ResizeRaw(dataset->num_data());
    const size_t row_size = dataset->num_numeric_features_ * sizeof(float);
    // read the row-major raw values a block of rows at a time
    const int num_data = dataset->num_data();
    const int rows_per_block = row_size == 0 ? num_data
        : static_cast<int>(std::max<size_t>(1, std::min<size_t>(num_data, (size_t{16} << 20) / row_size)));
    std::vector<char> block(static_cast<size_t>(rows_per_block) * row_size);
    for (int block_start = 0; block_start < num_data; block_start += rows_per_block) {
      const int block_rows = std::min(rows_per_block, num_data - block_start);
      const size_t block_bytes = static_cast<size_t>(block_rows) * row_size;
      read_cnt = read_seq(block.data(), block_bytes);
      if (read_cnt != block_bytes) {
        Log::Fatal("Binary file error: rows %d to %d of raw data are incorrect, read count: %zu",
                   block_start, block_start + block_rows - 1, read_cnt);
      }
      for (int r = 0; r < block_rows; ++r) {
        const float* tmp_ptr_raw_row = reinterpret_cast<const float*>(block.data() + static_cast<size_t>(r) * row_size);
        for (int j = 0; j < dataset->num_features(); ++j) {
          int feat_ind = dataset->numeric_feature_map_[j];
          if (feat_ind >= 0) {
            dataset->raw_data_[feat_ind][block_start + r] = tmp_ptr_raw_row[feat_ind];
          }
        }
      }
    }
  }

  dataset->is_finish_load_ = true;
  return dataset.release();
}

// categorical_feature and ignore_column name feature indices (not counting the label); one at or past the feature
// count used to be ignored silently, so a mistyped index left the intended feature numerical (or used)
static void CheckFeatureIndexParams(const std::unordered_set<int>& categorical_features,
                                    const std::unordered_set<int>& ignore_features, int num_features) {
  for (const int index : categorical_features) {
    if (index < 0 || index >= num_features) {
      Log::Fatal("categorical_feature %d is out of range: the data has %d features", index, num_features);
    }
  }
  for (const int index : ignore_features) {
    if (index < 0 || index >= num_features) {
      Log::Fatal("ignore_column %d is out of range: the data has %d features", index, num_features);
    }
  }
}

void DatasetLoader::FindBinLocal(int i, double* values, int num_values,
                                 size_t total_sample_size,
                                 data_size_t filter_cnt,
                                 const std::vector<std::vector<double>>& forced_bin_bounds,
                                 std::unique_ptr<BinMapper>* out) const {
  if (ignore_features_.count(i) > 0) {
    out->reset(nullptr);
    return;
  }
  BinType bin_type = BinType::NumericalBin;
  if (categorical_features_.count(i)) {
    bin_type = BinType::CategoricalBin;
    CheckNotMonotoneCategorical(i);
  }
  out->reset(new BinMapper());
  if (config_.max_bin_by_feature.empty()) {
    (*out)->FindBin(values, num_values, total_sample_size,
                    config_.max_bin, config_.min_data_in_bin, filter_cnt, config_.feature_pre_filter,
                    bin_type, config_.use_missing, config_.zero_as_missing,
                    forced_bin_bounds[i], config_.tail_bin_fraction, config_.max_cat_bins);
  } else {
    (*out)->FindBin(values, num_values, total_sample_size,
                    config_.max_bin_by_feature[i], config_.min_data_in_bin,
                    filter_cnt, config_.feature_pre_filter, bin_type, config_.use_missing,
                    config_.zero_as_missing, forced_bin_bounds[i], config_.tail_bin_fraction,
                    config_.max_cat_bins);
  }
}

namespace {

// EFB view of a SampleColumnSource: row ids are re-derived from the source one
// column at a time; the most-frequent-bin flags of each entry were recorded
// while the column's bin mapper was found (the values are not kept).
class SourceEFBSampleView : public EFBSampleView {
 public:
  SourceEFBSampleView(const SampleColumnSource& source,
                      const std::vector<int>& num_per_col,
                      const std::vector<std::vector<uint64_t>>& most_freq_masks)
      : source_(source), num_per_col_(num_per_col),
        most_freq_masks_(most_freq_masks) {}
  int num_sample_col() const override { return source_.num_col(); }
  const int* num_per_col() const override { return num_per_col_.data(); }
  const int* Indices(int fidx, std::vector<int>* buf) const override {
    source_.GetColumnIndices(fidx, buf);
    CHECK_EQ(static_cast<int>(buf->size()), num_per_col_[fidx]);
    return buf->data();
  }
  const uint64_t* MostFreqMask(int fidx, const BinMapper&,
                               std::vector<uint64_t>*) const override {
    CHECK_EQ(most_freq_masks_[fidx].size(),
             (static_cast<size_t>(num_per_col_[fidx]) + 63) / 64);
    return most_freq_masks_[fidx].data();
  }

 private:
  const SampleColumnSource& source_;
  const std::vector<int>& num_per_col_;
  const std::vector<std::vector<uint64_t>>& most_freq_masks_;
};

}  // namespace

Dataset* DatasetLoader::ConstructFromSampleSource(const SampleColumnSource& source,
                                                  size_t total_sample_size,
                                                  data_size_t num_local_data,
                                                  int64_t num_dist_data) {
  const int num_col = source.num_col();
  if (Network::num_machines() > 1) {
    // distributed bin finding exchanges whole columns between machines; keep
    // the classic path there (all columns expanded at once)
    std::vector<std::vector<double>> sample_values(num_col);
    std::vector<std::vector<int>> sample_idx(num_col);
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(dynamic)
    for (int i = 0; i < num_col; ++i) {
      source.GetColumn(i, &sample_values[i], &sample_idx[i]);
    }
    return ConstructFromSampleData(Common::Vector2Ptr<double>(&sample_values).data(),
                                   Common::Vector2Ptr<int>(&sample_idx).data(),
                                   num_col,
                                   Common::VectorSize<double>(sample_values).data(),
                                   total_sample_size, num_local_data, num_dist_data);
  }
  CheckSampleSize(total_sample_size, static_cast<size_t>(num_dist_data));
  const int num_total_features = num_col;
  std::vector<std::unique_ptr<BinMapper>> bin_mappers(num_total_features);
  if (feature_names_.empty()) {
    for (int i = 0; i < num_col; ++i) {
      std::stringstream str_buf;
      str_buf << "Column_" << i;
      feature_names_.push_back(str_buf.str());
    }
  }
  if (!config_.max_bin_by_feature.empty()) {
    CheckMaxBinByFeature(config_.max_bin_by_feature, num_col);
  }
  std::string forced_bins_path = config_.forcedbins_filename;
  std::vector<std::vector<double>> forced_bin_bounds = DatasetLoader::GetForcedBins(forced_bins_path, num_col, categorical_features_);
  CheckFeatureIndexParams(categorical_features_, ignore_features_, num_total_features);
  const data_size_t filter_cnt = (num_dist_data > 0)
      ? static_cast<data_size_t>(
            static_cast<double>(config_.min_data_in_leaf * total_sample_size) / num_dist_data)
      : 0;

  // One column at a time per thread: expand it from the source, find its bin
  // mapper, record what feature bundling needs later (its count and, where the
  // default bin is not the most frequent one, which entries fall into the most
  // frequent bin: entry j is the value of the row GetColumnIndices lists j-th),
  // drop the expansion.
  // Host peak: the source + threads x one expanded column, instead of every
  // column expanded at once.
  std::vector<int> num_per_col(num_col, 0);
  std::vector<std::vector<uint64_t>> most_freq_masks(num_col);
  const bool need_masks = config_.enable_bundle;
  OMP_INIT_EX();
  #pragma omp parallel num_threads(OMP_NUM_THREADS())
  {
  std::vector<double> values;
  std::vector<int> indices;
  #pragma omp for schedule(guided)
  for (int i = 0; i < num_col; ++i) {
    OMP_LOOP_EX_BEGIN();
    source.GetColumn(i, &values, &indices);
    const int n = static_cast<int>(values.size());
    num_per_col[i] = n;
    FindBinLocal(i, values.data(), n, total_sample_size, filter_cnt,
                 forced_bin_bounds, &bin_mappers[i]);
    const BinMapper* mapper = bin_mappers[i].get();
    if (need_masks && mapper != nullptr && !mapper->is_trivial() &&
        mapper->GetDefaultBin() != mapper->GetMostFreqBin()) {
      auto& mask = most_freq_masks[i];
      mask.assign((static_cast<size_t>(n) + 63) / 64, 0);
      const uint32_t most_freq_bin = mapper->GetMostFreqBin();
      for (int j = 0; j < n; ++j) {
        if (mapper->ValueToBin(values[j]) == most_freq_bin) {
          mask[j >> 6] |= (1ULL << (j & 63));
        }
      }
    }
    OMP_LOOP_EX_END();
  }
  }
  OMP_THROW_EX();
  CheckCategoricalFeatureNumBin(bin_mappers, config_.max_bin, config_.max_bin_by_feature);
  auto dataset = std::unique_ptr<Dataset>(new Dataset(num_local_data));
  const SourceEFBSampleView sample(source, num_per_col, most_freq_masks);
  dataset->Construct(&bin_mappers, num_total_features, forced_bin_bounds, sample,
                     total_sample_size, config_);
  if (dataset->has_raw()) {
    dataset->ResizeRaw(num_local_data);
  }
  dataset->set_feature_names(feature_names_);
  return dataset.release();
}

Dataset* DatasetLoader::ConstructFromSampleData(double** sample_values,
                                                int** sample_indices,
                                                int num_col,
                                                const int* num_per_col,
                                                size_t total_sample_size,
                                                data_size_t num_local_data,
                                                int64_t num_dist_data,
                                                bool optimistic_gpu_efb) {
  CheckSampleSize(total_sample_size, static_cast<size_t>(num_dist_data));
  int num_total_features = num_col;
  if (Network::num_machines() > 1) {
    num_total_features = Network::GlobalSyncUpByMax(num_total_features);
  }
  std::vector<std::unique_ptr<BinMapper>> bin_mappers(num_total_features);
  // fill feature_names_ if not header
  if (feature_names_.empty()) {
    for (int i = 0; i < num_col; ++i) {
      std::stringstream str_buf;
      str_buf << "Column_" << i;
      feature_names_.push_back(str_buf.str());
    }
  }
  if (!config_.max_bin_by_feature.empty()) {
    CheckMaxBinByFeature(config_.max_bin_by_feature, num_col);
  }

  // get forced split
  std::string forced_bins_path = config_.forcedbins_filename;
  std::vector<std::vector<double>> forced_bin_bounds = DatasetLoader::GetForcedBins(forced_bins_path, num_col, categorical_features_);
  // against the global count: in distributed construction a worker may lack trailing features the others have
  CheckFeatureIndexParams(categorical_features_, ignore_features_, num_total_features);

  const data_size_t filter_cnt = (num_dist_data > 0)
      ? static_cast<data_size_t>(
            static_cast<double>(config_.min_data_in_leaf * total_sample_size) / num_dist_data)
      : 0;
  if (Network::num_machines() == 1) {
    // if only one machine, find bin locally
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(guided)
    for (int i = 0; i < num_col; ++i) {
      OMP_LOOP_EX_BEGIN();
      FindBinLocal(i, sample_values[i], num_per_col[i], total_sample_size,
                   filter_cnt, forced_bin_bounds, &bin_mappers[i]);
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  } else {
    // if have multi-machines, need to find bin distributed
    // different machines will find bin for different features
    worker_sample::WarnOnSkewedSamples(sample_values, num_per_col, num_col, num_total_features, total_sample_size,
                                       ignore_features_, feature_names_,
                                       static_cast<uint64_t>(config_.data_random_seed));
    int num_machines = Network::num_machines();
    int rank = Network::rank();
    // start and len will store the process feature indices for different machines
    // machine i will find bins for features in [ start[i], start[i] + len[i] )
    std::vector<int> start(num_machines);
    std::vector<int> len(num_machines);
    int step = (num_total_features + num_machines - 1) / num_machines;
    if (step < 1) {
      step = 1;
    }

    start[0] = 0;
    for (int i = 0; i < num_machines - 1; ++i) {
      len[i] = std::min(step, num_total_features - start[i]);
      start[i + 1] = start[i] + len[i];
    }
    len[num_machines - 1] = num_total_features - start[num_machines - 1];
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(guided)
    for (int i = 0; i < len[rank]; ++i) {
      OMP_LOOP_EX_BEGIN();
      if (ignore_features_.count(start[rank] + i) > 0) {
        continue;
      }
      BinType bin_type = BinType::NumericalBin;
      if (categorical_features_.count(start[rank] + i)) {
        bin_type = BinType::CategoricalBin;
        CheckNotMonotoneCategorical(start[rank] + i);
      }
      bin_mappers[i].reset(new BinMapper());
      if (num_col <= start[rank] + i) {
        continue;
      }
      if (config_.max_bin_by_feature.empty()) {
        bin_mappers[i]->FindBin(sample_values[start[rank] + i], num_per_col[start[rank] + i],
                                total_sample_size, config_.max_bin, config_.min_data_in_bin,
                                filter_cnt, config_.feature_pre_filter, bin_type, config_.use_missing, config_.zero_as_missing,
                                forced_bin_bounds[start[rank] + i], config_.tail_bin_fraction, config_.max_cat_bins);
      } else {
        bin_mappers[i]->FindBin(sample_values[start[rank] + i], num_per_col[start[rank] + i],
                                total_sample_size, config_.max_bin_by_feature[start[rank] + i],
                                config_.min_data_in_bin, filter_cnt, config_.feature_pre_filter, bin_type, config_.use_missing,
                                config_.zero_as_missing, forced_bin_bounds[start[rank] + i], config_.tail_bin_fraction,
                                config_.max_cat_bins);
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    comm_size_t self_buf_size = 0;
    for (int i = 0; i < len[rank]; ++i) {
      if (ignore_features_.count(start[rank] + i) > 0) {
        continue;
      }
      self_buf_size += static_cast<comm_size_t>(bin_mappers[i]->SizesInByte());
    }
    std::vector<char> input_buffer(self_buf_size);
    auto cp_ptr = input_buffer.data();
    for (int i = 0; i < len[rank]; ++i) {
      if (ignore_features_.count(start[rank] + i) > 0) {
        continue;
      }
      bin_mappers[i]->CopyTo(cp_ptr);
      cp_ptr += bin_mappers[i]->SizesInByte();
      // free
      bin_mappers[i].reset(nullptr);
    }
    std::vector<comm_size_t> size_len = Network::GlobalArray(self_buf_size);
    std::vector<comm_size_t> size_start(num_machines, 0);
    for (int i = 1; i < num_machines; ++i) {
      size_start[i] = size_start[i - 1] + size_len[i - 1];
    }
    comm_size_t total_buffer_size = size_start[num_machines - 1] + size_len[num_machines - 1];
    std::vector<char> output_buffer(total_buffer_size);
    // gather global feature bin mappers
    Network::Allgather(input_buffer.data(), size_start.data(), size_len.data(), output_buffer.data(), total_buffer_size);
    cp_ptr = output_buffer.data();
    // restore features bins from buffer
    for (int i = 0; i < num_total_features; ++i) {
      if (ignore_features_.count(i) > 0) {
        bin_mappers[i] = nullptr;
        continue;
      }
      bin_mappers[i].reset(new BinMapper());
      // the gathered buffer comes from the other machines: read each mapper within what is left of it
      const char* gathered_end = output_buffer.data() + output_buffer.size();
      if (cp_ptr > gathered_end) {
        Log::Fatal("The bin mappers gathered from the other machines are shorter than their features need");
      }
      cp_ptr += bin_mappers[i]->CopyFrom(cp_ptr, static_cast<size_t>(gathered_end - cp_ptr));
    }
  }
  CheckCategoricalFeatureNumBin(bin_mappers, config_.max_bin, config_.max_bin_by_feature);
  auto dataset = std::unique_ptr<Dataset>(new Dataset(num_local_data));
  dataset->Construct(&bin_mappers, num_total_features, forced_bin_bounds, sample_indices, sample_values, num_per_col, num_col, total_sample_size, config_, optimistic_gpu_efb);
  if (dataset->has_raw()) {
    dataset->ResizeRaw(num_local_data);
  }
  dataset->set_feature_names(feature_names_);
  return dataset.release();
}


// ---- private functions ----

void DatasetLoader::LoadHeaderFromMemory(Dataset* dataset, const char* buffer, size_t size) {
  // The header comes from a file or buffer that may be truncated or corrupt:
  // every field is read through a bounded cursor and every count and index
  // is checked before it sizes an array or indexes one.
  BoundedReader reader(buffer, size, "Binary dataset header");
  auto read_ints = [&reader](int count, bool aligned) {
    // take the bytes first: the buffer, not the claimed count, bounds the allocation
    const char* bytes = reader.TakeArray(static_cast<size_t>(count), sizeof(int), aligned);
    std::vector<int> out(static_cast<size_t>(count));
    if (count > 0) std::memcpy(out.data(), bytes, sizeof(int) * out.size());
    return out;
  };
  dataset->num_data_ = reader.ReadAligned<data_size_t>();
  dataset->num_features_ = reader.ReadAligned<int>();
  dataset->num_total_features_ = reader.ReadAligned<int>();
  dataset->label_idx_ = reader.ReadAligned<int>();
  dataset->file_label_idx_ = -1;  // Binary headers store only the alignment index, not the original text column.
  dataset->max_bin_ = reader.ReadAligned<int>();
  dataset->bin_construct_sample_cnt_ = reader.ReadAligned<int>();
  dataset->min_data_in_bin_ = reader.ReadAligned<int>();
  dataset->use_missing_ = reader.ReadAlignedBool();
  dataset->zero_as_missing_ = reader.ReadAlignedBool();
  dataset->has_raw_ = reader.ReadAlignedBool();
  if (dataset->num_data_ < 0 || dataset->num_total_features_ < 0 || dataset->num_features_ < 0 ||
      dataset->num_features_ > dataset->num_total_features_) {
    Log::Fatal("Binary dataset header is corrupt: num_data=%d, num_features=%d, num_total_features=%d",
               dataset->num_data_, dataset->num_features_, dataset->num_total_features_);
  }
  const int num_features = dataset->num_features_;
  const int num_total_features = dataset->num_total_features_;

  dataset->used_feature_map_ = read_ints(num_total_features, true);
  // num_groups
  dataset->num_groups_ = reader.ReadAligned<int>();
  const int num_groups = dataset->num_groups_;
  if (num_groups < 0 || num_groups > num_features || (num_features > 0 && num_groups == 0)) {
    Log::Fatal("Binary dataset header is corrupt: %d feature groups for %d features", num_groups, num_features);
  }
  // real_feature_idx_, feature2group, feature2subfeature
  dataset->real_feature_idx_ = read_ints(num_features, true);
  dataset->feature2group_ = read_ints(num_features, true);
  dataset->feature2subfeature_ = read_ints(num_features, true);
  // group_bin_boundaries
  dataset->group_bin_boundaries_.clear();
  const char* boundaries = reader.TakeArray(static_cast<size_t>(num_groups) + 1, sizeof(uint64_t), false);
  for (int i = 0; i < num_groups + 1; ++i) {
    uint64_t boundary;
    std::memcpy(&boundary, boundaries + sizeof(uint64_t) * i, sizeof(boundary));
    dataset->group_bin_boundaries_.push_back(boundary);
  }
  // the boundaries are the groups' offsets into the histogram buffer, which is sized from the groups' own bin
  // counts: the per-group widths are checked against the feature groups once they are loaded, so the first
  // offset must be 0 for the last one to stay inside the buffer
  if (dataset->group_bin_boundaries_.front() != 0) {
    Log::Fatal("Binary dataset header is corrupt: group bin boundaries start at %llu, not 0",
               static_cast<unsigned long long>(dataset->group_bin_boundaries_.front()));  // NOLINT(runtime/int): %llu format
  }
  // group_feature_start_, group_feature_cnt_
  dataset->group_feature_start_ = read_ints(num_groups, true);
  dataset->group_feature_cnt_ = read_ints(num_groups, true);

  // the cross-references between those arrays
  for (int i = 0; i < num_total_features; ++i) {
    const int inner = dataset->used_feature_map_[i];
    if (inner < -1 || inner >= num_features) {
      Log::Fatal("Binary dataset header is corrupt: feature %d maps to inner feature %d", i, inner);
    }
  }
  for (int g = 0; g < num_groups; ++g) {
    const int start = dataset->group_feature_start_[g];
    const int cnt = dataset->group_feature_cnt_[g];
    if (start < 0 || cnt < 1 || start > num_features - cnt) {
      Log::Fatal("Binary dataset header is corrupt: group %d covers features [%d, %d+%d)", g, start, start, cnt);
    }
    if (dataset->group_bin_boundaries_[g + 1] < dataset->group_bin_boundaries_[g]) {
      Log::Fatal("Binary dataset header is corrupt: group bin boundaries must be non-decreasing");
    }
  }
  for (int i = 0; i < num_features; ++i) {
    const int real = dataset->real_feature_idx_[i];
    const int group = dataset->feature2group_[i];
    const int sub = dataset->feature2subfeature_[i];
    if (real < 0 || real >= num_total_features || group < 0 || group >= num_groups || sub < 0 ||
        sub >= dataset->group_feature_cnt_[group]) {
      Log::Fatal("Binary dataset header is corrupt: inner feature %d (real %d, group %d, sub-feature %d)",
                 i, real, group, sub);
    }
  }

  if (!config_.max_bin_by_feature.empty()) {
    CheckMaxBinByFeature(config_.max_bin_by_feature, dataset->num_total_features_);
    dataset->max_bin_by_feature_.resize(dataset->num_total_features_);
    dataset->max_bin_by_feature_.assign(config_.max_bin_by_feature.begin(), config_.max_bin_by_feature.end());
    reader.TakeArray(static_cast<size_t>(num_total_features), sizeof(int32_t), true);
  } else {
    dataset->max_bin_by_feature_ = read_ints(num_total_features, true);
  }
  if (ArrayArgs<int32_t>::CheckAll(dataset->max_bin_by_feature_, -1)) {
    dataset->max_bin_by_feature_.clear();
  }

  // get feature names
  dataset->feature_names_.clear();
  for (int i = 0; i < num_total_features; ++i) {
    const int str_len = reader.ReadAligned<int>();
    if (str_len < 0) {
      Log::Fatal("Binary dataset header is corrupt: feature name %d has length %d", i, str_len);
    }
    const char* name = reader.TakeArray(static_cast<size_t>(str_len), sizeof(char), true);
    dataset->feature_names_.emplace_back(name, static_cast<size_t>(str_len));
  }
  // get forced_bin_bounds_
  dataset->forced_bin_bounds_ = std::vector<std::vector<double>>(num_total_features, std::vector<double>());
  for (int i = 0; i < num_total_features; ++i) {
    const int num_bounds = reader.ReadAligned<int>();
    if (num_bounds < 0) {
      Log::Fatal("Binary dataset header is corrupt: feature %d has %d forced bin bounds", i, num_bounds);
    }
    const char* bounds = reader.TakeArray(static_cast<size_t>(num_bounds), sizeof(double), false);
    dataset->forced_bin_bounds_[i].resize(static_cast<size_t>(num_bounds));
    if (num_bounds > 0) {
      std::memcpy(dataset->forced_bin_bounds_[i].data(), bounds, sizeof(double) * num_bounds);
    }
  }
}

void DatasetLoader::CheckDataset(const Dataset* dataset, bool is_load_from_binary) {
  if (dataset->num_data_ <= 0) {
    Log::Fatal("Data file %s is empty", dataset->data_filename_.c_str());
  }
  if (dataset->feature_names_.size() != static_cast<size_t>(dataset->num_total_features_)) {
    Log::Fatal("Size of feature name error, should be %d, got %d", dataset->num_total_features_,
               static_cast<int>(dataset->feature_names_.size()));
  }
  bool is_feature_order_by_group = true;
  int last_group = -1;
  int last_sub_feature = -1;
  // if features are ordered, not need to use hist_buf
  for (int i = 0; i < dataset->num_features_; ++i) {
    int group = dataset->feature2group_[i];
    int sub_feature = dataset->feature2subfeature_[i];
    if (group < last_group) {
      is_feature_order_by_group = false;
    } else if (group == last_group) {
      if (sub_feature <= last_sub_feature) {
        is_feature_order_by_group = false;
        break;
      }
    }
    last_group = group;
    last_sub_feature = sub_feature;
  }
  if (!is_feature_order_by_group) {
    Log::Fatal("Features in dataset should be ordered by group");
  }

  if (is_load_from_binary) {
    if (dataset->max_bin_ != config_.max_bin) {
      Log::Fatal("Dataset was constructed with parameter max_bin=%d. It cannot be changed to %d when loading from binary file.",
                 dataset->max_bin_, config_.max_bin);
    }
    if (dataset->min_data_in_bin_ != config_.min_data_in_bin) {
      Log::Fatal("Dataset was constructed with parameter min_data_in_bin=%d. It cannot be changed to %d when loading from binary file.",
                 dataset->min_data_in_bin_, config_.min_data_in_bin);
    }
    if (dataset->use_missing_ != config_.use_missing) {
      Log::Fatal("Dataset was constructed with parameter use_missing=%d. It cannot be changed to %d when loading from binary file.",
                 dataset->use_missing_, config_.use_missing);
    }
    if (dataset->zero_as_missing_ != config_.zero_as_missing) {
      Log::Fatal("Dataset was constructed with parameter zero_as_missing=%d. It cannot be changed to %d when loading from binary file.",
                 dataset->zero_as_missing_, config_.zero_as_missing);
    }
    if (dataset->bin_construct_sample_cnt_ != config_.bin_construct_sample_cnt) {
      Log::Fatal("Dataset was constructed with parameter bin_construct_sample_cnt=%d. It cannot be changed to %d when loading from binary file.",
                 dataset->bin_construct_sample_cnt_, config_.bin_construct_sample_cnt);
    }
    if ((dataset->max_bin_by_feature_.size() != config_.max_bin_by_feature.size()) ||
        !std::equal(dataset->max_bin_by_feature_.begin(), dataset->max_bin_by_feature_.end(),
            config_.max_bin_by_feature.begin())) {
      Log::Fatal("Parameter max_bin_by_feature cannot be changed when loading from binary file.");
    }

    if (config_.label_column != "") {
      Log::Warning("Parameter label_column works only in case of loading data directly from text file. It will be ignored when loading from binary file.");
    }
    if (config_.weight_column != "") {
      Log::Warning("Parameter weight_column works only in case of loading data directly from text file. It will be ignored when loading from binary file.");
    }
    if (config_.group_column != "") {
      Log::Warning("Parameter group_column works only in case of loading data directly from text file. It will be ignored when loading from binary file.");
    }
    if (config_.ignore_column != "") {
      Log::Warning("Parameter ignore_column works only in case of loading data directly from text file. It will be ignored when loading from binary file.");
    }
    if (config_.two_round) {
      Log::Warning("Parameter two_round works only in case of loading data directly from text file. It will be ignored when loading from binary file.");
    }
    if (config_.header) {
      Log::Warning("Parameter header works only in case of loading data directly from text file. It will be ignored when loading from binary file.");
    }
  }
}

std::vector<std::string> DatasetLoader::LoadTextDataToMemory(const char* filename, const Metadata& metadata,
                                                             int rank, int num_machines, int* num_global_data,
                                                             std::vector<data_size_t>* used_data_indices) {
  TextReader<data_size_t> text_reader(filename, config_.header, config_.file_load_progress_interval_bytes);
  used_data_indices->clear();
  if (num_machines == 1 || config_.pre_partition) {
    // read all lines
    *num_global_data = text_reader.ReadAllLines();
  } else {  // need partition data
            // get query data
    const data_size_t* query_boundaries = metadata.query_boundaries();

    if (query_boundaries == nullptr) {
      // if not contain query data, minimal sample unit is one record
      *num_global_data = text_reader.ReadAndFilterLines([this, rank, num_machines](data_size_t) {
        if (random_.NextShort(0, num_machines) == rank) {
          return true;
        } else {
          return false;
        }
      }, used_data_indices);
    } else {
      // if contain query data, minimal sample unit is one query
      data_size_t num_queries = metadata.num_queries();
      data_size_t qid = -1;
      bool is_query_used = false;
      *num_global_data = text_reader.ReadAndFilterLines(
        [this, rank, num_machines, &qid, &query_boundaries, &is_query_used, num_queries]
      (data_size_t line_idx) {
        if (qid >= num_queries) {
          Log::Fatal("Current query exceeds the range of the query file,\n"
                     "please ensure the query file is correct");
        }
        if (line_idx >= query_boundaries[qid + 1]) {
          // if is new query
          is_query_used = false;
          if (random_.NextShort(0, num_machines) == rank) {
            is_query_used = true;
          }
          ++qid;
        }
        return is_query_used;
      }, used_data_indices);
    }
  }
  return std::move(text_reader.Lines());
}

std::vector<std::string> DatasetLoader::SampleTextDataFromMemory(const std::vector<std::string>& data) {
  int sample_cnt = config_.bin_construct_sample_cnt;
  if (static_cast<size_t>(sample_cnt) > data.size()) {
    sample_cnt = static_cast<int>(data.size());
  }
  auto sample_indices = random_.Sample(static_cast<int>(data.size()), sample_cnt);
  std::vector<std::string> out(sample_indices.size());
  for (size_t i = 0; i < sample_indices.size(); ++i) {
    const size_t idx = sample_indices[i];
    out[i] = data[idx];
  }
  return out;
}

std::vector<std::string> DatasetLoader::SampleTextDataFromFile(const char* filename, const Metadata& metadata,
                                                               int rank, int num_machines, int* num_global_data,
                                                               std::vector<data_size_t>* used_data_indices) {
  const data_size_t sample_cnt = static_cast<data_size_t>(config_.bin_construct_sample_cnt);
  TextReader<data_size_t> text_reader(filename, config_.header, config_.file_load_progress_interval_bytes);
  std::vector<std::string> out_data;
  if (num_machines == 1 || config_.pre_partition) {
    *num_global_data = static_cast<data_size_t>(text_reader.SampleFromFile(&random_, sample_cnt, &out_data));
  } else {  // need partition data
            // get query data
    const data_size_t* query_boundaries = metadata.query_boundaries();
    if (query_boundaries == nullptr) {
      // if not contain query file, minimal sample unit is one record
      *num_global_data = text_reader.SampleAndFilterFromFile([this, rank, num_machines]
      (data_size_t) {
        if (random_.NextShort(0, num_machines) == rank) {
          return true;
        } else {
          return false;
        }
      }, used_data_indices, &random_, sample_cnt, &out_data);
    } else {
      // if contain query file, minimal sample unit is one query
      data_size_t num_queries = metadata.num_queries();
      data_size_t qid = -1;
      bool is_query_used = false;
      *num_global_data = text_reader.SampleAndFilterFromFile(
        [this, rank, num_machines, &qid, &query_boundaries, &is_query_used, num_queries]
      (data_size_t line_idx) {
        if (qid >= num_queries) {
          Log::Fatal("Query id exceeds the range of the query file, "
                     "please ensure the query file is correct");
        }
        if (line_idx >= query_boundaries[qid + 1]) {
          // if is new query
          is_query_used = false;
          if (random_.NextShort(0, num_machines) == rank) {
            is_query_used = true;
          }
          ++qid;
        }
        return is_query_used;
      }, used_data_indices, &random_, sample_cnt, &out_data);
    }
  }
  return out_data;
}

void DatasetLoader::ConstructBinMappersFromTextData(int rank, int num_machines,
                                                    const std::vector<std::string>& sample_data,
                                                    const Parser* parser, Dataset* dataset) {
  auto t1 = std::chrono::high_resolution_clock::now();
  const int sample_size = static_cast<int>(sample_data.size());
  std::vector<std::vector<double>> sample_values;
  std::vector<std::vector<int>> sample_indices;
  const int parse_threads = std::min<int>(OMP_NUM_THREADS(), std::max<int>(1, sample_size / 256));
  if (parse_threads <= 1) {
    std::vector<std::pair<int, double>> oneline_features;
    double label = 0.0;
    for (int i = 0; i < sample_size; ++i) {
      oneline_features.clear();
      // parse features
      parser->ParseOneLine(sample_data[i].c_str(), &oneline_features, &label);
      for (const std::pair<int, double>& inner_data : oneline_features) {
        if (inner_data.first < 0) {
          continue;
        }
        if (static_cast<size_t>(inner_data.first) >= sample_values.size()) {
          sample_values.resize(static_cast<size_t>(inner_data.first) + 1);
          sample_indices.resize(static_cast<size_t>(inner_data.first) + 1);
        }
        if (std::fabs(inner_data.second) > kZeroThreshold || std::isnan(inner_data.second)) {
          sample_values[static_cast<size_t>(inner_data.first)].emplace_back(inner_data.second);
          sample_indices[static_cast<size_t>(inner_data.first)].emplace_back(i);
        }
      }
    }
  } else {
    // Parse contiguous sample chunks in parallel into flat per-chunk entry buffers,
    // then scatter in chunk order to preserve the exact deterministic sample ordering.
    // Iterate over chunk indices (not omp_get_thread_num()) so every chunk is processed
    // even when OpenMP supplies a smaller team (OMP_THREAD_LIMIT, OMP_DYNAMIC, nested team).
    struct SampleEntry {
      int32_t col;
      int32_t row;
      double val;
    };
    const int chunk = (sample_size + parse_threads - 1) / parse_threads;
    std::vector<std::vector<SampleEntry>> thread_entries(static_cast<size_t>(parse_threads));
    std::vector<int> thread_max_cols(static_cast<size_t>(parse_threads), 0);

    OMP_INIT_EX();
    #pragma omp parallel for num_threads(parse_threads) schedule(static, 1)
    for (int t = 0; t < parse_threads; ++t) {
      OMP_LOOP_EX_BEGIN();
      const int start = std::min(sample_size, t * chunk);
      const int end = std::min(sample_size, start + chunk);
      auto& entries = thread_entries[static_cast<size_t>(t)];
      int local_max_cols = 0;
      std::vector<std::pair<int, double>> oneline_features;
      double label = 0.0;
      for (int i = start; i < end; ++i) {
        oneline_features.clear();
        parser->ParseOneLine(sample_data[i].c_str(), &oneline_features, &label);
        for (const std::pair<int, double>& inner_data : oneline_features) {
          if (inner_data.first < 0) {
            continue;
          }
          if (inner_data.first + 1 > local_max_cols) {
            local_max_cols = inner_data.first + 1;
          }
          if (std::fabs(inner_data.second) > kZeroThreshold || std::isnan(inner_data.second)) {
            entries.push_back({inner_data.first, i, inner_data.second});
          }
        }
      }
      thread_max_cols[static_cast<size_t>(t)] = local_max_cols;
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();

    int total_cols = 0;
    for (int t = 0; t < parse_threads; ++t) {
      total_cols = std::max(total_cols, thread_max_cols[static_cast<size_t>(t)]);
    }
    sample_values.resize(static_cast<size_t>(total_cols));
    sample_indices.resize(static_cast<size_t>(total_cols));
    if (total_cols > 0) {
      const int64_t count_table_elems = static_cast<int64_t>(parse_threads) * static_cast<int64_t>(total_cols);
      if (count_table_elems <= 4LL * 1024 * 1024) {
        std::vector<size_t> counts(static_cast<size_t>(count_table_elems), 0);
        #pragma omp parallel for num_threads(parse_threads) schedule(static, 1)
        for (int t = 0; t < parse_threads; ++t) {
          size_t* my_counts = counts.data() + static_cast<size_t>(t) * static_cast<size_t>(total_cols);
          for (const auto& e : thread_entries[static_cast<size_t>(t)]) {
            ++my_counts[e.col];
          }
        }
        #pragma omp parallel for num_threads(parse_threads) schedule(static)
        for (int col = 0; col < total_cols; ++col) {
          size_t sum = 0;
          for (int t = 0; t < parse_threads; ++t) {
            size_t& entry = counts[static_cast<size_t>(t) * static_cast<size_t>(total_cols) + static_cast<size_t>(col)];
            const size_t c = entry;
            entry = sum;
            sum += c;
          }
          sample_values[static_cast<size_t>(col)].resize(sum);
          sample_indices[static_cast<size_t>(col)].resize(sum);
        }
        #pragma omp parallel for num_threads(parse_threads) schedule(static, 1)
        for (int t = 0; t < parse_threads; ++t) {
          size_t* my_offsets = counts.data() + static_cast<size_t>(t) * static_cast<size_t>(total_cols);
          for (const auto& e : thread_entries[static_cast<size_t>(t)]) {
            const size_t pos = my_offsets[e.col]++;
            sample_values[static_cast<size_t>(e.col)][pos] = e.val;
            sample_indices[static_cast<size_t>(e.col)][pos] = e.row;
          }
        }
      } else {
        std::vector<size_t> col_counts(static_cast<size_t>(total_cols), 0);
        for (int t = 0; t < parse_threads; ++t) {
          for (const auto& e : thread_entries[static_cast<size_t>(t)]) {
            ++col_counts[static_cast<size_t>(e.col)];
          }
        }
        for (int col = 0; col < total_cols; ++col) {
          sample_values[static_cast<size_t>(col)].reserve(col_counts[static_cast<size_t>(col)]);
          sample_indices[static_cast<size_t>(col)].reserve(col_counts[static_cast<size_t>(col)]);
        }
        for (int t = 0; t < parse_threads; ++t) {
          for (const auto& e : thread_entries[static_cast<size_t>(t)]) {
            sample_values[static_cast<size_t>(e.col)].emplace_back(e.val);
            sample_indices[static_cast<size_t>(e.col)].emplace_back(e.row);
          }
        }
      }
    }
  }

  dataset->feature_groups_.clear();
  dataset->num_total_features_ = std::max(static_cast<int>(sample_values.size()), parser->NumFeatures());
  if (num_machines > 1) {
    dataset->num_total_features_ = Network::GlobalSyncUpByMax(dataset->num_total_features_);
  }
  if (!feature_names_.empty()) {
    CHECK_EQ(dataset->num_total_features_, static_cast<int>(feature_names_.size()));
  }

  if (!config_.max_bin_by_feature.empty()) {
    CheckMaxBinByFeature(config_.max_bin_by_feature, dataset->num_total_features_);
  }

  // get forced split
  std::string forced_bins_path = config_.forcedbins_filename;
  std::vector<std::vector<double>> forced_bin_bounds = DatasetLoader::GetForcedBins(forced_bins_path,
                                                                                    dataset->num_total_features_,
                                                                                    categorical_features_);

  // check the range of label_idx, weight_idx and group_idx
  // skip label check if user input parser config file,
  // because label id is got from raw features while dataset features are consistent with customized parser.
  if (dataset->parser_config_str_.empty() && (label_idx_ < 0 || label_idx_ > dataset->num_total_features_)) {
    Log::Fatal("label_column %d is out of range for the columns of the data", label_idx_);
  }
  if (weight_idx_ >= dataset->num_total_features_) {
    Log::Fatal("weight_column %d is out of range: the data has %d columns besides the label", weight_idx_,
               dataset->num_total_features_);
  }
  if (group_idx_ >= dataset->num_total_features_) {
    Log::Fatal("group_column %d is out of range: the data has %d columns besides the label", group_idx_,
               dataset->num_total_features_);
  }

  // fill feature_names_ if not header
  if (feature_names_.empty()) {
    for (int i = 0; i < dataset->num_total_features_; ++i) {
      std::stringstream str_buf;
      str_buf << "Column_" << i;
      feature_names_.push_back(str_buf.str());
    }
  }
  dataset->set_feature_names(feature_names_);
  CheckFeatureIndexParams(categorical_features_, ignore_features_, dataset->num_total_features_);
  std::vector<std::unique_ptr<BinMapper>> bin_mappers(dataset->num_total_features_);
  const data_size_t filter_cnt = (dataset->num_data_ > 0)
      ? static_cast<data_size_t>(
            static_cast<double>(config_.min_data_in_leaf * sample_data.size()) / dataset->num_data_)
      : 0;
  // start find bins
  if (num_machines == 1) {
    // if only one machine, find bin locally
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(guided)
    for (int i = 0; i < static_cast<int>(sample_values.size()); ++i) {
      OMP_LOOP_EX_BEGIN();
      if (ignore_features_.count(i) > 0) {
        bin_mappers[i] = nullptr;
        continue;
      }
      BinType bin_type = BinType::NumericalBin;
      if (categorical_features_.count(i)) {
        bin_type = BinType::CategoricalBin;
        CheckNotMonotoneCategorical(i);
      }
      bin_mappers[i].reset(new BinMapper());
      if (config_.max_bin_by_feature.empty()) {
        bin_mappers[i]->FindBin(sample_values[i].data(), static_cast<int>(sample_values[i].size()),
                                sample_data.size(), config_.max_bin, config_.min_data_in_bin,
                                filter_cnt, config_.feature_pre_filter, bin_type, config_.use_missing, config_.zero_as_missing,
                                forced_bin_bounds[i], config_.tail_bin_fraction, config_.max_cat_bins);
      } else {
        bin_mappers[i]->FindBin(sample_values[i].data(), static_cast<int>(sample_values[i].size()),
                                sample_data.size(), config_.max_bin_by_feature[i],
                                config_.min_data_in_bin, filter_cnt, config_.feature_pre_filter, bin_type, config_.use_missing,
                                config_.zero_as_missing, forced_bin_bounds[i], config_.tail_bin_fraction,
                                config_.max_cat_bins);
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  } else {
    {
      const std::vector<int> num_per_col = Common::VectorSize<double>(sample_values);
      worker_sample::WarnOnSkewedSamples(Common::Vector2Ptr<double>(&sample_values).data(), num_per_col.data(),
                                         static_cast<int>(sample_values.size()), dataset->num_total_features_,
                                         sample_data.size(), ignore_features_, feature_names_,
                                         static_cast<uint64_t>(config_.data_random_seed));
    }
    // start and len will store the process feature indices for different machines
    // machine i will find bins for features in [ start[i], start[i] + len[i] )
    std::vector<int> start(num_machines);
    std::vector<int> len(num_machines);
    int step = (dataset->num_total_features_ + num_machines - 1) / num_machines;
    if (step < 1) {
      step = 1;
    }

    start[0] = 0;
    for (int i = 0; i < num_machines - 1; ++i) {
      len[i] = std::min(step, dataset->num_total_features_ - start[i]);
      start[i + 1] = start[i] + len[i];
    }
    len[num_machines - 1] = dataset->num_total_features_ - start[num_machines - 1];
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(guided)
    for (int i = 0; i < len[rank]; ++i) {
      OMP_LOOP_EX_BEGIN();
      if (ignore_features_.count(start[rank] + i) > 0) {
        continue;
      }
      BinType bin_type = BinType::NumericalBin;
      if (categorical_features_.count(start[rank] + i)) {
        bin_type = BinType::CategoricalBin;
        CheckNotMonotoneCategorical(start[rank] + i);
      }
      bin_mappers[i].reset(new BinMapper());
      if (static_cast<int>(sample_values.size()) <= start[rank] + i) {
        continue;
      }
      if (config_.max_bin_by_feature.empty()) {
        bin_mappers[i]->FindBin(sample_values[start[rank] + i].data(),
                                static_cast<int>(sample_values[start[rank] + i].size()),
                                sample_data.size(), config_.max_bin, config_.min_data_in_bin,
                                filter_cnt, config_.feature_pre_filter, bin_type, config_.use_missing, config_.zero_as_missing,
                                forced_bin_bounds[start[rank] + i], config_.tail_bin_fraction, config_.max_cat_bins);
      } else {
        bin_mappers[i]->FindBin(sample_values[start[rank] + i].data(),
                                static_cast<int>(sample_values[start[rank] + i].size()),
                                sample_data.size(), config_.max_bin_by_feature[start[rank] + i],
                                config_.min_data_in_bin, filter_cnt, config_.feature_pre_filter, bin_type,
                                config_.use_missing, config_.zero_as_missing, forced_bin_bounds[start[rank] + i],
                                config_.tail_bin_fraction, config_.max_cat_bins);
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    comm_size_t self_buf_size = 0;
    for (int i = 0; i < len[rank]; ++i) {
      if (ignore_features_.count(start[rank] + i) > 0) {
        continue;
      }
      self_buf_size += static_cast<comm_size_t>(bin_mappers[i]->SizesInByte());
    }
    std::vector<char> input_buffer(self_buf_size);
    auto cp_ptr = input_buffer.data();
    for (int i = 0; i < len[rank]; ++i) {
      if (ignore_features_.count(start[rank] + i) > 0) {
        continue;
      }
      bin_mappers[i]->CopyTo(cp_ptr);
      cp_ptr += bin_mappers[i]->SizesInByte();
      // free
      bin_mappers[i].reset(nullptr);
    }
    std::vector<comm_size_t> size_len = Network::GlobalArray(self_buf_size);
    std::vector<comm_size_t> size_start(num_machines, 0);
    for (int i = 1; i < num_machines; ++i) {
      size_start[i] = size_start[i - 1] + size_len[i - 1];
    }
    comm_size_t total_buffer_size = size_start[num_machines - 1] + size_len[num_machines - 1];
    std::vector<char> output_buffer(total_buffer_size);
    // gather global feature bin mappers
    Network::Allgather(input_buffer.data(), size_start.data(), size_len.data(), output_buffer.data(), total_buffer_size);
    cp_ptr = output_buffer.data();
    // restore features bins from buffer
    for (int i = 0; i < dataset->num_total_features_; ++i) {
      if (ignore_features_.count(i) > 0) {
        bin_mappers[i] = nullptr;
        continue;
      }
      bin_mappers[i].reset(new BinMapper());
      // the gathered buffer comes from the other machines: read each mapper within what is left of it
      const char* gathered_end = output_buffer.data() + output_buffer.size();
      if (cp_ptr > gathered_end) {
        Log::Fatal("The bin mappers gathered from the other machines are shorter than their features need");
      }
      cp_ptr += bin_mappers[i]->CopyFrom(cp_ptr, static_cast<size_t>(gathered_end - cp_ptr));
    }
  }
  CheckCategoricalFeatureNumBin(bin_mappers, config_.max_bin, config_.max_bin_by_feature);
  dataset->Construct(&bin_mappers, dataset->num_total_features_, forced_bin_bounds, Common::Vector2Ptr<int>(&sample_indices).data(),
                     Common::Vector2Ptr<double>(&sample_values).data(),
                     Common::VectorSize<int>(sample_indices).data(), static_cast<int>(sample_indices.size()), sample_data.size(), config_);
  if (dataset->has_raw()) {
    dataset->ResizeRaw(static_cast<int>(sample_data.size()));
  }

  auto t2 = std::chrono::high_resolution_clock::now();
  Log::Info("Construct bin mappers from text data time %.2f seconds",
            std::chrono::duration<double, std::milli>(t2 - t1).count() * 1e-3);
}

namespace {

struct TextPushTables {
  struct ColInfo {
    Bin* target = nullptr;
    const BinMapper* mapper = nullptr;
    uint32_t most_freq_bin = 0;
    uint32_t bin_add_offset = 0;
    int feature_idx = -1;
  };
  struct ZeroPushEntry {
    int feature_idx;
    Bin* target;
    uint32_t zero_bin;
  };

  int num_total_features = 0;
  int num_features = 0;
  bool has_raw = false;
  std::vector<ColInfo> col_info;
  std::vector<ZeroPushEntry> zero_push_entries;

  explicit TextPushTables(Dataset* dataset)
      : num_total_features(dataset->num_total_features()),
        num_features(dataset->num_features()),
        has_raw(dataset->has_raw()),
        col_info(static_cast<size_t>(std::max(0, dataset->num_total_features()))) {
    for (int col = 0; col < num_total_features; ++col) {
      const Dataset::ColumnPushHandle h = dataset->GetColumnPushHandle(col);
      if (h.target != nullptr) {
        col_info[static_cast<size_t>(col)] = {
            h.target, h.mapper, h.most_freq_bin, h.bin_add_offset, dataset->InnerFeatureIndex(col)};
      }
    }
    const auto& need_zeros = dataset->feature_need_push_zeros();
    if (!need_zeros.empty()) {
      zero_push_entries.reserve(need_zeros.size());
      for (int fidx : need_zeros) {
        const int real_col = dataset->RealFeatureIndex(fidx);
        const Dataset::ColumnPushHandle h = dataset->GetColumnPushHandle(real_col);
        if (h.target != nullptr) {
          const uint32_t zb = h.EncodeValue(0.0);
          if (zb != Bin::kSkipBin) {
            zero_push_entries.push_back({fidx, h.target, zb});
          }
        }
      }
    }
  }
};

}  // namespace

/*! \brief Extract local features from memory */
void DatasetLoader::ExtractFeaturesFromMemory(std::vector<std::string>* text_data, const Parser* parser, Dataset* dataset) {
  auto& ref_text_data = *text_data;
  TextPushTables tables(dataset);
  const bool need_zeros = !tables.zero_push_entries.empty();
  const bool has_raw = tables.has_raw;
  const int num_total_features = tables.num_total_features;
  const int num_features = tables.num_features;
  const auto* col_info_ptr = tables.col_info.data();

  std::vector<double> init_score;
  if (predict_fun_) {
    init_score.resize(InitScoreSize(dataset->num_data_, num_class_));
  }

  OMP_INIT_EX();
  #pragma omp parallel num_threads(OMP_NUM_THREADS())
  {
    const int tid = omp_get_thread_num();
    std::vector<std::pair<int, double>> oneline_features;
    Dataset::RowPushScratch scratch;
    std::vector<double> oneline_init_score(predict_fun_ ? static_cast<size_t>(num_class_) : 0);
    std::vector<double> feature_row(has_raw ? static_cast<size_t>(num_features) : 0);
    const bool has_raw_double = dataset->has_raw_double();
    double tmp_label = 0.0;

    #pragma omp for schedule(static)
    for (data_size_t i = 0; i < dataset->num_data_; ++i) {
      OMP_LOOP_EX_BEGIN();
      oneline_features.clear();
      // parser
      parser->ParseOneLine(ref_text_data[i].c_str(), &oneline_features, &tmp_label);
      if (predict_fun_) {
        predict_fun_(oneline_features, oneline_init_score.data());
        for (int k = 0; k < num_class_; ++k) {
          init_score[InitScoreOffset(k, dataset->num_data_, i)] = static_cast<double>(oneline_init_score[k]);
        }
      }
      // set label
      dataset->metadata_.SetLabelAt(i, static_cast<label_t>(tmp_label));
      // free processed line:
      ref_text_data[i].clear();
      // shrink_to_fit will be very slow in linux, and seems not free memory, disable for now
      // text_reader_->Lines()[i].shrink_to_fit();
      if (need_zeros) {
        scratch.Prepare(num_features);
      }
      if (has_raw) {
        std::fill(feature_row.begin(), feature_row.end(), 0.0);
      }
      // push data
      for (const auto& inner_data : oneline_features) {
        if (inner_data.first < 0 || inner_data.first >= num_total_features) {
          continue;
        }
        const auto& ci = col_info_ptr[inner_data.first];
        if (ci.target != nullptr) {
          if (need_zeros) {
            scratch.Mark(ci.feature_idx);
          }
          const uint32_t b = ci.mapper->ValueToBin(inner_data.second);
          if (b != ci.most_freq_bin) {
            ci.target->Push(tid, i, b + ci.bin_add_offset);
          }
          if (has_raw) {
            feature_row[static_cast<size_t>(ci.feature_idx)] = inner_data.second;
          }
        } else {
          if (inner_data.first == weight_idx_) {
            dataset->metadata_.SetWeightAt(i, static_cast<label_t>(inner_data.second));
          } else if (inner_data.first == group_idx_) {
            dataset->metadata_.SetQueryAt(i, static_cast<data_size_t>(inner_data.second));
          }
        }
      }
      if (has_raw) {
        for (size_t j = 0; j < feature_row.size(); ++j) {
          int feat_ind = dataset->numeric_feature_map_[j];
          if (feat_ind >= 0) {
            dataset->raw_data_[feat_ind][i] = static_cast<float>(feature_row[j]);
            if (has_raw_double) {
              dataset->raw_data_double_[feat_ind][i] = feature_row[j];
            }
          }
        }
      }
      if (need_zeros) {
        for (const auto& zp : tables.zero_push_entries) {
          if (!scratch.IsMarked(zp.feature_idx)) {
            zp.target->Push(tid, i, zp.zero_bin);
          }
        }
      }
      OMP_LOOP_EX_END();
    }
  }
  OMP_THROW_EX();
  if (predict_fun_) {
    // metadata_ will manage space of init_score
    dataset->metadata_.SetInitScore(init_score.data(), static_cast<data_size_t>(init_score.size()));
  }
  dataset->FinishLoad();
  // text data can be free after loaded feature values
  text_data->clear();
}

/*! \brief Extract local features from file */
void DatasetLoader::ExtractFeaturesFromFile(const char* filename, const Parser* parser,
                                            const std::vector<data_size_t>& used_data_indices, Dataset* dataset) {
  std::vector<double> init_score;
  if (predict_fun_) {
    init_score = std::vector<double>(InitScoreSize(dataset->num_data_, num_class_));
  }
  TextPushTables tables(dataset);
  const bool need_zeros = !tables.zero_push_entries.empty();
  const bool has_raw = tables.has_raw;
  const int num_total_features = tables.num_total_features;
  const int num_features = tables.num_features;
  const auto* col_info_ptr = tables.col_info.data();

  std::function<void(data_size_t, const std::vector<std::string>&)> process_fun =
    [this, &init_score, &parser, &dataset, &tables, need_zeros, has_raw,
     num_total_features, num_features, col_info_ptr]
  (data_size_t start_idx, const std::vector<std::string>& lines) {
    const data_size_t num_lines = static_cast<data_size_t>(lines.size());
    OMP_INIT_EX();
    #pragma omp parallel num_threads(OMP_NUM_THREADS())
    {
      const int tid = omp_get_thread_num();
      std::vector<std::pair<int, double>> oneline_features;
      Dataset::RowPushScratch scratch;
      std::vector<double> oneline_init_score(!init_score.empty() ? static_cast<size_t>(num_class_) : 0);
      std::vector<double> feature_row(has_raw ? static_cast<size_t>(num_features) : 0);
      const bool has_raw_double = dataset->has_raw_double();
      double tmp_label = 0.0;

      #pragma omp for schedule(static)
      for (data_size_t i = 0; i < num_lines; ++i) {
        OMP_LOOP_EX_BEGIN();
        const data_size_t row_idx = start_idx + i;
        oneline_features.clear();
        // parser
        parser->ParseOneLine(lines[i].c_str(), &oneline_features, &tmp_label);
        // set initial score
        if (!init_score.empty()) {
          predict_fun_(oneline_features, oneline_init_score.data());
          for (int k = 0; k < num_class_; ++k) {
            init_score[InitScoreOffset(k, dataset->num_data_, row_idx)] = static_cast<double>(oneline_init_score[k]);
          }
        }
        // set label
        dataset->metadata_.SetLabelAt(row_idx, static_cast<label_t>(tmp_label));
        if (need_zeros) {
          scratch.Prepare(num_features);
        }
        if (has_raw) {
          std::fill(feature_row.begin(), feature_row.end(), 0.0);
        }
        // push data
        for (const auto& inner_data : oneline_features) {
          if (inner_data.first < 0 || inner_data.first >= num_total_features) {
            continue;
          }
          const auto& ci = col_info_ptr[inner_data.first];
          if (ci.target != nullptr) {
            if (need_zeros) {
              scratch.Mark(ci.feature_idx);
            }
            const uint32_t b = ci.mapper->ValueToBin(inner_data.second);
            if (b != ci.most_freq_bin) {
              ci.target->Push(tid, row_idx, b + ci.bin_add_offset);
            }
            if (has_raw) {
              feature_row[static_cast<size_t>(ci.feature_idx)] = inner_data.second;
            }
          } else {
            if (inner_data.first == weight_idx_) {
              dataset->metadata_.SetWeightAt(row_idx, static_cast<label_t>(inner_data.second));
            } else if (inner_data.first == group_idx_) {
              dataset->metadata_.SetQueryAt(row_idx, static_cast<data_size_t>(inner_data.second));
            }
          }
        }
        if (has_raw) {
          for (size_t j = 0; j < feature_row.size(); ++j) {
            int feat_ind = dataset->numeric_feature_map_[j];
            if (feat_ind >= 0) {
              dataset->raw_data_[feat_ind][row_idx] = static_cast<float>(feature_row[j]);
              if (has_raw_double) {
                dataset->raw_data_double_[feat_ind][row_idx] = feature_row[j];
              }
            }
          }
        }
        if (need_zeros) {
          for (const auto& zp : tables.zero_push_entries) {
            if (!scratch.IsMarked(zp.feature_idx)) {
              zp.target->Push(tid, row_idx, zp.zero_bin);
            }
          }
        }
        OMP_LOOP_EX_END();
      }
    }
    OMP_THROW_EX();
  };
  TextReader<data_size_t> text_reader(filename, config_.header, config_.file_load_progress_interval_bytes);
  if (!used_data_indices.empty()) {
    // only need part of data
    text_reader.ReadPartAndProcessParallel(used_data_indices, process_fun);
  } else {
    // need full data
    text_reader.ReadAllAndProcessParallel(process_fun);
  }

  // metadata_ will manage space of init_score
  if (!init_score.empty()) {
    dataset->metadata_.SetInitScore(init_score.data(), static_cast<data_size_t>(init_score.size()));
  }
  dataset->FinishLoad();
}

/*! \brief Check can load from binary file */
std::string DatasetLoader::CheckCanLoadFromBin(const char* filename) {
  std::string bin_filename(filename);
  bin_filename.append(".bin");

  auto reader = VirtualFileReader::Make(bin_filename.c_str());

  if (!reader->Init()) {
    bin_filename = std::string(filename);
    reader = VirtualFileReader::Make(bin_filename.c_str());
    if (!reader->Init()) {
      Log::Fatal("Cannot open data file %s", bin_filename.c_str());
    }
  }

  size_t buffer_size = 256;
  auto buffer = std::vector<char>(buffer_size);
  // read size of token
  size_t size_of_token = std::strlen(Dataset::binary_file_token);
  size_t read_cnt = reader->Read(buffer.data(), size_of_token);
  if (read_cnt == size_of_token
      && std::string(buffer.data()) == std::string(Dataset::binary_file_token)) {
    return bin_filename;
  } else {
    return std::string();
  }
}

std::vector<std::vector<double>> DatasetLoader::GetForcedBins(std::string forced_bins_path, int num_total_features,
                                                              const std::unordered_set<int>& categorical_features) {
  std::vector<std::vector<double>> forced_bins(num_total_features, std::vector<double>());
  if (forced_bins_path != "") {
    std::ifstream forced_bins_stream(forced_bins_path.c_str());
    if (forced_bins_stream.fail()) {
      // a file the user names must exist: this was a warning (hidden at verbose < 0), and a mistyped path trained
      // without the forced bins; a missing forcedsplits_filename is already an error
      Log::Fatal("Could not open forced bins file %s", forced_bins_path.c_str());
    } else {
      std::stringstream buffer;
      buffer << forced_bins_stream.rdbuf();
      std::string err;
      Json forced_bins_json = Json::parse(buffer.str(), &err);
      if (!err.empty()) {
        Log::Fatal("Could not parse forced bins file %s: %s", forced_bins_path.c_str(), err.c_str());
      }
      if (!forced_bins_json.is_array()) {
        Log::Fatal("Forced bins file %s must contain a JSON array", forced_bins_path.c_str());
      }
      std::vector<Json> forced_bins_arr = forced_bins_json.array_items();
      for (size_t i = 0; i < forced_bins_arr.size(); ++i) {
        // json11 reads a missing or non-numeric value as 0: "feature": "x" (or null, or no key) put the bounds on
        // feature 0, a non-numeric bound became 0.0, and a bin_upper_bound that is not an array was ignored
        const Json& entry = forced_bins_arr[i];
        if (!entry.is_object() || !entry["feature"].is_number() || !entry["bin_upper_bound"].is_array()) {
          Log::Fatal("Forced bins file %s: each entry needs an integer \"feature\" and a \"bin_upper_bound\" array, got %s",
                     forced_bins_path.c_str(), entry.dump().c_str());
        }
        const double feature_number = entry["feature"].number_value();
        for (const Json& bound : entry["bin_upper_bound"].array_items()) {
          if (!bound.is_number()) {
            Log::Fatal("Forced bins file %s: bin_upper_bound values must be numbers, got %s", forced_bins_path.c_str(),
                       bound.dump().c_str());
          }
        }
        if (feature_number != std::floor(feature_number)) {
          Log::Fatal("Forced bins file %s: \"feature\" must be an integer feature index, got %s", forced_bins_path.c_str(),
                     entry["feature"].dump().c_str());
        }
        if (feature_number < 0 || feature_number >= num_total_features) {
          Log::Fatal("Forced bins file %s names feature %s, outside [0, %d)", forced_bins_path.c_str(),
                     entry["feature"].dump().c_str(), num_total_features);
        }
        const int feature_num = static_cast<int>(feature_number);
        if (categorical_features.count(feature_num)) {
          Log::Warning("Feature %d is categorical. Will ignore forced bins for this feature.", feature_num);
        } else {
          std::vector<Json> bounds_arr = entry["bin_upper_bound"].array_items();
          for (size_t j = 0; j < bounds_arr.size(); ++j) {
            forced_bins[feature_num].push_back(bounds_arr[j].number_value());
          }
        }
      }
      // remove duplicates (std::unique alone only drops adjacent ones), keeping
      // the first occurrence and the given order: FindBin takes the bounds in
      // this order while it has room for them
      for (int i = 0; i < num_total_features; ++i) {
        std::unordered_set<double> seen;
        auto new_end = std::remove_if(forced_bins[i].begin(), forced_bins[i].end(),
                                      [&seen](double bound) { return !seen.insert(bound).second; });
        forced_bins[i].erase(new_end, forced_bins[i].end());
      }
    }
  }
  return forced_bins;
}

void DatasetLoader::CheckCategoricalFeatureNumBin(
  const std::vector<std::unique_ptr<BinMapper>>& bin_mappers,
  const int max_bin, const std::vector<int>& max_bin_by_feature) const {
  bool need_warning = false;
  if (bin_mappers.size() < 1024) {
    for (size_t i = 0; i < bin_mappers.size(); ++i) {
      const int max_bin_for_this_feature = max_bin_by_feature.empty() ? max_bin : max_bin_by_feature[i];
      if (bin_mappers[i] != nullptr && bin_mappers[i]->bin_type() == BinType::CategoricalBin && bin_mappers[i]->num_bin() > max_bin_for_this_feature) {
        need_warning = true;
        break;
      }
    }
  } else {
    const int num_threads = OMP_NUM_THREADS();
    // char, not bool: std::vector<bool> packs the per-thread flags into shared
    // words, so concurrent writes from different threads would race
    std::vector<char> thread_need_warning(num_threads, false);
    Threading::For<size_t>(0, bin_mappers.size(), 1,
      [&bin_mappers, &thread_need_warning, &max_bin_by_feature, max_bin] (int thread_index, size_t start, size_t end) {
        for (size_t i = start; i < end; ++i) {
          thread_need_warning[thread_index] = false;
          const int max_bin_for_this_feature = max_bin_by_feature.empty() ? max_bin : max_bin_by_feature[i];
          if (bin_mappers[i] != nullptr && bin_mappers[i]->bin_type() == BinType::CategoricalBin && bin_mappers[i]->num_bin() > max_bin_for_this_feature) {
            thread_need_warning[thread_index] = true;
            break;
          }
        }
      });
    for (int thread_index = 0; thread_index < num_threads; ++thread_index) {
      if (thread_need_warning[thread_index]) {
        need_warning = true;
        break;
      }
    }
  }

  if (need_warning) {
    Log::Warning("Categorical features with more bins than the configured maximum bin number found.");
    Log::Warning("For categorical features, max_bin and max_bin_by_feature may be ignored with a large number of categories.");
  }
}

}  // namespace Falcata
