/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_APPLICATION_PREDICTOR_HPP_
#define FALCATA_SRC_APPLICATION_PREDICTOR_HPP_

#include <Falcata/boosting.h>
#include <Falcata/dataset.h>
#include <Falcata/meta.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <Falcata/utils/text_reader.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Falcata {

/*!
* \brief Used to predict data with input model
*/
class Predictor {
 public:
  /*!
  * \brief Constructor
  * \param boosting Input boosting model
  * \param start_iteration Start index of the iteration to predict
  * \param num_iteration Number of boosting round
  * \param is_raw_score True if need to predict result with raw score
  * \param predict_leaf_index True to output leaf index instead of prediction score
  * \param predict_contrib True to output feature contributions instead of prediction score
  */
  Predictor(Boosting* boosting, int start_iteration, int num_iteration, bool is_raw_score,
            bool predict_leaf_index, bool predict_contrib, bool early_stop,
            int early_stop_freq, double early_stop_margin,
            bool predict_interactions = false) {
    if (early_stop && !boosting->NeedAccuratePrediction()) {
      PredictionEarlyStopConfig pred_early_stop_config;
      CHECK_GT(early_stop_freq, 0);
      CHECK_GE(early_stop_margin, 0);
      pred_early_stop_config.margin_threshold = early_stop_margin;
      pred_early_stop_config.round_period = early_stop_freq;
      if (boosting->NumberOfClasses() == 1) {
        early_stop_ =
            CreatePredictionEarlyStopInstance("binary", pred_early_stop_config);
      } else {
        early_stop_ = CreatePredictionEarlyStopInstance("multiclass",
                                                        pred_early_stop_config);
      }
      early_stop_ptr_ = &early_stop_;
    } else {
      early_stop_ptr_ = &NoEarlyStop();
    }

    if (predict_contrib && boosting->IsLinear()) {
      Log::Fatal("Predicting SHAP feature contributions is not implemented for linear trees.");
    }
    if (predict_interactions && boosting->IsLinear()) {
      Log::Fatal("Predicting SHAP interaction values is not implemented for linear trees.");
    }

    // the range is resolved once and kept by this predictor: InitPredict would change the range shared by every
    // prediction on the booster, so a later or concurrent prediction with another range would change this one
    const bool need_shap = predict_contrib || predict_interactions;
    range_ = boosting->ResolvePredictRange(start_iteration, num_iteration, need_shap);
    boosting_ = boosting;
    is_raw_score_ = is_raw_score;
    predict_leaf_index_ = predict_leaf_index;
    predict_contrib_ = predict_contrib;
    predict_interactions_ = predict_interactions;
    num_pred_one_row_ = boosting_->NumPredictOneRow64(start_iteration,
        num_iteration, predict_leaf_index, predict_contrib, predict_interactions);
    num_feature_ = boosting_->MaxFeatureIdx() + 1;
    cat_ctr_pool_ = boosting_->GetCatCTRPool();
    feature_pool_ = boosting_->GetFeaturePool();
    oblique_pool_ = boosting_->GetObliquePool();
    if (feature_pool_ != nullptr) {
      const int32_t expected_fp_out =
          (oblique_pool_ != nullptr) ? oblique_pool_->num_raw_features : num_feature_;
      if (feature_pool_->TotalAugmentedFeatures() != expected_fp_out) {
        Log::Fatal("EmbeddedFeaturePool: augmented features (%d) does not match expected feature count (%d).",
                   feature_pool_->TotalAugmentedFeatures(), expected_fp_out);
      }
    }
    if (cat_ctr_pool_ != nullptr) {
      const int32_t expected_ctr_out =
          (feature_pool_ != nullptr)
              ? feature_pool_->num_input_features
              : ((oblique_pool_ != nullptr) ? oblique_pool_->num_raw_features : num_feature_);
      if (cat_ctr_pool_->TotalAugmentedFeatures() != expected_ctr_out) {
        Log::Fatal("EmbeddedCatCTRPool: augmented features (%d) does not match expected feature count (%d).",
                   cat_ctr_pool_->TotalAugmentedFeatures(), expected_ctr_out);
      }
    }
  }

  Predictor(const Predictor&) = delete;
  Predictor& operator=(const Predictor&) = delete;
  Predictor(Predictor&&) = delete;
  Predictor& operator=(Predictor&&) = delete;

  /*!
  * \brief Destructor
  */
  ~Predictor() {
  }

  inline const PredictFunction& GetPredictFunction() const {
    EnsurePredictFunctions();
    return predict_fun_;
  }


  inline const PredictSparseFunction& GetPredictSparseFunction() const {
    EnsurePredictFunctions();
    return predict_sparse_fun_;
  }

  static constexpr int kSparseFeatureThreshold = 100000;

  inline void PredictMapRow(const std::unordered_map<int, double>& features, double* output) const {
    CHECK(!predict_contrib_ && !predict_interactions_);
    if (predict_leaf_index_) {
      boosting_->PredictLeafIndexByMapInRange(features, output, range_);
    } else if (is_raw_score_) {
      boosting_->PredictRawByMapInRange(features, output, early_stop_ptr_, range_);
    } else {
      boosting_->PredictByMapInRange(features, output, early_stop_ptr_, range_);
    }
  }

  inline bool is_predict_contrib() const { return predict_contrib_; }
  inline bool is_predict_interactions() const { return predict_interactions_; }

  inline const EmbeddedCatCTRPool* cat_ctr_pool() const { return cat_ctr_pool_; }

  inline const EmbeddedFeaturePool* feature_pool() const { return feature_pool_; }

  inline const EmbeddedObliquePool* oblique_pool() const { return oblique_pool_; }

  inline bool has_embedded_transform() const {
    return cat_ctr_pool_ != nullptr || feature_pool_ != nullptr || oblique_pool_ != nullptr;
  }

  inline int expected_raw_features() const {
    if (cat_ctr_pool_ != nullptr) {
      return cat_ctr_pool_->num_raw_features;
    }
    if (feature_pool_ != nullptr) {
      return feature_pool_->num_input_features;
    }
    if (oblique_pool_ != nullptr) {
      return oblique_pool_->num_raw_features;
    }
    return num_feature_;
  }

  /*!
  * \brief Thread-safe direct prediction from a dense num_feature_-length row buffer
  *        (already zero-padded and zero-threshold sanitized), bypassing vector<pair> staging.
  */
  inline void PredictDenseRow(const double* features, double* output) const {
    if (predict_leaf_index_) {
      boosting_->PredictLeafIndexInRange(features, output, range_);
    } else if (predict_interactions_) {
      boosting_->PredictInteractionsInRange(features, output, range_);
    } else if (predict_contrib_) {
      boosting_->PredictContribInRange(features, output, range_);
    } else if (is_raw_score_) {
      boosting_->PredictRawInRange(features, output, early_stop_ptr_, range_);
    } else {
      boosting_->PredictInRange(features, output, early_stop_ptr_, range_);
    }
  }

  /*!
  * \brief Thread-safe cache-blocked batch prediction for normal/raw_score/leaf_index dense rows.
  */
  inline void PredictDenseBatch(const double* const* rows, int num_rows, double* output) const {
    CHECK(!predict_contrib_ && !predict_interactions_);
    if (predict_leaf_index_) {
      boosting_->PredictLeafIndexBatchInRange(rows, num_rows, output, range_);
    } else {
      boosting_->PredictDenseBatchInRange(rows, num_rows, output, is_raw_score_, early_stop_ptr_, range_);
    }
  }

  /*!
  * \brief Whether this predictor supports zero-copy native float32 dense prediction.
  */
  inline bool SupportsDenseFloat() const {
    const bool use_early_stop =
        (early_stop_ptr_->round_period > 0 && early_stop_ptr_->round_period <= range_.num_iteration);
    return !predict_leaf_index_ && !predict_contrib_ && !predict_interactions_ && !use_early_stop &&
           boosting_->SupportsDenseFloatPredict();
  }

  /*!
  * \brief Thread-safe zero-copy prediction from a dense float32 row (length >= num_feature_).
  */
  inline void PredictDenseRowFloat(const float* features, double* output) const {
    if (is_raw_score_) {
      boosting_->PredictRawFloatInRange(features, output, range_);
    } else {
      boosting_->PredictFloatInRange(features, output, range_);
    }
  }

  /*!
  * \brief Thread-safe zero-copy cache-blocked batch prediction for dense float32 rows.
  */
  inline void PredictDenseBatchFloat(const float* const* rows, int num_rows, double* output) const {
    boosting_->PredictDenseBatchFloatInRange(rows, num_rows, output, is_raw_score_, range_);
  }

  inline int num_feature() const { return num_feature_; }
  inline int64_t num_pred_one_row() const { return num_pred_one_row_; }
  inline int num_trees_in_range() const {
    return range_.num_iteration * boosting_->NumModelPerIteration();
  }
  inline bool needs_zero_threshold_sanitize() const {
    return boosting_->NeedsZeroThresholdSanitize();
  }
  inline bool is_composite() const {
    return boosting_->IsComposite();
  }

  /*!
  * \brief predicting on data, then saving result to disk
  * \param data_filename Filename of data
  * \param result_filename Filename of output result
  */
  void Predict(const char* data_filename, const char* result_filename, bool header, bool disable_shape_check, bool precise_float_parser) {
    auto writer = VirtualFileWriter::Make(result_filename);
    if (!writer->Init()) {
      Log::Fatal("Prediction results file %s cannot be created", result_filename);
    }
    const int64_t num_pred = num_pred_one_row_;
    PredictFileInBatches(data_filename, header, disable_shape_check, precise_float_parser,
                         [&writer, num_pred](data_size_t num_rows, const double* results) {
      std::vector<std::string> result_to_write(num_rows);
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_rows; ++i) {
        const double* row = results + static_cast<size_t>(i) * static_cast<size_t>(num_pred);
        result_to_write[i] = Common::Join<double>(std::vector<double>(row, row + num_pred), "\t");
      }
      for (data_size_t i = 0; i < num_rows; ++i) {
        writer->Write(result_to_write[i].c_str(), result_to_write[i].size());
        writer->Write("\n", 1);
      }
    });
    if (!writer->Close()) {
      Log::Fatal("Cannot write prediction results to %s (disk full or I/O error); the file is incomplete",
                 result_filename);
    }
  }

  /*!
  * \brief predicting on data into memory: the values Predict writes, row-major, at full precision
  * \param data_filename Filename of data
  * \param[out] out_result predictions, num_pred_one_row_ per row
  * \param[out] out_num_row number of rows predicted
  */
  void PredictToArray(const char* data_filename, bool header, bool disable_shape_check, bool precise_float_parser,
                      std::vector<double>* out_result, int64_t* out_num_row) {
    out_result->clear();
    *out_num_row = 0;
    PredictFileInBatches(data_filename, header, disable_shape_check, precise_float_parser,
                         [out_result, out_num_row, this](data_size_t num_rows, const double* results) {
      out_result->insert(out_result->end(), results, results + static_cast<size_t>(num_rows) * num_pred_one_row_);
      *out_num_row += num_rows;
    });
  }

 private:
  /*!
  * \brief parses and predicts data_filename a batch of lines at a time, in file order; sink receives each batch's
  *        row count and its predictions (num_pred_one_row_ per row, row-major)
  */
  void PredictFileInBatches(const char* data_filename, bool header, bool disable_shape_check, bool precise_float_parser,
                            const std::function<void(data_size_t, const double*)>& sink) {
    auto label_idx = header ? -1 : boosting_->LabelIdx();
    const int expected_cols = boosting_->ExpectedInputNumFeatures();
    auto parser = std::unique_ptr<Parser>(Parser::CreateParser(data_filename, header, expected_cols, label_idx,
                                                               precise_float_parser, boosting_->ParserConfigStr()));

    if (parser == nullptr) {
      Log::Fatal("Could not recognize the data format of data file %s", data_filename);
    }
    if (has_embedded_transform() || boosting_->IsComposite()) {
      parser->SetPreserveTinyNonzero(true);
    }
    if (!header && !disable_shape_check && parser->NumFeatures() != expected_cols) {
      Log::Fatal("The number of features in data (%d) is not the same as it was in training data (%d).\n" \
                 "You can set ``predict_disable_shape_check=true`` to discard this error, but please be aware what you are doing.", parser->NumFeatures(), expected_cols);
    }
    if (has_embedded_transform() && (!header || !boosting_->ParserConfigStr().empty()) &&
        parser->NumFeatures() < expected_raw_features()) {
      Log::Fatal("The number of features in data (%d) is fewer than the model's embedded transform raw features (%d).",
                 parser->NumFeatures(), expected_raw_features());
    }
    TextReader<data_size_t> predict_data_reader(data_filename, header);
    std::vector<int> feature_remapper(parser->NumFeatures(), -1);
    bool need_adjust = false;
    // skip raw feature remapping if trained model has parser config str which may contain actual feature names.
    if (header && boosting_->ParserConfigStr().empty()) {
      std::string first_line = predict_data_reader.first_line();
      std::vector<std::string> header_words = Common::Split(first_line.c_str(), "\t,");
      std::unordered_map<std::string, int> header_mapper;
      for (int i = 0; i < static_cast<int>(header_words.size()); ++i) {
        if (header_mapper.count(header_words[i]) > 0) {
          Log::Fatal("Feature (%s) appears more than one time.", header_words[i].c_str());
        }
        header_mapper[header_words[i]] = i;
      }
      const auto& fnames = boosting_->FeatureNames();
      const int map_limit = std::min<int>(static_cast<int>(fnames.size()), expected_cols);
      std::vector<uint8_t> mapped_raw;
      const int raw_limit = expected_raw_features();
      if (has_embedded_transform()) {
        mapped_raw.assign(static_cast<size_t>(raw_limit), 0);
      }
      for (int i = 0; i < map_limit; ++i) {
        // a header naming more columns than the data lines hold cannot place the extra names
        if (header_mapper.count(fnames[i]) > 0 &&
            header_mapper.at(fnames[i]) >= static_cast<int>(feature_remapper.size())) {
          header_mapper.erase(fnames[i]);
        }
        if (header_mapper.count(fnames[i]) <= 0) {
          Log::Warning("Feature (%s) is missed in data file. If it is weight/query/group/ignore_column, you can ignore this warning.", fnames[i].c_str());
        } else {
          feature_remapper[header_mapper.at(fnames[i])] = i;
          if (has_embedded_transform() && i < raw_limit) {
            mapped_raw[static_cast<size_t>(i)] = 1;
          }
        }
      }
      if (has_embedded_transform()) {
        if (cat_ctr_pool_ != nullptr) {
          for (int32_t c : cat_ctr_pool_->referenced_cols) {
            if (!mapped_raw[static_cast<size_t>(c)]) {
              Log::Fatal("Embedded CatCTR pool raw feature index %d (%s) is missing from data file header.",
                         c, (c < static_cast<int32_t>(fnames.size())) ? fnames[c].c_str() : "");
            }
          }
        }
        if (feature_pool_ != nullptr) {
          for (int32_t c : feature_pool_->referenced_cols) {
            if (c < raw_limit && !mapped_raw[static_cast<size_t>(c)]) {
              Log::Fatal("Embedded FeaturePool raw feature index %d (%s) is missing from data file header.",
                         c, (c < static_cast<int32_t>(fnames.size())) ? fnames[c].c_str() : "");
            }
          }
        }
        if (oblique_pool_ != nullptr) {
          for (int32_t c : oblique_pool_->referenced_cols) {
            if (c < raw_limit && !mapped_raw[static_cast<size_t>(c)]) {
              Log::Fatal("Embedded oblique pool raw feature index %d (%s) is missing from data file header.",
                         c, (c < static_cast<int32_t>(fnames.size())) ? fnames[c].c_str() : "");
            }
          }
          if (oblique_pool_->na_summary_blocks > 0) {
            const int32_t na_lim = std::min<int32_t>(oblique_pool_->EffectiveNaRawLimit(), raw_limit);
            for (int32_t c = 0; c < na_lim; ++c) {
              if (!mapped_raw[static_cast<size_t>(c)]) {
                Log::Fatal("Embedded oblique NA summary feature index %d (%s) is missing from data file header.",
                           c, (c < static_cast<int32_t>(fnames.size())) ? fnames[c].c_str() : "");
              }
            }
          }
        }
        if (!disable_shape_check) {
          for (int32_t c = 0; c < raw_limit; ++c) {
            if (!mapped_raw[static_cast<size_t>(c)]) {
              Log::Fatal("Embedded transform raw feature index %d (%s) is missing from data file header.",
                         c, (c < static_cast<int32_t>(fnames.size())) ? fnames[c].c_str() : "");
            }
          }
        }
      }
      for (int i = 0; i < static_cast<int>(feature_remapper.size()); ++i) {
        if (feature_remapper[i] >= 0 && i != feature_remapper[i]) {
          need_adjust = true;
          break;
        }
      }
    }
    // function for parse data
    std::function<void(const char*, std::vector<std::pair<int, double>>*)> parser_fun;
    parser_fun = [&parser, &feature_remapper, need_adjust]
    (const char* buffer, std::vector<std::pair<int, double>>* feature) {
      // per call: parser_fun runs on every OpenMP thread, so a shared label
      // would be a data race (the label is not used for prediction)
      double tmp_label = 0.0;
      parser->ParseOneLine(buffer, feature, &tmp_label);
      if (need_adjust) {
        int i = 0, j = static_cast<int>(feature->size());
        const int num_remapped = static_cast<int>(feature_remapper.size());
        while (i < j) {
          // a line with more fields than the header has columns past the remapper; drop them,
          // like the columns the model does not use
          const int idx = (*feature)[i].first;
          if (idx >= 0 && idx < num_remapped && feature_remapper[idx] >= 0) {
            (*feature)[i].first = feature_remapper[(*feature)[i].first];
            ++i;
          } else {
            // move the non-used features to the end of the feature vector
            std::swap((*feature)[i], (*feature)[--j]);
          }
        }
        feature->resize(i);
      }
    };

    std::vector<double> results;
    const size_t row_bytes =
        std::max<size_t>(1u, static_cast<size_t>(num_pred_one_row_)) * sizeof(double);
    const data_size_t max_sub_rows = std::max<data_size_t>(
        1, static_cast<data_size_t>((size_t(256) << 20) / row_bytes));
    std::function<void(data_size_t, const std::vector<std::string>&)>
        process_fun = [&parser_fun, &sink, &results, max_sub_rows, this](
                          data_size_t, const std::vector<std::string>& lines) {
      std::vector<std::pair<int, double>> oneline_features;
      const data_size_t total_rows = static_cast<data_size_t>(lines.size());
      for (data_size_t offset = 0; offset < total_rows; offset += max_sub_rows) {
        const data_size_t num_rows = std::min<data_size_t>(max_sub_rows, total_rows - offset);
        // zeroed: contributions and interactions accumulate into the output
        results.assign(static_cast<size_t>(num_rows) * static_cast<size_t>(num_pred_one_row_), 0.0);
        OMP_INIT_EX();
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) firstprivate(oneline_features)
        for (data_size_t i = 0; i < num_rows; ++i) {
          OMP_LOOP_EX_BEGIN();
          oneline_features.clear();
          // parser
          parser_fun(lines[offset + i].c_str(), &oneline_features);
          // predict
          predict_fun_(oneline_features,
                       results.data() + static_cast<size_t>(i) * static_cast<size_t>(num_pred_one_row_));
          OMP_LOOP_EX_END();
        }
        OMP_THROW_EX();
        sink(num_rows, results.data());
      }
    };
    EnsurePredictFunctions();
    predict_data_reader.ReadAllAndProcessParallel(process_fun);
  }

  static const PredictionEarlyStopInstance& NoEarlyStop() {
    static const PredictionEarlyStopInstance kNoEarlyStop =
        CreatePredictionEarlyStopInstance("none", Falcata::PredictionEarlyStopConfig());
    return kNoEarlyStop;
  }

  void EnsurePredictFunctions() const {
    std::call_once(predict_fun_init_flag_, [this]() {
      // one dense buffer per thread, allocated on the thread's first dense row
      // (rows of a wide sparse model go through the map path and need none)
      predict_buf_.resize(OMP_NUM_THREADS());
      const size_t KSparseThreshold = static_cast<size_t>(0.01 * num_feature_);
      if (predict_leaf_index_) {
        predict_fun_ = [this, KSparseThreshold](
                           const std::vector<std::pair<int, double>>& features,
                           double* output) {
          if (!has_embedded_transform() && num_feature_ > kSparseFeatureThreshold &&
              features.size() < KSparseThreshold) {
            auto buf = CopyToPredictMap(features);
            boosting_->PredictLeafIndexByMapInRange(buf, output, range_);
          } else {
            // get result for leaf index
            WithPredictBuffer(features, [&](const double* buf) {
              boosting_->PredictLeafIndexInRange(buf, output, range_);
            });
          }
        };
      } else if (predict_interactions_) {
        predict_fun_ = [this](const std::vector<std::pair<int, double>>& features,
                              double* output) {
          WithPredictBuffer(features, [&](const double* buf) {
            boosting_->PredictInteractionsInRange(buf, output, range_);
          });
        };
      } else if (predict_contrib_) {
        predict_fun_ = [this](const std::vector<std::pair<int, double>>& features,
                              double* output) {
          // get feature importances
          WithPredictBuffer(features, [&](const double* buf) {
            boosting_->PredictContribInRange(buf, output, range_);
          });
        };
        predict_sparse_fun_ = [this](const std::vector<std::pair<int, double>>& features,
                                     std::vector<std::unordered_map<int, double>>* output) {
          auto buf = CopyToPredictMap(features);
          // get sparse feature importances
          boosting_->PredictContribByMapInRange(buf, output, range_);
        };
      } else if (is_raw_score_) {
        predict_fun_ = [this, KSparseThreshold](
                           const std::vector<std::pair<int, double>>& features,
                           double* output) {
          if (!has_embedded_transform() && num_feature_ > kSparseFeatureThreshold &&
              features.size() < KSparseThreshold) {
            auto buf = CopyToPredictMap(features);
            boosting_->PredictRawByMapInRange(buf, output, early_stop_ptr_, range_);
          } else {
            WithPredictBuffer(features, [&](const double* buf) {
              boosting_->PredictRawInRange(buf, output, early_stop_ptr_, range_);
            });
          }
        };
      } else {
        predict_fun_ = [this, KSparseThreshold](
                           const std::vector<std::pair<int, double>>& features,
                           double* output) {
          if (!has_embedded_transform() && num_feature_ > kSparseFeatureThreshold &&
              features.size() < KSparseThreshold) {
            auto buf = CopyToPredictMap(features);
            boosting_->PredictByMapInRange(buf, output, early_stop_ptr_, range_);
          } else {
            WithPredictBuffer(features, [&](const double* buf) {
              boosting_->PredictInRange(buf, output, early_stop_ptr_, range_);
            });
          }
        };
      }
    });
  }

  /*!
  * \brief Calls fun with a num_feature_-long dense buffer holding features (zero elsewhere).
  *        The buffers are per OpenMP thread, sized with OMP_NUM_THREADS() on first sparse/file use; a call
  *        from a thread number beyond that (a caller's own parallel region, a later larger thread
  *        count) uses a temporary buffer instead of indexing past them.
  */
  template <typename Fun>
  void WithPredictBuffer(const std::vector<std::pair<int, double>>& features, const Fun& fun) const {
    const int tid = omp_get_thread_num();
    if (tid >= 0 && tid < static_cast<int>(predict_buf_.size())) {
      EnsurePredictBuffer(tid);
      auto& buf = predict_buf_[tid];
      CopyToPredictBuffer(buf.data(), features);
      fun(buf.data());
      ClearPredictBuffer(buf.data(), buf.size(), features);
    } else {
      std::vector<double> buf(num_feature_, 0.0);
      CopyToPredictBuffer(buf.data(), features);
      fun(buf.data());
    }
  }

  // the calling thread's dense buffer is allocated on its first dense row; the
  // allocation is out of line so the per-row check stays a single compare
  void EnsurePredictBuffer(int tid) const {
    if (predict_buf_[tid].empty()) {
      AllocatePredictBuffer(tid);
    }
  }

#if defined(__GNUC__)
  __attribute__((noinline, cold))
#endif
  void AllocatePredictBuffer(int tid) const {
    predict_buf_[tid].assign(num_feature_, 0.0);
  }

  void CopyToPredictBuffer(double* pred_buf, const std::vector<std::pair<int, double>>& features) const {
    if (has_embedded_transform()) {
      const int raw_limit = expected_raw_features();
      for (const auto& feature : features) {
        if (feature.first >= 0 && feature.first < raw_limit) {
          pred_buf[feature.first] = feature.second;
        }
      }
      if (cat_ctr_pool_ != nullptr) {
        cat_ctr_pool_->ComputeCTRRow(pred_buf, pred_buf + cat_ctr_pool_->num_raw_features);
      }
      if (feature_pool_ != nullptr) {
        feature_pool_->ComputeFeaturesRow(pred_buf, pred_buf + feature_pool_->num_input_features);
      }
      if (oblique_pool_ != nullptr) {
        oblique_pool_->ComputeProjectionsRow(pred_buf, pred_buf + oblique_pool_->num_raw_features);
      }
      return;
    }
    for (const auto &feature : features) {
      if (feature.first >= 0 && feature.first < num_feature_) {
        pred_buf[feature.first] = feature.second;
      }
    }
  }

  void ClearPredictBuffer(double* pred_buf, size_t buf_size, const std::vector<std::pair<int, double>>& features) const {
    if (has_embedded_transform()) {
      const int raw_limit = expected_raw_features();
      if (features.size() > static_cast<size_t>(raw_limit / 2)) {
        std::memset(pred_buf, 0, sizeof(double) * static_cast<size_t>(raw_limit));
      } else {
        for (const auto& feature : features) {
          if (feature.first >= 0 && feature.first < raw_limit) {
            pred_buf[feature.first] = 0.0;
          }
        }
      }
      if (num_feature_ > raw_limit) {
        std::memset(pred_buf + raw_limit, 0, sizeof(double) * static_cast<size_t>(num_feature_ - raw_limit));
      }
      return;
    }
    if (features.size() > static_cast<size_t>(buf_size / 2)) {
      std::memset(pred_buf, 0, sizeof(double)*(buf_size));
    } else {
      for (const auto &feature : features) {
        if (feature.first >= 0 && feature.first < num_feature_) {
          pred_buf[feature.first] = 0.0f;
        }
      }
    }
  }

  std::unordered_map<int, double> CopyToPredictMap(const std::vector<std::pair<int, double>>& features) const {
    std::unordered_map<int, double> buf;
    if (has_embedded_transform()) {
      const int raw_limit = expected_raw_features();
      std::vector<double> full(static_cast<size_t>(num_feature_), 0.0);
      for (const auto& feature : features) {
        if (feature.first >= 0 && feature.first < raw_limit) {
          full[static_cast<size_t>(feature.first)] = feature.second;
          buf[feature.first] = feature.second;
        }
      }
      if (cat_ctr_pool_ != nullptr) {
        cat_ctr_pool_->ComputeCTRRow(full.data(), full.data() + cat_ctr_pool_->num_raw_features);
      }
      if (feature_pool_ != nullptr) {
        feature_pool_->ComputeFeaturesRow(full.data(), full.data() + feature_pool_->num_input_features);
      }
      if (oblique_pool_ != nullptr) {
        oblique_pool_->ComputeProjectionsRow(full.data(), full.data() + oblique_pool_->num_raw_features);
      }
      for (int j = raw_limit; j < num_feature_; ++j) {
        if (full[static_cast<size_t>(j)] != 0.0) {
          buf[j] = full[static_cast<size_t>(j)];
        }
      }
      return buf;
    }
    for (const auto &feature : features) {
      if (feature.first < num_feature_) {
        buf[feature.first] = feature.second;
      }
    }
    return buf;
  }

  /*! \brief Boosting model */
  const Boosting* boosting_;
  /*! \brief iterations used by this predictor, fixed at construction */
  Boosting::PredictRange range_;
  /*! \brief lazily initialized functions for sparse/file prediction */
  mutable std::once_flag predict_fun_init_flag_;
  mutable PredictFunction predict_fun_;
  mutable PredictSparseFunction predict_sparse_fun_;
  PredictionEarlyStopInstance early_stop_;
  const PredictionEarlyStopInstance* early_stop_ptr_ = nullptr;
  bool is_raw_score_ = false;
  bool predict_leaf_index_ = false;
  bool predict_contrib_ = false;
  bool predict_interactions_ = false;
  int num_feature_;
  int64_t num_pred_one_row_;
  const EmbeddedCatCTRPool* cat_ctr_pool_ = nullptr;
  const EmbeddedFeaturePool* feature_pool_ = nullptr;
  const EmbeddedObliquePool* oblique_pool_ = nullptr;
  mutable std::vector<std::vector<double, Common::AlignmentAllocator<double, kAlignedSize>>> predict_buf_;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_APPLICATION_PREDICTOR_HPP_
