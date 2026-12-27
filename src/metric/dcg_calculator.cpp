/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/metric.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <vector>

namespace Falcata {

/*! \brief Declaration for some static members */
std::vector<double> DCGCalculator::label_gain_;
std::vector<double> DCGCalculator::discount_;
const data_size_t DCGCalculator::kMaxPosition = 10000;


void DCGCalculator::DefaultEvalAt(std::vector<int>* eval_at) {
  auto& ref_eval_at = *eval_at;
  if (ref_eval_at.empty()) {
    for (int i = 1; i <= 5; ++i) {
      ref_eval_at.push_back(i);
    }
  } else {
    for (size_t i = 0; i < eval_at->size(); ++i) {
      if (ref_eval_at[i] <= 0) {
        Log::Fatal("eval_at positions must be positive, got %d", ref_eval_at[i]);
      }
    }
  }
}

void DCGCalculator::DefaultLabelGain(std::vector<double>* label_gain) {
  if (!label_gain->empty()) {
    return;
  }
  // label_gain = 2^i - 1, may overflow, so we use 31 here
  const int max_label = 31;
  label_gain->push_back(0.0f);
  for (int i = 1; i < max_label; ++i) {
    label_gain->push_back(static_cast<double>((1 << i) - 1));
  }
}

void DCGCalculator::Init(const std::vector<double>& input_label_gain) {
  static std::mutex dcg_init_mutex;
  std::lock_guard<std::mutex> lock(dcg_init_mutex);
  if (label_gain_ != input_label_gain) {
    label_gain_ = input_label_gain;
  }
  // The discounts never change: other trainings may be reading them.
  if (discount_.size() == static_cast<size_t>(kMaxPosition)) {
    return;
  }
  discount_.resize(kMaxPosition);
  for (data_size_t i = 0; i < kMaxPosition; ++i) {
    discount_[i] = 1.0 / std::log2(2.0 + i);
  }
}

double DCGCalculator::CalMaxDCGAtK(data_size_t k, const label_t* label, data_size_t num_data,
                                   const std::vector<double>* label_gain) {
  const std::vector<double>& gains = (label_gain != nullptr) ? *label_gain : label_gain_;
  double ret = 0.0f;
  // counts for all labels
  std::vector<data_size_t> label_cnt(gains.size(), 0);
  for (data_size_t i = 0; i < num_data; ++i) {
    ++label_cnt[static_cast<int>(label[i])];
  }
  int top_label = static_cast<int>(gains.size()) - 1;

  if (k > num_data) {
    k = num_data;
  }
  //  start from top label, and accumulate DCG
  for (data_size_t j = 0; j < k; ++j) {
    while (top_label > 0 && label_cnt[top_label] <= 0) {
      top_label -= 1;
    }
    if (top_label < 0) {
      break;
    }
    ret += discount_[j] * gains[top_label];
    label_cnt[top_label] -= 1;
  }
  return ret;
}

void DCGCalculator::CalMaxDCG(const std::vector<data_size_t>& ks,
                              const label_t* label,
                              data_size_t num_data,
                              std::vector<double>* out,
                              const std::vector<double>* label_gain) {
  const std::vector<double>& gains = (label_gain != nullptr) ? *label_gain : label_gain_;
  std::vector<data_size_t> label_cnt(gains.size(), 0);
  // counts for all labels
  for (data_size_t i = 0; i < num_data; ++i) {
    ++label_cnt[static_cast<int>(label[i])];
  }
  double cur_result = 0.0f;
  data_size_t cur_left = 0;
  int top_label = static_cast<int>(gains.size()) - 1;
  // calculate k Max DCG by one pass
  for (size_t i = 0; i < ks.size(); ++i) {
    data_size_t cur_k = ks[i];
    if (cur_k > num_data) {
      cur_k = num_data;
    }
    for (data_size_t j = cur_left; j < cur_k; ++j) {
      while (top_label > 0 && label_cnt[top_label] <= 0) {
        top_label -= 1;
      }
      if (top_label < 0) {
        break;
      }
      cur_result += discount_[j] * gains[top_label];
      label_cnt[top_label] -= 1;
    }
    (*out)[i] = cur_result;
    cur_left = cur_k;
  }
}

namespace {

template <typename IndexAtFn>
inline void AccumulateMultiDCG(const std::vector<data_size_t>& ks,
                               const data_size_t num_data,
                               const label_t* label,
                               const double* label_gain,
                               const double* discount,
                               IndexAtFn&& index_at,
                               double* out) {
  double cur_result = 0.0;
  data_size_t cur_left = 0;
  for (size_t i = 0; i < ks.size(); ++i) {
    data_size_t cur_k = ks[i];
    if (cur_k > num_data) {
      cur_k = num_data;
    }
    for (data_size_t j = cur_left; j < cur_k; ++j) {
      const data_size_t idx = index_at(j);
      cur_result += label_gain[static_cast<int>(label[idx])] * discount[j];
    }
    out[i] = cur_result;
    cur_left = cur_k;
  }
}

void CalDCGStableFallback(const std::vector<data_size_t>& ks,
                          const label_t* label, const double* score,
                          data_size_t num_data,
                          const std::vector<double>& label_gain,
                          const std::vector<double>& discount,
                          double* out) {
  std::vector<data_size_t> sorted_idx(num_data);
  for (data_size_t i = 0; i < num_data; ++i) {
    sorted_idx[i] = i;
  }
  std::stable_sort(sorted_idx.begin(), sorted_idx.end(),
                   [score](data_size_t a, data_size_t b) { return score[a] > score[b]; });

  AccumulateMultiDCG(ks, num_data, label, label_gain.data(), discount.data(),
                     [&sorted_idx](data_size_t j) { return sorted_idx[j]; }, out);
}

}  // namespace

void DCGCalculator::CalDCG(const std::vector<data_size_t>& ks, const label_t* label,
                           const double* score, data_size_t num_data, std::vector<double>* out) {
  std::vector<ScoreIndex> workspace;
  CalDCG(ks, label, score, num_data, out->data(), &workspace);
}

void DCGCalculator::CalDCG(const std::vector<data_size_t>& ks, const label_t* label,
                           const double* score, data_size_t num_data, double* out,
                           std::vector<ScoreIndex>* workspace,
                           const std::vector<double>* label_gains) {
  const std::vector<double>& gains = (label_gains != nullptr) ? *label_gains : label_gain_;
  if (ks.empty()) {
    return;
  }
  data_size_t max_k = 0;
  for (size_t i = 0; i < ks.size(); ++i) {
    if (ks[i] > max_k) {
      max_k = ks[i];
    }
  }
  const data_size_t top_k = std::min(max_k, num_data);
  if (top_k <= 0) {
    for (size_t i = 0; i < ks.size(); ++i) {
      out[i] = 0.0;
    }
    return;
  }

  const double* const label_gain = gains.data();
  const double* const discount = discount_.data();

  if (top_k == 1) {
    double best_score = score[0];
    data_size_t best_idx = 0;
    int any_nan = static_cast<int>(std::isnan(best_score));
    for (data_size_t i = 1; i < num_data; ++i) {
      const double s = score[i];
      any_nan |= static_cast<int>(std::isnan(s));
      if (s > best_score) {
        best_score = s;
        best_idx = i;
      }
    }
    if (any_nan) {
      CalDCGStableFallback(ks, label, score, num_data, gains, discount_, out);
      return;
    }
    AccumulateMultiDCG(ks, num_data, label, label_gain, discount,
                       [best_idx](data_size_t /*j*/) { return best_idx; }, out);
    return;
  }

  if (num_data <= 16) {
    data_size_t small_idx[16];
    double prev_score = score[0];
    int any_nan = static_cast<int>(std::isnan(prev_score));
    int unsorted = 0;
    small_idx[0] = 0;
    for (data_size_t i = 1; i < num_data; ++i) {
      const double s = score[i];
      any_nan |= static_cast<int>(std::isnan(s));
      unsorted |= static_cast<int>(prev_score < s);
      prev_score = s;
      small_idx[i] = i;
    }
    if (any_nan) {
      CalDCGStableFallback(ks, label, score, num_data, gains, discount_, out);
      return;
    }
    if (unsorted) {
      // Stable insertion sort on 4-byte indices: preserves ascending idx on score ties (including -0.0 / +0.0).
      for (data_size_t i = 1; i < num_data; ++i) {
        const double key_score = score[i];
        data_size_t k = i;
        while (k > 0 && key_score > score[small_idx[k - 1]]) {
          small_idx[k] = small_idx[k - 1];
          --k;
        }
        small_idx[k] = i;
      }
    }
    AccumulateMultiDCG(ks, num_data, label, label_gain, discount,
                       [&small_idx](data_size_t j) { return small_idx[j]; }, out);
    return;
  }

  const auto cmp = [](const ScoreIndex& a, const ScoreIndex& b) {
    return a.score != b.score ? a.score > b.score : a.idx < b.idx;
  };

  // Single-pass stack-resident top-K heap for small K (e.g. eval_at <= 32) on larger queries:
  // rejects non-top-K documents with a single `!(s <= root_score)` check (also catching NaNs)
  // without writing the full query to workspace memory.
  if (top_k <= 32 && top_k < num_data / 2) {
    ScoreIndex heap[32];
    int any_nan = 0;
    for (data_size_t i = 0; i < top_k; ++i) {
      const double s = score[i];
      any_nan |= static_cast<int>(std::isnan(s));
      heap[i] = {s, i};
    }
    if (any_nan) {
      CalDCGStableFallback(ks, label, score, num_data, gains, discount_, out);
      return;
    }
    std::make_heap(heap, heap + top_k, cmp);
    double root_score = heap[0].score;
    const data_size_t half = top_k >> 1;
    for (data_size_t i = top_k; i < num_data; ++i) {
      const double s = score[i];
      // For non-NaN doubles, every element in heap has idx < i, so {s, i} beats heap[0] iff s > root_score.
      // Using !(s <= root_score) catches both s > root_score and NaN in a single comparison.
      if (!(s <= root_score)) {
        if (std::isnan(s)) {
          CalDCGStableFallback(ks, label, score, num_data, gains, discount_, out);
          return;
        }
        const ScoreIndex item{s, i};
        data_size_t pos = 0;
        while (pos < half) {
          data_size_t child = (pos << 1) + 1;
          if (child + 1 < top_k && cmp(heap[child], heap[child + 1])) {
            ++child;
          }
          if (!cmp(item, heap[child])) {
            break;
          }
          heap[pos] = heap[child];
          pos = child;
        }
        heap[pos] = item;
        root_score = heap[0].score;
      }
    }
    std::sort_heap(heap, heap + top_k, cmp);
    AccumulateMultiDCG(ks, num_data, label, label_gain, discount,
                       [&heap](data_size_t j) { return heap[j].idx; }, out);
    return;
  }

  std::vector<ScoreIndex> local_ws;
  if (workspace == nullptr) {
    workspace = &local_ws;
  }
  workspace->resize(static_cast<size_t>(num_data));
  ScoreIndex* const buf = workspace->data();

  double prev_score = score[0];
  int any_nan = static_cast<int>(std::isnan(prev_score));
  int unsorted = 0;
  buf[0] = {prev_score, 0};
  for (data_size_t i = 1; i < num_data; ++i) {
    const double s = score[i];
    any_nan |= static_cast<int>(std::isnan(s));
    unsorted |= static_cast<int>(prev_score < s);
    prev_score = s;
    buf[i] = {s, i};
  }

  if (any_nan) {
    CalDCGStableFallback(ks, label, score, num_data, gains, discount_, out);
    return;
  }

  if (unsorted) {
    if (top_k < num_data / 2) {
      std::partial_sort(buf, buf + top_k, buf + num_data, cmp);
    } else {
      std::sort(buf, buf + num_data, cmp);
    }
  }

  AccumulateMultiDCG(ks, num_data, label, label_gain, discount,
                     [buf](data_size_t j) { return buf[j].idx; }, out);
}

void DCGCalculator::CheckMetadata(const Metadata& metadata, data_size_t num_queries) {
  const data_size_t* query_boundaries = metadata.query_boundaries();
  if (num_queries > 0 && query_boundaries != nullptr) {
    for (data_size_t i = 0; i < num_queries; i++) {
      data_size_t num_rows = query_boundaries[i + 1] - query_boundaries[i];
      if (num_rows > kMaxPosition) {
        Log::Fatal("Number of rows %i exceeds upper limit of %i for a query", static_cast<int>(num_rows), static_cast<int>(kMaxPosition));
      }
    }
  }
}


void DCGCalculator::CheckLabel(const label_t* label, data_size_t num_data,
                               const std::vector<double>* label_gain) {
  const std::vector<double>& gains = (label_gain != nullptr) ? *label_gain : label_gain_;
  for (data_size_t i = 0; i < num_data; ++i) {
    // range first: casting a label beyond int (or NaN) to int is undefined behaviour
    if (!(label[i] >= 0)) {
      Log::Fatal("Label should be non-negative (met %f) for ranking task", label[i]);
    }
    if (label[i] >= static_cast<label_t>(gains.size())) {
      Log::Fatal("Label %f is not less than the number of label mappings (%zu)", label[i], gains.size());
    }

    label_t delta = std::fabs(label[i] - static_cast<int>(label[i]));
    if (delta > kEpsilon) {
      Log::Fatal("label should be int type (met %f) for ranking task,\n"
                 "for the gain of label, please set the label_gain parameter", label[i]);
    }

    if (static_cast<size_t>(label[i]) >= gains.size()) {
      Log::Fatal("Label %zu is not less than the number of label mappings (%zu)", static_cast<size_t>(label[i]), gains.size());
    }
  }
}

// The signatures without label_gain, kept for code compiled against earlier headers.
double DCGCalculator::CalMaxDCGAtK(data_size_t k, const label_t* label, data_size_t num_data) {
  return CalMaxDCGAtK(k, label, num_data, nullptr);
}

void DCGCalculator::CalMaxDCG(const std::vector<data_size_t>& ks, const label_t* label, data_size_t num_data,
                              std::vector<double>* out) {
  CalMaxDCG(ks, label, num_data, out, nullptr);
}

void DCGCalculator::CalDCG(const std::vector<data_size_t>& ks, const label_t* label, const double* score,
                           data_size_t num_data, double* out, std::vector<ScoreIndex>* workspace) {
  CalDCG(ks, label, score, num_data, out, workspace, nullptr);
}

void DCGCalculator::CheckLabel(const label_t* label, data_size_t num_data) {
  CheckLabel(label, num_data, nullptr);
}

}  // namespace Falcata
