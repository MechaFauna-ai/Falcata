/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "many_target.hpp"

#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace Falcata {
namespace many_target {

void RankedFeatures::Build(const float* data, const int rows, const int features) {
  num_rows = rows;
  num_features = features;
  codes.assign(static_cast<size_t>(rows) * features, 0);
  lo_begin.assign(features, 0);
  lo_end.assign(features, 0);
  hi_end.assign(features, 0);
  std::vector<std::vector<uint32_t>> parts(features);
  std::vector<int64_t> below(features, 0);
  bool bad = false;
#pragma omp parallel num_threads(OMP_NUM_THREADS())
  {
    std::vector<std::pair<float, uint32_t>> order(rows);
    std::vector<int> run_begin;
#pragma omp for schedule(dynamic, 8)
    for (int f = 0; f < features; ++f) {
      bool finite = true;
      for (int i = 0; i < rows; ++i) {
        const float value = data[static_cast<size_t>(i) * features + f];
        finite = finite && std::isfinite(value);
        order[i] = {value + 0.0f, static_cast<uint32_t>(i)};
      }
      if (!finite) {
#pragma omp critical
        bad = true;
        continue;
      }
      std::sort(order.begin(), order.end());
      run_begin.clear();
      for (int i = 0; i < rows; ++i) {
        if (i == 0 || order[i].first != order[i - 1].first) {
          run_begin.push_back(i);
        }
      }
      // more distinct values than a 16-bit code holds: merge neighbouring runs into equal-count groups
      if (run_begin.size() > 65000) {
        std::vector<int> merged;
        const int step = rows / 65000 + 1;
        int next = 0;
        for (const int b : run_begin) {
          if (b >= next) {
            merged.push_back(b);
            next = b + step;
          }
        }
        run_begin.swap(merged);
      }
      const int runs = static_cast<int>(run_begin.size());
      run_begin.push_back(rows);
      int common = 0;
      for (int r = 1; r < runs; ++r) {
        if (run_begin[r + 1] - run_begin[r] > run_begin[common + 1] - run_begin[common]) {
          common = r;
        }
      }
      uint16_t* code = codes.data() + static_cast<size_t>(f) * rows;
      auto& part = parts[f];
      const auto append = [&](const int r) {
        for (int i = run_begin[r]; i < run_begin[r + 1]; ++i) {
          part.push_back(order[i].second | (i + 1 == run_begin[r + 1] ? kEndOfRun : 0u));
        }
      };
      for (int r = 0; r < runs; ++r) {
        for (int i = run_begin[r]; i < run_begin[r + 1]; ++i) {
          code[order[i].second] = static_cast<uint16_t>(r);
        }
      }
      for (int r = 0; r < common; ++r) {
        append(r);
      }
      below[f] = static_cast<int64_t>(part.size());
      for (int r = runs - 1; r > common; --r) {
        append(r);
      }
    }
  }
  if (bad) {
    Log::Fatal("The feature matrix contains NaN or infinite values");
  }
  int64_t total = 0;
  for (int f = 0; f < features; ++f) {
    lo_begin[f] = total;
    lo_end[f] = total + below[f];
    total += static_cast<int64_t>(parts[f].size());
    hi_end[f] = total;
  }
  entries.resize(total);
#pragma omp parallel for schedule(static) num_threads(OMP_NUM_THREADS())
  for (int f = 0; f < features; ++f) {
    std::copy(parts[f].begin(), parts[f].end(), entries.begin() + lo_begin[f]);
  }
}

void TargetSource::Standardized(const int t, float* out) const {
  if (indptr_ == nullptr) {
    std::copy_n(values_ + static_cast<size_t>(t) * rows_, rows_, out);
  } else {
    std::fill_n(out, rows_, 0.0f);
    for (int64_t i = indptr_[t]; i < indptr_[t + 1]; ++i) {
      out[indices_[i]] = values_[i];
    }
  }
  double mean = 0.0, var = 0.0;
  for (int i = 0; i < rows_; ++i) {
    mean += out[i];
  }
  mean /= rows_;
  for (int i = 0; i < rows_; ++i) {
    var += (out[i] - mean) * (out[i] - mean);
  }
  if (!std::isfinite(var)) {
    Log::Fatal("Target %d contains NaN or infinite values", t);
  }
  const double scale = var > 0.0 ? 1.0 / std::sqrt(var / rows_) : 0.0;
  for (int i = 0; i < rows_; ++i) {
    out[i] = static_cast<float>((out[i] - mean) * scale);
  }
}

namespace {

int NumThreads(const Params& p) { return p.num_threads > 0 ? p.num_threads : OMP_NUM_THREADS(); }

struct Best {
  double gain = -1.0;
  int feature = -1;
  uint32_t code = 0;
  double left = 0.0;
  int left_rows = 0;
};

/*! \brief Partial Fisher-Yates: the next feature of a random order. */
class FeatureOrder {
 public:
  explicit FeatureOrder(int n) : perm_(n) { std::iota(perm_.begin(), perm_.end(), 0); }
  /*! \brief Back to the identity order, so that a target's draws do not depend on which thread ran before it. */
  void Restart() { std::iota(perm_.begin(), perm_.end(), 0); }
  void Reset() { left_ = static_cast<int>(perm_.size()); }
  bool Empty() const { return left_ == 0; }
  int Next(std::mt19937_64* rng) {
    const int pick = static_cast<int>(((*rng)() >> 32) * static_cast<uint64_t>(left_) >> 32);
    std::swap(perm_[pick], perm_[--left_]);
    return perm_[left_];
  }

 private:
  std::vector<int> perm_;
  int left_ = 0;
};

/*! \brief Add gains, normalised to sum to scale. */
void AddImportance(const std::vector<double>& gain, const double scale, float* out) {
  double sum = 0.0;
  for (const double g : gain) {
    sum += g;
  }
  for (size_t i = 0; i < gain.size(); ++i) {
    out[i] += sum > 0.0 ? static_cast<float>(gain[i] / sum * scale) : 0.0f;
  }
}

/*! \brief The random stream of one repeat of a target. */
std::mt19937_64 Stream(const Params& p, const TargetSource& y, const int t, const int repeat) {
  return std::mt19937_64(p.seed * 0x9e3779b97f4a7c15ULL + static_cast<uint64_t>(t) +
                         static_cast<uint64_t>(repeat) * static_cast<uint64_t>(y.num_targets()));
}

void BoostOnce(const RankedFeatures& x, const TargetSource& y, const Params& p, const int repeat, float* out_importance,
               int* out_trees) {
  const int n = x.num_rows, f = x.num_features,
            tries = std::max(1, std::min(f, static_cast<int>(p.feature_fraction * f)));
#pragma omp parallel num_threads(NumThreads(p))
  {
    std::vector<float> r(n);
    std::vector<uint8_t> node(n);  // node id, or +128 when out of the bag
    std::vector<double> gain(f), history;
    FeatureOrder order(f);
#pragma omp for schedule(dynamic, 1)
    for (int t = 0; t < y.num_targets(); ++t) {
      y.Standardized(t, r.data());
      std::fill(gain.begin(), gain.end(), 0.0);
      history.clear();
      order.Restart();
      std::mt19937_64 rng = Stream(p, y, t, repeat);
      const uint64_t keep = p.subsample >= 1.0 ? (1ULL << 32) : static_cast<uint64_t>(p.subsample * 4294967296.0);
      const int self = y.self_feature(t);
      int tree = 0;
      while (tree < p.num_trees) {
        std::vector<double> g(1, 0.0);
        std::vector<int> c(1, 0);
        for (int i = 0; i < n; ++i) {
          const bool in = (rng() >> 32) < keep;
          node[i] = in ? 0 : 128;
          if (in) {
            g[0] += r[i];
            ++c[0];
          }
        }
        const int root = std::max(c[0], 1);
        for (int level = 0; level < p.max_depth; ++level) {
          const int nodes = 1 << level;
          std::vector<Best> best(nodes);
          for (int k = 0; k < nodes; ++k) {
            if (c[k] < 2) {
              continue;
            }
            order.Reset();
            // as scikit-learn: constant features count as tried, but at least one feature must be able to split
            for (int tried = 0; (tried < tries || best[k].feature < 0) && !order.Empty();) {
              const int feature = order.Next(&rng);
              if (feature == self) {
                continue;
              }
              ++tried;
              for (int side = 0; side < 2; ++side) {
                double sum = 0.0;
                int cnt = 0;
                const int64_t end = side == 0 ? x.lo_end[feature] : x.hi_end[feature];
                for (int64_t e = side == 0 ? x.lo_begin[feature] : x.lo_end[feature]; e < end; ++e) {
                  const uint32_t entry = x.entries[e], row = entry & ~RankedFeatures::kEndOfRun;
                  const bool mine = node[row] == k;
                  sum += mine ? r[row] : 0.0f;
                  cnt += mine;
                  if ((entry & RankedFeatures::kEndOfRun) != 0u && cnt > 0 && cnt < c[k]) {
                    const double rest = g[k] - sum, value = sum * sum / cnt + rest * rest / (c[k] - cnt);
                    if (value > best[k].gain) {
                      const uint32_t code = x.codes[static_cast<size_t>(feature) * n + row];
                      best[k] = {value, feature, side == 0 ? code : code - 1, side == 0 ? sum : rest,
                                 side == 0 ? cnt : c[k] - cnt};
                    }
                  }
                }
              }
            }
          }
          std::vector<double> cg(2 * nodes, 0.0);
          std::vector<int> cc(2 * nodes, 0);
          for (int k = 0; k < nodes; ++k) {
            const double parent = c[k] > 0 ? g[k] * g[k] / c[k] : 0.0, improvement = best[k].gain - parent;
            if (best[k].feature >= 0 && improvement > 1e-12) {
              gain[best[k].feature] += improvement / root;
              cg[2 * k] = best[k].left;
              cc[2 * k] = best[k].left_rows;
              cg[2 * k + 1] = g[k] - best[k].left;
              cc[2 * k + 1] = c[k] - best[k].left_rows;
            } else {
              best[k].feature = -1;
              cg[2 * k] = g[k];
              cc[2 * k] = c[k];
            }
          }
          for (int i = 0; i < n; ++i) {
            const int k = node[i] & 127;
            const Best& b = best[k];
            const int right = b.feature >= 0 && x.codes[static_cast<size_t>(b.feature) * n + i] > b.code;
            node[i] = static_cast<uint8_t>((node[i] & 128) | (2 * k + right));
          }
          g.swap(cg);
          c.swap(cc);
        }
        double oob = 0.0;
        int oob_rows = 0;
        for (int i = 0; i < n; ++i) {
          const int k = node[i] & 127;
          const float before = r[i];
          r[i] = static_cast<float>(before - (c[k] > 0 ? p.learning_rate * g[k] / c[k] : 0.0));
          if (node[i] & 128) {
            oob += static_cast<double>(before - r[i]) * (before + r[i]);
            ++oob_rows;
          }
        }
        ++tree;
        history.push_back(oob_rows > 0 ? oob / oob_rows : 0.0);
        const int w = p.early_stop_window;
        if (w > 0 && p.subsample < 1.0 && tree >= w && std::accumulate(history.end() - w, history.end(), 0.0) < 0.0) {
          break;
        }
      }
      AddImportance(gain, static_cast<double>(tree) / p.num_repeats, out_importance + static_cast<size_t>(t) * f);
      if (out_trees != nullptr) {
        out_trees[t] += tree;
      }
    }
  }
}

void ForestOnce(const RankedFeatures& x, const TargetSource& y, const Params& p, const int repeat, float* out_importance,
                int* out_trees) {
  const int n = x.num_rows, f = x.num_features,
            tries = std::max(1, std::min(f, static_cast<int>(p.feature_fraction * f)));
#pragma omp parallel num_threads(NumThreads(p))
  {
    struct Item {
      uint32_t code;
      int w;
      double g;
    };
    std::vector<float> r(n);
    std::vector<int> w(n), rows;
    std::vector<Item> items(n), bins(n);
    std::vector<double> gain(f), tree_gain(f);
    FeatureOrder order(f);
    std::vector<std::pair<int, int>> stack;
#pragma omp for schedule(dynamic, 1)
    for (int t = 0; t < y.num_targets(); ++t) {
      y.Standardized(t, r.data());
      std::fill(gain.begin(), gain.end(), 0.0);
      const int self = y.self_feature(t);
      order.Restart();
      std::mt19937_64 rng = Stream(p, y, t, repeat);
      for (int tree = 0; tree < p.num_trees; ++tree) {
        std::fill(w.begin(), w.end(), 0);
        std::fill(tree_gain.begin(), tree_gain.end(), 0.0);
        rows.clear();
        for (int i = 0; i < n; ++i) {
          ++w[(rng() >> 32) * static_cast<uint64_t>(n) >> 32];
        }
        for (int i = 0; i < n; ++i) {
          if (w[i] > 0) {
            rows.push_back(i);
          }
        }
        stack.assign(1, {0, static_cast<int>(rows.size())});
        while (!stack.empty()) {
          const auto [begin, end] = stack.back();
          stack.pop_back();
          const int size = end - begin;
          if (size < 2) {
            continue;
          }
          double g = 0.0;
          int c = 0;
          float lo = r[rows[begin]], hi = lo;
          for (int i = begin; i < end; ++i) {
            const int q = rows[i];
            g += static_cast<double>(r[q]) * w[q];
            c += w[q];
            lo = std::min(lo, r[q]);
            hi = std::max(hi, r[q]);
          }
          if (lo == hi) {
            continue;
          }
          Best best;
          order.Reset();
          for (int tried = 0; (tried < tries || best.feature < 0) && !order.Empty();) {
            const int feature = order.Next(&rng);
            if (feature == self) {
              continue;
            }
            ++tried;
            const uint16_t* code = x.codes.data() + static_cast<size_t>(feature) * n;
            int used = size;
            if (size > n / 8) {  // counting sort over the ranks
              std::fill(bins.begin(), bins.end(), Item{0u, 0, 0.0});
              for (int i = begin; i < end; ++i) {
                const int q = rows[i];
                Item& b = bins[code[q]];
                b.w += w[q];
                b.g += static_cast<double>(r[q]) * w[q];
              }
              used = 0;
              for (int b = 0; b < n; ++b) {
                if (bins[b].w > 0) {
                  items[used++] = {static_cast<uint32_t>(b), bins[b].w, bins[b].g};
                }
              }
            } else {
              for (int i = 0; i < size; ++i) {
                const int q = rows[begin + i];
                items[i] = {code[q], w[q], static_cast<double>(r[q]) * w[q]};
              }
              std::sort(items.begin(), items.begin() + size,
                        [](const Item& a, const Item& b) { return a.code < b.code; });
            }
            if (items[0].code == items[used - 1].code) {
              continue;
            }
            double left = 0.0;
            int left_rows = 0;
            for (int i = 0; i + 1 < used; ++i) {
              left += items[i].g;
              left_rows += items[i].w;
              if (items[i].code == items[i + 1].code) {
                continue;
              }
              const double value = left * left / left_rows + (g - left) * (g - left) / (c - left_rows);
              if (value > best.gain) {
                best = {value, feature, items[i].code, left, left_rows};
              }
            }
          }
          if (best.feature < 0) {
            continue;
          }
          tree_gain[best.feature] += std::max(best.gain - g * g / c, 0.0);
          const uint16_t* code = x.codes.data() + static_cast<size_t>(best.feature) * n;
          const int mid = static_cast<int>(
              std::partition(rows.begin() + begin, rows.begin() + end, [&](int q) { return code[q] <= best.code; }) -
              rows.begin());
          stack.push_back({begin, mid});
          stack.push_back({mid, end});
        }
        double sum = 0.0;
        for (const double v : tree_gain) {
          sum += v;
        }
        if (sum > 0.0) {
          for (int i = 0; i < f; ++i) {
            gain[i] += tree_gain[i] / sum;
          }
        }
      }
      AddImportance(gain, 1.0 / p.num_repeats, out_importance + static_cast<size_t>(t) * f);
      if (out_trees != nullptr) {
        out_trees[t] += p.num_trees;
      }
    }
  }
}

template <typename Once>
void Repeat(const Once& once, const RankedFeatures& x, const TargetSource& y, const Params& p, float* out_importance,
            int* out_trees) {
  std::fill_n(out_importance, static_cast<size_t>(y.num_targets()) * x.num_features, 0.0f);
  if (out_trees != nullptr) {
    std::fill_n(out_trees, y.num_targets(), 0);
  }
  for (int repeat = 0; repeat < p.num_repeats; ++repeat) {
    once(x, y, p, repeat, out_importance, out_trees);
  }
}

}  // namespace

void BoostCPU(const RankedFeatures& x, const TargetSource& y, const Params& p, float* out_importance, int* out_trees) {
  Repeat(BoostOnce, x, y, p, out_importance, out_trees);
}

void ForestCPU(const RankedFeatures& x, const TargetSource& y, const Params& p, float* out_importance, int* out_trees) {
  Repeat(ForestOnce, x, y, p, out_importance, out_trees);
}

}  // namespace many_target
}  // namespace Falcata
