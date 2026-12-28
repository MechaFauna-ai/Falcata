/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include <Falcata/ranger_forest.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "../geurts_math.hpp"
#include "cuda_ranger_buffer.hpp"

// Level-wise CUDA grower of split_rule=geurts. A node is handled by one team of threads (one block): 32 threads for
// small nodes, 256 for the rest. The team sums the node, tries its candidate features one after the other, and
// partitions its rows. For large nodes, the first mtry candidates are scored beforehand by one team each. A threshold
// needs no histogram: one pass finds the feature's range in the node, a second sums the left child.
namespace Falcata {
namespace ranger_detail {
namespace {

using cuda_ull_t = unsigned long long;  // NOLINT(runtime/int)

constexpr int32_t kSmallTeam = 32;
constexpr int32_t kLargeTeam = 256;
constexpr int32_t kSmallNodeRows = 512;   // up to this many rows: one small team
constexpr int32_t kLargeNodeRows = 8192;  // above: one large team per candidate

struct NodeDev {
  uint64_t key;
  int64_t min_weight;  // of a child
  int32_t slot;  // tree within the batch
  int32_t start;
  int32_t end;
};

struct SplitDev {
  double gain;
  double threshold;
  int32_t feature;
  int32_t bin;
  int32_t missing_left;
  int32_t varies;  // the feature is not constant in the node
};

struct NodeOutDev {
  double value;  // regression: mean of the standardized target, or the target itself in a pure node
  double gain;
  double threshold;
  int64_t weight;
  int32_t feature;  // -1: leaf
  int32_t mid;
  int32_t draws;
  uint8_t bin;
  uint8_t missing_left;
  uint8_t pure;
  uint8_t pad;
};

struct ForestDev {
  const uint8_t* bins;
  const int32_t* value_offsets;
  const float* bin_lo;
  const float* bin_hi;
  const float* y;
  const int64_t* q_target;  // regression
  const int64_t* q_rest;    // may be null
  const int32_t* cls;       // classification
  const int64_t* q_weight;  // may be null
  const uint16_t* inbag;    // [slot][row], may be null
  int32_t* rows;            // [slot][n_rows]
  int32_t* rows_tmp;
  double rest_scale;
  int64_t unit;
  int32_t n_rows;
  int32_t n_features;
  int32_t n_classes;
  int32_t mtry;
  int32_t min_split;
  int32_t min_bucket;
  int32_t feistel_bits;
};

// Shared-memory accumulators of one team. The class arrays live in dynamic shared memory.
struct TeamShared {
  cuda_ull_t left_w, left_t, miss_w, miss_t;
  int32_t lo, hi, missing, left_n;
};

struct Totals {
  int64_t w;
  int64_t t;
  int64_t rest;
};

struct Team {
  TeamShared* s;
  cuda_ull_t* node_cls;
  cuda_ull_t* left_cls;
  cuda_ull_t* miss_cls;
  const int32_t* rows;
  const uint16_t* inbag;
  int64_t min_weight;
  int32_t n;
};

__device__ __forceinline__ int64_t RowWeight(const ForestDev& g, const Team& team, int32_t r) {
  const int64_t w = (g.q_weight != nullptr) ? g.q_weight[r] : g.unit;
  return (team.inbag != nullptr) ? w * static_cast<int64_t>(team.inbag[r]) : w;
}

__device__ __forceinline__ int64_t RowTarget(const ForestDev& g, const Team& team, int32_t r) {
  return (team.inbag != nullptr) ? g.q_target[r] * static_cast<int64_t>(team.inbag[r]) : g.q_target[r];
}

// Sums of the node; per class in node_cls.
template <bool REG>
__device__ Totals SumNode(const ForestDev& g, const Team& team) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t nt = static_cast<int32_t>(blockDim.x);
  if (tid == 0) {
    team.s->left_w = 0;
    team.s->left_t = 0;
    team.s->miss_t = 0;  // holds the rest here
  }
  if constexpr (!REG) {
    for (int32_t c = tid; c < g.n_classes; c += nt) team.node_cls[c] = 0;
  }
  __syncthreads();
  int64_t w = 0;
  int64_t t = 0;
  int64_t rest = 0;
  for (int32_t i = tid; i < team.n; i += nt) {
    const int32_t r = team.rows[i];
    const int64_t rw = RowWeight(g, team, r);
    w += rw;
    if constexpr (REG) {
      t += RowTarget(g, team, r);
      if (g.q_rest != nullptr) {
        rest += (team.inbag != nullptr) ? g.q_rest[r] * static_cast<int64_t>(team.inbag[r]) : g.q_rest[r];
      }
    } else {
      atomicAdd(&team.node_cls[g.cls[r]], static_cast<cuda_ull_t>(rw));
    }
  }
  atomicAdd(&team.s->left_w, static_cast<cuda_ull_t>(w));
  if constexpr (REG) {
    atomicAdd(&team.s->left_t, static_cast<cuda_ull_t>(t));
    atomicAdd(&team.s->miss_t, static_cast<cuda_ull_t>(rest));
  }
  __syncthreads();
  Totals total;
  total.w = static_cast<int64_t>(team.s->left_w);
  total.t = static_cast<int64_t>(team.s->left_t);
  total.rest = static_cast<int64_t>(team.s->miss_t);
  __syncthreads();
  return total;
}

// Scores the random cut of feature f; every thread of the team returns the same split. The CPU twin is
// GeurtsGrower::TryFeature.
template <bool REG>
__device__ SplitDev TryFeature(const ForestDev& g, const Team& team, const Totals& total, uint64_t key, int32_t f) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t nt = static_cast<int32_t>(blockDim.x);
  TeamShared* s = team.s;
  SplitDev best;
  best.gain = -1.0;
  best.threshold = 0.0;
  best.feature = -1;
  best.bin = 0;
  best.missing_left = 0;
  best.varies = 0;

  __syncthreads();
  if (tid == 0) {
    s->left_w = 0;
    s->left_t = 0;
    s->miss_w = 0;
    s->miss_t = 0;
    s->lo = 255;
    s->hi = -1;
    s->missing = 0;
    s->left_n = 0;
  }
  __syncthreads();

  const uint8_t* col = g.bins + static_cast<size_t>(f) * static_cast<size_t>(g.n_rows);
  int32_t lo = 255;
  int32_t hi = -1;
  int32_t missing = 0;
  for (int32_t i = tid; i < team.n; i += nt) {
    const int32_t b = col[team.rows[i]];
    if (b == kRangerMissingBin) {
      ++missing;
    } else {
      lo = min(lo, b);
      hi = max(hi, b);
    }
  }
  if (hi >= 0) {
    atomicMin(&s->lo, lo);
    atomicMax(&s->hi, hi);
  }
  if (missing > 0) atomicAdd(&s->missing, missing);
  __syncthreads();
  lo = s->lo;
  hi = s->hi;
  missing = s->missing;
  if (missing == team.n || (lo == hi && missing == 0)) return best;
  best.varies = 1;

  GeurtsCut cut;
  cut.bin = kRangerMissingBin - 1;
  cut.threshold = CUDART_INF;
  if (lo < hi) {
    const int32_t off = g.value_offsets[f];
    cut = GeurtsDrawCut(g.bin_lo + off, g.bin_hi + off, lo, hi, GeurtsUniform(key, f));
  }

  if constexpr (!REG) {
    for (int32_t c = tid; c < g.n_classes; c += nt) {
      team.left_cls[c] = 0;
      team.miss_cls[c] = 0;
    }
    __syncthreads();
  }
  int32_t left_n = 0;
  int64_t left_w = 0, left_t = 0, miss_w = 0, miss_t = 0;
  for (int32_t i = tid; i < team.n; i += nt) {
    const int32_t r = team.rows[i];
    const int32_t b = col[r];
    const bool is_missing = b == kRangerMissingBin;
    if (!is_missing && b > cut.bin) continue;
    const int64_t rw = RowWeight(g, team, r);
    if (is_missing) {
      miss_w += rw;
    } else {
      ++left_n;
      left_w += rw;
    }
    if constexpr (REG) {
      const int64_t rt = RowTarget(g, team, r);
      if (is_missing) {
        miss_t += rt;
      } else {
        left_t += rt;
      }
    } else {
      atomicAdd(&(is_missing ? team.miss_cls : team.left_cls)[g.cls[r]], static_cast<cuda_ull_t>(rw));
    }
  }
  atomicAdd(&s->left_n, left_n);
  atomicAdd(&s->left_w, static_cast<cuda_ull_t>(left_w));
  if constexpr (REG) atomicAdd(&s->left_t, static_cast<cuda_ull_t>(left_t));
  if (missing > 0) {
    atomicAdd(&s->miss_w, static_cast<cuda_ull_t>(miss_w));
    if constexpr (REG) atomicAdd(&s->miss_t, static_cast<cuda_ull_t>(miss_t));
  }
  __syncthreads();
  left_n = s->left_n;
  left_w = static_cast<int64_t>(s->left_w);
  left_t = static_cast<int64_t>(s->left_t);
  miss_w = static_cast<int64_t>(s->miss_w);
  miss_t = static_cast<int64_t>(s->miss_t);

  for (int32_t side = 0; side < (missing > 0 ? 2 : 1); ++side) {
    const int32_t ln = left_n + side * missing;
    const int32_t rn = team.n - ln;
    const int64_t lw = left_w + side * miss_w;
    const int64_t rw = total.w - lw;
    if (ln < g.min_bucket || rn < g.min_bucket || lw < team.min_weight || rw < team.min_weight) continue;
    double gain = 0.0;
    if constexpr (REG) {
      const int64_t lt = left_t + side * miss_t;
      gain = GeurtsMeanDiff2(lt, lw, total.t - lt, rw);
    } else {
      for (int32_t c = 0; c < g.n_classes; ++c) {
        const int64_t lc = static_cast<int64_t>(team.left_cls[c]) + side * static_cast<int64_t>(team.miss_cls[c]);
        gain += GeurtsMeanDiff2(lc, lw, static_cast<int64_t>(team.node_cls[c]) - lc, rw);
      }
    }
    gain = GeurtsMul(gain, GeurtsGainFactor(lw, rw));
    if (GeurtsBetter(gain, best.gain, total.w)) {
      best.gain = gain;
      best.feature = f;
      best.bin = cut.bin;
      best.threshold = cut.threshold;
      best.missing_left = (missing > 0) ? side : (ln > rn ? 1 : 0);
    }
  }
  return best;
}

__device__ __forceinline__ Team MakeTeam(const ForestDev& g, const NodeDev& node, TeamShared* s, cuda_ull_t* dyn) {
  const size_t off = static_cast<size_t>(node.slot) * static_cast<size_t>(g.n_rows);
  Team team;
  team.s = s;
  team.node_cls = dyn;
  team.left_cls = dyn + g.n_classes;
  team.miss_cls = dyn + 2 * g.n_classes;
  team.rows = g.rows + off + node.start;
  team.inbag = (g.inbag != nullptr) ? g.inbag + off : nullptr;
  team.min_weight = node.min_weight;
  team.n = node.end - node.start;
  return team;
}

// One block per (large node, one of its first mtry candidates).
template <bool REG>
__global__ void GeurtsCandidateKernel(const ForestDev g, const NodeDev* nodes, const int32_t* order, SplitDev* out) {
  extern __shared__ cuda_ull_t dyn[];
  __shared__ TeamShared shared;
  const int32_t which = static_cast<int32_t>(blockIdx.x) / g.mtry;
  const int32_t k = static_cast<int32_t>(blockIdx.x) % g.mtry;
  const NodeDev node = nodes[order[which]];
  const Team team = MakeTeam(g, node, &shared, dyn);
  const Totals total = SumNode<REG>(g, team);
  const SplitDev split =
      TryFeature<REG>(g, team, total, node.key, GeurtsFeature(node.key, k, g.n_features, g.feistel_bits));
  if (threadIdx.x == 0) out[blockIdx.x] = split;
}

// One block per node: sums, split search, partition. `scored` holds the first mtry candidates of every node of
// `order` when they were scored by GeurtsCandidateKernel.
template <bool REG>
__global__ void GeurtsNodeKernel(const ForestDev g, const NodeDev* nodes, const int32_t* order,
                                 const SplitDev* scored, int32_t can_go_deeper, NodeOutDev* out, int64_t* out_cls) {
  extern __shared__ cuda_ull_t dyn[];
  __shared__ TeamShared shared;
  __shared__ int32_t s_impure;
  __shared__ int32_t s_draws;
  __shared__ int32_t s_count[kLargeTeam];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t nt = static_cast<int32_t>(blockDim.x);
  const int32_t id = order[blockIdx.x];
  const NodeDev node = nodes[id];
  const Team team = MakeTeam(g, node, &shared, dyn);
  const Totals total = SumNode<REG>(g, team);

  // Purity and number of draws.
  if (tid == 0) {
    s_impure = 0;
    s_draws = 0;
  }
  __syncthreads();
  const float y0 = g.y[team.rows[0]];
  bool impure = false;
  int32_t draws = 0;
  for (int32_t i = tid; i < team.n; i += nt) {
    const int32_t r = team.rows[i];
    impure = impure || g.y[r] != y0;
    draws += (team.inbag != nullptr) ? static_cast<int32_t>(team.inbag[r]) : 1;
  }
  if (impure) atomicExch(&s_impure, 1);
  atomicAdd(&s_draws, draws);
  __syncthreads();
  impure = s_impure != 0;

  NodeOutDev res;
  res.value = impure ? GeurtsMean(total.t, total.rest, g.rest_scale, total.w) : static_cast<double>(y0);
  res.gain = 0.0;
  res.threshold = 0.0;
  res.weight = total.w;
  res.feature = -1;
  res.mid = 0;
  res.draws = s_draws;
  res.bin = 0;
  res.missing_left = 1;
  res.pure = impure ? 0 : 1;
  res.pad = 0;
  if constexpr (!REG) {
    int64_t* dst = out_cls + static_cast<size_t>(id) * static_cast<size_t>(g.n_classes);
    for (int32_t c = tid; c < g.n_classes; c += nt) dst[c] = static_cast<int64_t>(team.node_cls[c]);
  }

  SplitDev best;
  best.gain = -1.0;
  best.feature = -1;
  best.threshold = 0.0;
  best.bin = 0;
  best.missing_left = 0;
  if (impure && can_go_deeper != 0 && team.n >= g.min_split && team.n / 2 >= g.min_bucket &&
      total.w >= 2 * node.min_weight) {
    bool varies = false;
    for (int32_t k = 0; k < g.n_features && (k < g.mtry || !varies); ++k) {
      const SplitDev split =
          (scored != nullptr && k < g.mtry)
              ? scored[static_cast<size_t>(blockIdx.x) * static_cast<size_t>(g.mtry) + static_cast<size_t>(k)]
              : TryFeature<REG>(g, team, total, node.key, GeurtsFeature(node.key, k, g.n_features, g.feistel_bits));
      varies = varies || split.varies != 0;
      if (split.feature >= 0 && GeurtsBetter(split.gain, best.gain, total.w)) best = split;
    }
  }

  if (best.feature >= 0) {
    // Stable partition: every thread moves one contiguous chunk.
    const uint8_t* col = g.bins + static_cast<size_t>(best.feature) * static_cast<size_t>(g.n_rows);
    const size_t off = static_cast<size_t>(node.slot) * static_cast<size_t>(g.n_rows) + static_cast<size_t>(node.start);
    int32_t* rows = g.rows + off;
    int32_t* tmp = g.rows_tmp + off;
    const int32_t chunk = (team.n + nt - 1) / nt;
    const int32_t from = min(tid * chunk, team.n);
    const int32_t to = min(from + chunk, team.n);
    const auto goes_left = [&](int32_t r) {
      const int32_t b = col[r];
      return (b == kRangerMissingBin) ? best.missing_left != 0 : b <= best.bin;
    };
    int32_t mine = 0;
    for (int32_t i = from; i < to; ++i) mine += goes_left(rows[i]) ? 1 : 0;
    __syncthreads();
    s_count[tid] = mine;
    __syncthreads();
    int32_t before = 0;
    int32_t all = 0;
    for (int32_t t = 0; t < nt; ++t) {
      const int32_t c = s_count[t];
      if (t < tid) before += c;
      all += c;
    }
    int32_t l = before;
    int32_t r = all + (from - before);
    for (int32_t i = from; i < to; ++i) {
      const int32_t row = rows[i];
      if (goes_left(row)) {
        tmp[l++] = row;
      } else {
        tmp[r++] = row;
      }
    }
    __syncthreads();
    for (int32_t i = tid; i < team.n; i += nt) rows[i] = tmp[i];
    res.gain = best.gain;
    res.threshold = best.threshold;
    res.feature = best.feature;
    res.mid = node.start + all;
    res.bin = static_cast<uint8_t>(best.bin);
    res.missing_left = static_cast<uint8_t>(best.missing_left);
  }
  if (tid == 0) out[id] = res;
}

}  // namespace

std::unique_ptr<RangerForestModel> FitGeurtsForestCUDA(const RangerFitInput& input, const RangerParams& params) {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    Log::Fatal("split_rule=geurts: no usable CUDA device found.");
  }
  RF_CUDA_CHECK(cudaSetDevice((params.gpu_device_id >= 0 && params.gpu_device_id < dev_count) ? params.gpu_device_id
                                                                                             : 0));
  const GeurtsData data = PrepareGeurts(input, params);
  std::unique_ptr<RangerForestModel> model = NewGeurtsModel(input, params, data, true);
  const bool is_reg = params.task_type == kRangerTaskRegression;
  const size_t n = static_cast<size_t>(input.n_rows);
  const int32_t n_trees = static_cast<int32_t>(model->trees.size());
  const size_t n_classes = static_cast<size_t>(data.n_classes);
  const size_t shared_bytes = is_reg ? 0 : 3 * n_classes * sizeof(cuda_ull_t);
  if (shared_bytes > 44 * 1024) {
    Log::Fatal("split_rule=geurts on CUDA supports up to %d classes (got %d); use device_type=cpu.",
               static_cast<int>(44 * 1024 / (3 * sizeof(cuda_ull_t))), data.n_classes);
  }

  CudaBuf<uint8_t> d_bins;
  CudaBuf<int32_t> d_value_offsets, d_cls, d_pool, d_rows, d_rows_tmp, d_order;
  CudaBuf<float> d_bin_lo, d_bin_hi, d_y;
  CudaBuf<int64_t> d_q_target, d_q_rest, d_q_weight, d_out_cls;
  CudaBuf<uint16_t> d_inbag;
  CudaBuf<NodeDev> d_nodes;
  CudaBuf<SplitDev> d_scored;
  CudaBuf<NodeOutDev> d_out;
  d_bins.Upload(data.binned.bins.data(), data.binned.bins.size());
  d_value_offsets.Upload(data.value_offsets.data(), data.value_offsets.size());
  d_bin_lo.Upload(data.bin_lo.data(), data.bin_lo.size());
  d_bin_hi.Upload(data.bin_hi.data(), data.bin_hi.size());
  d_y.Upload(input.y, n);
  if (is_reg) {
    d_q_target.Upload(data.q_target.data(), n);
    if (!data.q_rest.empty()) d_q_rest.Upload(data.q_rest.data(), n);
  } else {
    d_cls.Upload(data.cls.data(), n);
  }
  if (!data.q_weight.empty()) d_q_weight.Upload(data.q_weight.data(), n);
  if (!data.sampled) d_pool.Upload(data.pool.data(), data.pool.size());

  // Trees grown together share 1 GB: per row, 8 bytes of row lists, and the class sums of a node, because a level can
  // have as many nodes as rows.
  const size_t row_bytes = 2 * sizeof(int32_t) + (is_reg ? 0 : n_classes * sizeof(int64_t));
  const size_t fits = std::max<size_t>(1, (size_t{1} << 30) / row_bytes / n);
  const int32_t batch = static_cast<int32_t>(std::min<size_t>(fits, static_cast<size_t>(std::min(n_trees, 64))));
  d_rows.Alloc(static_cast<size_t>(batch) * n);
  d_rows_tmp.Alloc(static_cast<size_t>(batch) * n);

  ForestDev g;
  g.bins = d_bins.ptr;
  g.value_offsets = d_value_offsets.ptr;
  g.bin_lo = d_bin_lo.ptr;
  g.bin_hi = d_bin_hi.ptr;
  g.y = d_y.ptr;
  g.q_target = d_q_target.ptr;
  g.q_rest = d_q_rest.ptr;
  g.rest_scale = data.rest_scale;
  g.cls = d_cls.ptr;
  g.q_weight = d_q_weight.ptr;
  g.inbag = nullptr;
  g.rows = d_rows.ptr;
  g.rows_tmp = d_rows_tmp.ptr;
  g.unit = static_cast<int64_t>(data.unit);
  g.n_rows = input.n_rows;
  g.n_features = input.n_features;
  g.n_classes = data.n_classes;
  g.mtry = data.mtry;
  g.min_split = data.min_split;
  g.min_bucket = data.min_bucket;
  g.feistel_bits = RFComputeFeistelBits(input.n_features);

  std::vector<uint16_t> inbag_all;
  if (data.sampled) inbag_all.assign(n * static_cast<size_t>(n_trees), 0u);
  std::vector<std::vector<double>> importance(static_cast<size_t>(n_trees),
                                              std::vector<double>(static_cast<size_t>(input.n_features), 0.0));

  // The host keeps the tree arrays. Nodes of one level are ordered by slot, so each tree is assembled on its own.
  struct Pending {
    NodeDev dev;
    int32_t id;
  };
  std::vector<std::vector<double>> gains(static_cast<size_t>(n_trees));  // per node
  std::vector<std::vector<Pending>> level(static_cast<size_t>(batch)), next(static_cast<size_t>(batch));
  std::vector<size_t> level_offset(static_cast<size_t>(batch) + 1, 0);
  std::vector<NodeDev> h_nodes;
  std::vector<int32_t> h_order[3];
  std::vector<NodeOutDev> h_out;
  std::vector<int64_t> h_cls;

  const auto add_node = [n_classes](RangerTree* tree) {
    const int32_t id = static_cast<int32_t>(tree->left_child.size());
    tree->left_child.push_back(-1);
    tree->right_child.push_back(-1);
    tree->split_feature.push_back(-1);
    tree->split_threshold.push_back(0.0);
    tree->split_bin.push_back(0u);
    tree->default_left.push_back(1u);
    tree->is_cat_split.push_back(0u);
    tree->cat_mask_offset.push_back(-1);
    tree->leaf_count.push_back(0);
    tree->node_values.resize(tree->node_values.size() + n_classes, 0.0);
    return id;
  };

  for (int32_t t0 = 0; t0 < n_trees; t0 += batch) {
    const int32_t slots = std::min(batch, n_trees - t0);
    std::vector<int32_t> n_rows_of(static_cast<size_t>(slots), static_cast<int32_t>(data.pool.size()));
    std::vector<int64_t> min_weight(static_cast<size_t>(slots), data.sampled ? 1 : GeurtsMinWeight(data, data.pool, {}));
    if (data.sampled) {
      std::vector<uint16_t> h_inbag(static_cast<size_t>(slots) * n);
      std::vector<int32_t> h_rows(static_cast<size_t>(slots) * n, 0);
      #pragma omp parallel for num_threads(data.n_threads) schedule(static)
      for (int32_t s = 0; s < slots; ++s) {
        std::vector<uint16_t> inbag;
        std::vector<int32_t> rows;
        SampleGeurtsRows(input, params, data, t0 + s, &inbag, &rows);
        min_weight[s] = GeurtsMinWeight(data, rows, inbag);
        n_rows_of[s] = static_cast<int32_t>(rows.size());
        std::copy(inbag.begin(), inbag.end(), h_inbag.begin() + static_cast<size_t>(s) * n);
        std::copy(rows.begin(), rows.end(), h_rows.begin() + static_cast<size_t>(s) * n);
        for (size_t r = 0; r < n; ++r) {
          inbag_all[r * static_cast<size_t>(n_trees) + static_cast<size_t>(t0 + s)] = inbag[r];
        }
      }
      d_inbag.Upload(h_inbag.data(), h_inbag.size());
      d_rows.Upload(h_rows.data(), h_rows.size());
      g.inbag = d_inbag.ptr;
    } else {
      for (int32_t s = 0; s < slots; ++s) {
        RF_CUDA_CHECK(cudaMemcpyAsync(d_rows.ptr + static_cast<size_t>(s) * n, d_pool.ptr,
                                      data.pool.size() * sizeof(int32_t), cudaMemcpyDeviceToDevice, nullptr));
      }
    }

    for (int32_t s = 0; s < slots; ++s) {
      level[s].assign(1, Pending{NodeDev{GeurtsRootKey(params.seed, t0 + s), min_weight[s], s, 0, n_rows_of[s]},
                                 add_node(&model->trees[t0 + s])});
    }
    for (int32_t depth = 0;; ++depth) {
      for (int32_t s = 0; s < slots; ++s) level_offset[s + 1] = level_offset[s] + level[s].size();
      const size_t n_level = level_offset[slots];
      if (n_level == 0) break;
      h_nodes.resize(n_level);
      #pragma omp parallel for num_threads(data.n_threads) schedule(static)
      for (int32_t s = 0; s < slots; ++s) {
        for (size_t i = 0; i < level[s].size(); ++i) h_nodes[level_offset[s] + i] = level[s][i].dev;
      }
      for (auto& o : h_order) o.clear();
      for (size_t i = 0; i < n_level; ++i) {
        const int32_t rows = h_nodes[i].end - h_nodes[i].start;
        h_order[rows <= kSmallNodeRows ? 0 : (rows <= kLargeNodeRows ? 1 : 2)].push_back(static_cast<int32_t>(i));
      }
      d_nodes.Upload(h_nodes.data(), n_level);
      d_out.Alloc(n_level);
      if (!is_reg) d_out_cls.Alloc(n_level * n_classes);
      const int32_t deeper = depth < data.max_depth ? 1 : 0;
      for (int size_class = 0; size_class < 3; ++size_class) {
        const std::vector<int32_t>& order = h_order[size_class];
        if (order.empty()) continue;
        d_order.Upload(order.data(), order.size());
        const uint32_t count = static_cast<uint32_t>(order.size());
        const SplitDev* scored = nullptr;
        if (size_class == 2 && deeper != 0) {
          const uint32_t blocks = count * static_cast<uint32_t>(data.mtry);
          d_scored.Alloc(blocks);
          if (is_reg) {
            GeurtsCandidateKernel<true><<<blocks, kLargeTeam, shared_bytes>>>(g, d_nodes.ptr, d_order.ptr,
                                                                              d_scored.ptr);
          } else {
            GeurtsCandidateKernel<false><<<blocks, kLargeTeam, shared_bytes>>>(g, d_nodes.ptr, d_order.ptr,
                                                                               d_scored.ptr);
          }
          RF_CUDA_CHECK(cudaGetLastError());
          scored = d_scored.ptr;
        }
        const int32_t team = size_class == 0 ? kSmallTeam : kLargeTeam;
        if (is_reg) {
          GeurtsNodeKernel<true><<<count, team, shared_bytes>>>(g, d_nodes.ptr, d_order.ptr, scored, deeper,
                                                                d_out.ptr, d_out_cls.ptr);
        } else {
          GeurtsNodeKernel<false><<<count, team, shared_bytes>>>(g, d_nodes.ptr, d_order.ptr, scored, deeper,
                                                                 d_out.ptr, d_out_cls.ptr);
        }
        RF_CUDA_CHECK(cudaGetLastError());
        RF_CUDA_CHECK(cudaDeviceSynchronize());  // d_order and d_scored are reused by the next size class
      }
      // Per node, not per row: the tree itself.
      h_out.resize(n_level);
      RF_CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.ptr, n_level * sizeof(NodeOutDev), cudaMemcpyDeviceToHost));
      if (!is_reg) {
        h_cls.resize(n_level * n_classes);
        RF_CUDA_CHECK(cudaMemcpy(h_cls.data(), d_out_cls.ptr, h_cls.size() * sizeof(int64_t),
                                 cudaMemcpyDeviceToHost));
      }
      #pragma omp parallel for num_threads(data.n_threads) schedule(dynamic, 1)
      for (int32_t s = 0; s < slots; ++s) {
        RangerTree* tree = &model->trees[t0 + s];
        next[s].clear();
        for (size_t i = 0; i < level[s].size(); ++i) {
          const Pending& p = level[s][i];
          const NodeOutDev& o = h_out[level_offset[s] + i];
          const size_t id = static_cast<size_t>(p.id);
          tree->leaf_count[id] = o.draws;
          if (is_reg) {
            tree->node_values[id] = (o.pure != 0) ? o.value : data.y_mean + data.y_scale * o.value;
          } else {
            const int64_t* c = h_cls.data() + (level_offset[s] + i) * n_classes;
            for (size_t k = 0; k < n_classes; ++k) {
              tree->node_values[id * n_classes + k] = static_cast<double>(c[k]) / static_cast<double>(o.weight);
            }
          }
          gains[t0 + s].resize(tree->left_child.size(), 0.0);
          gains[t0 + s][id] = o.gain;
          if (o.feature < 0) continue;
          const int32_t left = add_node(tree);
          const int32_t right = add_node(tree);
          tree->left_child[id] = left;
          tree->right_child[id] = right;
          tree->split_feature[id] = o.feature;
          tree->split_bin[id] = o.bin;
          tree->split_threshold[id] = o.threshold;
          tree->default_left[id] = o.missing_left;
          next[s].push_back(Pending{NodeDev{GeurtsChildKey(p.dev.key, false), p.dev.min_weight, s, p.dev.start, o.mid}, left});
          next[s].push_back(Pending{NodeDev{GeurtsChildKey(p.dev.key, true), p.dev.min_weight, s, o.mid, p.dev.end}, right});
        }
        level[s].swap(next[s]);
      }
    }
  }

  // Floating-point sums depend on the order: add the gains depth-first, as the CPU engine grows its trees.
  #pragma omp parallel for num_threads(data.n_threads) schedule(dynamic, 1)
  for (int32_t t = 0; t < n_trees; ++t) {
    const RangerTree& tree = model->trees[t];
    std::vector<int32_t> stack(1, 0);
    while (!stack.empty()) {
      const int32_t id = stack.back();
      stack.pop_back();
      if (tree.left_child[id] < 0) continue;
      importance[t][tree.split_feature[id]] += gains[t][id];
      stack.push_back(tree.right_child[id]);
      stack.push_back(tree.left_child[id]);
    }
  }

  FinishGeurtsModel(input, params, data, importance, std::move(inbag_all), model.get());
  return model;
}

}  // namespace ranger_detail
}  // namespace Falcata

#endif  // USE_CUDA
