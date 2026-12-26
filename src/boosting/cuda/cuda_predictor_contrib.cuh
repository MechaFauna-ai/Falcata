/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_CUDA_CUDA_PREDICTOR_CONTRIB_CUH_
#define FALCATA_SRC_BOOSTING_CUDA_CUDA_PREDICTOR_CONTRIB_CUH_

#include <Falcata/utils/quadrature_shap.h>

#include "cuda_predictor_common.cuh"

#ifdef USE_CUDA

#include <algorithm>

namespace Falcata {

namespace cuda_predictor_detail {

// ------------------------------------------------------------------ Quadrature-TreeSHAP (CPU bit-identical)
// Gauss-Legendre Quadrature-TreeSHAP (arXiv:2605.04497) for first-order feature contributions
// (pred_contrib) and exact pairwise SHAP interaction values (pred_interactions).
//
// Each (row, output) is processed by a subwarp of SUBWARP in {4, 8, 16, 32} lanes, where lane q
// holds quadrature node t_q. Using non-contracted IEEE-754 operations (__dadd_rn/__dsub_rn/
// __dmul_rn/__ddiv_rn) and binary-tree __shfl_down_sync butterfly reductions matching CPU
// QuadSHAP::PairwiseSumHost, outputs are bit-identical to CPU Tree::PredictContrib and
// Tree::PredictInteractions.

// Compile-time initialized constant memory table: no runtime cudaMemcpyToSymbolAsync or
// cudaStreamSynchronize (safe under CUDA graph capture, multi-GPU, and cudaDeviceReset).
static __constant__ const QuadSHAP::QuadTable kDevQuadTable = QuadSHAP::kHostQuadTable;

struct DevQuadScalarFrame {
  double hot_wf;
  double cold_wf;
  double old_z;
  double edge_z;
  int32_t node;
  int32_t feat;
  int32_t hot_child;
  int32_t cold_child;
  uint32_t stage_flags;  // bits 0..7: stage, 8..15: old_o, 16..23: has_old, 24..31: edge_o
  uint32_t pad;
};
static_assert(sizeof(DevQuadScalarFrame) == 56, "DevQuadScalarFrame must be 56 bytes (8-byte aligned)");

__device__ __forceinline__ uint32_t PackStageFlags(uint32_t stage, uint32_t old_o, uint32_t has_old, uint32_t edge_o) {
  return (stage & 0xffu) | ((old_o & 0xffu) << 8) | ((has_old & 0xffu) << 16) | ((edge_o & 0xffu) << 24);
}
__device__ __forceinline__ int UnpackStage(uint32_t sf) { return static_cast<int>(sf & 0xffu); }
__device__ __forceinline__ bool UnpackOldO(uint32_t sf) { return ((sf >> 8) & 0xffu) != 0u; }
__device__ __forceinline__ bool UnpackHasOld(uint32_t sf) { return ((sf >> 16) & 0xffu) != 0u; }
__device__ __forceinline__ bool UnpackEdgeO(uint32_t sf) { return ((sf >> 24) & 0xffu) != 0u; }

__device__ __forceinline__ void LoadQuadNodeWeight(int n_q, int lane, double* tq, double* wq) {
  if (lane >= n_q) {
    *tq = 0.5;
    *wq = 0.0;
    return;
  }
  if (n_q == 4) {
    *tq = kDevQuadTable.t4[lane];
    *wq = kDevQuadTable.w4[lane];
  } else if (n_q == 8) {
    *tq = kDevQuadTable.t8[lane];
    *wq = kDevQuadTable.w8[lane];
  } else if (n_q == 16) {
    *tq = kDevQuadTable.t16[lane];
    *wq = kDevQuadTable.w16[lane];
  } else {
    *tq = kDevQuadTable.t32[lane];
    *wq = kDevQuadTable.w32[lane];
  }
}

// Binary-tree reduction across lanes [0, n_q) of a SUBWARP-wide subwarp, bit-identical to
// QuadSHAP::PairwiseSumHost<n_q>. Explicit width=SUBWARP keeps every shuffle strictly inside sub_mask.
template <int SUBWARP>
__device__ __forceinline__ double SubwarpPairwiseSum(double val, int n_q, unsigned sub_mask) {
  for (int stride = 1; stride < n_q; stride <<= 1) {
    const double other = __shfl_down_sync(sub_mask, val, stride, SUBWARP);
    val = __dadd_rn(val, other);
  }
  return val;
}

__device__ __forceinline__ void ComputeQuadChildEdgeDevice(double tq,
                                                           double P_parent,
                                                           double old_z,
                                                           bool old_o_is_one,
                                                           bool has_old,
                                                           double new_z,
                                                           bool new_o_is_one,
                                                           double* P_child,
                                                           double* delta_out) {
  const double omt = __dsub_rn(1.0, tq);
  const double new_g = new_o_is_one ? __dadd_rn(__dmul_rn(omt, new_z), tq) : __dmul_rn(omt, new_z);
  const double num_new = new_o_is_one ? __dsub_rn(1.0, new_z) : (-new_z);
  if (has_old) {
    const double old_g = old_o_is_one ? __dadd_rn(__dmul_rn(omt, old_z), tq) : __dmul_rn(omt, old_z);
    const double num_old = old_o_is_one ? __dsub_rn(1.0, old_z) : (-old_z);
    *P_child = __dmul_rn(P_parent, __ddiv_rn(new_g, old_g));
    *delta_out = __dsub_rn(__ddiv_rn(num_new, new_g), __ddiv_rn(num_old, old_g));
  } else {
    *P_child = __dmul_rn(P_parent, new_g);
    *delta_out = __ddiv_rn(num_new, new_g);
  }
}

template <typename TIn, typename TThr, bool HAS_CAT, int SUBWARP, bool USE_SMEM, bool STAGE_PHI, bool INTERACTIONS>
__global__ void PredictQuadShapKernel(const DeviceForestView<TThr> forest,
                                      const DeviceRows<TIn> rows,
                                      int tree_begin,
                                      int num_iteration,
                                      int num_tree_per_iteration,
                                      int num_feature,
                                      double avg_div,
                                      double* __restrict__ out,
                                      void* __restrict__ scratch,
                                      int stack_len,
                                      size_t per_row_bytes) {
  constexpr int kGroupsPerWarp = 32 / SUBWARP;
  const int group_in_warp = static_cast<int>(threadIdx.x) / SUBWARP;
  const int lane = static_cast<int>(threadIdx.x) & (SUBWARP - 1);
  const unsigned sub_mask =
      (SUBWARP == 32) ? 0xffffffffu : (((1u << SUBWARP) - 1u) << (group_in_warp * SUBWARP));

  extern __shared__ char smem[];
  const int64_t f1 = static_cast<int64_t>(num_feature) + 1;
  const int64_t out_stride_per_class = INTERACTIONS ? (f1 * f1) : f1;

  const int64_t row_step = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(kGroupsPerWarp);
  for (int out_idx = static_cast<int>(blockIdx.y); out_idx < num_tree_per_iteration;
       out_idx += static_cast<int>(gridDim.y)) {
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kGroupsPerWarp) +
                       static_cast<int64_t>(group_in_warp);
         row < rows.num_row; row += row_step) {
      char* g_base = nullptr;
      if (USE_SMEM) {
        g_base = smem + static_cast<size_t>(group_in_warp) * per_row_bytes;
      } else {
        const size_t slot = static_cast<size_t>(row) * static_cast<size_t>(num_tree_per_iteration) +
                            static_cast<size_t>(out_idx);
        g_base = reinterpret_cast<char*>(scratch) + slot * per_row_bytes;
      }
      DevQuadScalarFrame* frames = reinterpret_cast<DevQuadScalarFrame*>(g_base);
      double* vec_base =
          reinterpret_cast<double*>(g_base + static_cast<size_t>(stack_len) * sizeof(DevQuadScalarFrame));

      auto P_at = [&](int d) -> double& { return vec_base[(static_cast<size_t>(3 * d + 0)) * SUBWARP + lane]; };
      auto Q_at = [&](int d) -> double& { return vec_base[(static_cast<size_t>(3 * d + 1)) * SUBWARP + lane]; };
      auto D_at = [&](int d) -> double& { return vec_base[(static_cast<size_t>(3 * d + 2)) * SUBWARP + lane]; };

      double* out_dst = out + (row * static_cast<int64_t>(num_tree_per_iteration) + static_cast<int64_t>(out_idx)) *
                                  out_stride_per_class;

      double* s_phi = nullptr;
      if (STAGE_PHI && !INTERACTIONS) {
        double* s_phi_all = reinterpret_cast<double*>(smem + static_cast<size_t>(kGroupsPerWarp) * per_row_bytes);
        s_phi = s_phi_all + static_cast<size_t>(group_in_warp) * static_cast<size_t>(num_feature);
        for (int f = lane; f < num_feature; f += SUBWARP) {
          s_phi[f] = 0.0;
        }
      } else {
        for (int64_t idx = lane; idx < out_stride_per_class; idx += SUBWARP) {
          out_dst[idx] = 0.0;
        }
      }
      __syncwarp(sub_mask);

      const GlobalRow<TIn> read_x{rows.data + row * rows.row_stride, rows.num_col, rows.col_stride};

      double bias = 0.0;

      for (int iter = 0; iter < num_iteration; ++iter) {
        const int tree = tree_begin + iter * num_tree_per_iteration + out_idx;
        if (lane == 0) {
          bias = __dadd_rn(bias, __ldg(forest.tree_expected + tree));
        }
        const int32_t root = __ldg(forest.tree_root + tree);
        if (root < 0) {
          continue;
        }

        const int n_q = static_cast<int>(__ldg(forest.tree_quad_order + tree));
        double tq = 0.5;
        double wq = 0.0;
        LoadQuadNodeWeight(n_q, lane, &tq, &wq);
        const bool active_lane = (lane < n_q);

        if (lane == 0) {
          frames[0].node = root;
          frames[0].stage_flags = PackStageFlags(0u, 1u, 0u, 1u);
        }
        if (active_lane) {
          P_at(0) = 1.0;
        }
        __syncwarp(sub_mask);

        auto accumulate_edge = [&](int cur_d) {
          const int f = frames[cur_d].feat;
          const double qc = active_lane ? Q_at(cur_d + 1) : 0.0;
          const double term = active_lane ? __dmul_rn(__dmul_rn(wq, qc), D_at(cur_d)) : 0.0;
          const double first_order = SubwarpPairwiseSum<SUBWARP>(term, n_q, sub_mask);
          if (!INTERACTIONS) {
            if (lane == 0) {
              if (STAGE_PHI) {
                s_phi[f] = __dadd_rn(s_phi[f], first_order);
              } else {
                out_dst[f] = __dadd_rn(out_dst[f], first_order);
              }
            }
          } else {
            const int64_t sf = static_cast<int64_t>(f);
            if (lane == 0) {
              const int64_t diag_f = sf * f1 + sf;
              out_dst[diag_f] = __dadd_rn(out_dst[diag_f], first_order);
            }
            for (int a = 0; a < cur_d; ++a) {
              const int af = frames[a].feat;
              if (af == f) continue;
              const double inter_term = active_lane ? __dmul_rn(term, D_at(a)) : 0.0;
              const double isum = SubwarpPairwiseSum<SUBWARP>(inter_term, n_q, sub_mask);
              if (lane == 0) {
                const double val = __dmul_rn(0.5, isum);
                const int64_t saf = static_cast<int64_t>(af);
                const int64_t idx_af = saf * f1 + sf;
                const int64_t idx_fa = sf * f1 + saf;
                const int64_t diag_a = saf * f1 + saf;
                const int64_t diag_f = sf * f1 + sf;
                out_dst[idx_af] = __dadd_rn(out_dst[idx_af], val);
                out_dst[idx_fa] = __dadd_rn(out_dst[idx_fa], val);
                out_dst[diag_a] = __dsub_rn(out_dst[diag_a], val);
                out_dst[diag_f] = __dsub_rn(out_dst[diag_f], val);
              }
            }
          }
          if (active_lane) {
            Q_at(cur_d) = __dadd_rn(Q_at(cur_d), qc);
          }
        };

        int d = 0;
        while (d >= 0) {
          const uint32_t sf = frames[d].stage_flags;
          const int stage = UnpackStage(sf);
          if (stage == 0) {
            const int32_t u = frames[d].node;
            if (u < 0) {
              if (active_lane) {
                const double leaf_val = __ldg(forest.leaf_values + (~u));
                Q_at(d) = __dmul_rn(leaf_val, P_at(d));
              }
              __syncwarp(sub_mask);
              --d;
              continue;
            }
            const int32_t fr_node = u;
            const PackedNode<TThr> n = forest.nodes[fr_node];
            const uint32_t ff = n.feature_flags;
            const int split_feat = static_cast<int>(ff & kNodeFeatureMask);
            const TIn x = read_x(static_cast<uint32_t>(split_feat));
            const int hot = (HAS_CAT && (ff & kNodeCategorical))
                                ? CategoricalNext(n, static_cast<double>(x), forest)
                                : NumericalNext<TIn, TThr>(n, x);
            const bool hot_is_left = (hot == n.left);
            const int cold = hot_is_left ? n.right : n.left;
            const double2 zf = __ldg(forest.node_zero_frac + fr_node);
            const double hot_wf = hot_is_left ? zf.x : zf.y;
            const double cold_wf = hot_is_left ? zf.y : zf.x;

            double old_z = 1.0;
            bool old_o = true;
            bool has_old = false;
            for (int k = d - 1; k >= 0; --k) {
              if (frames[k].feat == split_feat) {
                old_z = frames[k].edge_z;
                old_o = UnpackEdgeO(frames[k].stage_flags);
                has_old = true;
                break;
              }
            }

            if (active_lane) {
              Q_at(d) = 0.0;
            }
            // Ensure all lanes finish reading frames[d] before lane 0 overwrites it.
            __syncwarp(sub_mask);
            const double hot_zf = __dmul_rn(hot_wf, old_z);
            if (hot_zf > 0.0 || old_o) {
              if (active_lane) {
                double p_ch = 0.0;
                double d_e = 0.0;
                ComputeQuadChildEdgeDevice(tq, P_at(d), old_z, old_o, has_old, hot_zf, old_o, &p_ch, &d_e);
                P_at(d + 1) = p_ch;
                D_at(d) = d_e;
              }
              if (lane == 0) {
                frames[d].feat = split_feat;
                frames[d].hot_child = hot;
                frames[d].cold_child = cold;
                frames[d].hot_wf = hot_wf;
                frames[d].cold_wf = cold_wf;
                frames[d].old_z = old_z;
                frames[d].edge_z = hot_zf;
                frames[d].stage_flags = PackStageFlags(1u, old_o ? 1u : 0u, has_old ? 1u : 0u, old_o ? 1u : 0u);
                frames[d + 1].node = hot;
                frames[d + 1].stage_flags = PackStageFlags(0u, 1u, 0u, 1u);
              }
              __syncwarp(sub_mask);
              ++d;
            } else {
              const double cold_zf = __dmul_rn(cold_wf, old_z);
              if (cold_zf > 0.0) {
                if (active_lane) {
                  double p_ch = 0.0;
                  double d_e = 0.0;
                  ComputeQuadChildEdgeDevice(tq, P_at(d), old_z, old_o, has_old, cold_zf, false, &p_ch, &d_e);
                  P_at(d + 1) = p_ch;
                  D_at(d) = d_e;
                }
                if (lane == 0) {
                  frames[d].feat = split_feat;
                  frames[d].hot_child = hot;
                  frames[d].cold_child = cold;
                  frames[d].hot_wf = hot_wf;
                  frames[d].cold_wf = cold_wf;
                  frames[d].old_z = old_z;
                  frames[d].edge_z = cold_zf;
                  frames[d].stage_flags = PackStageFlags(2u, old_o ? 1u : 0u, has_old ? 1u : 0u, 0u);
                  frames[d + 1].node = cold;
                  frames[d + 1].stage_flags = PackStageFlags(0u, 1u, 0u, 1u);
                }
                __syncwarp(sub_mask);
                ++d;
              } else {
                __syncwarp(sub_mask);
                --d;
              }
            }
          } else if (stage == 1) {
            accumulate_edge(d);
            const double old_z = frames[d].old_z;
            const double cold_wf = frames[d].cold_wf;
            const int32_t cold_child = frames[d].cold_child;
            const double cold_zf = __dmul_rn(cold_wf, old_z);
            __syncwarp(sub_mask);
            if (cold_zf > 0.0) {
              const bool old_o = UnpackOldO(sf);
              const bool has_old = UnpackHasOld(sf);
              if (active_lane) {
                double p_ch = 0.0;
                double d_e = 0.0;
                ComputeQuadChildEdgeDevice(tq, P_at(d), old_z, old_o, has_old, cold_zf, false, &p_ch, &d_e);
                P_at(d + 1) = p_ch;
                D_at(d) = d_e;
              }
              if (lane == 0) {
                frames[d].edge_z = cold_zf;
                frames[d].stage_flags = PackStageFlags(2u, old_o ? 1u : 0u, has_old ? 1u : 0u, 0u);
                frames[d + 1].node = cold_child;
                frames[d + 1].stage_flags = PackStageFlags(0u, 1u, 0u, 1u);
              }
              __syncwarp(sub_mask);
              ++d;
            } else {
              __syncwarp(sub_mask);
              --d;
            }
          } else {
            accumulate_edge(d);
            __syncwarp(sub_mask);
            --d;
          }
        }
      }

      __syncwarp(sub_mask);
      if (!INTERACTIONS) {
        if (STAGE_PHI) {
          for (int f = lane; f < num_feature; f += SUBWARP) {
            out_dst[f] = avg_div > 1.0 ? __ddiv_rn(s_phi[f], avg_div) : s_phi[f];
          }
        } else if (avg_div > 1.0) {
          for (int f = lane; f < num_feature; f += SUBWARP) {
            out_dst[f] = __ddiv_rn(out_dst[f], avg_div);
          }
        }
        if (lane == 0) {
          out_dst[num_feature] = avg_div > 1.0 ? __ddiv_rn(bias, avg_div) : bias;
        }
      } else {
        if (lane == 0) {
          out_dst[static_cast<int64_t>(num_feature) * f1 + static_cast<int64_t>(num_feature)] = bias;
        }
        if (avg_div > 1.0) {
          __syncwarp(sub_mask);
          const int64_t mat_elems = f1 * f1;
          for (int64_t idx = lane; idx < mat_elems; idx += SUBWARP) {
            out_dst[idx] = __ddiv_rn(out_dst[idx], avg_div);
          }
        }
      }
      __syncwarp(sub_mask);
    }
  }
}

template <typename TIn, typename TThr, bool HAS_CAT, int SUBWARP, bool USE_SMEM, bool STAGE_PHI, bool INTERACTIONS>
static void LaunchQuadShapTyped(const DeviceForestView<TThr>& forest,
                                const DeviceRows<TIn>& rows,
                                int tree_begin,
                                int num_iteration,
                                int num_tree_per_iteration,
                                int num_feature,
                                const ContribPlan& plan,
                                double avg_div,
                                double* out,
                                void* scratch,
                                int stack_len,
                                size_t per_row_bytes,
                                cudaStream_t stream) {
  auto kernel = PredictQuadShapKernel<TIn, TThr, HAS_CAT, SUBWARP, USE_SMEM, STAGE_PHI, INTERACTIONS>;
  if (plan.shared_bytes > (size_t(48) << 10)) {
    const size_t limit = std::max(plan.shared_bytes, plan.max_shared_limit);
    CUDASUCCESS_OR_FATAL(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              static_cast<int>(limit)));
  }
  constexpr int kGroupsPerWarp = 32 / SUBWARP;
  const int64_t total_blocks_x = (rows.num_row + kGroupsPerWarp - 1) / kGroupsPerWarp;
  const uint32_t grid_x = static_cast<uint32_t>(std::min<int64_t>(total_blocks_x, 0x7fffffffLL));
  const uint32_t grid_y = static_cast<uint32_t>(std::min<int>(num_tree_per_iteration, 65535));
  const dim3 grid(grid_x, grid_y);
  kernel<<<grid, 32, plan.shared_bytes, stream>>>(
      forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature,
      avg_div, out, scratch, stack_len, per_row_bytes);
}

template <typename TIn, typename TThr, bool HAS_CAT, int SUBWARP, bool INTERACTIONS>
static void DispatchQuadShapMem(const DeviceForestView<TThr>& forest,
                                const DeviceRows<TIn>& rows,
                                int tree_begin,
                                int num_iteration,
                                int num_tree_per_iteration,
                                int num_feature,
                                const ContribPlan& plan,
                                double avg_div,
                                double* out,
                                void* scratch,
                                int stack_len,
                                size_t per_row_bytes,
                                cudaStream_t stream) {
  if (plan.smem_path) {
    if (plan.stage_phi && !INTERACTIONS) {
      LaunchQuadShapTyped<TIn, TThr, HAS_CAT, SUBWARP, true, true, INTERACTIONS>(
          forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature,
          plan, avg_div, out, scratch, stack_len, per_row_bytes, stream);
    } else {
      LaunchQuadShapTyped<TIn, TThr, HAS_CAT, SUBWARP, true, false, INTERACTIONS>(
          forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature,
          plan, avg_div, out, scratch, stack_len, per_row_bytes, stream);
    }
  } else {
    LaunchQuadShapTyped<TIn, TThr, HAS_CAT, SUBWARP, false, false, INTERACTIONS>(
        forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature,
        plan, avg_div, out, scratch, stack_len, per_row_bytes, stream);
  }
}

template <typename TIn, typename TThr, bool HAS_CAT, bool INTERACTIONS>
static void DispatchQuadShapSubwarp(const DeviceForestView<TThr>& forest,
                                    const DeviceRows<TIn>& rows,
                                    int tree_begin,
                                    int num_iteration,
                                    int num_tree_per_iteration,
                                    int num_feature,
                                    const ContribPlan& plan,
                                    double avg_div,
                                    double* out,
                                    void* scratch,
                                    cudaStream_t stream) {
  const int subwarp = QuadSHAP::SelectQuadOrder(forest.max_depth);
  const int stack_len = std::max(0, forest.max_depth) + 2;
  const size_t raw_row_bytes =
      static_cast<size_t>(stack_len) * (sizeof(DevQuadScalarFrame) + 24u * static_cast<size_t>(subwarp));
  const size_t per_row_bytes = (raw_row_bytes + 15u) & ~size_t{15};
  if (subwarp == 4) {
    DispatchQuadShapMem<TIn, TThr, HAS_CAT, 4, INTERACTIONS>(
        forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature,
        plan, avg_div, out, scratch, stack_len, per_row_bytes, stream);
  } else if (subwarp == 8) {
    DispatchQuadShapMem<TIn, TThr, HAS_CAT, 8, INTERACTIONS>(
        forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature,
        plan, avg_div, out, scratch, stack_len, per_row_bytes, stream);
  } else if (subwarp == 16) {
    DispatchQuadShapMem<TIn, TThr, HAS_CAT, 16, INTERACTIONS>(
        forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature,
        plan, avg_div, out, scratch, stack_len, per_row_bytes, stream);
  } else {
    DispatchQuadShapMem<TIn, TThr, HAS_CAT, 32, INTERACTIONS>(
        forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature,
        plan, avg_div, out, scratch, stack_len, per_row_bytes, stream);
  }
}

}  // namespace cuda_predictor_detail

template <typename TIn, typename TThr>
void LaunchPredictContribKernel(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                                int num_iteration, int num_tree_per_iteration, int num_feature,
                                const ContribPlan& plan, double avg_div, double* out, void* scratch,
                                cudaStream_t stream) {
  if (rows.num_row == 0 || num_tree_per_iteration <= 0) {
    return;
  }
  if (forest.has_categorical) {
    cuda_predictor_detail::DispatchQuadShapSubwarp<TIn, TThr, true, false>(
        forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature,
        plan, avg_div, out, scratch, stream);
  } else {
    cuda_predictor_detail::DispatchQuadShapSubwarp<TIn, TThr, false, false>(
        forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature,
        plan, avg_div, out, scratch, stream);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template <typename TIn, typename TThr>
void LaunchPredictInteractionsKernel(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                                     int num_iteration, int num_tree_per_iteration, int num_feature,
                                     const ContribPlan& plan, double avg_div, double* out, void* scratch,
                                     cudaStream_t stream) {
  if (rows.num_row == 0 || num_tree_per_iteration <= 0) {
    return;
  }
  if (forest.has_categorical) {
    cuda_predictor_detail::DispatchQuadShapSubwarp<TIn, TThr, true, true>(
        forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature,
        plan, avg_div, out, scratch, stream);
  } else {
    cuda_predictor_detail::DispatchQuadShapSubwarp<TIn, TThr, false, true>(
        forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature,
        plan, avg_div, out, scratch, stream);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_BOOSTING_CUDA_CUDA_PREDICTOR_CONTRIB_CUH_
