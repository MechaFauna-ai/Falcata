/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "metal_feature_pool.hpp"

#ifdef USE_METAL

#include <Falcata/c_api.h>
#include <Falcata/utils/log.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <mach/vm_page_size.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "../../boosting/metal/metal_predictor.hpp"
#include "../../metal/metal_context.hpp"
#include "metal_cat_ctr.hpp"
#include "metal_soft_fp64_msl.hpp"

namespace Falcata {

namespace {

struct alignas(16) MetalFPParams {
  int64_t nrow;
  int64_t row_stride;
  int64_t col_stride;
  int32_t num_in;
  int32_t out_width;
  int32_t gen_col_off;
  int32_t copy_orig;
  int32_t num_inter;
  int32_t num_gb;
  int32_t gb_feat_per_spec;
  int32_t gb_col_off;
  int32_t num_freq;
  int32_t freq_col_off;
  int32_t num_row_bin_cols;
  int32_t num_row_num_cols;
  int32_t row_stats_col_off;
  int32_t svd_rank;
  int32_t svd_num_na_cols;
  int32_t svd_num_bin_cols;
  int32_t svd_num_cat_cols;
  int32_t svd_col_off;
  uint32_t in_is_f64;
  uint32_t out_is_f64;
  uint32_t pad0;
  // Offsets into buf_i32
  int64_t off_inter_col0;
  int64_t off_inter_col1;
  int64_t off_inter_op;
  int64_t off_gb_cat_col;
  int64_t off_gb_num_col;
  int64_t off_freq_col;
  int64_t off_row_bin_cols;
  int64_t off_row_num_cols;
  int64_t off_svd_na_cols;
  int64_t off_svd_bin_cols;
  int64_t off_svd_cat_cols;
  int64_t off_svd_cat_term_ids;
  // Offsets into buf_u32
  int64_t off_gb_table_keys;
  int64_t off_freq_keys;
  int64_t off_svd_cat_keys;
  // Offsets into buf_i64
  int64_t off_gb_table_offsets;
  int64_t off_gb_bin_offsets;
  int64_t off_freq_offsets;
  int64_t off_svd_cat_offsets;
  // Offsets into buf_f64
  int64_t off_gb_global_mean;
  int64_t off_gb_global_std;
  int64_t off_gb_table_mean;
  int64_t off_gb_table_std;
  int64_t off_gb_bin_edges;
  int64_t off_freq_vals;
  int64_t off_row_bin_idf;
  int64_t off_row_num_mean;
  int64_t off_row_num_inv_std;
  int64_t off_svd_weights;
  int64_t off_svd_V;
};

static const char* const kFPMetalBodyMSL = R"MSL(
constant ulong kF64MaxAbsVal   = 0x430C6BF526340000UL;  // 1e15
constant ulong kF64NegMaxAbs   = 0xC30C6BF526340000UL;  // -1e15
constant ulong kF64RowZClamp   = 0x412E848000000000UL;  // 1e6
constant ulong kF64NegRowZClp  = 0xC12E848000000000UL;  // -1e6
constant ulong kF64RatioEps    = 0x3F50624DD2F1A9FCUL;  // 1e-3
constant ulong kF64NegRatioEps = 0xBF50624DD2F1A9FCUL;  // -1e-3
constant ulong kF64ZScoreEps   = 0x3EB0C6F7A0B5ED8DUL;  // 1e-6

struct MetalFPParams {
  long nrow;
  long row_stride;
  long col_stride;
  int num_in;
  int out_width;
  int gen_col_off;
  int copy_orig;
  int num_inter;
  int num_gb;
  int gb_feat_per_spec;
  int gb_col_off;
  int num_freq;
  int freq_col_off;
  int num_row_bin_cols;
  int num_row_num_cols;
  int row_stats_col_off;
  int svd_rank;
  int svd_num_na_cols;
  int svd_num_bin_cols;
  int svd_num_cat_cols;
  int svd_col_off;
  uint in_is_f64;
  uint out_is_f64;
  uint pad0;
  long off_inter_col0;
  long off_inter_col1;
  long off_inter_op;
  long off_gb_cat_col;
  long off_gb_num_col;
  long off_freq_col;
  long off_row_bin_cols;
  long off_row_num_cols;
  long off_svd_na_cols;
  long off_svd_bin_cols;
  long off_svd_cat_cols;
  long off_svd_cat_term_ids;
  long off_gb_table_keys;
  long off_freq_keys;
  long off_svd_cat_keys;
  long off_gb_table_offsets;
  long off_gb_bin_offsets;
  long off_freq_offsets;
  long off_svd_cat_offsets;
  long off_gb_global_mean;
  long off_gb_global_std;
  long off_gb_table_mean;
  long off_gb_table_std;
  long off_gb_bin_edges;
  long off_freq_vals;
  long off_row_bin_idf;
  long off_row_num_mean;
  long off_row_num_inv_std;
  long off_svd_weights;
  long off_svd_V;
};

inline ulong fp_read_f64(device const float* src_f32,
                         device const ulong* src_f64,
                         uint in_is_f64,
                         long idx) {
  return (in_is_f64 != 0u) ? src_f64[idx] : f64_from_f32(src_f32[idx]);
}

inline void fp_write_f32(device float* dst_f32,
                         device ulong* dst_f64,
                         uint out_is_f64,
                         ulong idx,
                         float val) {
  if (out_is_f64 != 0u) {
    dst_f64[idx] = f64_from_f32(val);
  } else {
    dst_f32[idx] = val;
  }
}

inline ulong fp_clamp_abs(ulong v) {
  if (f64_is_nan(v)) return v;
  if (f64_gt(v, kF64MaxAbsVal)) return kF64MaxAbsVal;
  if (f64_lt(v, kF64NegMaxAbs)) return kF64NegMaxAbs;
  return v;
}

inline float eval_interaction_f32(device const float* src_f32,
                                  device const ulong* src_f64,
                                  uint in_is_f64,
                                  long row_base,
                                  long col_stride,
                                  int c0,
                                  int c1,
                                  int op) {
  ulong a = fp_read_f64(src_f32, src_f64, in_is_f64, row_base + long(c0) * col_stride);
  ulong b = fp_read_f64(src_f32, src_f64, in_is_f64, row_base + long(c1) * col_stride);
  if (!f64_is_finite(a) || !f64_is_finite(b)) {
    return as_type<float>(0x7FC00000u);
  }
  ulong val = kF64NaN;
  if (op == 0) {
    val = f64_sub(a, b);
  } else if (op == 1) {
    val = f64_add(a, b);
  } else if (op == 2) {
    val = f64_mul(a, b);
  } else if (op == 4) {
    ulong eps = f64_lt(b, 0UL) ? kF64NegRatioEps : kF64RatioEps;
    val = f64_div(a, f64_add(b, eps));
  } else if (op == 5) {
    ulong den = f64_add(f64_add(f64_abs(a), f64_abs(b)), kF64RatioEps);
    val = f64_div(f64_sub(a, b), den);
  } else if (op == 6) {
    val = f64_sub(f64_signed_log1p(a), f64_signed_log1p(b));
  } else {
    val = f64_div(a, f64_add(f64_abs(b), kF64RatioEps));
  }
  if (!f64_is_finite(val)) {
    return as_type<float>(0x7FC00000u);
  }
  return f64_to_f32(fp_clamp_abs(val));
}

inline void eval_groupby_spec(constant MetalFPParams& p,
                              device const float* src_f32,
                              device const ulong* src_f64,
                              device float* dst_f32,
                              device ulong* dst_f64,
                              device const int* buf_i32,
                              device const uint* buf_u32,
                              device const long* buf_i64,
                              device const ulong* buf_f64,
                              long row_base,
                              ulong dst_row,
                              int g) {
  int cc = buf_i32[p.off_gb_cat_col + long(g)];
  int nc = buf_i32[p.off_gb_num_col + long(g)];
  ulong cv = fp_read_f64(src_f32, src_f64, p.in_is_f64, row_base + long(cc) * p.col_stride);
  ulong xv = fp_read_f64(src_f32, src_f64, p.in_is_f64, row_base + long(nc) * p.col_stride);

  long blo = buf_i64[p.off_gb_bin_offsets + long(g)];
  long bhi = buf_i64[p.off_gb_bin_offsets + long(g) + 1];
  uint key = 0u;
  if (blo == bhi) {
    key = encode_cat_code_f64_bits(cv);
  } else if (f64_is_finite(cv)) {
    float qf = f64_to_f32(cv);
    if (isfinite(qf)) {
      ulong qv = f64_from_f32(qf);
      device const ulong* edges = buf_f64 + p.off_gb_bin_edges;
      long bl = blo;
      long bh = bhi;
      while (bl < bh) {
        long bmid = bl + ((bh - bl) >> 1);
        if (f64_lt(edges[bmid], qv)) {
          bl = bmid + 1;
        } else {
          bh = bmid;
        }
      }
      key = uint(bl - blo + 1);
    }
  }

  long lo = buf_i64[p.off_gb_table_offsets + long(g)];
  long hi = buf_i64[p.off_gb_table_offsets + long(g) + 1];
  device const uint* keys = buf_u32 + p.off_gb_table_keys;
  long l = lo;
  long h = hi;
  while (l < h) {
    long mid = l + ((h - l) >> 1);
    if (keys[mid] < key) {
      l = mid + 1;
    } else {
      h = mid;
    }
  }
  bool found = (l < hi && keys[l] == key);
  ulong mu = found ? buf_f64[p.off_gb_table_mean + l] : buf_f64[p.off_gb_global_mean + long(g)];
  ulong sd = found ? buf_f64[p.off_gb_table_std + l] : buf_f64[p.off_gb_global_std + long(g)];
  bool x_fin = f64_is_finite(xv);

  ulong out_off = dst_row + ulong(p.gb_col_off) + ulong(g) * ulong(p.gb_feat_per_spec);
  fp_write_f32(dst_f32, dst_f64, p.out_is_f64, out_off, f64_to_f32(fp_clamp_abs(mu)));
  fp_write_f32(dst_f32, dst_f64, p.out_is_f64, out_off + 1UL, f64_to_f32(fp_clamp_abs(sd)));
  float qnan = as_type<float>(0x7FC00000u);
  if (x_fin) {
    ulong z = fp_clamp_abs(f64_div(f64_sub(xv, mu), f64_add(sd, kF64ZScoreEps)));
    fp_write_f32(dst_f32, dst_f64, p.out_is_f64, out_off + 2UL, f64_to_f32(z));
  } else {
    fp_write_f32(dst_f32, dst_f64, p.out_is_f64, out_off + 2UL, qnan);
  }
  if (p.gb_feat_per_spec == 5) {
    if (x_fin) {
      ulong rdiff = fp_clamp_abs(f64_sub(xv, mu));
      ulong rratio = fp_clamp_abs(f64_div(xv, f64_add(f64_add(f64_abs(mu), sd), kF64RatioEps)));
      fp_write_f32(dst_f32, dst_f64, p.out_is_f64, out_off + 3UL, f64_to_f32(rdiff));
      fp_write_f32(dst_f32, dst_f64, p.out_is_f64, out_off + 4UL, f64_to_f32(rratio));
    } else {
      fp_write_f32(dst_f32, dst_f64, p.out_is_f64, out_off + 3UL, qnan);
      fp_write_f32(dst_f32, dst_f64, p.out_is_f64, out_off + 4UL, qnan);
    }
  }
}

inline float eval_freq_spec_f32(constant MetalFPParams& p,
                                device const float* src_f32,
                                device const ulong* src_f64,
                                device const int* buf_i32,
                                device const uint* buf_u32,
                                device const long* buf_i64,
                                device const ulong* buf_f64,
                                long row_base,
                                int f) {
  int fc = buf_i32[p.off_freq_col + long(f)];
  ulong cv = fp_read_f64(src_f32, src_f64, p.in_is_f64, row_base + long(fc) * p.col_stride);
  uint key = encode_cat_code_f64_bits(cv);
  long lo = buf_i64[p.off_freq_offsets + long(f)];
  long hi = buf_i64[p.off_freq_offsets + long(f) + 1];
  device const uint* keys = buf_u32 + p.off_freq_keys;
  long l = lo;
  long h = hi;
  while (l < h) {
    long mid = l + ((h - l) >> 1);
    if (keys[mid] < key) {
      l = mid + 1;
    } else {
      h = mid;
    }
  }
  ulong fv = (l < hi && keys[l] == key) ? buf_f64[p.off_freq_vals + l] : 0UL;
  return f64_to_f32(fp_clamp_abs(fv));
}

inline void eval_row_stats(constant MetalFPParams& p,
                           device const float* src_f32,
                           device const ulong* src_f64,
                           device float* dst_f32,
                           device ulong* dst_f64,
                           device const int* buf_i32,
                           device const ulong* buf_f64,
                           long row_base,
                           ulong dst_row) {
  ulong rs_off = dst_row + ulong(p.row_stats_col_off);
  float qnan = as_type<float>(0x7FC00000u);
  if (p.num_row_bin_cols > 0) {
    int n_fin = 0;
    int n_pos = 0;
    ulong idf_sum = 0UL;
    ulong idf_max = 0UL;
    device const int* rb_cols = buf_i32 + p.off_row_bin_cols;
    device const ulong* rb_idf = buf_f64 + p.off_row_bin_idf;
    for (int j = 0; j < p.num_row_bin_cols; ++j) {
      ulong x = fp_read_f64(src_f32, src_f64, p.in_is_f64, row_base + long(rb_cols[j]) * p.col_stride);
      if (f64_is_finite(x)) {
        ++n_fin;
        if (f64_gt(x, kF64Half)) {
          ++n_pos;
          ulong w = rb_idf[j];
          idf_sum = f64_add(idf_sum, w);
          if (f64_gt(w, idf_max)) idf_max = w;
        }
      }
    }
    if (n_fin > 0) {
      ulong dp = f64_from_u64(ulong(n_pos));
      ulong df = f64_from_u64(ulong(n_fin));
      fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off, f64_to_f32(dp));
      fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off + 1UL, f64_to_f32(f64_div(dp, df)));
      fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off + 2UL, f64_to_f32(fp_clamp_abs(idf_sum)));
      fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off + 3UL, f64_to_f32(fp_clamp_abs(idf_max)));
    } else {
      for (ulong k = 0; k < 4UL; ++k) fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off + k, qnan);
    }
    rs_off += 4UL;
  }
  if (p.num_row_num_cols > 0) {
    int n_fin = 0;
    int n_nz = 0;
    ulong mean = 0UL;
    ulong m2 = 0UL;
    ulong sum_sq = 0UL;
    ulong z_min = kF64PosInf;
    ulong z_max = kF64SignMask | kF64PosInf;
    device const int* rn_cols = buf_i32 + p.off_row_num_cols;
    device const ulong* rn_mean = buf_f64 + p.off_row_num_mean;
    device const ulong* rn_inv_std = buf_f64 + p.off_row_num_inv_std;
    for (int j = 0; j < p.num_row_num_cols; ++j) {
      ulong x = fp_read_f64(src_f32, src_f64, p.in_is_f64, row_base + long(rn_cols[j]) * p.col_stride);
      if (f64_is_finite(x)) {
        if ((x & kF64AbsMask) != 0UL) ++n_nz;
        ulong z = f64_mul(f64_sub(x, rn_mean[j]), rn_inv_std[j]);
        if (f64_gt(z, kF64RowZClamp)) z = kF64RowZClamp;
        if (f64_lt(z, kF64NegRowZClp)) z = kF64NegRowZClp;
        ++n_fin;
        ulong delta = f64_sub(z, mean);
        mean = f64_add(mean, f64_div(delta, f64_from_u64(ulong(n_fin))));
        m2 = f64_add(m2, f64_mul(delta, f64_sub(z, mean)));
        sum_sq = f64_add(sum_sq, f64_mul(z, z));
        if (f64_lt(z, z_min)) z_min = z;
        if (f64_gt(z, z_max)) z_max = z;
      }
    }
    if (n_fin > 0) {
      ulong dn = f64_from_u64(ulong(n_fin));
      ulong var = f64_gt(m2, 0UL) ? f64_div(m2, dn) : 0UL;
      ulong l2 = f64_gt(sum_sq, 0UL) ? f64_sqrt(f64_div(sum_sq, dn)) : 0UL;
      fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off, f64_to_f32(fp_clamp_abs(mean)));
      fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off + 1UL, f64_to_f32(fp_clamp_abs(f64_sqrt(var))));
      fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off + 2UL, f64_to_f32(fp_clamp_abs(z_min)));
      fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off + 3UL, f64_to_f32(fp_clamp_abs(z_max)));
      fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off + 4UL, f64_to_f32(fp_clamp_abs(l2)));
      fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off + 5UL, f64_to_f32(f64_div(f64_from_u64(ulong(n_nz)), dn)));
    } else {
      for (ulong k = 0; k < 6UL; ++k) fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off + k, qnan);
    }
  }
}

inline void eval_svd_simd_row(constant MetalFPParams& p,
                              device const float* src_f32,
                              device const ulong* src_f64,
                              device float* dst_f32,
                              device ulong* dst_f64,
                              device const int* buf_i32,
                              device const uint* buf_u32,
                              device const long* buf_i64,
                              device const ulong* buf_f64,
                              long row_base,
                              ulong dst_row,
                              uint lane) {
  ulong my_acc = 0UL;
  ulong norm_sq = 0UL;
  device const ulong* svd_w = buf_f64 + p.off_svd_weights;
  device const ulong* svd_V = buf_f64 + p.off_svd_V;

  // Helper lambda-equivalent macro for simd_ballot drain in exact ascending lane order.
  for (int base = 0; base < p.svd_num_na_cols; base += 32) {
    int j = base + int(lane);
    int active_tid = -1;
    if (j < p.svd_num_na_cols) {
      int c = buf_i32[p.off_svd_na_cols + long(j)];
      ulong x = fp_read_f64(src_f32, src_f64, p.in_is_f64, row_base + long(c) * p.col_stride);
      if (!f64_is_finite(x)) active_tid = j;
    }
    uint mask = uint(simd_vote::vote_t(simd_ballot(active_tid >= 0)));
    while (mask != 0u) {
      uint src_lane = ctz(mask);
      mask &= (mask - 1u);
      int tid = simd_shuffle(active_tid, ushort(src_lane));
      ulong w = svd_w[tid];
      norm_sq = f64_add(norm_sq, f64_mul(w, w));
      if (int(lane) < p.svd_rank) {
        my_acc = f64_add(my_acc, f64_mul(w, svd_V[long(tid) * long(p.svd_rank) + long(lane)]));
      }
    }
  }

  for (int base = 0; base < p.svd_num_bin_cols; base += 32) {
    int j = base + int(lane);
    int active_tid = -1;
    if (j < p.svd_num_bin_cols) {
      int c = buf_i32[p.off_svd_bin_cols + long(j)];
      ulong x = fp_read_f64(src_f32, src_f64, p.in_is_f64, row_base + long(c) * p.col_stride);
      if (f64_is_finite(x) && f64_gt(x, kF64Half)) active_tid = p.svd_num_na_cols + j;
    }
    uint mask = uint(simd_vote::vote_t(simd_ballot(active_tid >= 0)));
    while (mask != 0u) {
      uint src_lane = ctz(mask);
      mask &= (mask - 1u);
      int tid = simd_shuffle(active_tid, ushort(src_lane));
      ulong w = svd_w[tid];
      norm_sq = f64_add(norm_sq, f64_mul(w, w));
      if (int(lane) < p.svd_rank) {
        my_acc = f64_add(my_acc, f64_mul(w, svd_V[long(tid) * long(p.svd_rank) + long(lane)]));
      }
    }
  }

  device const uint* scat_keys = buf_u32 + p.off_svd_cat_keys;
  device const int* scat_tids = buf_i32 + p.off_svd_cat_term_ids;
  for (int base = 0; base < p.svd_num_cat_cols; base += 32) {
    int ci = base + int(lane);
    int active_tid = -1;
    if (ci < p.svd_num_cat_cols) {
      int c = buf_i32[p.off_svd_cat_cols + long(ci)];
      ulong cv = fp_read_f64(src_f32, src_f64, p.in_is_f64, row_base + long(c) * p.col_stride);
      uint key = encode_cat_code_f64_bits(cv);
      long lo = buf_i64[p.off_svd_cat_offsets + long(ci)];
      long hi = buf_i64[p.off_svd_cat_offsets + long(ci) + 1];
      long l = lo;
      long h = hi;
      while (l < h) {
        long mid = l + ((h - l) >> 1);
        if (scat_keys[mid] < key) {
          l = mid + 1;
        } else {
          h = mid;
        }
      }
      if (l < hi && scat_keys[l] == key) {
        active_tid = scat_tids[l];
      }
    }
    uint mask = uint(simd_vote::vote_t(simd_ballot(active_tid >= 0)));
    while (mask != 0u) {
      uint src_lane = ctz(mask);
      mask &= (mask - 1u);
      int tid = simd_shuffle(active_tid, ushort(src_lane));
      ulong w = svd_w[tid];
      norm_sq = f64_add(norm_sq, f64_mul(w, w));
      if (int(lane) < p.svd_rank) {
        my_acc = f64_add(my_acc, f64_mul(w, svd_V[long(tid) * long(p.svd_rank) + long(lane)]));
      }
    }
  }

  ulong inv_n = f64_gt(norm_sq, 0UL) ? f64_div(kF64One, f64_sqrt(norm_sq)) : 0UL;
  if (int(lane) < p.svd_rank) {
    fp_write_f32(dst_f32, dst_f64, p.out_is_f64, dst_row + ulong(p.svd_col_off) + ulong(lane),
                 f64_to_f32(fp_clamp_abs(f64_mul(my_acc, inv_n))));
  }
}

// Single-launch fused simdgroup-per-row kernel (row-major & small inputs).
kernel void fp_fused_simd(
    device const float* src_f32 [[buffer(0)]],
    device float* dst_f32 [[buffer(1)]],
    device const int* buf_i32 [[buffer(2)]],
    device const uint* buf_u32 [[buffer(3)]],
    device const long* buf_i64 [[buffer(4)]],
    device const ulong* buf_f64 [[buffer(5)]],
    constant MetalFPParams& p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
  long r = long(tg_id) * long(sgs_per_tg) + long(sg_id);
  if (r >= p.nrow) return;
  device const ulong* src_f64 = reinterpret_cast<device const ulong*>(src_f32);
  device ulong* dst_f64 = reinterpret_cast<device ulong*>(dst_f32);
  long row_base = r * p.row_stride;
  ulong dst_row = ulong(r) * ulong(p.out_width);

  // 1) Coalesced raw copy
  if (p.copy_orig != 0) {
    for (long c = long(lane); c < long(p.num_in); c += 32) {
      long sidx = row_base + c * p.col_stride;
      ulong didx = dst_row + ulong(c);
      if (p.in_is_f64 != 0u && p.out_is_f64 != 0u) {
        dst_f64[didx] = src_f64[sidx];
      } else if (p.in_is_f64 == 0u && p.out_is_f64 == 0u) {
        dst_f32[didx] = src_f32[sidx];
      } else if (p.in_is_f64 != 0u) {
        dst_f32[didx] = f64_to_f32(src_f64[sidx]);
      } else {
        dst_f64[didx] = f64_from_f32(src_f32[sidx]);
      }
    }
  }

  // 2) Pairwise numeric interactions
  for (int k = int(lane); k < p.num_inter; k += 32) {
    float v = eval_interaction_f32(src_f32, src_f64, p.in_is_f64, row_base, p.col_stride,
                                   buf_i32[p.off_inter_col0 + long(k)],
                                   buf_i32[p.off_inter_col1 + long(k)],
                                   buf_i32[p.off_inter_op + long(k)]);
    fp_write_f32(dst_f32, dst_f64, p.out_is_f64, dst_row + ulong(p.gen_col_off) + ulong(k), v);
  }

  // 3) Empirical-Bayes group-by aggregations
  for (int g = int(lane); g < p.num_gb; g += 32) {
    eval_groupby_spec(p, src_f32, src_f64, dst_f32, dst_f64, buf_i32, buf_u32, buf_i64, buf_f64, row_base, dst_row, g);
  }

  // 4) Frequency encodings
  for (int f = int(lane); f < p.num_freq; f += 32) {
    float fv = eval_freq_spec_f32(p, src_f32, src_f64, buf_i32, buf_u32, buf_i64, buf_f64, row_base, f);
    fp_write_f32(dst_f32, dst_f64, p.out_is_f64, dst_row + ulong(p.freq_col_off) + ulong(f), fv);
  }

  // 5) Row-wise binary & continuous stats (lane 0 in exact CPU column order)
  if (lane == 0u && (p.num_row_bin_cols > 0 || p.num_row_num_cols > 0)) {
    eval_row_stats(p, src_f32, src_f64, dst_f32, dst_f64, buf_i32, buf_f64, row_base, dst_row);
  }

  // 6) Simdgroup-cooperative ballot-filtered sparse Truncated SVD
  if (p.svd_rank > 0) {
    eval_svd_simd_row(p, src_f32, src_f64, dst_f32, dst_f64, buf_i32, buf_u32, buf_i64, buf_f64, row_base, dst_row,
                      lane);
  }
}

// Thread-per-row kernel for large column-major inputs (coalesced reads across adjacent rows).
// SVD (if present) is dispatched separately via fp_svd_simd_only to avoid register pressure.
kernel void fp_fused_row_nosvd(
    device const float* src_f32 [[buffer(0)]],
    device float* dst_f32 [[buffer(1)]],
    device const int* buf_i32 [[buffer(2)]],
    device const uint* buf_u32 [[buffer(3)]],
    device const long* buf_i64 [[buffer(4)]],
    device const ulong* buf_f64 [[buffer(5)]],
    constant MetalFPParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
  long r = long(gid);
  if (r >= p.nrow) return;
  device const ulong* src_f64 = reinterpret_cast<device const ulong*>(src_f32);
  device ulong* dst_f64 = reinterpret_cast<device ulong*>(dst_f32);
  long row_base = r * p.row_stride;
  ulong dst_row = ulong(r) * ulong(p.out_width);

  if (p.copy_orig != 0) {
    for (int c = 0; c < p.num_in; ++c) {
      long sidx = row_base + long(c) * p.col_stride;
      ulong didx = dst_row + ulong(c);
      if (p.in_is_f64 != 0u && p.out_is_f64 != 0u) {
        dst_f64[didx] = src_f64[sidx];
      } else if (p.in_is_f64 == 0u && p.out_is_f64 == 0u) {
        dst_f32[didx] = src_f32[sidx];
      } else if (p.in_is_f64 != 0u) {
        dst_f32[didx] = f64_to_f32(src_f64[sidx]);
      } else {
        dst_f64[didx] = f64_from_f32(src_f32[sidx]);
      }
    }
  }
  for (int k = 0; k < p.num_inter; ++k) {
    float v = eval_interaction_f32(src_f32, src_f64, p.in_is_f64, row_base, p.col_stride,
                                   buf_i32[p.off_inter_col0 + long(k)],
                                   buf_i32[p.off_inter_col1 + long(k)],
                                   buf_i32[p.off_inter_op + long(k)]);
    fp_write_f32(dst_f32, dst_f64, p.out_is_f64, dst_row + ulong(p.gen_col_off) + ulong(k), v);
  }
  for (int g = 0; g < p.num_gb; ++g) {
    eval_groupby_spec(p, src_f32, src_f64, dst_f32, dst_f64, buf_i32, buf_u32, buf_i64, buf_f64, row_base, dst_row, g);
  }
  for (int f = 0; f < p.num_freq; ++f) {
    float fv = eval_freq_spec_f32(p, src_f32, src_f64, buf_i32, buf_u32, buf_i64, buf_f64, row_base, f);
    fp_write_f32(dst_f32, dst_f64, p.out_is_f64, dst_row + ulong(p.freq_col_off) + ulong(f), fv);
  }
  if (p.num_row_bin_cols > 0 || p.num_row_num_cols > 0) {
    eval_row_stats(p, src_f32, src_f64, dst_f32, dst_f64, buf_i32, buf_f64, row_base, dst_row);
  }
}

kernel void fp_svd_simd_only(
    device const float* src_f32 [[buffer(0)]],
    device float* dst_f32 [[buffer(1)]],
    device const int* buf_i32 [[buffer(2)]],
    device const uint* buf_u32 [[buffer(3)]],
    device const long* buf_i64 [[buffer(4)]],
    device const ulong* buf_f64 [[buffer(5)]],
    constant MetalFPParams& p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
  long r = long(tg_id) * long(sgs_per_tg) + long(sg_id);
  if (r >= p.nrow) return;
  device const ulong* src_f64 = reinterpret_cast<device const ulong*>(src_f32);
  device ulong* dst_f64 = reinterpret_cast<device ulong*>(dst_f32);
  eval_svd_simd_row(p, src_f32, src_f64, dst_f32, dst_f64, buf_i32, buf_u32, buf_i64, buf_f64,
                    r * p.row_stride, ulong(r) * ulong(p.out_width), lane);
}

// ---------- Hardware-FP32 / Double-Float fast-path kernels (for float32 inputs & FP32-safe pools) ----------

inline float fp_clamp_f32(float v) {
  if (isnan(v)) return v;
  return clamp(v, -1e15f, 1e15f);
}

inline float fp_signed_log1p_f32(float u) {
  float au = fabs(u);
  float r;
  if (au < 0.01f) {
    r = au * (1.0f - au * (0.5f - au * (0.33333334f - au * 0.25f)));
  } else {
    float up = 1.0f + au;
    float c = au - (up - 1.0f);
    r = log(up) + (c != 0.0f ? (c / up) : 0.0f);
  }
  return (u < 0.0f) ? -r : r;
}

// Exact 48-bit subtraction (x - (mu.x + mu.y)) returning f32 without offset cancellation.
inline float fp_sub_df_to_f32(float x, float2 mu) {
  float s = x - mu.x;
  float v = s - x;
  float e = (x - (s - v)) - (mu.x + v);
  return s + (e - mu.y);
}

kernel void fp_copy_raw_f32_simd(
    device const float* src_f32 [[buffer(0)]],
    device float* dst_f32 [[buffer(1)]],
    constant MetalFPParams& p [[buffer(2)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
  long r = long(tg_id) * long(sgs_per_tg) + long(sg_id);
  if (r >= p.nrow) return;
  device ulong* dst_f64 = reinterpret_cast<device ulong*>(dst_f32);
  long row_base = r * p.row_stride;
  ulong dst_row = ulong(r) * ulong(p.out_width);
  if (p.out_is_f64 == 0u) {
    for (long c = long(lane); c < long(p.num_in); c += 32) {
      dst_f32[dst_row + ulong(c)] = src_f32[row_base + c];
    }
  } else {
    for (long c = long(lane); c < long(p.num_in); c += 32) {
      dst_f64[dst_row + ulong(c)] = f64_from_f32(src_f32[row_base + c]);
    }
  }
}

kernel void fp_fast_f32_row(
    device const float* src_f32 [[buffer(0)]],
    device float* dst_f32 [[buffer(1)]],
    device const int* buf_i32 [[buffer(2)]],
    device const uint* buf_u32 [[buffer(3)]],
    device const long* buf_i64 [[buffer(4)]],
    device const float2* buf_df [[buffer(5)]],
    constant MetalFPParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
  long r = long(gid);
  if (r >= p.nrow) return;
  device ulong* dst_f64 = reinterpret_cast<device ulong*>(dst_f32);
  long row_base = r * p.row_stride;
  ulong dst_row = ulong(r) * ulong(p.out_width);
  float qnan = as_type<float>(0x7FC00000u);

  // Copy raw columns here only when col_stride != 1 (row-major uses coalesced fp_copy_raw_f32_simd).
  if (p.copy_orig != 0 && p.col_stride != 1) {
    for (int c = 0; c < p.num_in; ++c) {
      float raw = src_f32[row_base + long(c) * p.col_stride];
      fp_write_f32(dst_f32, dst_f64, p.out_is_f64, dst_row + ulong(c), raw);
    }
  }

  // 1) Pairwise numeric interactions
  for (int k = 0; k < p.num_inter; ++k) {
    int c0 = buf_i32[p.off_inter_col0 + long(k)];
    int c1 = buf_i32[p.off_inter_col1 + long(k)];
    int op = buf_i32[p.off_inter_op + long(k)];
    float a = src_f32[row_base + long(c0) * p.col_stride];
    float b = src_f32[row_base + long(c1) * p.col_stride];
    float out_v = qnan;
    if (isfinite(a) && isfinite(b)) {
      bool need_f64 = (fabs(a) > 1e18f || fabs(b) > 1e18f) ||
                      (op == 6 && fabs(a - b) <= 0.25f * max(fabs(a), fabs(b)));
      if (need_f64) {
        out_v = eval_interaction_f32(src_f32, reinterpret_cast<device const ulong*>(src_f32), 0u,
                                     row_base, p.col_stride, c0, c1, op);
      } else {
        float val;
        if (op == 0) {
          val = a - b;
        } else if (op == 1) {
          val = a + b;
        } else if (op == 2) {
          val = a * b;
        } else if (op == 4) {
          val = a / (b + ((b < 0.0f) ? -1e-3f : 1e-3f));
        } else if (op == 5) {
          val = (a - b) / (fabs(a) + fabs(b) + 1e-3f);
        } else if (op == 6) {
          val = fp_signed_log1p_f32(a) - fp_signed_log1p_f32(b);
        } else {
          val = a / (fabs(b) + 1e-3f);
        }
        out_v = isfinite(val) ? fp_clamp_f32(val) : qnan;
      }
    }
    fp_write_f32(dst_f32, dst_f64, p.out_is_f64, dst_row + ulong(p.gen_col_off) + ulong(k), out_v);
  }

  // 2) Empirical-Bayes group-by aggregations (48-bit double-float centering avoids offset cancellation)
  for (int g = 0; g < p.num_gb; ++g) {
    float cv = src_f32[row_base + long(buf_i32[p.off_gb_cat_col + long(g)]) * p.col_stride];
    float xv = src_f32[row_base + long(buf_i32[p.off_gb_num_col + long(g)]) * p.col_stride];

    long blo = buf_i64[p.off_gb_bin_offsets + long(g)];
    long bhi = buf_i64[p.off_gb_bin_offsets + long(g) + 1];
    uint key = 0u;
    if (blo == bhi) {
      key = encode_cat_code_f64_bits(f64_from_f32(cv));
    } else if (isfinite(cv)) {
      device const float2* edges = buf_df + p.off_gb_bin_edges;
      long bl = blo;
      long bh = bhi;
      while (bl < bh) {
        long bmid = bl + ((bh - bl) >> 1);
        if (edges[bmid].x < cv) {
          bl = bmid + 1;
        } else {
          bh = bmid;
        }
      }
      key = uint(bl - blo + 1);
    }

    long lo = buf_i64[p.off_gb_table_offsets + long(g)];
    long hi = buf_i64[p.off_gb_table_offsets + long(g) + 1];
    device const uint* keys = buf_u32 + p.off_gb_table_keys;
    long l = lo;
    long h = hi;
    while (l < h) {
      long mid = l + ((h - l) >> 1);
      if (keys[mid] < key) {
        l = mid + 1;
      } else {
        h = mid;
      }
    }
    bool found = (l < hi && keys[l] == key);
    float2 mu_df = found ? buf_df[p.off_gb_table_mean + l] : buf_df[p.off_gb_global_mean + long(g)];
    float2 sd_df = found ? buf_df[p.off_gb_table_std + l] : buf_df[p.off_gb_global_std + long(g)];
    float mu = mu_df.x;
    float sd = sd_df.x;
    bool x_fin = isfinite(xv);

    ulong out_off = dst_row + ulong(p.gb_col_off) + ulong(g) * ulong(p.gb_feat_per_spec);
    fp_write_f32(dst_f32, dst_f64, p.out_is_f64, out_off, fp_clamp_f32(mu));
    fp_write_f32(dst_f32, dst_f64, p.out_is_f64, out_off + 1UL, fp_clamp_f32(sd));
    if (x_fin) {
      float dx = fp_sub_df_to_f32(xv, mu_df);
      float z = fp_clamp_f32(dx / (sd + 1e-6f));
      fp_write_f32(dst_f32, dst_f64, p.out_is_f64, out_off + 2UL, z);
      if (p.gb_feat_per_spec == 5) {
        fp_write_f32(dst_f32, dst_f64, p.out_is_f64, out_off + 3UL, fp_clamp_f32(dx));
        fp_write_f32(dst_f32, dst_f64, p.out_is_f64, out_off + 4UL, fp_clamp_f32(xv / (fabs(mu) + sd + 1e-3f)));
      }
    } else {
      fp_write_f32(dst_f32, dst_f64, p.out_is_f64, out_off + 2UL, qnan);
      if (p.gb_feat_per_spec == 5) {
        fp_write_f32(dst_f32, dst_f64, p.out_is_f64, out_off + 3UL, qnan);
        fp_write_f32(dst_f32, dst_f64, p.out_is_f64, out_off + 4UL, qnan);
      }
    }
  }

  // 3) Frequency encodings
  for (int f = 0; f < p.num_freq; ++f) {
    float cv = src_f32[row_base + long(buf_i32[p.off_freq_col + long(f)]) * p.col_stride];
    uint key = encode_cat_code_f64_bits(f64_from_f32(cv));
    long lo = buf_i64[p.off_freq_offsets + long(f)];
    long hi = buf_i64[p.off_freq_offsets + long(f) + 1];
    device const uint* keys = buf_u32 + p.off_freq_keys;
    long l = lo;
    long h = hi;
    while (l < h) {
      long mid = l + ((h - l) >> 1);
      if (keys[mid] < key) {
        l = mid + 1;
      } else {
        h = mid;
      }
    }
    float fv = (l < hi && keys[l] == key) ? buf_df[p.off_freq_vals + l].x : 0.0f;
    fp_write_f32(dst_f32, dst_f64, p.out_is_f64, dst_row + ulong(p.freq_col_off) + ulong(f), fp_clamp_f32(fv));
  }

  // 4) Row-wise binary & continuous summaries (all 32 simdgroup lanes active; 48-bit centering)
  if (p.num_row_bin_cols > 0 || p.num_row_num_cols > 0) {
    ulong rs_off = dst_row + ulong(p.row_stats_col_off);
    if (p.num_row_bin_cols > 0) {
      int n_fin = 0;
      int n_pos = 0;
      float idf_sum = 0.0f;
      float idf_max = 0.0f;
      device const int* rb_cols = buf_i32 + p.off_row_bin_cols;
      device const float2* rb_idf = buf_df + p.off_row_bin_idf;
      for (int j = 0; j < p.num_row_bin_cols; ++j) {
        float x = src_f32[row_base + long(rb_cols[j]) * p.col_stride];
        if (isfinite(x)) {
          ++n_fin;
          if (x > 0.5f) {
            ++n_pos;
            float w = rb_idf[j].x;
            idf_sum += w;
            if (w > idf_max) idf_max = w;
          }
        }
      }
      if (n_fin > 0) {
        fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off, float(n_pos));
        fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off + 1UL, float(n_pos) / float(n_fin));
        fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off + 2UL, fp_clamp_f32(idf_sum));
        fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off + 3UL, fp_clamp_f32(idf_max));
      } else {
        for (ulong k = 0; k < 4UL; ++k) fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off + k, qnan);
      }
      rs_off += 4UL;
    }
    if (p.num_row_num_cols > 0) {
      int n_fin = 0;
      int n_nz = 0;
      float mean = 0.0f;
      float m2 = 0.0f;
      float sum_sq = 0.0f;
      float z_min = INFINITY;
      float z_max = -INFINITY;
      device const int* rn_cols = buf_i32 + p.off_row_num_cols;
      device const float2* rn_mean = buf_df + p.off_row_num_mean;
      device const float2* rn_inv_std = buf_df + p.off_row_num_inv_std;
      for (int j = 0; j < p.num_row_num_cols; ++j) {
        float x = src_f32[row_base + long(rn_cols[j]) * p.col_stride];
        if (isfinite(x)) {
          if (x != 0.0f) ++n_nz;
          float dx = fp_sub_df_to_f32(x, rn_mean[j]);
          float z = clamp(dx * rn_inv_std[j].x, -1e6f, 1e6f);
          ++n_fin;
          float delta = z - mean;
          mean += delta / float(n_fin);
          m2 += delta * (z - mean);
          sum_sq += z * z;
          if (z < z_min) z_min = z;
          if (z > z_max) z_max = z;
        }
      }
      if (n_fin > 0) {
        float dn = float(n_fin);
        float var = (m2 > 0.0f) ? (m2 / dn) : 0.0f;
        float l2 = (sum_sq > 0.0f) ? sqrt(sum_sq / dn) : 0.0f;
        fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off, fp_clamp_f32(mean));
        fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off + 1UL, fp_clamp_f32(sqrt(var)));
        fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off + 2UL, fp_clamp_f32(z_min));
        fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off + 3UL, fp_clamp_f32(z_max));
        fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off + 4UL, fp_clamp_f32(l2));
        fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off + 5UL, float(n_nz) / dn);
      } else {
        for (ulong k = 0; k < 6UL; ++k) fp_write_f32(dst_f32, dst_f64, p.out_is_f64, rs_off + k, qnan);
      }
    }
  }
}

kernel void fp_fast_f32_svd_simd(
    device const float* src_f32 [[buffer(0)]],
    device float* dst_f32 [[buffer(1)]],
    device const int* buf_i32 [[buffer(2)]],
    device const uint* buf_u32 [[buffer(3)]],
    device const long* buf_i64 [[buffer(4)]],
    device const float2* buf_df [[buffer(5)]],
    constant MetalFPParams& p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
  long r = long(tg_id) * long(sgs_per_tg) + long(sg_id);
  if (r >= p.nrow) return;
  device ulong* dst_f64 = reinterpret_cast<device ulong*>(dst_f32);
  long row_base = r * p.row_stride;
  ulong dst_row = ulong(r) * ulong(p.out_width);

  float my_acc = 0.0f;
  float norm_sq = 0.0f;
  device const float2* svd_w = buf_df + p.off_svd_weights;
  device const float2* svd_V = buf_df + p.off_svd_V;

  for (int base = 0; base < p.svd_num_na_cols; base += 32) {
    int j = base + int(lane);
    int active_tid = -1;
    if (j < p.svd_num_na_cols) {
      float x = src_f32[row_base + long(buf_i32[p.off_svd_na_cols + long(j)]) * p.col_stride];
      if (!isfinite(x)) active_tid = j;
    }
    uint mask = uint(simd_vote::vote_t(simd_ballot(active_tid >= 0)));
    while (mask != 0u) {
      uint src_lane = ctz(mask);
      mask &= (mask - 1u);
      int tid = simd_shuffle(active_tid, ushort(src_lane));
      float w = svd_w[tid].x;
      norm_sq += w * w;
      if (int(lane) < p.svd_rank) {
        my_acc += w * svd_V[long(tid) * long(p.svd_rank) + long(lane)].x;
      }
    }
  }

  for (int base = 0; base < p.svd_num_bin_cols; base += 32) {
    int j = base + int(lane);
    int active_tid = -1;
    if (j < p.svd_num_bin_cols) {
      float x = src_f32[row_base + long(buf_i32[p.off_svd_bin_cols + long(j)]) * p.col_stride];
      if (isfinite(x) && x > 0.5f) active_tid = p.svd_num_na_cols + j;
    }
    uint mask = uint(simd_vote::vote_t(simd_ballot(active_tid >= 0)));
    while (mask != 0u) {
      uint src_lane = ctz(mask);
      mask &= (mask - 1u);
      int tid = simd_shuffle(active_tid, ushort(src_lane));
      float w = svd_w[tid].x;
      norm_sq += w * w;
      if (int(lane) < p.svd_rank) {
        my_acc += w * svd_V[long(tid) * long(p.svd_rank) + long(lane)].x;
      }
    }
  }

  device const uint* scat_keys = buf_u32 + p.off_svd_cat_keys;
  device const int* scat_tids = buf_i32 + p.off_svd_cat_term_ids;
  for (int base = 0; base < p.svd_num_cat_cols; base += 32) {
    int ci = base + int(lane);
    int active_tid = -1;
    if (ci < p.svd_num_cat_cols) {
      float cv = src_f32[row_base + long(buf_i32[p.off_svd_cat_cols + long(ci)]) * p.col_stride];
      uint key = encode_cat_code_f64_bits(f64_from_f32(cv));
      long lo = buf_i64[p.off_svd_cat_offsets + long(ci)];
      long hi = buf_i64[p.off_svd_cat_offsets + long(ci) + 1];
      long l = lo;
      long h = hi;
      while (l < h) {
        long mid = l + ((h - l) >> 1);
        if (scat_keys[mid] < key) {
          l = mid + 1;
        } else {
          h = mid;
        }
      }
      if (l < hi && scat_keys[l] == key) {
        active_tid = scat_tids[l];
      }
    }
    uint mask = uint(simd_vote::vote_t(simd_ballot(active_tid >= 0)));
    while (mask != 0u) {
      uint src_lane = ctz(mask);
      mask &= (mask - 1u);
      int tid = simd_shuffle(active_tid, ushort(src_lane));
      float w = svd_w[tid].x;
      norm_sq += w * w;
      if (int(lane) < p.svd_rank) {
        my_acc += w * svd_V[long(tid) * long(p.svd_rank) + long(lane)].x;
      }
    }
  }

  float inv_n = (norm_sq > 0.0f) ? rsqrt(norm_sq) : 0.0f;
  if (int(lane) < p.svd_rank) {
    fp_write_f32(dst_f32, dst_f64, p.out_is_f64, dst_row + ulong(p.svd_col_off) + ulong(lane),
                 fp_clamp_f32(my_acc * inv_n));
  }
}
)MSL";

const std::string& GetFPMSLSource() {
  static const std::string src = std::string(metal::kMetalSoftFP64MSLHeader) + "\n" + kFPMetalBodyMSL;
  return src;
}

id<MTLComputePipelineState> GetFPPipeline(const char* fn_name) {
  auto& ctx = metal::MetalContext::Instance();
  void* raw = ctx.GetOrCreatePipeline("feature_pool_transform_v1", GetFPMSLSource().c_str(), fn_name,
                                      metal::MetalMathMode::kSafe);
  if (raw == nullptr) {
    Log::Fatal("Metal FeaturePool: failed to compile pipeline '%s'", fn_name);
  }
  return (__bridge id<MTLComputePipelineState>)raw;
}

id<MTLBuffer> TryWrapPageAlignedNoCopyFP(id<MTLDevice> dev, void* ptr, size_t nbytes, bool* out_wrapped) {
  *out_wrapped = false;
  if (ptr == nullptr || nbytes == 0) return nil;
  const size_t ps = static_cast<size_t>(vm_page_size);
  if (ps == 0 || (reinterpret_cast<uintptr_t>(ptr) % ps) != 0) return nil;
  if (nbytes > std::numeric_limits<size_t>::max() - ps) return nil;
  const size_t aligned = ((nbytes + ps - 1u) / ps) * ps;
  if (aligned > [dev maxBufferLength]) return nil;
  id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:ptr
                                             length:aligned
                                            options:MTLResourceStorageModeShared
                                        deallocator:nil];
  if (buf != nil) {
    *out_wrapped = true;
  }
  return buf;
}

void EncodeFeaturePoolTransformMetalInternal(const MetalDeviceFeaturePool& dev_pool,
                                             id<MTLCommandBuffer> cb,
                                             id<MTLBuffer> src_buf,
                                             int64_t src_byte_offset,
                                             int data_type,
                                             int64_t nrow,
                                             int64_t row_stride,
                                             int64_t col_stride,
                                             int copy_orig,
                                             int32_t gen_col_off,
                                             int out_dtype,
                                             int32_t out_width,
                                             id<MTLBuffer> dst_buf,
                                             int64_t dst_byte_offset,
                                             bool force_exact_fp64);

}  // namespace

struct MetalDeviceFeaturePool::Impl {
  int32_t num_input_features = 0;
  int32_t num_generated_features = 0;
  int32_t num_interactions = 0;
  int32_t num_groupby = 0;
  int32_t gb_features_per_spec = 0;
  int32_t num_freq = 0;
  int32_t num_row_bin_cols = 0;
  int32_t num_row_num_cols = 0;
  int32_t num_row_stats = 0;
  int32_t svd_rank = 0;
  int32_t svd_num_na_cols = 0;
  int32_t svd_num_bin_cols = 0;
  int32_t svd_num_cat_cols = 0;

  id<MTLBuffer> buf_i32 = nil;
  id<MTLBuffer> buf_u32 = nil;
  id<MTLBuffer> buf_i64 = nil;
  id<MTLBuffer> buf_f32 = nil;
  id<MTLBuffer> buf_f64 = nil;
  bool f32_safe = true;

  int64_t off_inter_col0 = 0;
  int64_t off_inter_col1 = 0;
  int64_t off_inter_op = 0;
  int64_t off_gb_cat_col = 0;
  int64_t off_gb_num_col = 0;
  int64_t off_freq_col = 0;
  int64_t off_row_bin_cols = 0;
  int64_t off_row_num_cols = 0;
  int64_t off_svd_na_cols = 0;
  int64_t off_svd_bin_cols = 0;
  int64_t off_svd_cat_cols = 0;
  int64_t off_svd_cat_term_ids = 0;

  int64_t off_gb_table_keys = 0;
  int64_t off_freq_keys = 0;
  int64_t off_svd_cat_keys = 0;

  int64_t off_gb_table_offsets = 0;
  int64_t off_gb_bin_offsets = 0;
  int64_t off_freq_offsets = 0;
  int64_t off_svd_cat_offsets = 0;

  int64_t off_gb_global_mean = 0;
  int64_t off_gb_global_std = 0;
  int64_t off_gb_table_mean = 0;
  int64_t off_gb_table_std = 0;
  int64_t off_gb_bin_edges = 0;
  int64_t off_freq_vals = 0;
  int64_t off_row_bin_idf = 0;
  int64_t off_row_num_mean = 0;
  int64_t off_row_num_inv_std = 0;
  int64_t off_svd_weights = 0;
  int64_t off_svd_V = 0;

  ~Impl() {
    buf_i32 = nil;
    buf_u32 = nil;
    buf_i64 = nil;
    buf_f32 = nil;
    buf_f64 = nil;
  }
};

MetalDeviceFeaturePool::MetalDeviceFeaturePool(const EmbeddedFeaturePool& host_pool)
    : impl_(new Impl()) {
  @autoreleasepool {
    auto& ctx = metal::MetalContext::Instance();
    if (!ctx.IsAvailable()) {
      Log::Fatal("MetalDeviceFeaturePool: Apple Metal GPU is not available.");
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    const size_t max_buf = ctx.MaxBufferLength();

    impl_->num_input_features = host_pool.num_input_features;
    impl_->num_generated_features = host_pool.num_generated_features;
    impl_->num_interactions = host_pool.num_interactions;
    impl_->num_groupby = host_pool.num_groupby;
    impl_->gb_features_per_spec = host_pool.gb_features_per_spec;
    impl_->num_freq = host_pool.num_freq;
    impl_->num_row_bin_cols = static_cast<int32_t>(host_pool.row_bin_cols.size());
    impl_->num_row_num_cols = static_cast<int32_t>(host_pool.row_num_cols.size());
    impl_->num_row_stats = host_pool.num_row_stats;
    impl_->svd_rank = host_pool.svd_rank;
    impl_->svd_num_na_cols = static_cast<int32_t>(host_pool.svd_na_cols.size());
    impl_->svd_num_bin_cols = static_cast<int32_t>(host_pool.svd_bin_cols.size());
    impl_->svd_num_cat_cols = static_cast<int32_t>(host_pool.svd_cat_cols.size());

    std::vector<int32_t> vec_i32;
    auto push_i32 = [&](const std::vector<int32_t>& src) -> int64_t {
      const int64_t off = static_cast<int64_t>(vec_i32.size());
      vec_i32.insert(vec_i32.end(), src.begin(), src.end());
      return off;
    };
    impl_->off_inter_col0 = push_i32(host_pool.inter_col0);
    impl_->off_inter_col1 = push_i32(host_pool.inter_col1);
    impl_->off_inter_op = push_i32(host_pool.inter_op);
    impl_->off_gb_cat_col = push_i32(host_pool.gb_cat_col);
    impl_->off_gb_num_col = push_i32(host_pool.gb_num_col);
    impl_->off_freq_col = push_i32(host_pool.freq_col);
    impl_->off_row_bin_cols = push_i32(host_pool.row_bin_cols);
    impl_->off_row_num_cols = push_i32(host_pool.row_num_cols);
    impl_->off_svd_na_cols = push_i32(host_pool.svd_na_cols);
    impl_->off_svd_bin_cols = push_i32(host_pool.svd_bin_cols);
    impl_->off_svd_cat_cols = push_i32(host_pool.svd_cat_cols);
    impl_->off_svd_cat_term_ids = push_i32(host_pool.svd_cat_term_ids);
    if (vec_i32.size() < 4u) vec_i32.resize(4u, 0);

    std::vector<uint32_t> vec_u32;
    auto push_u32 = [&](const std::vector<uint32_t>& src) -> int64_t {
      const int64_t off = static_cast<int64_t>(vec_u32.size());
      vec_u32.insert(vec_u32.end(), src.begin(), src.end());
      return off;
    };
    impl_->off_gb_table_keys = push_u32(host_pool.gb_table_keys);
    impl_->off_freq_keys = push_u32(host_pool.freq_keys);
    impl_->off_svd_cat_keys = push_u32(host_pool.svd_cat_keys);
    if (vec_u32.size() < 4u) vec_u32.resize(4u, 0u);

    std::vector<int64_t> vec_i64;
    auto push_i64 = [&](const std::vector<int64_t>& src) -> int64_t {
      const int64_t off = static_cast<int64_t>(vec_i64.size());
      vec_i64.insert(vec_i64.end(), src.begin(), src.end());
      return off;
    };
    impl_->off_gb_table_offsets = push_i64(host_pool.gb_table_offsets);
    impl_->off_gb_bin_offsets = push_i64(host_pool.gb_bin_offsets);
    impl_->off_freq_offsets = push_i64(host_pool.freq_offsets);
    impl_->off_svd_cat_offsets = push_i64(host_pool.svd_cat_offsets);
    if (vec_i64.size() < 2u) vec_i64.resize(2u, 0);

    struct Float2Pair {
      float x;
      float y;
    };
    static_assert(sizeof(Float2Pair) == 8, "Float2Pair must match MSL float2");
    std::vector<uint64_t> vec_f64;
    std::vector<Float2Pair> vec_df;
    impl_->f32_safe = true;
    auto push_f64 = [&](const std::vector<double>& src, bool exact_f32_check = false) -> int64_t {
      const int64_t off = static_cast<int64_t>(vec_f64.size());
      vec_f64.reserve(vec_f64.size() + src.size());
      vec_df.reserve(vec_df.size() + src.size());
      for (double v : src) {
        uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        vec_f64.push_back(bits);
        const float hi = static_cast<float>(v);
        const float lo = static_cast<float>(v - static_cast<double>(hi));
        vec_df.push_back(Float2Pair{hi, lo});
        if (std::fabs(v) > 1e15) impl_->f32_safe = false;
        if (exact_f32_check && static_cast<double>(hi) != v) impl_->f32_safe = false;
      }
      return off;
    };
    impl_->off_gb_global_mean = push_f64(host_pool.gb_global_mean);
    impl_->off_gb_global_std = push_f64(host_pool.gb_global_std);
    impl_->off_gb_table_mean = push_f64(host_pool.gb_table_mean);
    impl_->off_gb_table_std = push_f64(host_pool.gb_table_std);
    impl_->off_gb_bin_edges = push_f64(host_pool.gb_bin_edges, /*exact_f32_check=*/true);
    impl_->off_freq_vals = push_f64(host_pool.freq_vals);
    impl_->off_row_bin_idf = push_f64(host_pool.row_bin_idf);
    impl_->off_row_num_mean = push_f64(host_pool.row_num_mean);
    impl_->off_row_num_inv_std = push_f64(host_pool.row_num_inv_std);
    impl_->off_svd_weights = push_f64(host_pool.svd_weights);
    impl_->off_svd_V = push_f64(host_pool.svd_V);
    if (vec_f64.size() < 2u) vec_f64.resize(2u, 0ULL);
    if (vec_df.size() < 2u) vec_df.resize(2u, Float2Pair{0.0f, 0.0f});

    auto make_buf = [&](const void* src, size_t nbytes, const char* name) -> id<MTLBuffer> {
      if (nbytes > max_buf) {
        Log::Fatal("MetalDeviceFeaturePool: %s (%zu bytes) exceeds Metal maxBufferLength (%zu)",
                   name, nbytes, max_buf);
      }
      id<MTLBuffer> b = [dev newBufferWithBytes:src length:nbytes options:MTLResourceStorageModeShared];
      if (b == nil) {
        Log::Fatal("MetalDeviceFeaturePool: failed to allocate Metal buffer %s (%zu bytes)", name, nbytes);
      }
      return b;
    };
    impl_->buf_i32 = make_buf(vec_i32.data(), vec_i32.size() * sizeof(int32_t), "buf_i32");
    impl_->buf_u32 = make_buf(vec_u32.data(), vec_u32.size() * sizeof(uint32_t), "buf_u32");
    impl_->buf_i64 = make_buf(vec_i64.data(), vec_i64.size() * sizeof(int64_t), "buf_i64");
    impl_->buf_f32 = make_buf(vec_df.data(), vec_df.size() * sizeof(Float2Pair), "buf_df");
    impl_->buf_f64 = make_buf(vec_f64.data(), vec_f64.size() * sizeof(uint64_t), "buf_f64");
  }
}

MetalDeviceFeaturePool::~MetalDeviceFeaturePool() = default;

int32_t MetalDeviceFeaturePool::num_input_features() const { return impl_->num_input_features; }
int32_t MetalDeviceFeaturePool::num_generated_features() const { return impl_->num_generated_features; }

bool CanTransformFeaturePoolMetal(const EmbeddedFeaturePool& pool,
                                  int64_t nrow,
                                  int32_t ncol,
                                  int data_type,
                                  int copy_orig,
                                  int out_dtype) {
  (void)copy_orig;
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) return false;
  if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) return false;
  if (out_dtype != C_API_DTYPE_FLOAT32 && out_dtype != C_API_DTYPE_FLOAT64) return false;
  if (nrow <= 0) return true;
  if (ncol < pool.num_input_features) return false;
  if (pool.svd_rank > EmbeddedFeaturePool::kMaxSVDRank) return false;
  const size_t max_buf = ctx.MaxBufferLength();
  const size_t f64_elems =
      pool.gb_global_mean.size() + pool.gb_global_std.size() + pool.gb_table_mean.size() +
      pool.gb_table_std.size() + pool.gb_bin_edges.size() + pool.freq_vals.size() +
      pool.row_bin_idf.size() + pool.row_num_mean.size() + pool.row_num_inv_std.size() +
      pool.svd_weights.size() + pool.svd_V.size();
  if (f64_elems > max_buf / sizeof(uint64_t)) return false;
  return true;
}

namespace {

void EncodeFeaturePoolTransformMetalInternal(const MetalDeviceFeaturePool& dev_pool,
                                             id<MTLCommandBuffer> cb,
                                             id<MTLBuffer> src_buf,
                                             int64_t src_byte_offset,
                                             int data_type,
                                             int64_t nrow,
                                             int64_t row_stride,
                                             int64_t col_stride,
                                             int copy_orig,
                                             int32_t gen_col_off,
                                             int out_dtype,
                                             int32_t out_width,
                                             id<MTLBuffer> dst_buf,
                                             int64_t dst_byte_offset,
                                             bool force_exact_fp64) {
  if (nrow <= 0) return;
  const auto* d = dev_pool.impl();

  MetalFPParams params{};
  params.nrow = nrow;
  params.row_stride = row_stride;
  params.col_stride = col_stride;
  params.num_in = d->num_input_features;
  params.out_width = out_width;
  params.gen_col_off = gen_col_off;
  params.copy_orig = (copy_orig != 0) ? 1 : 0;
  params.num_inter = d->num_interactions;
  params.num_gb = d->num_groupby;
  params.gb_feat_per_spec = d->gb_features_per_spec;
  params.gb_col_off = gen_col_off + d->num_interactions;
  params.num_freq = d->num_freq;
  params.freq_col_off = params.gb_col_off + d->num_groupby * d->gb_features_per_spec;
  params.num_row_bin_cols = d->num_row_bin_cols;
  params.num_row_num_cols = d->num_row_num_cols;
  params.row_stats_col_off = params.freq_col_off + d->num_freq;
  params.svd_rank = d->svd_rank;
  params.svd_num_na_cols = d->svd_num_na_cols;
  params.svd_num_bin_cols = d->svd_num_bin_cols;
  params.svd_num_cat_cols = d->svd_num_cat_cols;
  params.svd_col_off = params.row_stats_col_off + d->num_row_stats;
  params.in_is_f64 = (data_type == C_API_DTYPE_FLOAT64) ? 1u : 0u;
  params.out_is_f64 = (out_dtype == C_API_DTYPE_FLOAT64) ? 1u : 0u;

  params.off_inter_col0 = d->off_inter_col0;
  params.off_inter_col1 = d->off_inter_col1;
  params.off_inter_op = d->off_inter_op;
  params.off_gb_cat_col = d->off_gb_cat_col;
  params.off_gb_num_col = d->off_gb_num_col;
  params.off_freq_col = d->off_freq_col;
  params.off_row_bin_cols = d->off_row_bin_cols;
  params.off_row_num_cols = d->off_row_num_cols;
  params.off_svd_na_cols = d->off_svd_na_cols;
  params.off_svd_bin_cols = d->off_svd_bin_cols;
  params.off_svd_cat_cols = d->off_svd_cat_cols;
  params.off_svd_cat_term_ids = d->off_svd_cat_term_ids;
  params.off_gb_table_keys = d->off_gb_table_keys;
  params.off_freq_keys = d->off_freq_keys;
  params.off_svd_cat_keys = d->off_svd_cat_keys;
  params.off_gb_table_offsets = d->off_gb_table_offsets;
  params.off_gb_bin_offsets = d->off_gb_bin_offsets;
  params.off_freq_offsets = d->off_freq_offsets;
  params.off_svd_cat_offsets = d->off_svd_cat_offsets;
  params.off_gb_global_mean = d->off_gb_global_mean;
  params.off_gb_global_std = d->off_gb_global_std;
  params.off_gb_table_mean = d->off_gb_table_mean;
  params.off_gb_table_std = d->off_gb_table_std;
  params.off_gb_bin_edges = d->off_gb_bin_edges;
  params.off_freq_vals = d->off_freq_vals;
  params.off_row_bin_idf = d->off_row_bin_idf;
  params.off_row_num_mean = d->off_row_num_mean;
  params.off_row_num_inv_std = d->off_row_num_inv_std;
  params.off_svd_weights = d->off_svd_weights;
  params.off_svd_V = d->off_svd_V;

  // Fetch all required pipelines BEFORE opening the compute encoder so any error cannot leak an un-ended encoder.
  const bool use_fast_f32 = (!force_exact_fp64 && data_type == C_API_DTYPE_FLOAT32 && d->f32_safe);
  if (use_fast_f32) {
    id<MTLComputePipelineState> copy_pso =
        (copy_orig != 0 && col_stride == 1 && d->num_input_features > 0) ? GetFPPipeline("fp_copy_raw_f32_simd") : nil;
    const bool has_non_svd =
        (copy_orig != 0 && col_stride != 1) || d->num_interactions > 0 || d->num_groupby > 0 ||
        d->num_freq > 0 || d->num_row_bin_cols > 0 || d->num_row_num_cols > 0;
    id<MTLComputePipelineState> row_pso = has_non_svd ? GetFPPipeline("fp_fast_f32_row") : nil;
    id<MTLComputePipelineState> svd_pso = (d->svd_rank > 0) ? GetFPPipeline("fp_fast_f32_svd_simd") : nil;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
      Log::Fatal("Metal FeaturePool: failed to create MTLComputeCommandEncoder");
    }
    if (copy_pso != nil) {
      [enc setComputePipelineState:copy_pso];
      [enc setBuffer:src_buf offset:static_cast<NSUInteger>(src_byte_offset) atIndex:0];
      [enc setBuffer:dst_buf offset:static_cast<NSUInteger>(dst_byte_offset) atIndex:1];
      [enc setBytes:&params length:sizeof(params) atIndex:2];
      const NSUInteger max_t = std::min<NSUInteger>(256u, [copy_pso maxTotalThreadsPerThreadgroup]);
      const NSUInteger sgs_per_tg = std::max<NSUInteger>(1u, max_t / 32u);
      const NSUInteger tg_threads = sgs_per_tg * 32u;
      const NSUInteger num_tgs = static_cast<NSUInteger>((nrow + static_cast<int64_t>(sgs_per_tg) - 1) /
                                                         static_cast<int64_t>(sgs_per_tg));
      [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    }
    if (row_pso != nil) {
      [enc setComputePipelineState:row_pso];
      [enc setBuffer:src_buf offset:static_cast<NSUInteger>(src_byte_offset) atIndex:0];
      [enc setBuffer:dst_buf offset:static_cast<NSUInteger>(dst_byte_offset) atIndex:1];
      [enc setBuffer:d->buf_i32 offset:0 atIndex:2];
      [enc setBuffer:d->buf_u32 offset:0 atIndex:3];
      [enc setBuffer:d->buf_i64 offset:0 atIndex:4];
      [enc setBuffer:d->buf_f32 offset:0 atIndex:5];
      [enc setBytes:&params length:sizeof(params) atIndex:6];
      const NSUInteger tg_x = std::min<NSUInteger>(256u, [row_pso maxTotalThreadsPerThreadgroup]);
      [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(nrow), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
    }
    if (svd_pso != nil) {
      [enc setComputePipelineState:svd_pso];
      [enc setBuffer:src_buf offset:static_cast<NSUInteger>(src_byte_offset) atIndex:0];
      [enc setBuffer:dst_buf offset:static_cast<NSUInteger>(dst_byte_offset) atIndex:1];
      [enc setBuffer:d->buf_i32 offset:0 atIndex:2];
      [enc setBuffer:d->buf_u32 offset:0 atIndex:3];
      [enc setBuffer:d->buf_i64 offset:0 atIndex:4];
      [enc setBuffer:d->buf_f32 offset:0 atIndex:5];
      [enc setBytes:&params length:sizeof(params) atIndex:6];
      const NSUInteger max_t = std::min<NSUInteger>(256u, [svd_pso maxTotalThreadsPerThreadgroup]);
      const NSUInteger sgs_per_tg = std::max<NSUInteger>(1u, max_t / 32u);
      const NSUInteger tg_threads = sgs_per_tg * 32u;
      const NSUInteger num_tgs = static_cast<NSUInteger>((nrow + static_cast<int64_t>(sgs_per_tg) - 1) /
                                                         static_cast<int64_t>(sgs_per_tg));
      [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    }
    [enc endEncoding];
    return;
  }

  const bool use_simd_per_row = (col_stride == 1) || (nrow < 4096);
  id<MTLComputePipelineState> main_pso =
      use_simd_per_row ? GetFPPipeline("fp_fused_simd") : GetFPPipeline("fp_fused_row_nosvd");
  id<MTLComputePipelineState> svd_pso = (!use_simd_per_row && d->svd_rank > 0) ? GetFPPipeline("fp_svd_simd_only") : nil;

  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  if (enc == nil) {
    Log::Fatal("Metal FeaturePool: failed to create MTLComputeCommandEncoder");
  }

  if (use_simd_per_row) {
    [enc setComputePipelineState:main_pso];
    [enc setBuffer:src_buf offset:static_cast<NSUInteger>(src_byte_offset) atIndex:0];
    [enc setBuffer:dst_buf offset:static_cast<NSUInteger>(dst_byte_offset) atIndex:1];
    [enc setBuffer:d->buf_i32 offset:0 atIndex:2];
    [enc setBuffer:d->buf_u32 offset:0 atIndex:3];
    [enc setBuffer:d->buf_i64 offset:0 atIndex:4];
    [enc setBuffer:d->buf_f64 offset:0 atIndex:5];
    [enc setBytes:&params length:sizeof(params) atIndex:6];
    const NSUInteger max_t = std::min<NSUInteger>(256u, [main_pso maxTotalThreadsPerThreadgroup]);
    const NSUInteger sgs_per_tg = std::max<NSUInteger>(1u, max_t / 32u);
    const NSUInteger tg_threads = sgs_per_tg * 32u;
    const NSUInteger num_tgs = static_cast<NSUInteger>((nrow + static_cast<int64_t>(sgs_per_tg) - 1) /
                                                       static_cast<int64_t>(sgs_per_tg));
    [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
  } else {
    [enc setComputePipelineState:main_pso];
    [enc setBuffer:src_buf offset:static_cast<NSUInteger>(src_byte_offset) atIndex:0];
    [enc setBuffer:dst_buf offset:static_cast<NSUInteger>(dst_byte_offset) atIndex:1];
    [enc setBuffer:d->buf_i32 offset:0 atIndex:2];
    [enc setBuffer:d->buf_u32 offset:0 atIndex:3];
    [enc setBuffer:d->buf_i64 offset:0 atIndex:4];
    [enc setBuffer:d->buf_f64 offset:0 atIndex:5];
    [enc setBytes:&params length:sizeof(params) atIndex:6];
    const NSUInteger tg_x = std::min<NSUInteger>(256u, [main_pso maxTotalThreadsPerThreadgroup]);
    [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(nrow), 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];

    if (svd_pso != nil) {
      [enc setComputePipelineState:svd_pso];
      [enc setBuffer:src_buf offset:static_cast<NSUInteger>(src_byte_offset) atIndex:0];
      [enc setBuffer:dst_buf offset:static_cast<NSUInteger>(dst_byte_offset) atIndex:1];
      [enc setBuffer:d->buf_i32 offset:0 atIndex:2];
      [enc setBuffer:d->buf_u32 offset:0 atIndex:3];
      [enc setBuffer:d->buf_i64 offset:0 atIndex:4];
      [enc setBuffer:d->buf_f64 offset:0 atIndex:5];
      [enc setBytes:&params length:sizeof(params) atIndex:6];
      const NSUInteger max_t = std::min<NSUInteger>(256u, [svd_pso maxTotalThreadsPerThreadgroup]);
      const NSUInteger sgs_per_tg = std::max<NSUInteger>(1u, max_t / 32u);
      const NSUInteger tg_threads = sgs_per_tg * 32u;
      const NSUInteger num_tgs = static_cast<NSUInteger>((nrow + static_cast<int64_t>(sgs_per_tg) - 1) /
                                                         static_cast<int64_t>(sgs_per_tg));
      [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    }
  }

  [enc endEncoding];
}

}  // namespace

void EncodeFeaturePoolTransformMetal(const MetalDeviceFeaturePool& dev_pool,
                                     void* cmd_buf_raw,
                                     void* src_mtl_buf_raw,
                                     int64_t src_byte_offset,
                                     int data_type,
                                     int64_t nrow,
                                     int64_t row_stride,
                                     int64_t col_stride,
                                     int copy_orig,
                                     int out_dtype,
                                     int32_t out_width,
                                     void* dst_mtl_buf_raw,
                                     int64_t dst_byte_offset,
                                     bool force_exact_fp64) {
  @autoreleasepool {
    const int32_t gen_col_off =
        (copy_orig != 0 || dst_mtl_buf_raw == src_mtl_buf_raw) ? dev_pool.num_input_features() : 0;
    EncodeFeaturePoolTransformMetalInternal(
        dev_pool, (__bridge id<MTLCommandBuffer>)cmd_buf_raw,
        (__bridge id<MTLBuffer>)src_mtl_buf_raw, src_byte_offset, data_type, nrow, row_stride, col_stride,
        copy_orig, gen_col_off, out_dtype, out_width, (__bridge id<MTLBuffer>)dst_mtl_buf_raw, dst_byte_offset,
        force_exact_fp64);
  }
}

void TransformFeaturePoolMetal(const EmbeddedFeaturePool& pool,
                               const void* data,
                               int data_type,
                               int64_t nrow,
                               int32_t ncol,
                               int is_row_major,
                               int copy_orig,
                               int out_dtype,
                               void* out,
                               int64_t out_len) {
  if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
    Log::Fatal("FLC_FeaturePoolTransformEx: data_type must be float32 or float64, got %d", data_type);
  }
  if (out_dtype != C_API_DTYPE_FLOAT32 && out_dtype != C_API_DTYPE_FLOAT64) {
    Log::Fatal("FLC_FeaturePoolTransformEx: out_dtype must be float32 or float64, got %d", out_dtype);
  }
  if (nrow <= 0) return;
  CHECK_NOTNULL(data);
  CHECK_NOTNULL(out);
  if (ncol < pool.num_input_features) {
    Log::Fatal("FLC_FeaturePoolTransformEx: ncol (%d) < pool.num_input_features (%d)", ncol, pool.num_input_features);
  }
  const int32_t gen_off = (copy_orig != 0) ? pool.num_input_features : 0;
  const int32_t out_width = gen_off + pool.num_generated_features;
  if (nrow > std::numeric_limits<int64_t>::max() / static_cast<int64_t>(out_width)) {
    Log::Fatal("FLC_FeaturePoolTransformEx: output element count overflows int64");
  }
  const int64_t req_out = nrow * static_cast<int64_t>(out_width);
  if (out_len < req_out) {
    Log::Fatal("FLC_FeaturePoolTransformEx: out_len (%" PRId64 ") < required (%" PRId64 ")", out_len, req_out);
  }

  @autoreleasepool {
    auto& ctx = metal::MetalContext::Instance();
    if (!ctx.IsAvailable()) {
      Log::Fatal("FLC_FeaturePoolTransformEx: Apple Metal GPU is not available.");
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    const size_t max_buf = ctx.MaxBufferLength();

    MetalDeviceFeaturePool dev_pool(pool);
    const size_t in_elem = (data_type == C_API_DTYPE_FLOAT64) ? sizeof(double) : sizeof(float);
    const size_t out_elem = (out_dtype == C_API_DTYPE_FLOAT64) ? sizeof(double) : sizeof(float);

    if (static_cast<uint64_t>(nrow) > std::numeric_limits<size_t>::max() / (static_cast<size_t>(ncol) * in_elem) ||
        static_cast<uint64_t>(nrow) > std::numeric_limits<size_t>::max() / (static_cast<size_t>(out_width) * out_elem)) {
      Log::Fatal("FLC_FeaturePoolTransformEx: input or output byte size overflows size_t");
    }
    const size_t total_in_bytes = static_cast<size_t>(nrow) * static_cast<size_t>(ncol) * in_elem;
    const size_t total_out_bytes = static_cast<size_t>(nrow) * static_cast<size_t>(out_width) * out_elem;

    if (total_in_bytes <= max_buf && total_out_bytes <= max_buf) {
      bool in_wrapped = false;
      bool out_wrapped = false;
      id<MTLBuffer> src_buf = TryWrapPageAlignedNoCopyFP(dev, const_cast<void*>(data), total_in_bytes, &in_wrapped);
      if (src_buf == nil) {
        src_buf = [dev newBufferWithBytes:data length:total_in_bytes options:MTLResourceStorageModeShared];
        if (src_buf == nil) {
          Log::Fatal("FLC_FeaturePoolTransformEx: failed to allocate Metal input buffer (%zu bytes)", total_in_bytes);
        }
      }
      id<MTLBuffer> dst_buf = TryWrapPageAlignedNoCopyFP(dev, out, total_out_bytes, &out_wrapped);
      if (dst_buf == nil) {
        dst_buf = [dev newBufferWithLength:total_out_bytes options:MTLResourceStorageModeShared];
        if (dst_buf == nil) {
          Log::Fatal("FLC_FeaturePoolTransformEx: failed to allocate Metal output buffer (%zu bytes)", total_out_bytes);
        }
      }

      const int64_t row_stride = (is_row_major != 0) ? static_cast<int64_t>(ncol) : int64_t{1};
      const int64_t col_stride = (is_row_major != 0) ? int64_t{1} : nrow;

      id<MTLCommandBuffer> cb = [queue commandBuffer];
      if (cb == nil) Log::Fatal("FLC_FeaturePoolTransformEx: failed to create MTLCommandBuffer");
      EncodeFeaturePoolTransformMetalInternal(dev_pool, cb, src_buf, 0, data_type, nrow, row_stride, col_stride,
                                              copy_orig, gen_off, out_dtype, out_width, dst_buf, 0,
                                              /*force_exact_fp64=*/false);
      [cb commit];
      [cb waitUntilCompleted];
      if ([cb status] == MTLCommandBufferStatusError) {
        Log::Fatal("FLC_FeaturePoolTransformEx: Metal execution failed: %s",
                   cb.error ? cb.error.localizedDescription.UTF8String : "unknown error");
      }
      if (!out_wrapped) {
        std::memcpy(out, [dst_buf contents], total_out_bytes);
      }
      return;
    }

    // Chunked path for huge matrices exceeding maxBufferLength.
    const size_t max_chunk_bytes = std::min<size_t>(max_buf, size_t(256) << 20);
    const size_t row_in_bytes = static_cast<size_t>(is_row_major ? ncol : pool.num_input_features) * in_elem;
    const size_t row_out_bytes = static_cast<size_t>(out_width) * out_elem;
    const int64_t chunk_rows = std::max<int64_t>(
        1, static_cast<int64_t>(std::min(max_chunk_bytes / std::max<size_t>(1u, row_in_bytes),
                                         max_chunk_bytes / std::max<size_t>(1u, row_out_bytes))));
    const size_t chunk_in_cap = static_cast<size_t>(std::min(nrow, chunk_rows)) * row_in_bytes;
    const size_t chunk_out_cap = static_cast<size_t>(std::min(nrow, chunk_rows)) * row_out_bytes;
    id<MTLBuffer> src_buf = [dev newBufferWithLength:chunk_in_cap options:MTLResourceStorageModeShared];
    id<MTLBuffer> dst_buf = [dev newBufferWithLength:chunk_out_cap options:MTLResourceStorageModeShared];
    if (src_buf == nil || dst_buf == nil) {
      Log::Fatal("FLC_FeaturePoolTransformEx: failed to allocate chunked Metal staging buffers");
    }

    const uint8_t* src_bytes = reinterpret_cast<const uint8_t*>(data);
    uint8_t* dst_bytes = reinterpret_cast<uint8_t*>(out);
    for (int64_t r0 = 0; r0 < nrow; r0 += chunk_rows) {
      const int64_t nr = std::min<int64_t>(chunk_rows, nrow - r0);
      int64_t row_stride = 0;
      int64_t col_stride = 0;
      if (is_row_major != 0) {
        std::memcpy([src_buf contents], src_bytes + static_cast<size_t>(r0) * static_cast<size_t>(ncol) * in_elem,
                    static_cast<size_t>(nr) * static_cast<size_t>(ncol) * in_elem);
        row_stride = static_cast<int64_t>(ncol);
        col_stride = 1;
      } else {
        uint8_t* stage = reinterpret_cast<uint8_t*>([src_buf contents]);
        for (int32_t c = 0; c < pool.num_input_features; ++c) {
          const size_t src_off = (static_cast<size_t>(c) * static_cast<size_t>(nrow) + static_cast<size_t>(r0)) * in_elem;
          const size_t dst_off = static_cast<size_t>(c) * static_cast<size_t>(nr) * in_elem;
          std::memcpy(stage + dst_off, src_bytes + src_off, static_cast<size_t>(nr) * in_elem);
        }
        row_stride = 1;
        col_stride = nr;
      }

      id<MTLCommandBuffer> cb = [queue commandBuffer];
      if (cb == nil) Log::Fatal("FLC_FeaturePoolTransformEx: failed to create MTLCommandBuffer");
      EncodeFeaturePoolTransformMetalInternal(dev_pool, cb, src_buf, 0, data_type, nr, row_stride, col_stride,
                                              copy_orig, gen_off, out_dtype, out_width, dst_buf, 0,
                                              /*force_exact_fp64=*/false);
      [cb commit];
      [cb waitUntilCompleted];
      if ([cb status] == MTLCommandBufferStatusError) {
        Log::Fatal("FLC_FeaturePoolTransformEx: Metal execution failed: %s",
                   cb.error ? cb.error.localizedDescription.UTF8String : "unknown error");
      }
      const size_t out_chunk_bytes = static_cast<size_t>(nr) * row_out_bytes;
      std::memcpy(dst_bytes + static_cast<size_t>(r0) * row_out_bytes, [dst_buf contents], out_chunk_bytes);
    }
  }
}

void PredictWithEmbeddedPoolsMetal(const MetalDeviceCatCTRPool* dev_ctr_pool,
                                   const MetalDeviceFeaturePool* dev_fp_pool,
                                   MetalPredictor* predictor,
                                   const void* data,
                                   int data_type,
                                   int32_t nrow,
                                   int32_t ncol,
                                   int is_row_major,
                                   int32_t total_features,
                                   bool use_f32_embed,
                                   int predict_type,
                                   int start_iteration,
                                   int num_iteration,
                                   bool deterministic,
                                   const MetalEarlyStopConfig& early_stop,
                                   int64_t per_row_out,
                                   double* out_result,
                                   MetalPredictStats* out_stats) {
  if (nrow <= 0) return;
  @autoreleasepool {
    auto& ctx = metal::MetalContext::Instance();
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    const size_t max_buf = ctx.MaxBufferLength();

    const int aug_dtype = use_f32_embed ? C_API_DTYPE_FLOAT32 : C_API_DTYPE_FLOAT64;
    const size_t aug_elem = use_f32_embed ? sizeof(float) : sizeof(double);
    const size_t in_elem = (data_type == C_API_DTYPE_FLOAT64) ? sizeof(double) : sizeof(float);
    const int32_t p_raw = (dev_ctr_pool != nullptr) ? dev_ctr_pool->num_raw_features()
                                                    : dev_fp_pool->num_input_features();
    const int32_t final_written_cols =
        (dev_fp_pool != nullptr) ? (dev_fp_pool->num_input_features() + dev_fp_pool->num_generated_features())
                                 : (dev_ctr_pool->num_raw_features() + dev_ctr_pool->num_ctr_features());
    const bool need_zero_aug = (total_features > final_written_cols);

    const size_t max_aug_bytes = std::min<size_t>(max_buf, size_t(64) << 20);
    const int64_t max_chunk_rows = std::max<int64_t>(
        1, static_cast<int64_t>(max_aug_bytes / (static_cast<size_t>(total_features) * aug_elem)));
    const int32_t chunk_rows = static_cast<int32_t>(std::min<int64_t>(nrow, max_chunk_rows));
    const size_t aug_bytes = static_cast<size_t>(chunk_rows) * static_cast<size_t>(total_features) * aug_elem;
    id<MTLBuffer> aug_buf = [dev newBufferWithLength:aug_bytes options:MTLResourceStorageModePrivate];
    if (aug_buf == nil) {
      Log::Fatal("PredictWithEmbeddedPoolsMetal: failed to allocate device-private augmented buffer (%zu bytes)",
                 aug_bytes);
    }

    const size_t total_in_bytes = static_cast<size_t>(nrow) * static_cast<size_t>(ncol) * in_elem;
    bool full_in_wrapped = false;
    id<MTLBuffer> full_src_buf = nil;
    if (total_in_bytes <= max_buf) {
      full_src_buf = TryWrapPageAlignedNoCopyFP(dev, const_cast<void*>(data), total_in_bytes, &full_in_wrapped);
      if (full_src_buf == nil && is_row_major == 0) {
        full_src_buf = [dev newBufferWithBytes:data length:total_in_bytes options:MTLResourceStorageModeShared];
      }
    }

    id<MTLBuffer> stage_in_buf = nil;
    if (full_src_buf == nil) {
      const size_t stage_bytes =
          static_cast<size_t>(chunk_rows) * static_cast<size_t>(is_row_major ? ncol : p_raw) * in_elem;
      stage_in_buf = [dev newBufferWithLength:stage_bytes options:MTLResourceStorageModeShared];
      if (stage_in_buf == nil) {
        Log::Fatal("PredictWithEmbeddedPoolsMetal: failed to allocate input staging buffer (%zu bytes)", stage_bytes);
      }
    }

    const uint8_t* src_bytes = reinterpret_cast<const uint8_t*>(data);
    for (int32_t r0 = 0; r0 < nrow; r0 += chunk_rows) {
      const int32_t nr = std::min<int32_t>(chunk_rows, nrow - r0);
      id<MTLBuffer> src_buf = full_src_buf;
      int64_t src_byte_offset = 0;
      int64_t row_stride = 0;
      int64_t col_stride = 0;
      if (src_buf != nil) {
        if (is_row_major != 0) {
          src_byte_offset = static_cast<int64_t>(r0) * static_cast<int64_t>(ncol) * static_cast<int64_t>(in_elem);
          row_stride = static_cast<int64_t>(ncol);
          col_stride = 1;
        } else {
          src_byte_offset = static_cast<int64_t>(r0) * static_cast<int64_t>(in_elem);
          row_stride = 1;
          col_stride = static_cast<int64_t>(nrow);
        }
      } else {
        src_buf = stage_in_buf;
        if (is_row_major != 0) {
          std::memcpy([src_buf contents], src_bytes + static_cast<size_t>(r0) * static_cast<size_t>(ncol) * in_elem,
                      static_cast<size_t>(nr) * static_cast<size_t>(ncol) * in_elem);
          row_stride = static_cast<int64_t>(ncol);
          col_stride = 1;
        } else {
          uint8_t* stage = reinterpret_cast<uint8_t*>([src_buf contents]);
          for (int32_t c = 0; c < p_raw; ++c) {
            const size_t s_off = (static_cast<size_t>(c) * static_cast<size_t>(nrow) + static_cast<size_t>(r0)) * in_elem;
            const size_t d_off = static_cast<size_t>(c) * static_cast<size_t>(nr) * in_elem;
            std::memcpy(stage + d_off, src_bytes + s_off, static_cast<size_t>(nr) * in_elem);
          }
          row_stride = 1;
          col_stride = static_cast<int64_t>(nr);
        }
      }

      id<MTLCommandBuffer> cb = [queue commandBuffer];
      if (cb == nil) Log::Fatal("PredictWithEmbeddedPoolsMetal: failed to create MTLCommandBuffer");
      if (need_zero_aug) {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit fillBuffer:aug_buf
                   range:NSMakeRange(0, static_cast<NSUInteger>(nr) * static_cast<NSUInteger>(total_features) * aug_elem)
                   value:0];
        [blit endEncoding];
      }

      if (dev_ctr_pool != nullptr) {
        EncodeCatCTRTransformMetal(*dev_ctr_pool, (__bridge void*)cb, (__bridge void*)src_buf, src_byte_offset,
                                   data_type, nr, row_stride, col_stride, /*copy_orig=*/1, aug_dtype, total_features,
                                   (__bridge void*)aug_buf, 0, /*force_exact_fp64=*/deterministic);
      }
      if (dev_fp_pool != nullptr) {
        if (dev_ctr_pool != nullptr) {
          // Read [raw | ctr] already written into aug_buf and append FeaturePool columns in-place.
          EncodeFeaturePoolTransformMetalInternal(*dev_fp_pool, cb, aug_buf, 0, aug_dtype, nr,
                                                  static_cast<int64_t>(total_features), 1,
                                                  /*copy_orig=*/0, dev_fp_pool->num_input_features(), aug_dtype,
                                                  total_features, aug_buf, 0, /*force_exact_fp64=*/deterministic);
        } else {
          EncodeFeaturePoolTransformMetalInternal(*dev_fp_pool, cb, src_buf, src_byte_offset, data_type, nr,
                                                  row_stride, col_stride, /*copy_orig=*/1,
                                                  dev_fp_pool->num_input_features(), aug_dtype, total_features,
                                                  aug_buf, 0, /*force_exact_fp64=*/deterministic);
        }
      }
      // Enqueue transform CB on the same serial MTLCommandQueue before PredictMTLBuffer;
      // RAII guard ensures in-flight GPU reads of no-copy host input complete even if PredictMTLBuffer throws.
      [cb commit];
      struct CmdBufWaitGuard {
        id<MTLCommandBuffer> buf;
        bool waited = false;
        ~CmdBufWaitGuard() {
          if (!waited && buf != nil) {
            [buf waitUntilCompleted];
          }
        }
      } wait_guard{cb, false};

      predictor->PredictMTLBuffer(
          (__bridge void*)aug_buf, 0, aug_dtype, nr, total_features, /*is_row_major=*/1,
          predict_type, start_iteration, num_iteration, deterministic, early_stop,
          /*out_mtl_buffer=*/nullptr, 0, C_API_DTYPE_FLOAT64,
          out_result + static_cast<size_t>(r0) * static_cast<size_t>(per_row_out), out_stats);

      [cb waitUntilCompleted];
      wait_guard.waited = true;
      if ([cb status] == MTLCommandBufferStatusError) {
        Log::Fatal("PredictWithEmbeddedPoolsMetal: Metal pool transform failed: %s",
                   cb.error ? cb.error.localizedDescription.UTF8String : "unknown error");
      }
    }
  }
}

}  // namespace Falcata

#endif  // USE_METAL
