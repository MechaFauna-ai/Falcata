/*!
 * Copyright (c) 2026 MechaFauna-ai. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_CUDA_CUDA_LINEAR_GRAM_OZAKI2_HPP_
#define FALCATA_SRC_TREELEARNER_CUDA_CUDA_LINEAR_GRAM_OZAKI2_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/vector_cudahost.h>
#include <Falcata/meta.h>

#include <cstdint>

namespace Falcata {

/*!
 * \brief Grow-only reusable GPU workspace for Ozaki II INT8 Tensor Core linear-tree Gram computation.
 *
 * All buffers are allocated lazily via non-fatal TryResizeDiscard on the first eligible leaf and reused
 * across trees/leaves without per-call cudaMalloc/cudaFree. Holds its own per-device CRT tables
 * (no global __constant__ races).
 */
struct CUDALinearGramOzaki2Workspace {
  bool crt_initialized = false;
  bool oom_disabled = false;
  int crt_device_id = -1;
  CUDAVector<uint8_t> crt_tables;     // 3 * sizeof(DeviceOzaki2CrtParams) for s in {16, 17, 18}
  CUDAVector<uint8_t> row_valid;      // [N] complete-row mask when leaf_has_nan
  CUDAVector<int> max_exp_a;          // [m]
  CUDAVector<int> min_exp_a;          // [m]
  CUDAVector<int> max_exp_b;          // [m]
  CUDAVector<int> min_exp_b;          // [m]
  CUDAVector<int> shift_a;            // [m]
  CUDAVector<int> shift_b;            // [m]
  CUDAVector<double> xtg_partial;     // [row_blks * m]
  CUDAVector<int> flags;              // [3]: [0]=has_nonfinite, [1]=hess_varies, [2]=span_too_wide
  CUDAVector<float> const_h0;         // [1]: reference hessian in const-hessian mode
  CUDAVector<int8_t> a_res;           // [s * m_pad * K_slab_pad]
  CUDAVector<int8_t> b_res;           // [s * m_pad * K_slab_pad] (unused in const-hessian mode)
  CUDAVector<int2> ut_tiles;          // upper-triangle 64x64 tile coords
  CUDAVector<uint32_t> chunk_res;     // [max_num_k_chunks * s * m_pad * m_pad]
  CUDAVector<uint32_t> running_res;   // [s * m_pad * m_pad]
};

/*!
 * \brief Returns true if the CUDA device AND the loaded device-code image support sm_80+ PTX
 *        mma.sync.aligned.m16n8k32 INT8 Tensor Cores (always false on ROCm, cc < 8.0, or sm_75-only PTX builds).
 */
bool CUDALinearGramOzaki2Supported(int device_id);

/*!
 * \brief Parses FALCATA_LINEAR_GRAM_OZAKI2 env override:
 *        0 = disabled ("0"/"off"/"false"), 1 = auto (default), 2 = force all leaves ("force"/"all").
 */
int CUDALinearGramOzaki2Mode();

/*!
 * \brief Returns true if a leaf with nf numeric features and leaf_num rows should use Ozaki II.
 */
bool CUDALinearGramOzaki2Eligible(int nf, data_size_t leaf_num, int mode);

/*!
 * \brief Computes X^T g (m entries), packed upper-triangle X^T diag(h) X (m*(m+1)/2 entries),
 *        and complete-row count for a single linear-tree leaf via 53-bit Ozaki II INT8 Tensor Cores
 *        (arXiv:2609.37693).
 *
 * Returns true on success. Returns false (leaving the caller to fall back to CalcLinearGramChunkKernel)
 * if any complete row contains non-finite x/g/h, if any column's intra-column exponent span exceeds 29 bits
 * (preserving 100% exact float32 precision on A and >= 24-bit precision on every active entry of B),
 * or if workspace allocation fails under VRAM pressure.
 */
bool LaunchCalcLinearGramOzaki2Leaf(
    int device_id,
    int nf,
    data_size_t leaf_num,
    bool leaf_has_nan,
    bool const_hess_hint,
    const data_size_t* cuda_leaf_indices,
    const float* cuda_raw_data,
    data_size_t num_data_stride,
    const score_t* cuda_gradients,
    const score_t* cuda_hessians,
    const int* cuda_leaf_feat_col,
    double* cuda_gram_out,
    int* cuda_nonzero_out,
    CUDALinearGramOzaki2Workspace* ws);

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_TREELEARNER_CUDA_CUDA_LINEAR_GRAM_OZAKI2_HPP_
