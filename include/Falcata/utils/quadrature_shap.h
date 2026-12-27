/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_UTILS_QUADRATURE_SHAP_H_
#define FALCATA_INCLUDE_FALCATA_UTILS_QUADRATURE_SHAP_H_

#include <cstdint>

#ifdef __CUDACC__
#define QSHAP_HD __host__ __device__ __forceinline__
#else
#define QSHAP_HD inline
#endif

namespace Falcata {
namespace QuadSHAP {

// Select Gauss-Legendre quadrature order N in {4, 8, 16, 32} from a tree's max_depth.
// An N-point Gauss-Legendre rule on [0, 1] integrates polynomials of degree <= 2*N - 1
// exactly (zero truncation error for all root-to-leaf paths with <= 2*N distinct features).
// Thus N in {4, 8, 16, 32} is exact to IEEE-754 machine precision for all paths with <= 64
// distinct features; paths with > 64 distinct features use the N = 32 rule (integrating
// degree <= 63 polynomials exactly).
QSHAP_HD int SelectQuadOrder(int max_depth) {
  if (max_depth <= 8) return 4;
  if (max_depth <= 16) return 8;
  if (max_depth <= 32) return 16;
  return 32;
}

// High-precision (17-digit) Gauss-Legendre nodes t_q in (0, 1) and weights w_q on [0, 1].
// Mapped from standard [-1, 1] via t_q = (xi_q + 1) / 2, w_q = omega_q / 2.
struct QuadTable {
  double t4[4];
  double w4[4];
  double t8[8];
  double w8[8];
  double t16[16];
  double w16[16];
  double t32[32];
  double w32[32];
};

inline constexpr QuadTable kHostQuadTable = {
    // N = 4
    {
        6.94318442029737137e-02, 3.30009478207571871e-01,
        6.69990521792428129e-01, 9.30568155797026231e-01,
    },
    {
        1.73927422568726786e-01, 3.26072577431273214e-01,
        3.26072577431273214e-01, 1.73927422568726786e-01,
    },
    // N = 8
    {
        1.98550717512319119e-02, 1.01666761293186636e-01,
        2.37233795041835505e-01, 4.08282678752175110e-01,
        5.91717321247824835e-01, 7.62766204958164495e-01,
        8.98333238706813364e-01, 9.80144928248768088e-01,
    },
    {
        5.06142681451885318e-02, 1.11190517226687213e-01,
        1.56853322938943440e-01, 1.81341891689180829e-01,
        1.81341891689180829e-01, 1.56853322938943440e-01,
        1.11190517226687213e-01, 5.06142681451885318e-02,
    },
    // N = 16
    {
        5.29953250417503074e-03, 2.77124884633836999e-02,
        6.71843988060841224e-02, 1.22297795822498501e-01,
        1.91061877798678115e-01, 2.70991611171386315e-01,
        3.59198224610370542e-01, 4.52493745081181287e-01,
        5.47506254918818769e-01, 6.40801775389629458e-01,
        7.29008388828613629e-01, 8.08938122201321885e-01,
        8.77702204177501555e-01, 9.32815601193915933e-01,
        9.72287511536616300e-01, 9.94700467495824969e-01,
    },
    {
        1.35762297058770881e-02, 3.11267619693237282e-02,
        4.75792558412463026e-02, 6.23144856277670356e-02,
        7.47979944082883541e-02, 8.45782596975013234e-02,
        9.13017075224618196e-02, 9.47253052275343205e-02,
        9.47253052275343205e-02, 9.13017075224618196e-02,
        8.45782596975013234e-02, 7.47979944082883541e-02,
        6.23144856277670356e-02, 4.75792558412463026e-02,
        3.11267619693237282e-02, 1.35762297058770881e-02,
    },
    // N = 32
    {
        1.36806907525921506e-03, 7.19424422736580915e-03,
        1.76188722062468051e-02, 3.25469620311301666e-02,
        5.18394221169739544e-02, 7.53161931337150148e-02,
        1.02758102016028807e-01, 1.33908940629855144e-01,
        1.68477866534892384e-01, 2.06142121379618848e-01,
        2.46550045533885320e-01, 2.89324361934682361e-01,
        3.34065698858936166e-01, 3.80356318873931454e-01,
        4.27764019208601742e-01, 4.75846167156130817e-01,
        5.24153832843869183e-01, 5.72235980791398258e-01,
        6.19643681126068491e-01, 6.65934301141063889e-01,
        7.10675638065317639e-01, 7.53449954466114624e-01,
        7.93857878620381152e-01, 8.31522133465107616e-01,
        8.66091059370144856e-01, 8.97241897983971137e-01,
        9.24683806866285041e-01, 9.48160577883025990e-01,
        9.67453037968869833e-01, 9.82381127793753195e-01,
        9.92805755772634191e-01, 9.98631930924740785e-01,
    },
    {
        3.50930500473525288e-03, 8.13719736545287162e-03,
        1.26960326546310120e-02, 1.71369314565108823e-02,
        2.14179490111134178e-02, 2.54990296311880457e-02,
        2.93420467392677825e-02, 3.29111113881808415e-02,
        3.61728970544241690e-02, 3.90969478935351139e-02,
        4.16559621134733535e-02, 4.38260465022018916e-02,
        4.55869393478818899e-02, 4.69221995404022554e-02,
        4.78193600396373542e-02, 4.82700442573638297e-02,
        4.82700442573638297e-02, 4.78193600396373542e-02,
        4.69221995404022554e-02, 4.55869393478818899e-02,
        4.38260465022018916e-02, 4.16559621134733535e-02,
        3.90969478935351139e-02, 3.61728970544241690e-02,
        3.29111113881808415e-02, 2.93420467392677825e-02,
        2.54990296311880457e-02, 2.14179490111134178e-02,
        1.71369314565108823e-02, 1.26960326546310120e-02,
        8.13719736545287162e-03, 3.50930500473525288e-03,
    },
};

// Exact binary-tree pairwise sum over N power-of-two terms matching CUDA __shfl_down_sync
// butterfly reduction (stride = 1, 2, 4, ..., N/2) bit-for-bit on IEEE-754 doubles.
template <int N>
inline double PairwiseSumHost(const double* v) {
  double buf[N];
  for (int i = 0; i < N; ++i) {
    buf[i] = v[i];
  }
  for (int stride = 1; stride < N; stride <<= 1) {
    for (int i = 0; i < N; i += (stride << 1)) {
      buf[i] = buf[i] + buf[i + stride];
    }
  }
  return buf[0];
}

template <int N>
inline const double* HostQuadNodes();
template <int N>
inline const double* HostQuadWeights();

template <> inline const double* HostQuadNodes<4>() { return kHostQuadTable.t4; }
template <> inline const double* HostQuadWeights<4>() { return kHostQuadTable.w4; }
template <> inline const double* HostQuadNodes<8>() { return kHostQuadTable.t8; }
template <> inline const double* HostQuadWeights<8>() { return kHostQuadTable.w8; }
template <> inline const double* HostQuadNodes<16>() { return kHostQuadTable.t16; }
template <> inline const double* HostQuadWeights<16>() { return kHostQuadTable.w16; }
template <> inline const double* HostQuadNodes<32>() { return kHostQuadTable.t32; }
template <> inline const double* HostQuadWeights<32>() { return kHostQuadTable.w32; }

}  // namespace QuadSHAP
}  // namespace Falcata

#undef QSHAP_HD

#endif  // FALCATA_INCLUDE_FALCATA_UTILS_QUADRATURE_SHAP_H_
