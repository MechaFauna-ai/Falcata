/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_CUDA_CUDA_PREDICTOR_HPP_
#define FALCATA_SRC_BOOSTING_CUDA_CUDA_PREDICTOR_HPP_

#ifdef USE_CUDA

#include <Falcata/boosting.h>
#include <Falcata/cuda/cuda_utils.hu>

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <utility>
#include <vector>

namespace Falcata {

/*!
 * \brief The native CUDA predictor: evaluates a model's trees on dense rows on the device.
 *
 * Routing is exact in both summation modes: a float64 input is compared with the double thresholds; a float32 input x
 * is compared with the largest float not above the threshold t, which decides (double)x <= t exactly for every float x
 * (floats are a subset of doubles). Values with |x| <= kZeroThreshold are zero, NaN and zero go where
 * Tree::NumericalDecision sends them, categorical splits follow Tree::CategoricalDecision. Linear leaves add
 * const + coeff_i * x_i with separate rounding of each product and sum, as the CPU build (-ffp-contract=off) does. So
 * every row reaches the CPU predictor's leaves, and the two modes differ only in how the leaf values are added:
 *  - deterministic (opt-in, CUDAPredictRequest::deterministic): each output's raw score is the sum in tree order and
 *    in double precision, exactly as GBDT::PredictRawInRange adds it (__dadd_rn, no contraction), so the raw scores
 *    are bit-identical to the CPU predictor's;
 *  - default: the canonical pairwise sum (PairwisePlan), which lets the trees of one row be spread over many
 *    threads. It is a fixed order that depends only on the iteration range, never on the batch, the plan or the
 *    device, so a row gets the same result in any batch, run and GPU; it differs from the in-order sum by rounding.
 * The normal (transformed) prediction applies Boosting::ConvertRawToPrediction: on the device asynchronously in the
 * default mode (and for exact algebraic transforms like forest averaging or reg_sqrt in deterministic mode), falling
 * back to the host for transcendental transforms in deterministic mode (bit-identical to host libm) and custom
 * objectives.
 */

/*! \brief flag bits of PackedNode::feature_flags; the feature index uses the bits below kNodeFeatureMask */
constexpr uint32_t kNodeCategorical = 1u << 31;
constexpr uint32_t kNodeDefaultLeft = 1u << 30;
constexpr int kNodeMissingShift = 28;           // two bits: MissingType::None / Zero / NaN
constexpr uint32_t kNodeOblique = 1u << 27;
constexpr uint32_t kNodeFeatureMask = (1u << 27) - 1;

/*!
 * \brief One internal node. Children are global indices into the forest: >= 0 an internal node, < 0 the leaf ~child
 *        (a global leaf index). A categorical node keeps its index into the bitset ranges in the bits of threshold.
 */
template <typename T>
struct alignas(sizeof(T) == 4 ? 16 : 8) PackedNode {
  T threshold;
  uint32_t feature_flags;
  int32_t left;
  int32_t right;
};

/*!
 * \brief The compact layout raw-score modes walk (when the model fits it): each tree is a run of slots in
 *        breadth-first order (its top levels share the first cache lines), a node's two children in adjacent slots
 *        `offset` slots on (left, then right); a leaf's slot holds its value (a double), so a walk ends with the load
 *        that reaches the leaf. A slot is 8 bytes for float thresholds
 *        (CompactSlot<float>: threshold or categorical range index, meta) and 16 for double thresholds. meta holds the
 *        feature in its low `feature_bits` bits, the children's offset up to bit 26, then the flags below. Models
 *        with linear leaves, vector leaves, or a feature index or subtree that does not fit stay on PackedNode only;
 *        the layout changes no result.
 */
constexpr uint32_t kSlotLeftLeaf = 1u << 26;
constexpr uint32_t kSlotRightLeaf = 1u << 27;
constexpr int kSlotMissingShift = 28;           // two bits, as kNodeMissingShift
constexpr uint32_t kSlotDefaultLeft = 1u << 30;
constexpr uint32_t kSlotCategorical = 1u << 31;
constexpr uint32_t kSlotLowMask = (1u << 26) - 1;   // feature and offset

template <typename T>
struct CompactSlot;
template <>
struct __align__(8) CompactSlot<float> {
  uint32_t lo;     // threshold bits / categorical range index, or the leaf value's low word
  uint32_t meta;   // or the leaf value's high word
};
template <>
struct __align__(16) CompactSlot<double> {
  double value;    // threshold, categorical range index (low word), or leaf value
  uint32_t meta;
  uint32_t pad;
};

/*! \brief device pointers of one packed forest (every tree of the model) */
template <typename T>
struct DeviceForestView {
  const PackedNode<T>* nodes = nullptr;
  const int32_t* tree_root = nullptr;         // [num_trees]: the root node, or ~leaf for a single-leaf tree
  const int32_t* tree_leaf_begin = nullptr;   // [num_trees]: global index of the tree's leaf 0
  const double* leaf_values = nullptr;        // [total_leaves * leaf_dim]
  const uint32_t* cat_words = nullptr;        // categorical bitsets
  const int64_t* cat_range = nullptr;         // [2 * num_cat_nodes]: word begin, word count
  const uint8_t* tree_is_linear = nullptr;    // [num_trees]
  const int64_t* linear_begin = nullptr;      // [total_leaves + 1] into linear_coeff / linear_feature
  const double* linear_const = nullptr;       // [total_leaves]
  const double* linear_coeff = nullptr;
  const int32_t* linear_feature = nullptr;
  const int64_t* oblique_begin = nullptr;       // [num_oblique_nodes + 1] into oblique_feature / weight / impute
  const int32_t* oblique_feature = nullptr;     // [total_oblique_terms]
  const double* oblique_weight = nullptr;       // [total_oblique_terms]
  const double* oblique_impute = nullptr;       // [total_oblique_terms]
  const double* oblique_threshold = nullptr;    // [num_oblique_nodes] exact FP64 split thresholds
  const double2* node_zero_frac = nullptr;       // [total_nodes]: {left, right} cover fractions (TreeSHAP)
  const uint8_t* tree_has_zero_cover = nullptr;  // [num_trees]: 1 if any node or child in the tree has count <= 0
  const uint8_t* tree_quad_order = nullptr;      // [num_trees]: Gauss-Legendre order in {4, 8, 16, 32}
  const double* tree_expected = nullptr;         // [num_trees]: Tree::ExpectedValue (TreeSHAP)
  const CompactSlot<T>* slots = nullptr;      // the compact layout, or nullptr when the model does not fit it
  const int32_t* slot_start = nullptr;        // [num_trees]: the tree's first slot; ~slot for a single-leaf tree
  int feature_bits = 0;
  uint32_t feature_mask = 0;                  // (1u << feature_bits) - 1u
  int leaf_dim = 1;
  int max_depth = 0;                          // edges on the longest root-to-leaf path
  int num_split_features = 0;                 // 1 + max split feature index in packed nodes (0 if all single-leaf)
  bool has_categorical = false;
  bool has_linear = false;
  bool has_oblique = false;
  bool fast_nan_missing = false;              // every numerical split uses MissingType::NaN with non-NaN threshold
};

/*! \brief one dense input matrix on the device: element (r, c) at data[r * row_stride + c * col_stride] */
template <typename T>
struct DeviceRows {
  const T* data = nullptr;
  int64_t num_row = 0;
  int32_t num_col = 0;
  int64_t row_stride = 0;
  int64_t col_stride = 0;
  bool snap_zero = true;
};

/*! \brief what a CUDA prediction measured: device bytes it held and how it split a host input */
struct CUDAPredictStats {
  int64_t forest_bytes = 0;     // the packed model, cached across calls
  int64_t scratch_bytes = 0;    // input chunk and output buffers of this call
  int64_t num_chunks = 0;       // host inputs: number of row chunks copied to the device
  int64_t chunk_rows = 0;
};

/*!
 * \brief How the deterministic mode computes raw scores; both kernels add each output's leaf values in tree order.
 *  - kTileWs (the plan's choice): a block stages `tile_rows` rows in shared memory; warp 0 keeps their running sums
 *    (lane r adds row r's leaf values in tree order) while the other warps walk the next tile of `tile_trees` trees
 *    for every (row, tree) pair, `ilp` walks in flight per thread; the tiles' leaf values are double-buffered.
 *  - kRow: a thread per row walks the trees, `ilp` of them at a time; for models with so many outputs per row that
 *    a block cannot hold its rows' sums.
 * Measured alternatives that lost (benchmarks/predict_gpu.py rounds, docs/performance.md): a thread per row for
 * every shape, tiles summed by one thread per row after a barrier, an 8-byte depth-first node layout, tree nodes
 * staged in shared memory, and two passes (all leaf values, then the sums) for small batches.
 */
struct PredictPlan {
  enum Kernel { kRow, kTileWs } kernel = kTileWs;
  int ilp = 2;
  int tile_rows = 8;
  int tile_trees = 56;
  bool stage_rows = true;   // rows in shared memory (else read from global memory)
  bool compact = false;     // walk the compact layout when the model has it
  int stage_cols = 0;       // a staged row covers max(input columns, stage_cols): the model's features
  int block_threads = 256;  // warp 0 sums, the others walk trees
};

/*! \brief iterations whose leaf values the default mode adds in tree order before the pairwise tree */
constexpr int kPairwiseGroupIterations = 8;

/*!
 * \brief The default (fast) mode. The canonical pairwise sum of one output of one row: the iterations of the range
 *        are cut into groups of kPairwiseGroupIterations (the last one may be shorter); each group's leaf values are
 *        added in tree order starting from 0.0; the group sums are then added by the complete binary tree over the
 *        group index (groups (0,1), (2,3), ..., then pairs of those, and so on), a missing partner counting as 0.0.
 *        Adding 0.0 changes nothing (no partial sum is ever -0.0, since every sum starts from +0.0), so any
 *        decomposition into aligned subtrees gives the same bits. The kernel computes such subtrees:
 *  - a block takes `tile_rows` rows and `out_chunk` outputs, and an aligned span of `span_groups` groups (all of them
 *    when `num_spans` is 1; otherwise each span's subtree goes to a scratch array and a second kernel adds the spans
 *    by the same tree);
 *  - it walks the span in waves of `wave_groups` units of `task_groups` groups: one task per (row, output, unit) walks
 *    each group's trees (`ilp` at a time), adds them in order, and adds the unit's group sums by the aligned tree in
 *    registers (with `group_lanes` > 1, small batches, a unit is one group whose trees are spread over that many
 *    lanes); aligned segments of `seg` unit sums are added by warp shuffles; the segment sums enter a binary-counter
 *    stack (`levels` deep) per (row, output) that keeps the aligned subtree sums.
 */
/*! \brief precomputed unsigned 32-bit reciprocal for exact division of non-negative 32-bit ints by d >= 2 */
struct FastDiv32 {
  uint32_t mul = 0;
  uint8_t shift = 0;
};

struct PairwisePlan {
  int tile_rows = 8;
  int out_chunk = 1;
  int wave_groups = 32;
  int seg = 32;
  int span_groups = 32;
  int num_spans = 1;
  int levels = 1;
  int ilp = 8;
  bool stage_rows = true;
  bool compact = true;      // walk the compact layout when the model has it
  int stage_cols = 0;       // a staged row covers max(input columns, stage_cols): the model's features
  int group_lanes = 1;      // lanes that share one group's walks (2, 4 or 8 for small batches)
  int task_groups = 1;      // consecutive groups one task adds in registers (1, 2, 4 or 8; 1 with group_lanes > 1)
  int block_threads = 256;
  // precomputed shifts (tile_rows, wave_groups, seg, group_lanes are always powers of 2) and fast dividers
  uint8_t tile_rows_shift = 3;
  uint8_t wg_shift = 5;
  uint8_t seg_shift = 5;
  uint8_t gl_shift = 0;
  FastDiv32 out_chunk_div;
  FastDiv32 last_kb_div;
  FastDiv32 stage_cols_div;
};

/*!
 * \brief Scalar elementwise output conversion fused into prediction kernel epilogues
 *        (every device-supported Boosting::OutputConversion except row-wise kSoftmax).
 */
struct ScalarOutputConversion {
  double param = 1.0;
  double avg_div = 1.0;
  int kind = Boosting::OutputConversion::kNone;
};

/*!
 * \brief Early-stopping configuration for GPU prediction (matches CPU CreatePredictionEarlyStopInstance).
 *        Active iff mode != kNone && round_period > 0 && round_period <= num_iteration.
 */
struct EarlyStopConfig {
  enum Mode : int { kNone = 0, kBinary = 1, kMulticlass = 2 };
  Mode mode = kNone;
  int round_period = 0;
  double margin_threshold = 0.0;

  __host__ __device__ bool IsActive(int num_iteration) const {
    return mode != kNone && round_period > 0 && round_period <= num_iteration;
  }
};

/*! \brief Launch plan for scalar-tree early-stopping prediction kernels */
struct EarlyStopPlan {
  enum Kernel { kTile, kWarpGroup, kWarpRow } kernel = kTile;
  int tile_rows = 16;        // kTile: rows/block (<= 32); kWarpGroup: rows/warp (<= 8); kWarpRow: warps/block
  int sub_iters = 10;        // kTile / kWarpGroup: iterations per sub-chunk (sub_trees = sub_iters * K)
  int block_threads = 128;   // threads per block (multiple of 32)
  int stage_cols = 0;        // model features to stage when stage_rows is true
  bool stage_rows = true;
  bool compact = false;      // walk CompactSlot layout when the model fits it
  size_t warp_smem_bytes = 0;  // kWarpGroup: per-warp SMEM stride (16-byte aligned)
  size_t shared_bytes = 0;   // dynamic shared memory bytes for the launch
};

/*! \brief in-place device-side output conversion for built-in objectives (cuda_predictor.cu) */
void LaunchConvertOutputKernel(double* out, int64_t num_row, int num_output,
                               const Boosting::OutputConversion& conv, cudaStream_t stream);

/*!
 * \brief Convert row-major ordinal_cdf raw scores [num_row][num_output] to tail probabilities and reduce each row
 *        to its expected value [num_row] on device (fuses into registers when num_output <= 64). May overwrite raw
 *        in place when num_output > 64.
 */
void LaunchConvertOrdinalCDFToMeanKernel(double* raw, int64_t num_row, int num_output, int num_lower,
                                         double avg_div, const double* coef, double center, double* out_mean,
                                         cudaStream_t stream);

/*! \brief Reduce row-major ordinal_cdf tail probabilities [num_row][num_output] to expected values [num_row]. */
void LaunchOrdinalExpectedValueKernel(const double* probabilities, int64_t num_row, int num_output,
                                      const double* coef, double center, double* out_mean, cudaStream_t stream);

/*! \brief Set *invalid to 1 if any offset is non-finite or any exposure is non-positive (cuda_predictor.cu) */
void LaunchValidateOffsetKernel(const double* offset, int64_t num_offset, bool is_exposure, int* invalid,
                                cudaStream_t stream);

/*!
 * \brief out = score / divisor + offset (or the logarithm of an exposure), with one offset or one per row. With
 *        from_prediction the scores are predictions that `conv` converts to a margin first, and back afterwards if
 *        convert_back is set (cuda_predictor.cu)
 */
void LaunchApplyOffsetKernel(const double* scores, int64_t num_row, int num_output, double divisor,
                             const double* offset, bool offset_per_row, bool is_exposure, bool from_prediction,
                             bool convert_back, const ScalarOutputConversion& conv, double* out,
                             cudaStream_t stream);

/*! \brief composite-boosting device helper kernels (cuda_predictor.cu) */
void LaunchFillDoubleKernel(double* out, int64_t n, double value, cudaStream_t stream);
void LaunchAddClippedScaledKernel(double* acc, const double* term, int64_t n, bool has_clip,
                                  double clip_lo, double clip_hi, double weight, bool has_acc,
                                  cudaStream_t stream);
/*! \brief Add ``weight`` times the mean combined prediction of the ``num_pairs`` model pairs of each row. */
void LaunchAddSignedMagnitudeKernel(double* acc, const double* size_raw, const double* direction_raw, int64_t n_rows,
                                    int num_pairs, double weight, double cap, bool has_acc, cudaStream_t stream);

void LaunchAddLog1pTermKernel(double* acc, const double* z_in, int64_t n_rows, double weight,
                              double smearing, double z_lo, double z_hi, bool has_acc,
                              cudaStream_t stream);
template <typename TIn>
void LaunchAssembleL2MetaKernel(const double* fam_raw, const double* weights, int k_families,
                                double l2_intercept, double sig_scale, const TIn* raw_data,
                                int32_t raw_num_col, int64_t raw_row_stride, int64_t raw_col_stride,
                                const int32_t* top_col_indices, int n_top_cols, int64_t num_row,
                                double* out_z_l1, float* out_meta_f32, cudaStream_t stream);
void LaunchCombineL2Kernel(const double* z_l1, const double* delta, int64_t num_row,
                           double sig_scale, double* out, cudaStream_t stream);
void LaunchAddScalarInterceptKernel(double* acc, int64_t n, double intercept, bool has_acc,
                                    cudaStream_t stream);
void LaunchAddClassInterceptsKernel(double* acc, const double* class_intercepts, int64_t num_row,
                                    int num_class, bool has_acc, cudaStream_t stream);
/*! \brief InputContribMap::AddFolded for every row and output: out += weight * (contrib, folded onto the inputs) */
void LaunchFoldContribKernel(const double* contrib, int32_t num_model_features, int32_t num_input_features,
                             const int64_t* offsets, const int32_t* cols, const double* shares, double weight,
                             int64_t num_row, int num_class, double* out, cudaStream_t stream);
/*! \brief In-place identity-map scaling matching InputContribMap::AddFolded when no pools or column_sources apply */
void LaunchScaleContribInPlaceKernel(double* contrib, int32_t num_features, double weight,
                                     int64_t num_row, int num_class, cudaStream_t stream);
void LaunchDivDoubleKernel(double* out, int64_t n, double denom, cudaStream_t stream);
template <typename TIn>
void LaunchGatherFloatColsKernel(const TIn* raw_data, int32_t raw_num_col, int64_t raw_row_stride,
                                 int64_t raw_col_stride, const int32_t* col_indices, int32_t num_cols,
                                 int64_t num_row, float* out_f32, cudaStream_t stream);
template <typename TIn>
void LaunchGatherCatColsKernel(const TIn* raw_data, int32_t raw_num_col, int64_t raw_row_stride,
                               int64_t raw_col_stride, const int32_t* col_indices, int32_t num_cols,
                               int64_t num_row, int32_t* out_i32, cudaStream_t stream);
template <typename TIn>
void LaunchCopyPadMatrixKernel(const TIn* src, int64_t num_row, int32_t src_cols, int64_t src_row_stride,
                               int64_t src_col_stride, int32_t dst_cols, TIn* dst_row_major, cudaStream_t stream);
template <typename TIn>
void LaunchPredictRFFKernel(const TIn* raw_data, int32_t raw_num_col, int64_t raw_row_stride, int64_t raw_col_stride,
                            const int32_t* col_indices, int32_t D, int32_t K, int32_t C, const double* mu,
                            const double* inv_sd, const double* W, const double* b, const double* weights,
                            double scale_rff, double intercept, double rff_weight, bool has_acc, int64_t num_row,
                            double* acc, cudaStream_t stream);

/*! \brief GPU-native CSR scatter, direct CSR evaluation, and Arrow column unpack kernels (cuda_predictor_sparse.cu) */
enum class CUDAArrowColType : int32_t {
  kInt8 = 0,
  kInt16 = 1,
  kInt32 = 2,
  kInt64 = 3,
  kUInt8 = 4,
  kUInt16 = 5,
  kUInt32 = 6,
  kUInt64 = 7,
  kFloat32 = 8,
  kFloat64 = 9,
  kBool = 10,
};

struct CUDAArrowColumnInput {
  CUDAArrowColType type = CUDAArrowColType::kFloat64;
  const void* data = nullptr;
  const uint8_t* validity = nullptr;
  int64_t offset = 0;
};

struct CUDAArrowChunkInput {
  int64_t length = 0;
  int64_t row_offset = 0;
  std::vector<CUDAArrowColumnInput> columns;
};

struct CUDACSRPredictRequest {
  const void* indptr = nullptr;
  int indptr_type = 0;          // C_API_DTYPE_INT32 or C_API_DTYPE_INT64
  const int32_t* indices = nullptr;
  const void* data = nullptr;
  int data_type = 0;            // C_API_DTYPE_FLOAT32 or C_API_DTYPE_FLOAT64
  int64_t num_row = 0;
  int32_t num_col = 0;
  int64_t nelem = 0;
  int predict_type = 0;
  int device_id = -1;
  bool deterministic = false;
  bool ordinal_mean = false;
  bool fold_contrib_to_input = false;
  const int32_t* column_sources = nullptr;
  int32_t num_source_columns = 0;
  EarlyStopConfig early_stop;
  void* out = nullptr;
};

struct CUDAArrowPredictRequest {
  const std::vector<CUDAArrowChunkInput>* chunks = nullptr;
  int64_t total_rows = 0;
  int32_t num_col = 0;
  int predict_type = 0;
  int device_id = -1;
  bool deterministic = false;
  bool ordinal_mean = false;
  bool fold_contrib_to_input = false;
  const int32_t* column_sources = nullptr;
  int32_t num_source_columns = 0;
  EarlyStopConfig early_stop;
  void* out = nullptr;
};

template <typename PtrT, typename TIn>
void LaunchScatterCSRToDenseKernel(const PtrT* d_indptr, int64_t base_offset, const int32_t* d_indices,
                                   const TIn* d_data, int64_t num_row, int32_t num_col, TIn* d_dense,
                                   cudaStream_t stream);

template <typename TIn, typename TThr>
void LaunchPredictCSRDirectKernel(const DeviceForestView<TThr>& forest, const int64_t* d_indptr,
                                  const int32_t* d_indices, const TIn* d_data, int64_t num_row,
                                  int tree_begin, int num_iteration, int num_tree_per_iteration,
                                  int num_output, int predict_type, bool vector_leaf, bool deterministic,
                                  const EarlyStopConfig& early_stop, const ScalarOutputConversion& conv,
                                  void* out, cudaStream_t stream);

template <typename TOut>
void LaunchUnpackArrowColumnKernel(const void* d_raw, const uint8_t* d_valid, CUDAArrowColType col_type,
                                   int32_t data_bit_offset, int32_t valid_bit_offset, int64_t num_row,
                                   TOut* d_out_col, cudaStream_t stream);

/*! \brief in-place cumulative prefix sum over K virtual ensemble segments stored as [K][num_row][num_output] */
void LaunchVirtualEnsemblePrefixSumKernel(double* segments, int64_t num_row, int num_members,
                                          int num_output, cudaStream_t stream);

/*! \brief transpose virtual ensemble members from [K][num_row][num_output] to [num_row][K][num_output] */
void LaunchVirtualEnsembleTransposeKernel(const double* members_kmc, double* out_rmc,
                                          int64_t num_row, int num_members, int num_output,
                                          cudaStream_t stream);

/*! \brief reduce virtual ensemble members [K][num_row][num_output] into [num_row][out_width] uncertainty summary */
void LaunchVirtualEnsembleUncertaintyKernel(const double* members_kmc, double* out,
                                            int64_t num_row, int num_members, int num_output,
                                            Boosting::VirtualUncertaintyKind kind,
                                            cudaStream_t stream);

/*! \brief propagate PGBM (mean, var) in exact tree order from [num_row][num_trees] leaf indices */
void LaunchPGBMPropagateKernel(const int32_t* leaf_indices,
                               const int64_t* leaf_offsets,
                               const double* leaf_values,
                               const double* leaf_vars,
                               int64_t num_row,
                               int num_trees,
                               double tree_correlation,
                               double init_var,
                               const Boosting::OutputConversion& conv,
                               double* out_mean_var,
                               cudaStream_t stream);

/*! \brief launchers (cuda_predictor*.cu); out is row-major [num_row][num_output] doubles */
template <typename TIn, typename TThr>
void LaunchPredictRawKernel(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                            int num_iteration, int num_tree_per_iteration, int num_output,
                            const PredictPlan& plan, const ScalarOutputConversion& conv, double* out,
                            cudaStream_t stream);

template <typename TIn, typename TThr>
void LaunchPredictEarlyStopKernel(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                                  int num_iteration, int num_tree_per_iteration, const EarlyStopPlan& plan,
                                  const EarlyStopConfig& early_stop, const ScalarOutputConversion& conv, double* out,
                                  cudaStream_t stream);

template <typename TIn, typename TThr>
void LaunchPredictVectorKernel(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                               int num_tree, int num_output, int sms, size_t max_shared,
                               const EarlyStopConfig& early_stop, double* out, cudaStream_t stream);

/*!
 * \brief One model's prediction in a batched launch (LaunchPredictPairwiseJobs): the default mode on rows of its own,
 *        over its own iteration range, with its own plan; the job's blocks start at `block_begin` of the flattened grid
 *        and its (row, output) cells at `cell_begin` of the combine pass.
 */
template <typename T>
struct PairwiseJob {
  DeviceForestView<T> forest;
  DeviceRows<T> rows;
  int tree_begin = 0;
  int num_iteration = 0;
  int num_tree_per_iteration = 1;
  PairwisePlan plan;
  ScalarOutputConversion conv;
  double* out = nullptr;
  double* partials = nullptr;
  int64_t block_begin = 0;
  int64_t cell_begin = 0;
};

/*!
 * \brief Launches a batch of jobs that share the input type, the layout (compact when `compact`) and whether rows
 *        are staged; `device_jobs` is the jobs' table in device memory (block_begin and cell_begin filled, ascending),
 *        `jobs` the same `num_jobs` entries on the host. Each job's result equals its own
 *        LaunchPredictPairwiseKernel's.
 */
template <typename T>
void LaunchPredictPairwiseJobs(const PairwiseJob<T>* jobs, int num_jobs, const PairwiseJob<T>* device_jobs,
                               bool has_categorical, bool compact, bool stage, size_t shared_bytes,
                               cudaStream_t stream);

/*!
 * \brief the default mode's launcher (scalar leaves): out is row-major [num_row][num_tree_per_iteration] doubles;
 *        `partials` holds plan.num_spans * num_row * num_tree_per_iteration doubles when plan.num_spans > 1
 */
template <typename TIn, typename TThr>
void LaunchPredictPairwiseKernel(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                                 int num_iteration, int num_tree_per_iteration, const PairwisePlan& plan,
                                 const ScalarOutputConversion& conv, double* out, double* partials,
                                 cudaStream_t stream);
size_t PairwiseSharedBytes(const PairwisePlan& plan, int num_col, size_t input_elem);

/*!
 * \brief 2D (row_tile, tree_tile) tiling plan for LaunchPredictLeafKernel.
 *        Each block owns `tile_rows` rows and a contiguous span of `span_trees` trees, processing
 *        them in chunks of `tile_trees` through a padded shared-memory transpose buffer so global
 *        int32 stores are coalesced across consecutive trees within each row.
 */
struct LeafPlan {
  int tile_rows = 32;        // power of 2 in {1, 2, 4, 8, 16, 32}
  int tile_trees = 64;       // multiple of 32 (32 or 64)
  int span_trees = 64;       // trees handled by one block (multiple of tile_trees)
  int num_tree_spans = 1;    // gridDim.y
  int block_threads = 256;   // multiple of 32, >= tile_rows
  int stage_cols = 0;        // features to stage into shared memory (all split features are < stage_cols)
  bool stage_rows = true;    // stage rows into shared memory vs read via GlobalRow
  uint8_t tile_rows_shift = 5;
  FastDiv32 stage_cols_div;
};

/*! \brief out is row-major [num_row][num_tree] int32 leaf indices of the trees [tree_begin, tree_begin + num_tree) */
template <typename TIn, typename TThr>
void LaunchPredictLeafKernel(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                             int num_tree, const LeafPlan& plan, int32_t* out, cudaStream_t stream);
size_t LeafSharedBytes(const LeafPlan& plan, size_t input_elem);

/*! \brief launch plan for Quadrature-TreeSHAP PredictContrib / PredictInteractions kernels */
struct ContribPlan {
  int block_threads = 32;        // threads per block (one warp: 32)
  bool smem_path = false;        // DFS frame + quadrature vectors live in shared memory (no global scratch needed)
  bool stage_phi = false;        // per-row first-order feature contributions staged in shared memory
  size_t shared_bytes = 0;       // dynamic shared memory bytes for the launch
  size_t max_shared_limit = 0;   // stable device dynamic shared memory ceiling for cudaFuncSetAttribute
};

/*!
 * \brief Feature contributions (Quadrature-TreeSHAP, Tree::PredictContrib) of rows [0, rows.num_row): out is row-major
 *        [num_row][num_tree_per_iteration][num_feature + 1]. Bit-identical to CPU Tree::PredictContrib.
 */
template <typename TIn, typename TThr>
void LaunchPredictContribKernel(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                                int num_iteration, int num_tree_per_iteration, int num_feature,
                                const ContribPlan& plan, double* out, void* scratch, cudaStream_t stream);

/*!
 * \brief Pairwise SHAP interaction values (Quadrature-TreeSHAP, Tree::PredictInteractions) of rows [0, rows.num_row):
 *        out is row-major [num_row][num_tree_per_iteration][num_feature + 1][num_feature + 1].
 *        Bit-identical to CPU Tree::PredictInteractions.
 */
template <typename TIn, typename TThr>
void LaunchPredictInteractionsKernel(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                                     int num_iteration, int num_tree_per_iteration, int num_feature,
                                     const ContribPlan& plan, double* out, void* scratch, cudaStream_t stream);

/*! \brief Friedman (2001) exact tree-based partial dependence (recursion method) on GPU. */
void LaunchPredictPDPRecursionKernel(const DeviceForestView<double>& forest, int tree_begin, int num_iteration,
                                     int num_tree_per_iteration, const int32_t* target_features,
                                     int num_target_features, const double* grid_values, int num_grid_points,
                                     double avg_div, double* out, cudaStream_t stream);

/*! \brief Fused zero-copy empirical partial dependence (brute method) on GPU. */
template <typename TIn>
void LaunchPredictPDPBruteKernel(const DeviceForestView<double>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                                 int num_iteration, int num_tree_per_iteration, const int32_t* target_features,
                                 int num_target_features, const double* grid_values, int num_grid_points,
                                 const double* sample_weight, bool apply_convert, bool rowwise_convert,
                                 const ScalarOutputConversion& scalar_conv, double* out, cudaStream_t stream);
size_t ContribScratchWarpBytes(int max_depth);

/*! \brief shared memory a kTileWs launch needs, and the most the device grants a block */
size_t TileWsSharedBytes(const PredictPlan& plan, int num_col, size_t input_elem, int num_tree_per_iteration);
size_t MaxSharedBytesPerBlock();

class CUDADeviceCatCTRPool;
class CUDADeviceContribMap;
class CUDADeviceFeaturePool;
class CUDADeviceObliquePool;
class CUDAPackedForest;
class CUDAPredictor;

/*! \brief One model's part of a CUDAPredictor::PredictMany request: its rows, its iteration range, its output */
struct CUDAPredictJob {
  const Boosting* boosting = nullptr;
  CUDAPredictor* predictor = nullptr;   // the booster's predictor, which keeps its packed forests
  Boosting::PredictRange range;
  const void* data = nullptr;
  int64_t num_row = 0;
  int32_t num_col = 0;
  int64_t row_stride = 0;
  int64_t col_stride = 0;
  EarlyStopConfig early_stop;
  void* out = nullptr;                  // doubles [num_row][num_output], where the input is (host or device)
};

/*! \brief A request to CUDAPredictor::Predict */
struct CUDAPredictRequest {
  const void* data = nullptr;
  int data_type = 0;            // C_API_DTYPE_FLOAT32 or C_API_DTYPE_FLOAT64
  int64_t num_row = 0;
  int32_t num_col = 0;
  int64_t row_stride = 0;       // in elements; host inputs must be C or F contiguous
  int64_t col_stride = 0;
  bool on_device = false;       // data and out are device pointers (else host pointers)
  bool out_on_device = false;   // when !on_device, write raw scores, leaf indices, or folded contribs directly to a device pointer
  bool out_on_host = false;     // when on_device && fold_contrib_to_input, copy folded contribs directly to host out
  int predict_type = 0;         // C_API_PREDICT_NORMAL, _RAW_SCORE or _LEAF_INDEX
  int device_id = -1;           // host inputs: the device to use (-1: the current device)
  cudaStream_t stream = nullptr;  // device inputs: the stream the input was written on
  bool deterministic = false;   // raw scores: sum in tree order (bit-identical to the CPU), else the pairwise sum
  bool snap_zero = true;        // snap |x| <= 1e-35f to 0.0 (true for dense matrices, false for CSR/Arrow)
  bool ordinal_mean = false;    // when predict_type == NORMAL on ordinal_cdf, reduce each chunk to E[y|x] on device
  bool fold_contrib_to_input = false;  // C_API_PREDICT_CONTRIB: fold internal features to input columns + RF/temp scale on GPU
  const int32_t* column_sources = nullptr;  // optional [expected_input_cols * 2], as FLC_BoosterContribToInput
  int32_t num_source_columns = 0;           // number of columns column_sources refers to
  std::shared_ptr<const CUDADeviceContribMap> prebuilt_contrib_map;  // optional pre-uploaded map reused across outer chunks
  EarlyStopConfig early_stop;
  void* out = nullptr;          // doubles [num_row][num_output], [num_row] for ordinal_mean, or int32 [num_row][num_tree]
};

/*! \brief Sparse contribution output from CUDAPredictor::PredictCSRSparseContrib */
struct CUDASparseContribResult {
  int64_t num_row = 0;
  int64_t num_col_out = 0;      // num_feature + 1
  int num_matrices = 1;
  std::vector<int64_t> indptr;  // [(num_row + 1) * num_matrices] per-matrix CSR indptr (or CSC colptr)
  std::vector<int32_t> indices;
  std::vector<double> data;
};

/*!
 * \brief The predictor a Booster keeps: packs the model once per (device, threshold precision) and evaluates any
 *        iteration range from that one copy. Invalidate() must be called whenever the model changes.
 */
class CUDAPredictor {
 public:
  CUDAPredictor();
  ~CUDAPredictor();
  void Predict(const Boosting* boosting, const Boosting::PredictRange& range, const CUDAPredictRequest& request,
               CUDAPredictStats* stats);
  void PredictCSR(const Boosting* boosting, const Boosting::PredictRange& range, const CUDACSRPredictRequest& request,
                  CUDAPredictStats* stats);
  void PredictCSRSparseContrib(const Boosting* boosting, const Boosting::PredictRange& range,
                               const CUDACSRPredictRequest& request, bool out_csc,
                               CUDASparseContribResult* out_sparse, CUDAPredictStats* stats);
  void PredictArrow(const Boosting* boosting, const Boosting::PredictRange& range,
                    const CUDAArrowPredictRequest& request, CUDAPredictStats* stats);
  void PredictVirtualEnsemble(const Boosting* boosting, const std::vector<int>& endpoints,
                              int ve_predict_type, bool raw_score,
                              const CUDAPredictRequest& request, CUDAPredictStats* stats);
  void PredictPGBM(const Boosting* boosting, const Boosting::PredictRange& range,
                   double tree_correlation, double init_var, bool raw_score,
                   const CUDAPredictRequest& request, CUDAPredictStats* stats);
  void PartialDependence(const Boosting* boosting, const Boosting::PredictRange& range,
                         const int32_t* target_features, int32_t num_target_features,
                         const double* grid_values, int32_t num_grid_points,
                         const void* data, int data_type, int64_t num_row, int32_t num_col,
                         int64_t row_stride, int64_t col_stride,
                         const double* sample_weight, int method, bool raw_score,
                         int device_id, double* out);
  void Invalidate();
  /*!
   * \brief whether a packed copy of the model is kept for `device_id` (-1: the current device), in any layout; false
   *        without touching the device when nothing is packed, and false (error cleared) when it cannot be resolved
   */
  bool HasForest(int device_id);
  /*!
   * \brief free memory of `device_id` (-1: the current device), in bytes; -1, never fatal, when it cannot be queried
   *        (the runtime's last error is cleared)
   */
  static int64_t FreeDeviceBytes(int device_id);
  /*!
   * \brief Several models' normal or raw-score predictions in a few launches. `common` gives what every job shares:
   *        data_type, on_device (device inputs on one device), stream, predict_type, device_id and deterministic.
   *        The default mode batches every job whose model has scalar leaves and no linear leaves into launches of the
   *        pairwise kernel (each job keeps its own plan, so its result equals its own Predict's); every other job,
   *        and every job of the deterministic mode, runs through Predict one after the other.
   */
  static void PredictMany(const std::vector<CUDAPredictJob>& jobs, const CUDAPredictRequest& common,
                          CUDAPredictStats* stats);
  /*! \brief Add an offset to device raw scores with `num_output` values per row and convert them, on their device */
  static void ApplyOffset(const Boosting* boosting, const Boosting::PredictRange& range, int num_output,
                          const OffsetRequest& request);
  /*! \brief a call's device scratch (the default mode's span sums): kept per device across calls, one call at a time */
  class Scratch;

 private:
  /*!
   * \brief Feature contributions of a composite: the submodels' contributions, folded onto the input columns and added
   *        on the GPU as CompositeBoosting::PredictContribInRange does on the CPU
   */
  void PredictCompositeContrib(const Boosting* boosting, const CUDAPredictRequest& request, int device_id,
                               CUDAPredictStats* stats);
  void PredictComposite(const Boosting* boosting, const Boosting::PredictRange& range,
                        const CUDAPredictRequest& request, CUDAPredictStats* stats);
  CUDAPredictor* GetSubPredictor(const Boosting* sub);
  std::shared_ptr<const CUDAPackedForest> GetForest(const Boosting* boosting, int device_id, bool double_thresholds,
                                                    bool compact);
  std::shared_ptr<const CUDADeviceCatCTRPool> GetCatCTRPool(const Boosting* boosting, int device_id);
  std::shared_ptr<const CUDADeviceContribMap> GetContribMap(const Boosting* boosting, int device_id);
  std::shared_ptr<const CUDADeviceFeaturePool> GetFeaturePool(const Boosting* boosting, int device_id);
  std::shared_ptr<const CUDADeviceObliquePool> GetObliquePool(const Boosting* boosting, int device_id);
  std::mutex mutex_;
  // (device, double thresholds, compact layout)
  std::map<std::tuple<int, bool, bool>, std::shared_ptr<const CUDAPackedForest>> forests_;
  // sub-booster -> child predictor for CompositeBoosting sub-models
  std::map<const Boosting*, std::unique_ptr<CUDAPredictor>> sub_predictors_;
  // device -> cached device-resident copy of boosting's EmbeddedCatCTRPool
  std::map<int, std::shared_ptr<const CUDADeviceCatCTRPool>> cat_ctr_pools_;
  // device -> cached device-resident default InputContribMap (when column_sources == nullptr)
  std::map<int, std::shared_ptr<const CUDADeviceContribMap>> contrib_maps_;
  // device -> cached device-resident copy of boosting's EmbeddedFeaturePool
  std::map<int, std::shared_ptr<const CUDADeviceFeaturePool>> feature_pools_;
  // device -> cached device-resident copy of boosting's EmbeddedObliquePool
  std::map<int, std::shared_ptr<const CUDADeviceObliquePool>> oblique_pools_;
  std::mutex scratch_mutex_;
  // (device, stream lane, use): 0=pairwise span sums, 1=host input chunk, 2=host output chunk,
  // 3=TreeSHAP scratch, 4=augmented oblique input chunk, 5=augmented CatCTR input chunk,
  // 6=augmented FeaturePool input chunk, 7=VE/PGBM temp, 10=unfolded TreeSHAP chunk,
  // 11=device-input folded contrib host-staging chunk
  std::map<std::tuple<int, int, int>, std::unique_ptr<CUDAVector<char>>> scratch_;
  std::map<std::pair<int, int>, cudaStream_t> streams_;   // (device, lane): the chunk streams of host inputs
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_BOOSTING_CUDA_CUDA_PREDICTOR_HPP_
