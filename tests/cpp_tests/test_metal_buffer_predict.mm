/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#ifdef USE_METAL

#import <Metal/Metal.h>
#include <Falcata/c_api.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../../src/boosting/metal/metal_boosting_ops.hpp"
#include "../../src/metal/metal_context.hpp"

namespace {

struct ScopedDataset {
  DatasetHandle handle = nullptr;
  ~ScopedDataset() {
    if (handle != nullptr) {
      FLC_DatasetFree(handle);
    }
  }
};

struct ScopedBooster {
  BoosterHandle handle = nullptr;
  ~ScopedBooster() {
    if (handle != nullptr) {
      FLC_BoosterFree(handle);
    }
  }
};

void TrainBooster(int32_t nrow, int32_t ncol, int rounds, const char* params, bool multiclass, ScopedBooster* out) {
  std::vector<float> X(static_cast<size_t>(nrow) * ncol);
  std::vector<float> y(static_cast<size_t>(nrow));
  for (int32_t i = 0; i < nrow; ++i) {
    float s = 0.0f;
    for (int32_t j = 0; j < ncol; ++j) {
      const float v = std::sin(0.37f * static_cast<float>(i) + 1.19f * static_cast<float>(j));
      X[static_cast<size_t>(i) * ncol + j] = v;
      s += (j % 2 == 0 ? 1.0f : -0.5f) * v;
    }
    y[static_cast<size_t>(i)] = multiclass ? static_cast<float>(i % 4) : s;
  }

  ScopedDataset ds;
  ASSERT_EQ(FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, "verbose=-1 max_bin=63", nullptr,
                                     &ds.handle),
            0);
  ASSERT_EQ(FLC_DatasetSetField(ds.handle, "label", y.data(), nrow, C_API_DTYPE_FLOAT32), 0);
  ASSERT_EQ(FLC_BoosterCreate(ds.handle, params, &out->handle), 0);
  int is_finished = 0;
  for (int r = 0; r < rounds; ++r) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(out->handle, &is_finished), 0);
  }
}

id<MTLBuffer> UploadPrivate(id<MTLDevice> dev, id<MTLCommandQueue> queue, const void* src, size_t bytes) {
  id<MTLBuffer> stage = [dev newBufferWithBytes:src length:bytes options:MTLResourceStorageModeShared];
  id<MTLBuffer> priv = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
  [blit copyFromBuffer:stage sourceOffset:0 toBuffer:priv destinationOffset:0 size:bytes];
  [blit endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  return priv;
}

void DownloadPrivate(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLBuffer> priv, size_t offset, size_t bytes,
                     void* dst) {
  id<MTLBuffer> stage = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
  [blit copyFromBuffer:priv sourceOffset:offset toBuffer:stage destinationOffset:0 size:bytes];
  [blit endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  std::memcpy(dst, [stage contents], bytes);
}

}  // namespace

TEST(MetalBufferPredict, ZeroCopySharedPrivateAndOffsets) {
  if (!Falcata::metal::HasMetalDevice()) {
    GTEST_SKIP() << "No Apple Silicon Metal GPU attached to this host";
  }

  @autoreleasepool {
    auto& ctx = Falcata::metal::MetalContext::Instance();
    ASSERT_TRUE(ctx.IsAvailable());
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();

    constexpr int32_t kTrainRows = 512;
    constexpr int32_t kEvalRows = 256;
    constexpr int32_t kCols = 12;
    constexpr int kRounds = 40;

    ScopedBooster reg_bst;
    TrainBooster(kTrainRows, kCols, kRounds,
                 "objective=regression num_leaves=15 max_depth=6 learning_rate=0.1 verbose=-1 num_threads=2",
                 false, &reg_bst);

    // Build padded input so we test non-zero byte offsets (simulating sliced MPS tensors).
    constexpr int32_t kPadRows = 3;
    std::vector<float> X_padded(static_cast<size_t>(kEvalRows + kPadRows) * kCols, 99.0f);
    for (int32_t i = 0; i < kEvalRows; ++i) {
      for (int32_t j = 0; j < kCols; ++j) {
        X_padded[static_cast<size_t>(i + kPadRows) * kCols + j] =
            std::cos(0.29f * static_cast<float>(i) - 0.83f * static_cast<float>(j));
      }
    }
    const float* X_eval = X_padded.data() + static_cast<size_t>(kPadRows) * kCols;
    const int64_t in_byte_off = static_cast<int64_t>(static_cast<size_t>(kPadRows) * kCols * sizeof(float));

    // CPU reference predictions.
    std::vector<double> cpu_norm(kEvalRows, 0.0);
    int64_t cpu_len = 0;
    ASSERT_EQ(FLC_BoosterPredictForMat(reg_bst.handle, X_eval, C_API_DTYPE_FLOAT32, kEvalRows, kCols, 1,
                                       C_API_PREDICT_NORMAL, 0, -1, "num_threads=2", &cpu_len, cpu_norm.data()),
              0);
    ASSERT_EQ(cpu_len, kEvalRows);

    std::vector<double> cpu_leaf(static_cast<size_t>(kEvalRows) * kRounds, 0.0);
    ASSERT_EQ(FLC_BoosterPredictForMat(reg_bst.handle, X_eval, C_API_DTYPE_FLOAT32, kEvalRows, kCols, 1,
                                       C_API_PREDICT_LEAF_INDEX, 0, -1, "num_threads=2", &cpu_len, cpu_leaf.data()),
              0);

    std::vector<double> cpu_shap(static_cast<size_t>(kEvalRows) * (kCols + 1), 0.0);
    ASSERT_EQ(FLC_BoosterPredictForMat(reg_bst.handle, X_eval, C_API_DTYPE_FLOAT32, kEvalRows, kCols, 1,
                                       C_API_PREDICT_CONTRIB, 0, -1, "num_threads=2", &cpu_len, cpu_shap.data()),
              0);

    id<MTLBuffer> shared_in = [dev newBufferWithBytes:X_padded.data()
                                               length:X_padded.size() * sizeof(float)
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> priv_in = UploadPrivate(dev, queue, X_padded.data(), X_padded.size() * sizeof(float));

    // 1. Shared MTLBuffer -> Shared MTLBuffer (f64 deterministic, bit-exact, non-zero offsets).
    constexpr int64_t kOutPadElems = 5;
    id<MTLBuffer> shared_out_f64 = [dev newBufferWithLength:(kEvalRows + kOutPadElems) * sizeof(double)
                                                    options:MTLResourceStorageModeShared];
    int64_t out_len = 0;
    ASSERT_EQ(FLC_BoosterPredictForMTLBuffer(
                  reg_bst.handle, (__bridge void*)shared_in, in_byte_off, C_API_DTYPE_FLOAT32, kEvalRows, kCols, 1,
                  C_API_PREDICT_NORMAL, 0, -1, "deterministic=true num_threads=2", (__bridge void*)shared_out_f64,
                  kOutPadElems * static_cast<int64_t>(sizeof(double)), C_API_DTYPE_FLOAT64, &out_len, nullptr),
              0);
    ASSERT_EQ(out_len, kEvalRows);
    const double* got_f64 = reinterpret_cast<const double*>([shared_out_f64 contents]) + kOutPadElems;
    for (int32_t i = 0; i < kEvalRows; ++i) {
      EXPECT_DOUBLE_EQ(got_f64[i], cpu_norm[i]);
    }

    // 2. Private MTLBuffer -> Private MTLBuffer (f32 output, PyTorch MPS path).
    id<MTLBuffer> priv_out_f32 = [dev newBufferWithLength:(kEvalRows + kOutPadElems) * sizeof(float)
                                                  options:MTLResourceStorageModePrivate];
    ASSERT_EQ(FLC_BoosterPredictForMTLBuffer(
                  reg_bst.handle, (__bridge void*)priv_in, in_byte_off, C_API_DTYPE_FLOAT32, kEvalRows, kCols, 1,
                  C_API_PREDICT_NORMAL, 0, -1, "num_threads=2", (__bridge void*)priv_out_f32,
                  kOutPadElems * static_cast<int64_t>(sizeof(float)), C_API_DTYPE_FLOAT32, &out_len, nullptr),
              0);
    ASSERT_EQ(out_len, kEvalRows);
    std::vector<float> got_f32(kEvalRows, 0.0f);
    DownloadPrivate(dev, queue, priv_out_f32, static_cast<size_t>(kOutPadElems) * sizeof(float),
                    kEvalRows * sizeof(float), got_f32.data());
    for (int32_t i = 0; i < kEvalRows; ++i) {
      EXPECT_NEAR(static_cast<double>(got_f32[i]), cpu_norm[i], 1e-4);
    }

    // 3. Private MTLBuffer -> Private MTLBuffer (int32 leaf indices).
    id<MTLBuffer> priv_out_leaf = [dev newBufferWithLength:static_cast<size_t>(kEvalRows) * kRounds * sizeof(int32_t)
                                                   options:MTLResourceStorageModePrivate];
    ASSERT_EQ(FLC_BoosterPredictForMTLBuffer(
                  reg_bst.handle, (__bridge void*)priv_in, in_byte_off, C_API_DTYPE_FLOAT32, kEvalRows, kCols, 1,
                  C_API_PREDICT_LEAF_INDEX, 0, -1, "num_threads=2", (__bridge void*)priv_out_leaf, 0,
                  C_API_DTYPE_INT32, &out_len, nullptr),
              0);
    ASSERT_EQ(out_len, static_cast<int64_t>(kEvalRows) * kRounds);
    std::vector<int32_t> got_leaf(static_cast<size_t>(kEvalRows) * kRounds, -1);
    DownloadPrivate(dev, queue, priv_out_leaf, 0, got_leaf.size() * sizeof(int32_t), got_leaf.data());
    for (size_t i = 0; i < got_leaf.size(); ++i) {
      EXPECT_EQ(got_leaf[i], static_cast<int32_t>(cpu_leaf[i]));
    }

    // 4. Shared MTLBuffer -> Host output (TreeSHAP deterministic).
    std::vector<double> got_shap(static_cast<size_t>(kEvalRows) * (kCols + 1), 0.0);
    ASSERT_EQ(FLC_BoosterPredictForMTLBuffer(
                  reg_bst.handle, (__bridge void*)shared_in, in_byte_off, C_API_DTYPE_FLOAT32, kEvalRows, kCols, 1,
                  C_API_PREDICT_CONTRIB, 0, -1, "deterministic=true num_threads=2", nullptr, 0,
                  C_API_DTYPE_FLOAT64, &out_len, got_shap.data()),
              0);
    ASSERT_EQ(out_len, static_cast<int64_t>(kEvalRows) * (kCols + 1));
    for (size_t i = 0; i < got_shap.size(); ++i) {
      EXPECT_NEAR(got_shap[i], cpu_shap[i], 1e-10);
    }

    // 5. Multiclass softmax GPU-to-GPU (Private -> Private, f32 output).
    ScopedBooster mc_bst;
    TrainBooster(kTrainRows, kCols, 15,
                 "objective=multiclass num_class=4 num_leaves=15 max_depth=6 learning_rate=0.1 verbose=-1 num_threads=2",
                 true, &mc_bst);
    std::vector<double> cpu_mc(static_cast<size_t>(kEvalRows) * 4, 0.0);
    ASSERT_EQ(FLC_BoosterPredictForMat(mc_bst.handle, X_eval, C_API_DTYPE_FLOAT32, kEvalRows, kCols, 1,
                                       C_API_PREDICT_NORMAL, 0, -1, "num_threads=2", &cpu_len, cpu_mc.data()),
              0);
    id<MTLBuffer> priv_out_mc = [dev newBufferWithLength:static_cast<size_t>(kEvalRows) * 4 * sizeof(float)
                                                 options:MTLResourceStorageModePrivate];
    ASSERT_EQ(FLC_BoosterPredictForMTLBuffer(
                  mc_bst.handle, (__bridge void*)priv_in, in_byte_off, C_API_DTYPE_FLOAT32, kEvalRows, kCols, 1,
                  C_API_PREDICT_NORMAL, 0, -1, "num_threads=2", (__bridge void*)priv_out_mc, 0,
                  C_API_DTYPE_FLOAT32, &out_len, nullptr),
              0);
    ASSERT_EQ(out_len, static_cast<int64_t>(kEvalRows) * 4);
    std::vector<float> got_mc(static_cast<size_t>(kEvalRows) * 4, 0.0f);
    DownloadPrivate(dev, queue, priv_out_mc, 0, got_mc.size() * sizeof(float), got_mc.data());
    for (size_t i = 0; i < got_mc.size(); ++i) {
      EXPECT_NEAR(static_cast<double>(got_mc[i]), cpu_mc[i], 1e-5);
    }

    // 6. External MTLBuffer input + large page-aligned host output with non-page-multiple tail (524289 rows > 4 MiB)
    //    plus ignored negative out_byte_offset when out_mtl_buffer == nullptr.
    constexpr int32_t kTailRows = 524289;
    std::vector<float> X_big(static_cast<size_t>(kTailRows) * kCols, 0.25f);
    id<MTLBuffer> big_in = [dev newBufferWithBytes:X_big.data()
                                            length:X_big.size() * sizeof(float)
                                           options:MTLResourceStorageModeShared];
    void* page_aligned_out = nullptr;
    ASSERT_EQ(posix_memalign(&page_aligned_out, 16384, static_cast<size_t>(kTailRows) * sizeof(double)), 0);
    double* big_out = static_cast<double*>(page_aligned_out);
    ASSERT_EQ(FLC_BoosterPredictForMTLBuffer(
                  reg_bst.handle, (__bridge void*)big_in, 0, C_API_DTYPE_FLOAT32, kTailRows, kCols, 1,
                  C_API_PREDICT_NORMAL, 0, -1, "deterministic=true num_threads=2", nullptr, -1,
                  C_API_DTYPE_FLOAT64, &out_len, big_out),
              0);
    ASSERT_EQ(out_len, kTailRows);
    double ref_single = 0.0;
    int64_t ref_len = 0;
    ASSERT_EQ(FLC_BoosterPredictForMat(reg_bst.handle, X_big.data(), C_API_DTYPE_FLOAT32, 1, kCols, 1,
                                       C_API_PREDICT_NORMAL, 0, -1, "num_threads=1", &ref_len, &ref_single),
              0);
    EXPECT_DOUBLE_EQ(big_out[0], ref_single);
    EXPECT_DOUBLE_EQ(big_out[kTailRows - 1], ref_single);
    free(page_aligned_out);

    // 7. Exact IEEE-754 rounding in f64->f32 cast (1 + 2^-24 + 2^-52 must round up, subnormal 2^-130 preserved).
    const char* round_model =
        "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\nmax_feature_idx=0\n"
        "objective=regression\nfeature_names=f0\nfeature_infos=[-1:1]\ntree_sizes=200\n\n"
        "Tree=0\nnum_leaves=2\nnum_cat=0\nsplit_feature=0\nsplit_gain=1\nthreshold=0\ndecision_type=2\n"
        "left_child=-1\nright_child=-2\n"
        "leaf_value=1.00000005960464499744 7.346839692639297e-40\n"
        "leaf_weight=1 1\nleaf_count=1 1\ninternal_value=0\ninternal_weight=2\ninternal_count=2\n"
        "is_linear=0\nshrinkage=1\n\nend of trees\n";
    ScopedBooster round_bst;
    int round_iters = 0;
    ASSERT_EQ(FLC_BoosterLoadModelFromString(round_model, &round_iters, &round_bst.handle), 0);
    float rx[2] = {-1.0f, 1.0f};
    id<MTLBuffer> rx_buf = [dev newBufferWithBytes:rx length:sizeof(rx) options:MTLResourceStorageModeShared];
    id<MTLBuffer> ro_buf = [dev newBufferWithLength:2 * sizeof(float) options:MTLResourceStorageModeShared];
    ASSERT_EQ(FLC_BoosterPredictForMTLBuffer(
                  round_bst.handle, (__bridge void*)rx_buf, 0, C_API_DTYPE_FLOAT32, 2, 1, 1,
                  C_API_PREDICT_RAW_SCORE, 0, -1, "deterministic=true num_threads=1", (__bridge void*)ro_buf, 0,
                  C_API_DTYPE_FLOAT32, &out_len, nullptr),
              0);
    const float* got_r = reinterpret_cast<const float*>([ro_buf contents]);
    EXPECT_EQ(got_r[0], static_cast<float>(1.0 + std::ldexp(1.0, -24) + std::ldexp(1.0, -52)));
    EXPECT_EQ(got_r[1], static_cast<float>(std::ldexp(1.0, -130)));

    // 8. Validation errors return -1 cleanly (null, both out, int32 non-leaf, overlapping in/out).
    EXPECT_EQ(FLC_BoosterPredictForMTLBuffer(
                  reg_bst.handle, nullptr, 0, C_API_DTYPE_FLOAT32, kEvalRows, kCols, 1,
                  C_API_PREDICT_NORMAL, 0, -1, "", (__bridge void*)shared_out_f64, 0,
                  C_API_DTYPE_FLOAT64, &out_len, nullptr),
              -1);
    EXPECT_EQ(FLC_BoosterPredictForMTLBuffer(
                  reg_bst.handle, (__bridge void*)shared_in, in_byte_off, C_API_DTYPE_FLOAT32, kEvalRows, kCols, 1,
                  C_API_PREDICT_NORMAL, 0, -1, "", (__bridge void*)shared_out_f64, 0,
                  C_API_DTYPE_FLOAT64, &out_len, got_shap.data()),
              -1);
    EXPECT_EQ(FLC_BoosterPredictForMTLBuffer(
                  reg_bst.handle, (__bridge void*)shared_in, in_byte_off, C_API_DTYPE_FLOAT32, kEvalRows, kCols, 1,
                  C_API_PREDICT_NORMAL, 0, -1, "", (__bridge void*)shared_out_f64, 0,
                  C_API_DTYPE_INT32, &out_len, nullptr),
              -1);
    EXPECT_EQ(FLC_BoosterPredictForMTLBuffer(
                  reg_bst.handle, (__bridge void*)shared_in, in_byte_off, C_API_DTYPE_FLOAT32, kEvalRows, kCols, 1,
                  C_API_PREDICT_NORMAL, 0, -1, "", (__bridge void*)shared_in, in_byte_off,
                  C_API_DTYPE_FLOAT64, &out_len, nullptr),
              -1);
  }
}

TEST(MetalBoostingOps, ZeroCopyLangevinAndCoxCacheIsolation) {
  if (!Falcata::metal::HasMetalDevice()) {
    GTEST_SKIP() << "No Apple Silicon Metal GPU attached to this host";
  }

  // 1. Verify MetalSharedScoreBuffer hits zero-copy in-place Langevin for non-page-multiple size.
  constexpr int32_t kLangRows = 70003;  // 280,012 bytes (not a multiple of 16 KiB)
  Falcata::metal::MetalSharedScoreBuffer shared_grad;
  ASSERT_TRUE(shared_grad.Resize(kLangRows));
  std::vector<float> staged_grad(kLangRows, 1.25f);
  for (int32_t i = 0; i < kLangRows; ++i) {
    shared_grad.data()[i] = 1.25f;
  }
  const uint64_t zc_before = Falcata::metal::MetalBoostingOpsGetZeroCopyLangevinCount();
  ASSERT_TRUE(Falcata::metal::MetalLangevinAddNoise(kLangRows, 1, 0.2, 3, 42u, nullptr, shared_grad.data()));
  const uint64_t zc_after_shared = Falcata::metal::MetalBoostingOpsGetZeroCopyLangevinCount();
  EXPECT_EQ(zc_after_shared, zc_before + 1);

  // Staged (non-shared, non-page-multiple) caller produces identical noise without incrementing zero-copy count.
  ASSERT_TRUE(Falcata::metal::MetalLangevinAddNoise(kLangRows, 1, 0.2, 3, 42u, nullptr, staged_grad.data()));
  EXPECT_EQ(Falcata::metal::MetalBoostingOpsGetZeroCopyLangevinCount(), zc_after_shared);
  for (int32_t i = 0; i < kLangRows; i += 97) {
    EXPECT_FLOAT_EQ(shared_grad.data()[i], staged_grad[i]);
  }

  // 2. Verify Cox table cache uploads once per unique cache_id with zero eviction across alternating calls.
  constexpr int32_t kCoxRows = 16384;
  std::vector<double> scores(kCoxRows, 0.0);
  std::vector<int32_t> sort_order(kCoxRows);
  std::vector<int32_t> tie_first(kCoxRows);
  std::vector<int32_t> tie_last(kCoxRows);
  std::vector<double> sorted_w(kCoxRows, 1.0);
  std::vector<double> sorted_ev_w(kCoxRows, 1.0);
  for (int32_t i = 0; i < kCoxRows; ++i) {
    scores[i] = 0.01 * std::sin(static_cast<double>(i));
    sort_order[i] = i;
    tie_first[i] = i;
    tie_last[i] = i;
    sorted_ev_w[i] = (i % 3 == 0) ? 1.0 : 0.0;
  }
  Falcata::metal::MetalSharedScoreBuffer g_buf, h_buf;
  ASSERT_TRUE(g_buf.Resize(kCoxRows));
  ASSERT_TRUE(h_buf.Resize(kCoxRows));

  const uint64_t id_obj = Falcata::metal::MetalCoxAllocateCacheId();
  const uint64_t id_val = Falcata::metal::MetalCoxAllocateCacheId();
  const uint64_t up_before = Falcata::metal::MetalBoostingOpsGetCoxUploadCount();
  bool has_nf = false;
  double nll = 0.0;
  ASSERT_TRUE(Falcata::metal::MetalSurvivalCoxGetGradients(
      id_obj, kCoxRows, scores.data(), nullptr, sort_order.data(), tie_first.data(), tie_last.data(),
      sorted_w.data(), sorted_ev_w.data(), g_buf.data(), h_buf.data(), &has_nf));
  EXPECT_FALSE(has_nf);
  ASSERT_TRUE(Falcata::metal::MetalSurvivalCoxNLL(
      id_val, kCoxRows, scores.data(), nullptr, sort_order.data(), tie_first.data(),
      sorted_w.data(), sorted_ev_w.data(), &nll, &has_nf));
  EXPECT_FALSE(has_nf);
  EXPECT_EQ(Falcata::metal::MetalBoostingOpsGetCoxUploadCount(), up_before + 2);

  // Alternating calls on id_obj and id_val must incur zero additional table uploads.
  for (int it = 0; it < 3; ++it) {
    ASSERT_TRUE(Falcata::metal::MetalSurvivalCoxGetGradients(
        id_obj, kCoxRows, scores.data(), nullptr, sort_order.data(), tie_first.data(), tie_last.data(),
        sorted_w.data(), sorted_ev_w.data(), g_buf.data(), h_buf.data(), &has_nf));
    ASSERT_TRUE(Falcata::metal::MetalSurvivalCoxNLL(
        id_val, kCoxRows, scores.data(), nullptr, sort_order.data(), tie_first.data(),
        sorted_w.data(), sorted_ev_w.data(), &nll, &has_nf));
  }
  EXPECT_EQ(Falcata::metal::MetalBoostingOpsGetCoxUploadCount(), up_before + 2);

  Falcata::metal::MetalCoxReleaseCache(id_obj);
  Falcata::metal::MetalCoxReleaseCache(id_val);
}

#endif  // USE_METAL
