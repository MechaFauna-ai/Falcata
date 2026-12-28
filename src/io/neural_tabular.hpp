/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_IO_NEURAL_TABULAR_HPP_
#define FALCATA_SRC_IO_NEURAL_TABULAR_HPP_

#include <cstdint>
#include <memory>
#include <vector>

namespace Falcata {

/*!
 * \brief Parameters for one CV-fold TabM-mini + Periodic-Embedding (PLR) BatchEnsemble MLP.
 *
 * Architecture:
 *   Input: [RankGauss numeric (D_num) | PLR sin/cos (D_num * 2 * m_freq) | NA flags (D_na) | Cat embeddings (D_cat_emb)]
 *   Layer 0: h0[k,b] = Drop(SiLU(RMSNorm((x[b] * R0[k]) @ W0 + b0[k])))
 *   Layer 1: h1[k,b] = h0[k,b] + Drop(SiLU(RMSNorm((h0[k,b] * R1[k]) @ W1 + b1[k])))
 *   Layer 2: h2[k,b] = h1[k,b] + Drop(SiLU(RMSNorm((h1[k,b] * R2[k]) @ W2 + b2[k])))
 *   Head:    logit[k,b,c] = h2[k,b] . W_out[k,:,c] + b_out[k,c]
 */
struct NeuralTabularFoldModel {
  static constexpr int32_t kMaxKnots = 64;

  // Per-fold leak-free RankGauss numeric preprocessing
  int32_t n_num = 0;
  std::vector<int32_t> rg_offsets;  // [n_num + 1]
  std::vector<float> rg_knots;      // sorted unique quantile x values
  std::vector<float> rg_zvals;      // corresponding Phi^{-1}(u) in [-3, 3]
  std::vector<int32_t> na_cols;     // subset of [0, n_num) emitting binary missingness flags

  // Per-fold categorical vocabulary (code 0 reserved for missing/rare/OOV)
  int32_t n_cat = 0;
  std::vector<int32_t> cat_vocab_offsets;  // [n_cat + 1]
  std::vector<int32_t> cat_vocab_keys;     // sorted raw integer codes -> mapped to 1..V_c
  std::vector<int32_t> cat_emb_dims;       // [n_cat]
  std::vector<int32_t> cat_emb_offsets;    // [n_cat + 1] offset into cat_emb_weights (in floats)
  int32_t total_cat_emb_dim = 0;

  // Network dimensions
  int32_t m_freq = 0;       // PLR frequency pairs per numeric col (0, 2, or 4)
  int32_t d_in = 0;         // n_num + n_num * 2 * m_freq + na_cols.size() + total_cat_emb_dim
  int32_t hidden_dim = 128;
  int32_t k_members = 8;
  int32_t c_out = 1;

  // Regression target standardization (y_std_norm = (y - y_mean) / y_std in float64)
  double y_mean = 0.0;
  double y_std = 1.0;

  // Learnable weights (all FP32 row-major)
  std::vector<float> plr_freq;         // [n_num * m_freq]
  std::vector<float> cat_emb_weights;  // sum_c (V_c + 1) * d_c
  std::vector<float> R0;               // [K * d_in]
  std::vector<float> W0;               // [d_in * H]
  std::vector<float> b0;               // [K * H]
  std::vector<float> gamma0;           // [H]
  std::vector<float> R1;               // [K * H]
  std::vector<float> W1;               // [H * H]
  std::vector<float> b1;               // [K * H]
  std::vector<float> gamma1;           // [H]
  std::vector<float> R2;               // [K * H]
  std::vector<float> W2;               // [H * H]
  std::vector<float> b2;               // [K * H]
  std::vector<float> gamma2;           // [H]
  std::vector<float> W_out;            // [K * H * c_out]
  std::vector<float> b_out;            // [K * c_out]

  int32_t best_epoch = 0;
  double best_val_loss = 0.0;
};

struct NeuralTabularModelData {
  static constexpr uint32_t kMagic = 0x544E4C46u;  // "FLNT" little-endian
  static constexpr int32_t kFormatVersion = 1;
  static constexpr int32_t kMaxK = 16;
  static constexpr int32_t kMaxHidden = 512;
  static constexpr int32_t kMaxClasses = 64;
  static constexpr int32_t kMaxDIn = 65536;
  static constexpr int32_t kMaxCatVocab = 128;
  static constexpr size_t kMaxVecElems = static_cast<size_t>(1u) << 26;

  int32_t task = 0;  // 0 = regression, 1 = binary, 2 = multiclass
  int32_t num_classes = 1;
  int32_t n_num = 0;
  int32_t n_cat = 0;
  int32_t hidden_dim = 128;
  int32_t k_members = 8;
  double cv_loss = 0.0;
  std::vector<NeuralTabularFoldModel> folds;

  std::vector<uint8_t> ToBytes() const;
  static std::unique_ptr<NeuralTabularModelData> FromBytes(const uint8_t* data, int64_t len);
  void Validate() const;
};

struct NeuralTabularTrainConfig {
  int32_t task = 0;          // 0 = regression, 1 = binary, 2 = multiclass
  int32_t num_classes = 1;   // 1 for regression/binary, 2..64 for multiclass
  int32_t k_members = 8;     // BatchEnsemble members [1, 16]
  int32_t hidden_dim = 0;    // 0 = auto (128 for N < 1500 else 192), or [16, 512]
  int32_t max_epochs = 120;  // [1, 1000]
  int32_t patience = 16;     // [1, 500]
  float learning_rate = 2e-3f;
  float weight_decay = 1e-3f;
  float dropout = 0.10f;     // [0.0, 0.5]
  uint64_t seed = 42;
  int32_t use_cuda = 1;
  int32_t device_mode = -2;  // -2 = legacy use_cuda semantics; -1 = auto, 0 = CPU, 1 = CUDA, 2 = Metal
  int32_t num_threads = 0;
  double time_limit_sec = 0.0;
};

/*!
 * \brief Fit a CV-bagged TabM-mini Periodic-Embedding BatchEnsemble MLP natively on CUDA, Apple Metal, or CPU.
 *
 * \param X_num Optional float32 row-major numeric matrix [n_rows, n_num] (nullable when n_num == 0).
 * \param n_rows Number of rows (>= 4).
 * \param n_num Number of numeric columns (>= 0).
 * \param X_cat Optional int32 row-major categorical code matrix [n_rows, n_cat] (negative = missing; nullable when n_cat == 0).
 * \param n_cat Number of categorical columns (>= 0; require n_num + n_cat >= 1).
 * \param y Target vector [n_rows] (regression value, binary 0/1, or integer class index in [0, num_classes)).
 * \param fold_ids Integer CV fold labels [n_rows] (at least 2 distinct folds).
 * \param cfg Training hyperparameters and device selection.
 * \param[out] out_oof Caller-allocated OOF raw predictions ([n_rows] for reg/bin, [n_rows * num_classes] for multiclass).
 * \param[out] out_cv_loss Optional mean CV validation loss (RMSE / binary logloss / multiclass logloss).
 * \param[out] out_model Fitted CV-bagged NeuralTabularModelData.
 */
void FitNeuralTabularCV(const float* X_num,
                        int64_t n_rows,
                        int32_t n_num,
                        const int32_t* X_cat,
                        int32_t n_cat,
                        const double* y,
                        const int32_t* fold_ids,
                        const NeuralTabularTrainConfig& cfg,
                        double* out_oof,
                        double* out_cv_loss,
                        std::unique_ptr<NeuralTabularModelData>* out_model,
                        bool* out_time_limit_reached = nullptr);

/*!
 * \brief Predict raw regression values, binary log-odds, or centered multiclass log-probs
 *        by averaging all CV folds and all K TabM members, with explicit output capacity check.
 */
void PredictNeuralTabular(const NeuralTabularModelData& model,
                          const float* X_num,
                          int64_t n_rows,
                          int32_t n_num,
                          const int32_t* X_cat,
                          int32_t n_cat,
                          int32_t use_cuda,
                          int32_t num_threads,
                          int64_t out_preds_len,
                          double* out_preds,
                          int32_t device_mode = -2);

}  // namespace Falcata

#endif  // FALCATA_SRC_IO_NEURAL_TABULAR_HPP_
