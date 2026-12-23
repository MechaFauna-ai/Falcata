<img class="mf-hero-mark" src="logo/falcata-mark.svg" alt="Falcata" width="150" height="150">

# Falcata

**CUDA-native gradient boosted decision trees, random forests, and diverse-tree ensembles for NVIDIA GPUs — with a LightGBM-compatible API and model format.**

Built by [MechaFauna](https://mechafauna.ai), Falcata is a fork of LightGBM rebuilt from the ground up around NVIDIA GPUs. Rather than adapting CPU leaf-wise loops to CUDA one split at a time, Falcata executes complete trees and [batched diverse-tree ensembles](guides/diverse-ensembles-automl.md) on the device using level-batched kernels, cached CUDA graphs, compact bit-packed feature views, warp-level split finders, concurrent multiclass streams, lossless forest compression, and a native GPU predictor.

---

## Why Falcata

| Capability | Details |
| --- | --- |
| **CUDA-native training** | Complete depth-bounded and selective leaf-wise trees execute on the GPU with cached CUDA graphs, hybrid level-batched kernels, and GPU-native dense binning. |
| **Quantized & full-precision modes** | Choose `quant_mode="stochastic"` (fastest), `quant_mode="fixedpoint"` (near-lossless, deterministic across GPUs), or `quant_mode="none"` (full precision with `fp64` or `fp32`). |
| **Native GPU inference, compression & `predict_many`** | Automatic CPU/GPU routing (`FLC_BoosterChoosePredictDevice`), zero-copy CuPy/PyTorch tensor I/O, GPU TreeSHAP (`pred_contrib`), native GPU `pred_early_stop`, batched multi-model scoring (`falcata.predict_many`), and unified C++ lossless forest compression (`falcata.compress`: QuickScorer/v-QuickScorer/RapidScorer, Hybrid CPU, Painsky & Rosset entropy coding, ADD, Born-Again, FIL/C/LLVM). |
| **Pure-tree & hybrid GPU AutoML** | `DiverseEnsemble` trains heterogeneous tree families (GBDT, Extra-Trees, fast GPU DART, Breiman RF/ERT, oblivious, oblique, supervised MHLD sparse-oblique, extrapolation-guarded linear & GPU/CPU piecewise-linear trees, interaction-masked families, and skewed-target Huber/`log1p`), embeds `CatCTRPool` (multiclass, nested fold-clean `cat_ctr_nested`, v3 RSFC), `FeaturePool` v4 (interactions, group-by, frequency, row stats, Sparse SVD), and `ObliquePool` (v2 RankGauss) transforms, selects a sparse subset natively in C++ (with exact 11-bit LSD radix ranking selectors, native `time_limit` budgeting, and CV-gated multiclass temperature calibration), and compiles pure-tree selections into a single self-contained `Booster`. `preset="max"` / `"tabarena"` adds 2-stage GPU batched successive halving, an up to 3-config native zero-dependency C++/CUDA TabM-mini neural zoo (`NeuralTabularModel`), multi-scale `RFFKernelModel` v2 blending, and CV-gated pure-tree / hybrid L2 residual stacking. |
| **Advanced tree algorithms & anomaly/survival** | Batched GPU random forests (`boosting="rf"`, Breiman log-odds leaves), oblivious (symmetric) trees (`tree_growth="oblivious"`), per-node sparse oblique splits (`split_axis="sparse_oblique"`), Honest Trees (`honest=True`), native `FeaturePool` / `CatCTRPool` / `ObliquePool` embedded transforms, multi-target vector leaves (`tree_mode="vector_leaf"`), Tensor Core linear trees (`linear_tree=True`), first-class imbalanced learning (Focal, Asymmetric Loss, LDAM positive-margin, `row_mult`, Tomek Links, 8-bit tail binning), GPU `IsolationForest`, and `survival_aft` / `survival_cox` with GPU `c_index`. |
| **Drop-in LightGBM compatibility** | Same core and scikit-learn APIs (including `LGBMRegressor` / `LGBMClassifier` / `LGBMRanker` aliases), format-compatible scalar text models (`version=v4`, excluding multiclass RF, vector-leaf, sparse-oblique, and embedded-pool extensions), and a ~10× smaller binary `.falb` format. |
| **Foreign model import** | Exact conversion of XGBoost (`from_xgboost`) and CatBoost (`from_catboost`) models into Falcata `Booster`s to score everything through one GPU/CPU engine. |

---

## Quick Install

On Linux x86_64 with an NVIDIA GPU (Turing `sm_75` through Blackwell `sm_120`, CUDA 13 driver R580+):

```bash
pip install falcata
```

For multi-GPU training (`num_gpu > 1`), install the NCCL runtime extra:

```bash
pip install "falcata[multigpu]"
```

See the [Installation Guide](getting-started/installation.md) for source builds, GPU architecture targeting, optional extras, and CPU-only builds.

---

## Minimal Example

On CUDA builds, Falcata automatically selects the GPU when a usable NVIDIA device is present.

```python
import falcata as flc
import numpy as np

X = np.random.randn(200_000, 100).astype(np.float32)
y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(np.float32)

dtrain = flc.Dataset(X, label=y)
params = {
    "objective": "binary",
    "num_leaves": 127,
    "max_depth": 7,
    "learning_rate": 0.05,
    "quant_mode": "fixedpoint",  # deterministic, near-lossless GPU quantization
}
booster = flc.train(params, dtrain, num_boost_round=500)

# Predict on GPU (or omit device= for automatic CPU/GPU routing)
preds = booster.predict(X[:10_000], device="cuda")

# Save in Falcata's compact binary format (.falb) or LightGBM-compatible text (.txt)
booster.save_model("model.falb")
booster.save_model("model.txt")
```

---

## Documentation Map

- **Getting Started**
    - [Installation](getting-started/installation.md) — Prebuilt wheels, optional extras, source builds, CMake options, and versioning.
    - [Quick Start](getting-started/quickstart.md) — Core `train`/`cv`, scikit-learn estimators, GPU-resident CuPy/PyTorch inputs, and saving/loading.
- **User Guides**
    - [GPU Training Engine](guides/gpu-training.md) — How Falcata's CUDA pipeline works, precision modes, VRAM management, and determinism.
    - [Quantized Training & Determinism](guides/quantized-training.md) — `stochastic`, `fixedpoint`, `none`, error feedback, outlier-robust scaling, and bit-reproducibility.
    - [GPU Inference & `predict_many`](guides/gpu-inference.md) — Auto routing, pairwise vs tree-order summation, GPU TreeSHAP, and batched multi-model scoring.
    - [Random Forests, Advanced Trees & Feature Pools](guides/advanced-features.md) — Batched GPU forests, Breiman RF leaves, oblivious trees, sparse oblique splits, Honest Trees, `FeaturePool`, `CatCTRPool`, `ObliquePool`, `RFFKernelModel`, vector leaves, Tensor Core linear trees, `IsolationForest`, and survival analysis.
    - [Imbalanced Learning & Unified Row Multiplicities](guides/imbalanced-learning.md) — Unified `uint8` `row_mult` resampling (RUS/ROS), exact GPU/CPU Tomek Links, Elkan prior recalibration, Focal / Asymmetric Loss (ASL) / LDAM positive-margin objectives, `pr_auc_blend`, and 8-bit tail-aware binning.
    - [Batched Ensembles & GPU CV](guides/batched-ensembles.md) — Single-GPU multi-family batched ensembles (`CUDAEnsembleTrainer` / `Ensemble`), all-folds-at-once GPU CV (`flc.cv`), and native C++ fold splitters.
    - [Diverse Ensembles & AutoML](guides/diverse-ensembles-automl.md) — Pure-tree & hybrid GPU AutoML (`DiverseEnsemble`), 2-stage GPU successive halving (`preset="max"`/`"tabarena"`), native `time_limit`, C++ sparse selection & multiclass temperature calibration, embedded `FeaturePool` v4 / `CatCTRPool` (nested & v3 RSFC) / `ObliquePool` v2, up to 3-config C++/CUDA TabM-mini zoo (`NeuralTabularModel`), `RFFKernelModel` v2, and pure-tree / hybrid L2 residual stacking.
    - [Lossless Forest Compression](guides/forest-compression.md) — Unified C++ compression (`falcata.compress`), QuickScorer/RapidScorer, Hybrid CPU, entropy coding (`.flca`/`FENC`), ADD, Born-Again, and FIL/C/LLVM/Tensor compilers.
    - [Pruning, Regularization & Constraints](guides/regularization-and-pruning.md) — Leaf/depth controls, L1/L2/path smoothing, pre-pruning & post-pruning, sampling, categoricals, and monotone/interaction constraints.
    - [Multi-GPU & Distributed Training](guides/multi-gpu-and-distributed.md) — Single-node multi-GPU via NCCL, multi-machine distributed learning, and Dask estimators.
    - [Model Formats, Importers & LightGBM Compatibility](guides/formats-and-compatibility.md) — `.falb` vs text v4, pickle payloads, `from_xgboost`, `from_catboost`, and LightGBM migration notes.
    - [CUDA Execution Plan & Environment Variables](guides/cuda-plan-and-env.md) — Complete `cuda_plan` key reference and `FALCATA_*` environment variables.
- **Reference**
    - [Python API](reference/python-api.md) — All exported classes, methods, functions, callbacks, and plotting helpers.
    - [Parameters](reference/parameters.md) — Auto-generated complete list of every engine parameter from `include/Falcata/config.h`.
    - [C API, R Package & CLI](reference/c-api-r-cli.md) — Exported `FLC_*` symbols, `LGBM_*` compatibility aliases, R package, and CLI tools.
    - [Performance & Design Notes](reference/performance-and-design.md) — Benchmark methodology, headline speedups, and pointers to design docs.
- **Release Notes**
    - [Falcata 1.4.0](release-notes/1.4.0.md), [1.3.0](release-notes/1.3.0.md), [1.2.0](release-notes/1.2.0.md), and [1.1.0](release-notes/1.1.0.md).
