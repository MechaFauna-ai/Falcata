# Changelog

A short summary of each Falcata release. The full notes, including which models
change, upgrade notes and measurements, are on the
[releases page](https://github.com/MechaFauna-ai/Falcata/releases). Dates are
the dates each version was published on [PyPI](https://pypi.org/project/falcata/#history).

## [1.4.0] - Unreleased

- Native single-GPU diverse-tree ensembling and AutoML (`DiverseEnsemble`,
  `CUDAEnsembleTrainer`, `FLC_EnsembleSelectAndMerge`) with CatBoost-style
  1-way/2-way `CatCTRPool`, supervised ridge oblique projections + embedded
  missingness summaries, 8-bit tail-aware binning (`tail_bin_fraction`),
  imbalance-aware presets (`imbalance="auto"`), and CV-gated L2 residual
  stacking (`meta_learner="auto"`).
- Broader NVIDIA GPU architecture tuning across Turing (`sm_75`), Ampere
  (`sm_80`), Hopper (`sm_90`), Blackwell (`sm_100`/`sm_120`), and 1/64-rate
  FP64 consumer GPUs; non-quantized sparse batched GPU histograms; multi-GPU
  NCCL worker-pool and packed-collective overhaul; default
  `CUDA_MODULE_LOADING=LAZY`; native Linux ARM64 CPU + CUDA CI.
- New tree algorithms and objectives: oblivious (symmetric) trees, per-node
  sparse oblique splits, Honest Trees, GPU-native fast DART, TF-DF local
  missing-value imputation, bottom-up post-pruning (`post_prune_gamma`),
  `trees_per_gradient`, Focal Loss, unified `uint8` `row_mult` resampling +
  CPU/GPU Tomek Links, and opt-in Breiman log-odds binary RF leaves.
- Unified C++ lossless and dynamic forest compression (`falcata.compress`),
  embedded `ObliquePool` / `CatCTRPool` inside C++ `Booster` (`.txt`/`.falb`),
  native GPU `pred_early_stop`, C-ABI auto predict routing, cached `FastConfig`,
  and an adaptive OpenMP barrier-wake threshold for small-batch CPU prediction.
- NumPy-only Python runtime dependency (lazy `scipy`, dropped `narwhals` and
  `nanoarrow`), C++ core consolidation for training/CV/importers/DataFrames,
  and the new documentation site at `docs.mechafauna.ai/Falcata`.
- **Models that change:** CUDA `extra_trees=true` and `cat_random_search` now
  use stateless Philox RNG on batched-level and `device_tree` routes.

## [1.3.0.post1] - 2026-12-08

Package metadata only; the code is 1.3.0. The PyPI summary and README now
describe Falcata as CUDA accelerated gradient boosted decision trees and random
forests for NVIDIA GPUs. The wheel's `lib_falcata.so` is byte for byte the one
in 1.3.0.

## [1.3.0] - 2026-12-08

- Faster CUDA training: multiclass trees of one round grow concurrently,
  leaf-wise growth with 16 or more leaves runs on the device, and more data
  shapes take the complete device tree.
- Faster prediction on the GPU and the CPU, and faster Dataset construction and
  model I/O.
- Removed the fmt, fast_double_parser and Eigen dependencies, the legacy OpenCL
  backend (with Boost and Boost.Compute) and the HIP/ROCm path.
  `device_type=gpu` now logs a warning and runs the CUDA learner.
- Multiclass random forests store each leaf's class share, and their
  predictions sum to 1. **This changes multiclass forest models.**
- Fixes for `bagging_by_query`, CUDA vector-leaf training and CUDA categorical
  splits.

## [1.2.0] - 2026-11-25

- Most eligible single-GPU CUDA trees grow level by level entirely on the GPU.
- GPU prediction uses Falcata's own CUDA predictor; cuML, Treelite and FIL are
  no longer used. Adds `falcata.predict_many`.
- Fixes, some of which change models, among them exclusive feature bundling
  storing some rows in the wrong bin.

## [1.1.0] - 2026-10-21

- Faster quantized CUDA training on wide and low-cardinality data.
- Non-quantized CUDA training is deterministic by default.
- Random forests run on the device.
- Removed the construct JIT (and the `libnvrtc` dependency), the runtime tuner
  and host quantized training.
- Several fixes change model outputs.

## [1.0.5] - 2026-09-02

A correctness release for defects that shipped in 1.0.4.

- Fixed: FALB (and so `pickle`) round trips silently corrupted tree
  statistics, models with a constant tree could not be pickled, quantized CUDA
  training could produce much worse models, and model text containing a NUL
  byte hung the loader.
- New: multi-target training with vector leaves on CUDA, `ObliquePool` and
  `cat_random_search`.

## [1.0.4] - 2026-08-20

Published on PyPI without a GitHub release; see tag
[v1.0.4](https://github.com/MechaFauna-ai/Falcata/tree/v1.0.4). Its defects are
fixed in 1.0.5.

## [1.0.3] - 2026-08-15

- Multi-GPU (`num_gpu > 1`) works from the prebuilt wheel: NCCL is loaded at
  runtime (`pip install 'falcata[multigpu]'`).
- `gpu_device_id=-1` (the default) no longer warns that it is invalid.

## [1.0.2] - 2026-08-14

- Source builds work on Kaggle and Colab images and fail early with a clear
  message on CUDA 13 toolkits for pre-sm_75 GPUs.
- Saved models no longer record an automatically chosen device.
- An unset `device_type` means auto: a usable GPU is used, otherwise the CPU.
- The prebuilt wheel covers the P100 (sm_60).

## [1.0.0] - 2026-08-12

First stable release.

[1.4.0]: https://github.com/MechaFauna-ai/Falcata/releases/tag/v1.4.0
[1.3.0.post1]: https://github.com/MechaFauna-ai/Falcata/releases/tag/v1.3.0.post1
[1.3.0]: https://github.com/MechaFauna-ai/Falcata/releases/tag/v1.3.0
[1.2.0]: https://github.com/MechaFauna-ai/Falcata/releases/tag/v1.2.0
[1.1.0]: https://github.com/MechaFauna-ai/Falcata/releases/tag/v1.1.0
[1.0.5]: https://github.com/MechaFauna-ai/Falcata/releases/tag/v1.0.5
[1.0.4]: https://github.com/MechaFauna-ai/Falcata/tree/v1.0.4
[1.0.3]: https://github.com/MechaFauna-ai/Falcata/releases/tag/v1.0.3
[1.0.2]: https://github.com/MechaFauna-ai/Falcata/releases/tag/v1.0.2
[1.0.0]: https://github.com/MechaFauna-ai/Falcata/releases/tag/v1.0.0
