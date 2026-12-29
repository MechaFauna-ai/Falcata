# GPU Training Engine

Falcata's primary backend on NVIDIA GPUs is its CUDA-native tree learner (`device_type="cuda"`). Rather than porting LightGBM's one-split-at-a-time CPU loop to the GPU, Falcata runs whole trees on the device with minimal host-GPU synchronization.

!!! tip "Apple Silicon macOS (`device_type='metal'`)"
    Running on an M1–M5+ Mac? Falcata also provides a native Unified Memory Metal GPU backend with single-command-buffer device trees, quantized/full-precision histograms, concurrent multiclass/RF, vector-leaf, sparse, 1/2-bit packed, and ultra-wide $p \gg n$ training. See the [Apple Silicon (Metal) Guide](apple-silicon-metal.md).

---

## Automatic Device Selection

On CUDA builds:

- Leaving `device_type` unset **automatically selects `device_type="cuda"`** when a usable NVIDIA GPU is present, logging a one-time startup message.
- Pass `"device_type": "cpu"` to force the CPU backend.
- The legacy LightGBM alias `"device_type": "gpu"` logs a deprecation warning and routes to `"cuda"` (OpenCL has been removed).
- Use `gpu_device_id` (default `-1`, meaning the current/default CUDA device) to pick a specific GPU on multi-GPU hosts.

---

## How Falcata Grows Trees on the GPU

Falcata selects its execution route automatically via the built-in static planner (`cuda_plan="auto"`). Every growth route is engineered to produce the same mathematical split decisions as exact leaf-wise growth (or bit-identical models across planner optimizations).

!!! note "CPU and CUDA can grow different trees with regularization"
    In the standard CPU scalar learner, when a feature has no split in a node that clears the gain threshold (after regularization and `min_gain_to_split`, tracked via `is_splittable()`), the CPU skips that feature in descendant nodes, as LightGBM does (except for forced splits and `monotone_constraints_method="advanced"`). CUDA does not carry this ancestor skip down the tree and searches every sampled feature in each node.

    With `lambda_l2 > 0` (as well as `lambda_l1 > 0` or `min_gain_to_split > 0`), a feature can fail the threshold in a parent node and still have a useful split further down, so CPU and CUDA can grow different trees. In synthetic benchmarks with `lambda_l2 > 0`, this divergence appeared mostly on small datasets with no consistent change in held-out loss.

### 1. Complete Device Trees (`device_tree`)

In the **depth-limited regime** where every level before the depth cap can split all valid leaves (`max_depth > 0` and `2^max_depth <= num_leaves + 1`, e.g. `max_depth=6, num_leaves=63` or `max_depth=10, num_leaves=1023`):

- Every level's split selection, row partitioning, histogram construction, subtraction, and best-split search execute **entirely on the GPU**, captured as a **cached CUDA graph** (`device_level_graph`, `device_graph_indirect`).
- Per-tree runtime scalars (active task counts, feature-sampled layouts, quantization ridge) live in a device parameter block uploaded once per tree, so feature-sampled and GOSS runs hit the same cached CUDA graph without graph churn.
- A single compact journal readback finishes the tree (`device_tree_lean_end`), with no per-level host-GPU synchronization.
- On Hopper/Blackwell GPUs (`sm_90`+), producer-consumer kernels on the level chain launch with **Programmatic Dependent Launch (PDL)** (`pdl_level_chain`) to overlap grid setup with producer drain.

For **non-quantized** training (`quant_mode="none"`), depth-limited trees at any depth (`max_depth >= 1` with `2^max_depth <= num_leaves + 1`; single GPU, scalar leaves, including categorical features, L1/path smoothing, and device per-node feature masks) also execute as complete device trees, using global bitonic select past depth 12 and pair chunking under tight VRAM.

!!! note "One leaf short of a full tree"
    With `num_leaves = 2^max_depth - 1`, one split of a full tree has to be left out. Complete device trees leave out the smallest gain of the last level. The CPU leaves out the split that leaf-wise growth would reach last, which can be another one when a child gains more than its parent. In a test built from such interactions, 1 of 50 trees differed from the CPU's. With `num_leaves = 2^max_depth`, nothing is left out.

### 2. Selective Leaf-Wise Growth on the Device (`selective_r3_device`)

When the leaf budget binds before `max_depth` (`2^max_depth > num_leaves + 1`, or `max_depth=-1`), greedy leaf-wise growth cannot split every leaf at a level:

- Levels before the leaf budget can bind (`applied_splits + valid_leaves <= num_leaves - 1`) run on the device via the dynamic R1 prefix (where splitting every valid leaf is provably identical to greedy best-first selection).
- Once the leaf budget binds, quantized single-GPU numerical trees with `num_leaves >= 16` stay on the device using **parallel R3 greedy selection** (`selective_r3_device`) inside a cached two-level CUDA graph, ranking leaves with a bitonic sort and pruning unselected branches identically to the host greedy order.
- Unsupported combinations (such as interaction constraints, forced splits, or very wide leaf tables exceeding shared memory) fall back cleanly to the host selective loop or classic per-split loop.

### 3. Concurrent Multiclass Rounds (`multiclass_concurrent`)

In single-GPU multiclass GBDT training (`objective="multiclass"` or `"multiclassova"`), Falcata grows up to `min(num_class, 16)` class trees of each boosting round **concurrently** on separate non-blocking CUDA streams from a single host thread over shared read-only row/column data — covering both leaf-wise and **whole-device zero-sync oblivious trees** (including oblivious `quant_train_renew_leaf=True`). Free device memory automatically caps concurrency (reserving `max(1 GiB, total_vram / 8, 2 * per_tree_vram)`). Configurations using GOSS, `bagging_by_query`, a copied bagging subset, CEGB, monotone/interaction constraints, forced splits, `linear_tree`, leaf-wise `quant_train_renew_leaf`, `era_split_mode`, `nesterov=True`, `feature_views`, `row_mult`, vector-leaf, multi-GPU, non-quantized sparse data, or non-quantized categoricals fall back to the serial class loop.

---

## GPU-Native Binning & Memory Layouts

Dataset construction (`flc.Dataset(X, label=y)`) and per-tree feature access are heavily specialized for GPU memory bandwidth:

- **GPU dense binning (`gpu_construct`)**: Dense host arrays (`int8`, `uint8`, `int16`, `uint16`, `float16`, `float32`, `float64`) and GPU-resident arrays (`__cuda_array_interface__` from CuPy/PyTorch) are binned directly on the GPU using shared-memory tiled kernels (`construct_tile_bin`, `construct_tile_bin_f32`) with overlapped H2D transfers (`construct_h2d_overlap`) and a persistent pinned staging pool (`construct_staging_pool`).
- **4-bit packed & code-word feature views**: Features with `<= 16` bins are packed two columns per byte (`rowdata_4bit`). When `feature_fraction < 1.0`, Falcata builds a per-tree **compact column view** (`compact_quant`) containing only the sampled columns — and for low-bin datasets, packs pairs of columns into 5-bit, 6-bit, or mixed-radix **joint histogram code words** (`pair_code5`, `pair_code_wide`, `pair_code_radix`), dramatically cutting DRAM sector traffic per gathered row.
- **Fused root histogram & async prefill**: On unbagged trees, the root histogram is accumulated inside the compact-view fill kernel (`fused_root_hist`). The next tree's compact view is pre-sampled and filled asynchronously on a low-priority stream (`compact_prefill_dt`) while the current tree trains.
- **Adaptive shared-memory histograms**: Wide 8-bit dense datasets automatically opt into 48 KB, 96 KB, or 192 KB of dynamic shared memory (`dense_wide_hist`, `dense_wide_hist_96k`) to reduce partition passes. Narrow L2-spilling 8-bit datasets pad rows to power-of-two widths and use sub-warp vectorized gathers (`dense_vec_narrow`).
- **Sequential row-major score updates (`seq_eval_score`)**: On large narrow 8-bit unbagged datasets where the `row -> leaf` map exceeds L2 cache, Falcata skips scattering the leaf map and evaluates finished trees sequentially in row order directly from coalesced rows.
- **Sparse datasets**: Sparse input is automatically densified on the GPU when the dense row matrix fits within 25% of device VRAM (`dense_rowdata`) — at any `sparse_rate` for quantized training, and below `0.65` average `sparse_rate` for non-quantized training. Larger or more sparse datasets that remain in CSR format use batched level sparse histogram construction (`sparse_batched_level`) and still unlock the complete device tree and CUDA graph route.

---

## Precision Modes (`cuda_precision`)

`cuda_precision` controls floating-point precision in CUDA split-gain math and non-quantized histogram storage:

| Value | Behavior |
| --- | --- |
| `"fp64"` *(default)* | Double-precision histogram accumulation and split-gain math. Bit-stable reference path. On consumer GPUs with 1/64-rate FP64, the quantized warp split finder (`warp_find`) uses certified FP32 gain-bound pruning (`find_prune_fp32`, `find_prune_sure`) and compacts only surviving thresholds for exact FP64 evaluation — preserving bit-identical splits while avoiding almost all FP64 work. |
| `"fp32"` | Single-precision split-gain math. In quantized training, runs an all-FP32 warp split finder (`warp_find_fp32`). In non-quantized training on supported dense numeric data using float atomics, also halves histogram memory traffic using FP32 histograms (the allocation keeps its size). Multi-target vector leaves (`tree_mode="vector_leaf"`) use FP32 histograms with double-precision split-gain math, with the [exceptions listed here](advanced-features.md#vector-leaf-capabilities-and-limits). |

!!! tip "When to use `cuda_precision='fp32'` (and `gpu_use_dp`)"
    With quantized training (`quant_mode="stochastic"` or `"fixedpoint"`), `cuda_precision="fp64"` is already fast because certified FP32 pruning eliminates >95% of FP64 evaluations while keeping exact FP64 winner selection. `cuda_precision="fp32"` primarily benefits non-quantized float-atomic runs or consumer GPUs with heavy continuous-feature split finding where small last-bit numerical differences are acceptable. Setting `gpu_use_dp=True` forces double-precision histograms on CUDA while keeping split-gain math in FP32 when `cuda_precision="fp32"`.

---

## Objectives & Metrics on the GPU

### Native GPU Objectives

The following objectives compute gradients, hessians, and score updates directly on the GPU — with fused min/max reductions for quantized training (`grad_minmax_fuse`), lean reduced-FP64 exponentials with exact-rounding certification (`gradient_fp64_lean`, `softmax_fp64_lean`), and O(N) radix-select leaf renewal for L1/Quantile/MAPE losses:

- **Regression & Probabilistic**: `regression` (L2), `regression_l1` (L1), `huber`, `fair`, `poisson`, `quantile`, `multi_quantile` (non-crossing rearrangement), `ordinal_cdf`, `mape`, `gamma`, `tweedie`, `multi_regression`, `rmse_with_uncertainty`, `distributional` (Normal / Laplace / Student-t / Gamma / LogNormal / NegativeBinomial), `era_corr`, `era_sharpe`
- **Classification & Fairness**: `binary` (with optional Asymmetric Loss `asl_gamma_neg` and LDAM positive-margin `binary_pos_margin`), `focal` / `binary_focal` / `focal_loss`, `fairgbm` (fairness-constrained boosting), `cross_entropy`, `cross_entropy_lambda`, `multiclass`, `multiclassova`, `multi_label` (`multi_binary_logloss` metric; supports both scalar and SketchBoost `tree_mode="vector_leaf"`)
- **Survival**: `survival_aft`, `survival_cox` (including multi-GPU NCCL Cox risk sets)
- **Ranking**: `lambdarank` (including GPU position debiasing via `Dataset(..., position=...)`), `rank_xendcg`, `query_softmax` (aliases: `querysmax`, `query_smax`, `listnet`; temperature `query_softmax_beta`), `yetirank` (alias: `yeti_rank`; `yetirank_permutations`, `yetirank_decay`, `sigmoid`, `objective_seed` — zero-atomic two-pass adjacent-pair CUDA kernels)

### Host-Gradient Objectives (Trees Still Grown on GPU)

The following configurations compute gradients on the CPU and transfer them to the GPU for tree construction:

- Custom Python/C objectives (`objective="custom"` / `objective="none"`).
- `boosting="rf"` combined with `data_sample_strategy="goss"`. (`boosting="gbdt"` and `boosting="dart"` with `data_sample_strategy="goss"` run gradients, GOSS top-k/random sampling, and CUDA evaluation metrics natively on the GPU.)

Evaluation metrics including `rmse`/`l2`, `l1`, `huber`, `fair`, `pearson`, `quantile`, `multi_quantile`, `mape`, `gamma`, `gamma_deviance`, `tweedie`, `poisson`, `binary_logloss`, `binary_focal`, `binary_error`, `multi_logloss`, `multi_error`, `multi_binary_logloss`, `multi_rmse`, `aft_nll`, `cox_nll`, `c_index`, `rmse_with_uncertainty`, `dist_nll`, `dist_crps`, `fpr_diff`, `fnr_diff`, `equalized_odds_diff`, `demographic_parity_diff`, `era_corr`, and `era_sharpe` evaluate directly on device memory without copying prediction arrays back to the host.

---

## Multi-Arch & GPU Fast Paths (1.4.0 – v1.5)

Falcata broadens GPU architecture tuning and expands GPU-native fast paths across training, binning, and boosting modes:

- **Turing through Blackwell (`sm_75`–`sm_120`) & 1/64-rate FP64 tuning**: Caps non-quantized partition bins and pair-joint shared memory carveouts on 64 KiB SMEM GPUs (`sm_75`), clamps device select/pair block sizes to `maxThreadsPerBlock`, tunes `sm_80`/`sm_90`/`sm_100` warp split finders and `sm_80` wide histogram tiers, eliminates `DenseNarrowKernel TX=8` and Blackwell `PackRadix32` local-memory spills, adds a fused 1-warp-per-feature Fix+Subtract quantized histogram kernel, and block-coalesces FP64 split-finder survivors.
- **16-bit multi-chunk (`>256`-bin) CUDA split finders**: Supports high-resolution `max_bin > 255` (e.g., `511` / `1023`) natively in shared-memory multi-chunk CUDA split finders (unlocked automatically by `DiverseEnsemble(auto_max_bin=True)`).
- **Whole-device zero-sync oblivious trees & multi-GPU RF/DART**: Eligible CUDA oblivious trees (`tree_growth="oblivious"`) run completely on device without per-level host synchronization (including concurrent multiclass streams), and single-node multi-GPU NCCL training natively supports `boosting="rf"` and `boosting="dart"` alongside `survival_cox`.
- **GPU split-time piecewise-linear trees (GBDT-PL) & adaptive MHLD sparse oblique**: `linear_split_gain=True` scores piecewise-linear splits directly on CUDA with atomic-free FP64 normal equations, and `split_axis="sparse_oblique"` adapts per-node between exact and histogram split search with supervised MHLD projections.
- **Non-quantized sparse batched GPU histograms**: Eliminates the legacy per-split slowdown on non-quantized sparse and `feature_fraction_bynode` workloads (up to 22.5× faster).
- **Expanded complete `device_tree`**: Lifts the historical depth-11 / 2,047-leaf cap on non-quantized `device_tree` via pair chunking, and extends complete `device_tree` coverage to categorical features, L1, `path_smooth`, `feature_fraction_bynode`, `extra_trees`, and `cat_random_search`.
- **Faster CUDA startup (`CUDA_MODULE_LOADING=LAZY`)**: `CudaDriverShim::Load()` defaults `CUDA_MODULE_LOADING=LAZY` (non-overwriting) before `dlopen("libcuda.so.1")` and isolates the startup device probe into a 7.8 KiB fatbin TU.
- **GPU EFB staged verification**: Verifies staged Exclusive Feature Bundling bundles directly on the GPU when CUDA is active.
- **8-bit tail-aware binning (`tail_bin_fraction`)**: Dedicates a fraction (in `[0.0, 0.5]`, default `0.0`) of `max_bin` to finer quantization of the outer 2% tails of numerical features without increasing `max_bin` (helpful for imbalanced and long-tailed features).
- **Gradient-batched boosting (`trees_per_gradient`)**: Set `trees_per_gradient=K` (`K > 1`, `boosting="gbdt"`) to grow $K$ randomized boosting trees on shared gradients/hessians using concurrent forest slots sharing bin matrix views (each tree shrinks by `min(learning_rate, 1 / K)`).
- **GPU Era Splitting & Directional Era Splitting (`era_split_mode`)**: Pass `Dataset(..., era=eras)` with `era_split_mode="mean" | "boltzmann" | "directional" | "directional_gain"` to build per-era GPU histograms (zero `E`-fold atomic amplification, histogram subtraction for larger children) and select invariant splits across eras on Numerai/TabReD-style shifted datasets, for scalar trees and (on one GPU) vector-leaf trees.
- **GPU-native fast DART (`boosting="dart"`)**: Runs dropout boosting natively on CUDA with cached leaf-ID score updates, CUDA evaluation metrics, and batched ensemble support.

---

## Memory Management & VRAM Tips

1. **Free GPU dataset buffers when done training**:
   ```python
   dtrain.free_device_data()
   ```
   This releases cached device-side bin buffers owned by the `Dataset` if you keep the Python `Dataset` handle around for later host work.
2. **Release booster references**: Call `booster.free_dataset()` after training if you only need inference.
3. **Prefer `max_bin <= 255` (8-bit) or low-bin data (`<= 16` bins per feature) on very large tables**: Features with at most 16 bins pack at 4 bits per value (half the VRAM of 8-bit bins); `max_bin > 255` uses native 16-bit multi-chunk CUDA split finders (2× feature storage vs 8-bit).
4. **Feature sampling saves VRAM too**: When `feature_fraction` is high (`>= 0.85` by default, controlled by `view_mask_ff`) and the compact view cannot be served by `pair_hist` (or `view_pair_rule:off`), Falcata switches from keeping a column-major store plus a compact view to keeping a single full row-major matrix with column masks (`view_mode=mask`), cutting peak matrix VRAM nearly in half.
5. **Diagnose fallback routes**: Set `FALCATA_DEBUG=diag` in the environment to log per-phase timings and any `device_tree: fallback (<reason>)` notices explaining why a tree did not take the complete device tree path.

---

## Summary of Recommended Starting Configs

| Workload Goal | Recommended Parameters |
| --- | --- |
| **Fastest overall (default-quality)** | `quant_mode="stochastic"` (auto `quant_bins=4`), `max_depth=7..10`, `num_leaves=2^max_depth - 1` |
| **Near-lossless + cross-GPU bit-identical** | `quant_mode="fixedpoint"` (auto `quant_bins=64`) or `deterministic=True` |
| **Exact full-precision (no gradient quantization)** | `quant_mode="none"`, `cuda_precision="fp64"` (add `deterministic=True` for run-to-run bit-identity) |
| **Fastest non-quantized** | `quant_mode="none"`, `cuda_precision="fp32"` |
