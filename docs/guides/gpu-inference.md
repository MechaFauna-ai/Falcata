# GPU Inference & `predict_many`

Falcata includes native **CUDA** (`device="cuda"`) and **Apple Silicon Metal** (`device="metal"`) GPU predictors alongside an optimized flat-tree CPU predictor. You can let Falcata choose CPU vs GPU automatically, pin any device explicitly, run zero-copy inference on CuPy/PyTorch CUDA tensors, PyTorch MPS tensors, or `MTLBuffer` objects, compute GPU TreeSHAP values, or score ensembles of models in batched launches with `falcata.predict_many`.

---

## Controlling Prediction Device (`device=`)

`Booster.predict()` (and scikit-learn `predict` / `predict_proba` / `decision_function`) accepts `device`:

```python
# Automatic routing (default: CUDA or Metal cost-model routing vs CPU)
preds = booster.predict(X)

# Force native CUDA predictor (NVIDIA GPUs)
preds_cuda = booster.predict(X, device="cuda")

# Force native Metal predictor (Apple Silicon Macs)
preds_metal = booster.predict(X, device="metal")

# Force CPU predictor (never initializes CUDA or Metal)
preds_cpu = booster.predict(X, device="cpu")
```

### Automatic Routing Rules (`device=None`)

When `device=None`, Falcata decides on the host before initializing CUDA or Metal via the C-ABI router (`FLC_BoosterChoosePredictDevice` / `FLC_BoosterChoosePredictDeviceMetal` / `FLC_BoosterPredictForMatAuto` / `FLC_BoosterPredictForMatAutoEx`):

1. **GPU device array input** (CuPy, PyTorch CUDA/MPS tensor, or any 2-D `__cuda_array_interface__` array):
   - Always predicted on that array's GPU (CUDA for CUDA arrays, Metal for PyTorch MPS tensors).
   - Returns a device array of the same library (PyTorch CUDA/MPS tensor for PyTorch input; CuPy array for CuPy or generic `__cuda_array_interface__` inputs).
2. **Host 2-D NumPy array or eligible pandas DataFrame** on a model configured with `device_type="cuda"` or `device_type="metal"` (without `pred_contrib` or `pred_interactions`):
   - **On CUDA**, evaluated by a host-side cost model weighing row count, average split depth, column count, PCIe transfer cost, CPU thread count (respecting `num_threads` / `OMP_NUM_THREADS`), whether the CUDA predictor is already loaded, and whether this model is already packed on the GPU. Routes to CUDA only when CUDA is predicted to finish faster by a clear margin **and** the call's input+output buffers fit within `256 MiB` and `10%` of free device VRAM.
   - **On Apple Silicon Metal**, evaluated by `FLC_BoosterChoosePredictDeviceMetal` using row count, tree count, input bytes, and fixed timing constants (excluding linear-tree models, embedded-pool models, and Python `pred_early_stop` requests).
   - Returns a NumPy array that is **bit-identical** to `device="cpu"` (because auto-routed host calls default to `deterministic=True`).
   - If the router picks CPU, **neither CUDA nor Metal is initialized** (C API callers of `FLC_BoosterPredictForMatAutoEx` also receive `out_selected_backend`, per-device executed row counts `out_cpu_rows` / `out_cuda_rows` / `out_metal_rows`, and `out_fallback_reason`).
   - For Apple Silicon Metal specifics (PyTorch MPS and `MTLBuffer` prediction via `FLC_BoosterPredictForMTLBuffer`, Metal TreeSHAP, native `int32` `pred_leaf`, CSR/CSC/Arrow inputs, and paired M5 Max benchmarks), see the [Apple Silicon (Metal) Guide](apple-silicon-metal.md).
3. **Everything else** (sparse matrices, Arrow/Polars tables, text files, CPU-trained models, or `pred_contrib=True` / `pred_interactions=True` on a host array):
   - Uses the CPU predictor.

!!! warning "Forking processes after GPU or multi-threaded CPU work"
    A call that runs on the GPU initializes a CUDA context in the current process, and multi-threaded CPU training or prediction initializes the OpenMP thread pool. Neither survives POSIX `fork()` cleanly. Prefer `multiprocessing.set_start_method("spawn")` (or `multiprocessing.get_context("spawn")`) for multi-threaded or GPU child processes; if a child is forked after multi-threaded CPU work, Falcata automatically falls back to 1 OpenMP thread to avoid deadlocking on the inherited thread pool. For GPU-only fork avoidance before `fork()`, pass `device="cpu"`.

!!! note "Errors never silently fall back on CUDA"
    If `device="cuda"` or a CUDA device array encounters a CUDA failure, Falcata raises an error immediately rather than silently falling back to CPU. On `device="metal"`, linear-tree models predict on CPU and unsupported vector-leaf modes (TreeSHAP, early stopping, column-major input) fall back to CPU with a logged warning (see the [Apple Silicon (Metal) Guide](apple-silicon-metal.md#explicit-metal-prediction-devicemetal)).

---

## Summation Order & Bit Identity (`deterministic=`)

`Booster.predict(..., deterministic=...)` controls how the CUDA predictor accumulates leaf values across trees (the CPU predictor always sums in tree order and ignores this argument):

| `deterministic` | Summation Order | Speed | Bit-Identical to CPU? |
| --- | --- | --- | --- |
| `False` | **Fixed pairwise order**: groups of 8 iterations summed in tree order, then reduced via a binary tree over groups. Allows multiple thread blocks/warps to parallelize a single row's trees across the GPU. | Fastest (especially on small/medium batches and deep ensembles). | Differs only in floating-point rounding ULPs (still **100% deterministic across batches, calls, and GPU models**). |
| `True` | **Strict tree order**: adds leaf values sequentially from `start_iteration` to `num_iteration`. | Slightly slower on small batches. | **Yes — bit-identical** to `device="cpu"` for raw scores and normal predictions. |
| `None` *(default)* | Resolves to `True` when `device=None` auto-routes a host array to GPU; resolves to `False` for explicit `device="cuda"` and GPU device arrays. | Best default for each caller. | Matches caller expectation. |

- **Leaf indices (`pred_leaf=True`)**, **TreeSHAP (`pred_contrib=True`)**, and **pairwise SHAP interactions (`pred_interactions=True`)** are always bit-identical (within floating-point rounding for Quadrature-TreeSHAP) between CPU and CUDA predictors regardless of `deterministic`.
- **Vector-leaf models** always accumulate in tree order.
- **Device-side output transforms**: In default (`deterministic=False`) mode, the CUDA predictor applies objective transforms (`sigmoid`, `multi_label` sigmoid, `exp`, `log1p`, `softmax` — register-resident up to 32 classes, two-pass above — `multi_quantile` non-crossing rearrangement, `rmse_with_uncertainty` mean/variance, `distributional` parameter transforms, and multiclass RF `class_share` normalization) directly on the GPU, fused into the prediction kernel epilogue where possible. Under `deterministic=True`, transcendental transforms and custom objectives run on the host to guarantee bit-identity with CPU.

---

## Prediction Modes on GPU

```python
# 1. Standard predictions (probabilities / transformed outputs)
probs = booster.predict(X, device="cuda")

# 2. Raw margin scores
margins = booster.predict(X, raw_score=True, device="cuda")

# 3. Leaf indices per tree (shape: [n_rows, n_trees])
leaves = booster.predict(X, pred_leaf=True, device="cuda")

# 4. GPU TreeSHAP feature contributions (shape: [n_rows, n_features + 1] or per-class)
shap_vals = booster.predict(X, pred_contrib=True, device="cuda")

# 5. GPU pairwise SHAP interaction values (shape: [n_rows, n_features + 1, n_features + 1])
shap_inter = booster.predict(X, pred_interactions=True, device="cuda")

# 6. Slice iteration ranges without re-packing
early_preds = booster.predict(X, start_iteration=0, num_iteration=200, device="cuda")

# 7. Native GPU early-stopping prediction (exact parity with CPU)
fast_preds = booster.predict(
    X,
    device="cuda",
    pred_early_stop=True,
    pred_early_stop_freq=10,
    pred_early_stop_margin=10.0,
)
```

For probabilistic models, `Booster` also provides native GPU/CPU uncertainty methods: `predict_virtual_ensemble(...)` (`rmse_with_uncertainty` or virtual-ensemble total/knowledge uncertainty), `predict_pgbm(...)` / `predict_pgbm_interval(...)` (PGBM leaf variance propagation), and `predict_dist_interval(...)` (`distributional` analytical intervals).

### Fused Embedded Feature Pools (`CatCTRPool`, `FeaturePool` & `ObliquePool`)

When a `Booster` embeds a `CatCTRPool` (`booster.set_cat_ctr_pool(...)`), a `FeaturePool` (`booster.set_feature_pool(...)`), and/or an `ObliquePool` (`booster.set_oblique_pool(...)`, including optional missingness summaries — as exported by `DiverseEnsemble.to_booster()`), both the CPU and CUDA predictors fuse feature expansion (`raw -> CatCTRPool -> FeaturePool -> ObliquePool -> Trees`) into a single `booster.predict(X_raw)` call on raw inputs:

- On CUDA, device-resident copies of all embedded pools (including the fused single-kernel CUDA `FeaturePool` transform and warp-cooperative `CatCTRPool` lookup) run directly on GPU without host round-trips.
- On CPU, `FastConfig` handles and OpenMP threads expand rows in place before tree traversal.
- All embedded pools persist automatically in `.txt` and `.falb` model files (and across direct compressors such as `quickscorer`, `v-quickscorer`, `rapidscorer`, `lossless-encoding`, and CUDA `fil`).

### Zero-Copy CuPy & PyTorch Tensor Prediction

```python
import torch
import falcata as flc

X_torch = torch.randn(50_000, 100, device="cuda", dtype=torch.float32)

# Stays completely on GPU; returns a torch.Tensor on X_torch.device
y_pred = booster.predict(X_torch)
assert y_pred.is_cuda

# Non-float32/float64 device tensors (e.g., int8/float16) are cast to float32 automatically
# for CuPy and PyTorch; other __cuda_array_interface__ producers must pass float32 or float64.
```

Falcata automatically synchronizes with the producer library's current CUDA stream (or `cai["stream"]`), so you do not need manual `torch.cuda.synchronize()` calls before predicting.

---

## Inspecting GPU Predictor Memory & Chunking

Host inputs that do not fit comfortably in VRAM are automatically split into row chunks and streamed through the CUDA predictor. Inspect the exact device footprint of the last CUDA prediction with `Booster.cuda_predict_stats`:

```python
preds = booster.predict(X_large, device="cuda")
print(booster.cuda_predict_stats)
# Example:
# {
#     "model_device_bytes": 48234496,   # packed model cached on GPU until model changes
#     "buffer_device_bytes": 134217728, # input + output buffers for this call
#     "num_chunks": 2,                  # number of host->device row chunks
#     "chunk_rows": 500000,             # rows per chunk
# }
```

To test chunking behavior on small inputs, set `FALCATA_DEBUG=predict_chunk_rows=1024`.

---

## Batched Multi-Model Scoring: `falcata.predict_many`

When serving ensembles, cross-validation folds, or multiple checkpoints on the GPU, calling `booster.predict()` in a loop pays a separate host-GPU launch and H2D copy for every model. `falcata.predict_many` packs multiple prediction jobs into as few GPU launches as possible and copies any shared input matrix to the device **only once**:

```python
import falcata as flc

# Score 5 fold boosters on the same matrix in a shared batched GPU launch
fold_preds = flc.predict_many(
    boosters=[b0, b1, b2, b3, b4],
    data=X_test,                # copied to GPU once (or pass a list of arrays, one per job)
    raw_score=False,
    deterministic=False,        # True runs jobs sequentially in strict tree order
)

# Score the same booster at multiple iteration checkpoints in one call
checkpoint_preds = flc.predict_many(
    boosters=[booster, booster, booster],
    data=X_test,
    num_iteration=[100, 300, 500],
)
```

### `predict_many` Rules & Behavior

- **Inputs**: `data` can be a single 2-D array shared across all jobs, or a `list` of 2-D arrays (one per job). Inputs within a single call must be either all NumPy arrays (returns a `list` of NumPy arrays) or all GPU device arrays on the same GPU (returns a `list` of device arrays of that library). pandas DataFrames are not accepted directly (convert with `.to_numpy()` first).
- **Dtypes & dimensions**: All inputs in a call must be float32 or all float64 (other dtypes are converted to float32); row and feature counts must fit in signed 32-bit integers.
- **Iteration slicing**: `start_iteration` and `num_iteration` can each be a single scalar/None or a per-job `list`.
- **Supported modes**: Raw scores (`raw_score=True`) and transformed predictions (`raw_score=False`). `pred_leaf`, `pred_contrib`, and `pred_interactions` are not supported in `predict_many`.
- **Summation order**: `deterministic` defaults to `False` (shared batched launches); `deterministic=True` evaluates jobs sequentially in strict tree order.
- **Shared kwargs**: Extra prediction options such as `predict_disable_shape_check` and `gpu_device_id` apply to all jobs.
- **Device**: `device=None` picks CUDA when it is usable, else Metal, else the CPU. `device="cuda"` / `"metal"` / `"cpu"` force one, and raise an error where it cannot run.
- **On the CPU** (`FLC_BoostersPredictForMat`, NumPy inputs only): each job gives exactly its `booster.predict(..., device="cpu")` result. Small jobs run side by side, one per thread; a job larger than one thread's share of the call uses every thread.

---

## CPU Predictor Highlights

When running on CPU (`device="cpu"` or CPU-only builds), Falcata also includes major inference optimizations over stock LightGBM:

- **Flat 16-byte node layout**: Lazily built contiguous array of 16-byte tree nodes; single-row calls walk 4 trees in lockstep, and batches tile 64 rows for L1 cache residency — covering numerical, categorical, linear trees, and `pred_leaf`.
- **Cached `FastConfig` handles (1.4.0+)**: `Booster.predict()` caches native `FastConfig` handles across repeated dense (`FLC_BoosterPredictForMatFastInit`/`Fast`), CSR (`FLC_BoosterPredictForCSRFastInit`/`Fast`), columnar pandas DataFrame (`FLC_BoosterPredictForColumnArraysFastInit`/`Fast`), and `pred_leaf` calls, eliminating per-call config parsing overhead.
- **Adaptive OpenMP barrier-wake threshold (1.4.0+)**: Small-batch CPU prediction replaces the fixed 8,192-row parallel cutoff with a one-time adaptive OpenMP barrier-wake probe in `[1024, 8192]`, accelerating small-batch and small-model scoring by 2.1×–8.6× on spinning OpenMP runtimes (such as manylinux wheels with `GOMP_SPINCOUNT=300000`) while keeping futex-sleeping runtimes clamped at 8,192 with bit-identical outputs.
- **Native float32 comparison**: Dense `float32` inputs compare directly against exact float thresholds without widening the input buffer to `float64`.
- **Zero-copy Arrow & fast sparse/Fortran paths**: PyArrow tables score in column-major tiles; CSR rows scatter into per-thread dense buffers; Fortran-ordered matrices stage via 8×8 transposes.
- **Gauss-Legendre Quadrature-TreeSHAP (CPU & CUDA)**: Non-recursive $O(D)$-stack Quadrature-TreeSHAP (exact up to 64 distinct path features) computes both `pred_contrib=True` and pairwise `pred_interactions=True` with high numerical stability.

---

## Lossless Forest Compression for Faster Serving

For even lower CPU latency (adaptive L1/L2-tiled AVX2 `v-QuickScorer` and `RapidScorer` with `block_size=0` auto chunking and bit-exact block-parallel small-batch execution, per-tree `Hybrid` CPU partitioning), cuML FIL-style GPU layouts, self-calibrated CPU↔CUDA routing (with small-batch CPU calibration below `crossover_rows`), and smaller `.flca`/`FENC` disk artifacts, see [Lossless Forest Compression](forest-compression.md).
