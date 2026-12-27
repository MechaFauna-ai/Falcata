# Quantized Training & Determinism

Gradient quantization is one of the largest drivers of Falcata's GPU training speed — and also the foundation of its **cross-GPU bit-reproducibility**. Because quantized histograms accumulate exact integers, integer addition commutes regardless of warp or thread-block execution order.

---

## `quant_mode` Options

Control gradient and hessian quantization with `quant_mode` (supported on `device_type="cuda"`, `device_type="metal"`, and `device_type="cpu"`):

| `quant_mode` | Default `quant_bins` | Behavior | Speed vs Accuracy | Deterministic? |
| --- | --- | --- | --- | --- |
| `"auto"` *(default)* | — | Resolves to `"stochastic"` if `use_quantized_grad=True`, to `"fixedpoint"` if `deterministic=True` (when eligible), otherwise `"none"`. | — | Depends on resolution |
| `"none"` | — | Full-precision gradients and hessians (no gradient quantization). | Baseline accuracy; slower on wide/deep shapes than quantized. | Opt-in (`deterministic=True` or `nonquant_deterministic:on`) |
| `"stochastic"` | `4` | Stochastic rounding of gradients and hessians into `quant_bins` integer bins (equivalent to `use_quantized_grad=True`). | Fastest; slight regularization noise at 4 bins (often neutral or helpful on noisy tabular data). | **Yes** — run-to-run and cross-GPU bit-identical (same seed & dataset) |
| `"fixedpoint"` | `64` *(or `256` on rare binary)* | Deterministic fixed-point quantization with **gap-gated outlier-robust scaling** (`robust_scale`) and **per-row error feedback** (`quant_ef`). On `objective="binary"` when the rarer class has at most 10% of training rows with weight > 0, automatically turns `robust_scale` off, raises `quant_bins` to `256`, and turns `quant_train_renew_leaf` on (unless set explicitly). | Near-lossless (matches full precision on standard and rare-class binary benchmarks) while keeping quantized histogram speed. | **Yes** — run-to-run and cross-GPU bit-identical |

!!! note "CPU and Apple Silicon Metal quantized training"
    Quantized training (`quant_mode="stochastic"` or `"fixedpoint"`, or `use_quantized_grad=True`) is supported on **`device_type="cuda"`**, **`device_type="metal"`**, and **`device_type="cpu"`**. On Apple Silicon Metal, `MetalTreeLearner` supports `"none"`, `"fixedpoint"` (with per-row sigma-delta error feedback and subtractive dither), and `"stochastic"`, packing 16-bit `(grad, hess)` pairs into unified memory for deterministic integer histograms (see the [Apple Silicon (Metal) Guide](apple-silicon-metal.md)). On CPU, `CpuGradientDiscretizer` mirrors the CUDA discretizer (Philox4x32-10 stochastic rounding, gap-gated outlier-robust scale, and per-slot error feedback with subtractive Philox dither) and feeds dequantized buffers through `SerialTreeLearner`'s FP64 histogram pipeline — preserving exact row counts, avoiding packed-integer overflow, and supporting `quant_train_renew_leaf=True` alongside full CPU feature compatibility (categoricals, missing values, oblivious trees, `vector_leaf`, monotone constraints, and CEGB). Note that automatic `"auto"` → `"fixedpoint"` promotion under `deterministic=True` applies on CUDA only; on CPU and Metal, pass `quant_mode="stochastic"` or `"fixedpoint"` explicitly.

---

## Quantization Parameters

| Parameter | Alias | Default | Notes |
| --- | --- | --- | --- |
| `quant_mode` | — | `"auto"` | `"auto"`, `"none"`, `"stochastic"`, or `"fixedpoint"`. |
| `num_grad_quant_bins` | `quant_bins` | `0` (auto) | Number of quantization bins (`[2, 32767]`, the `int16` range of per-row quantized hessians; clamped to `<= 256` for objectives with non-constant hessians). `0` selects `4` for `stochastic` and `64` for `fixedpoint` (`256` on `objective="binary"` when the rarer class has at most 10% of training rows with weight > 0, capped by `floor(2^31 / rows) - 1` on CUDA from `8,355,968` rows upward); `stochastic` automatically promotes to `16` (`64` for constant-hessian objectives) on large datasets with small leaves (`>= 100k` rows and `< 4096` expected rows per leaf, excluding multiclass and `>= 50:1`-imbalanced binary). Training rejects bin counts whose histogram sums could overflow at your row count. |
| `use_quantized_grad` | — | `false` | Legacy LightGBM toggle. When `quant_mode="auto"`, setting `use_quantized_grad=True` selects `quant_mode="stochastic"`. |
| `stochastic_rounding` | — | `true` | Applies when `use_quantized_grad=True` / `quant_mode="stochastic"`. Uses deterministic Philox per-row noise so runs are repeatable. |
| `quant_train_renew_leaf` | — | `false` *(auto `true` on rare binary `fixedpoint`)* | Recomputes final leaf values of each tree using the original unquantized gradients and hessians. Especially helpful for **ranking objectives** (`lambdarank`, `rank_xendcg`, `query_softmax`, `yetirank`) and high-skew losses. Automatically enabled for `quant_mode="fixedpoint"` on `objective="binary"` when the rarer class has at most 10% of training rows with weight > 0; an explicit `True` or `False` always wins. |

### Example: Comparing Quantization Modes

```python
import falcata as flc

# 1. Fastest quantized mode (stochastic rounding, 4 bins)
params_fast = {
    "objective": "binary",
    "num_leaves": 127,
    "max_depth": 7,
    "quant_mode": "stochastic",
    "quant_bins": 4,
}

# 2. Near-lossless deterministic fixed-point quantization (64 bins)
params_fp = {
    "objective": "binary",
    "num_leaves": 127,
    "max_depth": 7,
    "quant_mode": "fixedpoint",
    "quant_bins": 64,
}

# 3. Ranking with quantized splits + exact leaf renewal
params_rank = {
    "objective": "lambdarank",
    "num_leaves": 63,
    "max_depth": 6,
    "quant_mode": "fixedpoint",
    "quant_train_renew_leaf": True,
}
```

---

## How `fixedpoint` Achieves Near-Lossless Accuracy

Two built-in mechanisms distinguish `quant_mode="fixedpoint"` from naive uniform quantization (both are on by default and can be inspected or ablated via `cuda_plan`):

1. **Gap-gated outlier-robust gradient scale (`robust_scale`, default `on`)**:
   - On heavily skewed objectives or extreme class imbalance, a handful of outlier gradients can blow up `max(|g|)` and starve the remaining 99.9% of rows of quantization resolution.
   - `robust_scale` runs an asynchronous magnitude histogram and bucket scan (`robust_scale_async`) and clips the quantization scale when a clear outlier gap is detected, preserving dynamic range for the bulk of the data (active for `quant_mode="fixedpoint"` on non-`multiclass` / non-`multiclassova` objectives with `quant_bins <= 256`).
   - **Rare binary data (`<= 10%` minority class)**: on single-machine `objective="binary"` when both classes are present and the rarer class accounts for at most 10% of training rows with weight > 0 (counted once per training dataset from all rows — not per bag — consistently across bagging, zero-weight rows, and cross-validation; invalidated and recomputed once when training labels or weights are replaced in place via `set_label` / `set_weight`, when the training dataset is replaced, or when the objective changes), the outlier cut would clip the rare class's gradients and can produce models worse than predicting the base rate. Continued training with `init_model` counts the new training dataset's full rows. Both CPU and CUDA therefore automatically switch `fixedpoint` training to `robust_scale:off`, `quant_bins=256` (capped on CUDA at `floor(2^31 / rows) - 1` from `8,355,968` rows upward; CPU uses floating-point histogram sums and stays at `256`), and `quant_train_renew_leaf=True`. Any explicit value for `robust_scale`, `quant_bins`, or `quant_train_renew_leaf` always wins independently (including during `reset_parameter`). Automatic `quant_bins` provenance is preserved across partial parameter resets (such as learning-rate schedules).
   - **Scope & exclusions**: one-class data (0 rows in the minority class), balanced binary data (`> 10%`), multiclass, regression, ranking, `quant_mode="stochastic"`, and distributed training (`num_machines > 1` or multi-GPU NCCL, which logs a message when the local shard is rare so workers never disagree on local counts) are excluded and remain unchanged. On distributed rare binary data, pass `quant_bins=256`, `quant_train_renew_leaf=True`, and `cuda_plan="auto,robust_scale:off"` explicitly if needed.
   - **Saved parameters & constraints**: saved model text records the configured parameters (for example `num_grad_quant_bins: 64` and `quant_train_renew_leaf: 0`), not the auto-resolved effective values (`256` / `1`); predictions always use the saved leaf values. Under intermediate/advanced/oblivious monotone constraints, or monotone constraints with `post_prune_gamma > 0`, leaf renewal is skipped and strictly monotone quantized leaf values are kept (matching explicit `quant_train_renew_leaf=True`).
   - **Known limits**: row counts do not capture weights that vary from row to row within a class, and very unequal class weights with similar row counts can still yield an empty model (tracked separately as `b-20261227-quantized-training-with-very-unequal-class`).
2. **Error-feedback accumulation (`quant_ef`, default `on`)**:
   - Each row carries its quantization rounding residual forward into the next boosting iteration, so round-to-nearest bias telescopes away across trees instead of accumulating systematically.
   - Completely deterministic.

!!! warning "`robust_scale` and `quant_ef` change models"
    Unlike almost all other `cuda_plan` keys, turning `robust_scale:off` or `quant_ef:off` changes the trained model (they are modeling/numerics choices, not bit-identical kernel rewrites).

---

## Determinism & Reproducibility Rules

Reproducibility in Falcata depends on `device_type`, `quant_mode`, and `deterministic`:

### 1. Quantized CUDA Training (`stochastic` / `fixedpoint`)

- **Single-GPU quantized training is run-to-run deterministic and cross-GPU bit-identical** (for the same Falcata version, dataset, seed, and single-GPU config), across both leaf-wise (`tree_growth="leaf_wise"`) and oblivious (`tree_growth="oblivious"`) trees, because all histogram sums are order-invariant integers and random draws (bagging, stochastic rounding, keyed `feature_fraction_bynode`) use deterministic counter-based RNGs — with these exceptions:
  - **`lambdarank` with `deterministic=False`**: its default CUDA gradient kernel uses floating-point `atomicAdd_block`; set `deterministic=True` to select its ordered gradient kernel.
  - **`honest=True` with `deterministic=False`**: estimation-set leaf re-estimation on CUDA uses floating-point atomics; set `deterministic=True` to use the ordered leaf-reduction path.
  - **`quant_train_renew_leaf=True` with `deterministic=False`**: leaf-wise full-precision leaf renewal on CUDA sums per-block partial sums with floating-point `atomicAdd`; set `deterministic=True` to sum block partials in a fixed order.
  - **Multi-GPU (`num_gpu > 1`)**: quantized constant-Hessian data-parallel workloads (e.g., L2 regression) sum integer histograms identically across ranks and matched single-GPU bit-for-bit on measured runs, whereas variable-Hessian objectives, FP64 root/leaf reductions (`quant_train_renew_leaf=True`), and non-quantized floating-point reductions are not guaranteed bit-identical across runs or rank counts due to NCCL floating-point reduction order.

### 2. Non-Quantized CUDA Training (`quant_mode="none"`)

When `quant_mode="none"` and `deterministic=False` (default):

- Falcata chooses between **float-atomic histograms** and **64-bit fixed-point histograms** per training run based on a measured cost heuristic (`cuda_plan` key `nonquant_hist_cost`, comparing histogram footprint vs row work).
- Float-atomic histograms are fast (especially with `cuda_precision="fp32"`) but their floating-point addition order depends on warp scheduling, so models can vary in the last bits from run to run.

When you set **`deterministic=True`** on CUDA:

- **If `quant_mode` is `"auto"` (unset)** and the configuration supports quantization: Falcata automatically selects **`quant_mode="fixedpoint"`** at the finest safe `quant_bins` for the dataset — giving deterministic, cross-GPU bit-identical models at full-precision quality and high speed.
- **If `quant_mode="none"` is set explicitly** (or the request uses a feature where `deterministic=True` keeps the CPU-matching non-quantized path by default, such as forced splits, monotone constraints, interaction constraints, single-target vector-leaf trees, or sparse oblique splits — though forced splits, monotone/interaction constraints, and era splitting do support explicit `quant_mode="stochastic"` or `"fixedpoint"`): Falcata keeps non-quantized training and enables **`nonquant_deterministic:on`**, which accumulates every histogram in **64-bit fixed point** (exact power-of-two per-tree scaling + integer atomics) so every run produces the exact same bits. *(Note: `tree_growth="oblivious"` with `deterministic=True` and explicit `quant_mode="none"` raises a fatal error on CUDA; leave `quant_mode="auto"` or set `quant_mode="fixedpoint"` for deterministic oblivious trees.)*

You can also force non-quantized determinism directly without changing `quant_mode="auto"` via:

```python
params = {
    "quant_mode": "none",
    "cuda_plan": "auto,nonquant_deterministic:on",
}
```

### 3. Known Exceptions to Run-to-Run Bit Identity

Even with `deterministic=True`, the following modes are **not** guaranteed run-to-run bit-identical on CUDA:

- **Non-quantized or variable-Hessian multi-GPU training (`num_gpu > 1`)**: floating-point NCCL reductions (including FP64 root statistics and renewed leaves) can differ across runs and rank counts; quantized constant-Hessian workloads sum integer histograms order-invariantly.
- **Ranking objectives**: `lambdarank` with `deterministic=False` uses floating-point `atomicAdd_block` in its gradient kernel; `deterministic=True` selects its ordered kernel (`rank_xendcg`, `query_softmax`, and `yetirank` use zero-atomic block/two-pass reductions, though `config.h` lists ranking conservatively as an exception).
- **Multi-target vector-leaf trees (`tree_mode="vector_leaf"`)** without quantization.
- **Linear trees (`linear_tree=True`) & GBDT-PL (`linear_split_gain=True`)**: `nonquant_deterministic` does not cover `linear_tree=True` histogram accumulation on CUDA (the FP64 linear-tree Gram reduction itself is already a fixed-order deterministic reduction; Ozaki II Tensor Cores are selected purely for speed). Split-time GBDT-PL (`linear_split_gain=True`) bypasses quantized gradient discretization on CUDA and uses atomic-free FP64 normal equations.
- *(Era splitting `era_split_mode != "none"` and sparse oblique splits `split_axis="sparse_oblique"` ARE bit-identical run-to-run on CUDA under `deterministic=True` or `cuda_plan="auto,nonquant_deterministic:on"`, and era splitting also supports quantized gradients `quant_mode="fixedpoint"`/`"stochastic"`.)*

### 4. CPU Determinism

On `device_type="cpu"`, `deterministic=True` skips the layout timing test and selects column-wise histograms directly when neither `force_col_wise` nor `force_row_wise` is set (an explicit flag still overrides it). Column-wise groups also avoid thread-count-dependent histogram block splitting, whereas `force_row_wise=True` or sparse multi-value groups are repeatable at a fixed `num_threads`.
