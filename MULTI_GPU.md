# Multi-GPU Training in Falcata (Linux Only)

> **⚠️ Provisional.** These are working notes, not published benchmarks. All timings, speedups and parity values below come
> from our first runs and will be measured again under a strict protocol
> ([#1266](https://github.com/MechaFauna-ai/Falcata/issues/1266)). Please do not quote them. Values that we already
> doubt carry a mark:
>
> - **⚠️ᵃ Unexplained baseline.** The speedup is larger than the number of GPUs, or uses the same 1-GPU time as one that
>   is. We treat this as an error in the 1-GPU time or in the timing until it is explained, so the true speedup may be
>   lower.
> - **⚠️ᵇ Mixed versions.** The 1-, 2- and 4-GPU times of the row are from before
>   [#1156](https://github.com/MechaFauna-ai/Falcata/pull/1156), the 8-GPU time is from after it.
> - **⚠️ᶜ Unequal comparison.** 8 GPUs with Falcata against 1 GPU with XGBoost. XGBoost was not run on several GPUs.
> - **⚠️ᵈ Weak parity check.** `pred_head_max_diff` compares only the first 8 predictions, so `0.0` does not show that the
>   models are identical.
> - **⚠️ᵉ Unexplained difference.** The predictions differ from the 1-GPU model by more than rounding, and the cause is not
>   confirmed.

Falcata v1.5 trains on 1 to 8 NVIDIA GPUs of a single **Linux** node, with data-parallel NCCL (`tree_learner="serial"`) or feature-parallel (`tree_learner="feature"`) training, with near-complete CUDA feature parity (see the exceptions below).

> **Platform requirement (Linux only for single-booster NCCL):** Multi-GPU training of a single `Booster` (`num_gpu > 1`) uses NCCL collectives (`libnccl.so.2`) and is supported on **Linux only** (Windows CUDA builds are single-GPU for single-booster training because `USE_NCCL=OFF`, and Apple Silicon macOS uses single-GPU Metal via `device_type="metal"`). By contrast, batched multi-GPU ensemble/CV sharding (`flc.cv(..., batched=True)` / `FLC_EnsembleTrainCUDAEx3`) shards independent fold/member workers across CUDA devices under `USE_CUDA` without requiring NCCL.

First measurements:

- **200M rows × 64 features (100 trees, depth 8):**
  - **8× RTX PRO 6000 Blackwell (PCIe Gen5, no NVLink):** `17.27 s → 2.10 s` (8.21× ⚠️ᵃ)
  - **8× H100 80GB SXM (NVLink 4.0):** `13.44 s → 1.99 s` (6.76×, 84.5% efficiency)
- **50M rows × 64 features (200 trees, depth 8):**
  - **8× RTX PRO 6000 (PCIe):** `6.80 s → 1.05 s` (6.49×; 13.6× faster than 1-GPU XGBoost 3.5.0 at `14.31 s` ⚠️ᶜ)
  - **8× H100 (NVLink):** `6.90 s → 1.54 s` (4.49×; 10.1× faster than 1-GPU XGBoost 3.5.0 at `15.46 s` ⚠️ᶜ)
- **Synthetic Numerai-shaped data (2.7M × 2,376 integer 0–4 features):**
  - A single 2,000-tree model on 1 GPU takes 3.53 s on RTX PRO 6000 and 4.52 s on H100. 1-GPU XGBoost 3.5.0 takes `165.72 s` on H100 (36.6×).
  - Batched `k = 16`-fold CV (`flc.cv(..., nfold=16, batched=True)`, 1,000 trees/fold) goes from `38.11 s` to `8.23 s` (4.63×, 0.51 s/fold, full `oof_max_diff = 0.0`) on 8× RTX PRO 6000. A single 50M × 1,000F model goes from `10.77 s` to `1.57 s` (6.88× ⚠️ᵃ).

---

## Quick Start

### 1. Install the NCCL runtime

Falcata loads `libnccl.so.2` dynamically at runtime (`dlopen`) so single-GPU installs stay lightweight. Install the `multigpu` extra (or provide any NCCL 2.x library on your loader path):

```bash
pip install "falcata[multigpu]"
```

If `libnccl.so.2` is absent at runtime, Falcata logs a warning and continues safely on 1 GPU.

### 2. Train across multiple GPUs

Pass `"num_gpu": N` (and optionally `"gpu_device_id_list": "0,1,2,3"`). Ensure `num_threads` is unset (auto) or at least `num_gpu` (NCCL initialization requires at least one host worker thread per GPU). No Dask cluster or `mpirun` needed:

```python
import falcata as flc

params = {
    "device_type": "cuda",
    "num_gpu": 8,                  # data-parallel NCCL across 8 GPUs (requires num_threads >= num_gpu)
    "objective": "regression",
    "max_depth": 8,
    "num_leaves": 255,
    "quant_mode": "fixedpoint",    # integer histograms
    "learning_rate": 0.05,
}
dtrain = flc.Dataset(X, label=y, params={"device_type": "cuda"})
booster = flc.train(params, dtrain, num_boost_round=200)
```

For wide feature matrices with moderate row counts, switch to in-process single-node **feature-parallel** training with `"tree_learner": "feature"` (full rows on each GPU, feature stripes across GPUs, lightweight host-side winner merge).

---

## Provisional Scaling Measurements: 8× H100 NVLink vs. 8× RTX PRO 6000 PCIe

All measurements below were collected on dedicated Nebius nodes:
- **8× NVIDIA H100 80GB HBM3 SXM** (NVLink 4.0, 18× 26.56 GB/s links per GPU)
- **8× NVIDIA RTX PRO 6000 Blackwell Server Edition 96GB** (PCIe Gen5, **no NVLink**)

![Falcata v1.5 Multi-GPU Scaling: NVLink vs. PCIe Gen5](docs/assets/images/multigpu_scaling_nvlink_vs_pcie.png)

*Provisional: the plot also shows the values marked ⚠️ in the table below.*

### Data-Parallel Scaling Table (Depth 8, Quantized Fixed-Point unless noted)

| Workload | Hardware | 1 GPU | 2 GPUs | 4 GPUs | 8 GPUs | 8-GPU Speedup | 1-GPU Parity (`pred_head`) ⚠️ᵈ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **200M × 64F** (100 trees) | 8× RTX PRO 6000 (PCIe) | 17.27 s | 8.68 s (1.99× ⚠️ᵃ) | 4.24 s (4.07× ⚠️ᵃ) | 2.10 s | 8.21× ⚠️ᵃ | `0.0` |
| **200M × 64F** (100 trees) | 8× H100 SXM (NVLink) | 13.44 s | 6.98 s (1.93×) | 3.62 s (3.72×) | **1.99 s** | **6.76×** | `0.0` |
| **100M × 64F** (100 trees) | 8× RTX PRO 6000 (PCIe) | 8.15 s | 4.10 s (1.99× ⚠️ᵃ) | 1.99 s (4.10× ⚠️ᵃ) | 1.09 s | 7.46× ⚠️ᵃ | `0.0` |
| **100M × 64F** (100 trees) | 8× H100 SXM (NVLink) | 7.20 s | 3.81 s (1.89×) | 2.06 s (3.49×) | **1.23 s** | **5.86×** | `0.0` |
| **50M × 64F** (200 trees)\* ⚠️ᵇ | 8× RTX PRO 6000 (PCIe) | 6.78 s | 3.48 s (1.95×) | 1.89 s (3.58×) | 1.05 s | 6.49×\* | `0.0` |
| **50M × 64F** (200 trees) | 8× H100 SXM (NVLink) | 6.90 s | 3.86 s (1.79×) | 2.31 s (2.99×) | **1.54 s** | **4.49×** | `0.0` |
| **20M × 256F** (100 trees) | 8× H100 SXM (NVLink) | 5.25 s | 2.95 s (1.78×) | 1.85 s (2.83×) | **1.26 s** | **4.17×** | `0.0` |
| **20M × 256F** (100 trees) | 8× RTX PRO 6000 (PCIe) | 3.81 s | 2.29 s (1.67×) | 1.47 s (2.60×) | **1.13 s** | **3.36×** | `0.0` |
| **10M × 64F** (200 trees, FP64 non-quant) | 8× H100 SXM (NVLink) | 2.85 s | 1.69 s (1.69×) | 0.95 s (2.99×) | **0.68 s** | **4.20×** | `2.1e-14` |
| **10M × 64F** (200 trees, quant) | 8× H100 SXM (NVLink) | 1.48 s | 1.02 s (1.46×) | 0.72 s (2.07×) | **0.59 s** | **2.53×** | `0.0` |
| **10M × 64F** (200 trees, quant)\* ⚠️ᵇ | 8× RTX PRO 6000 (PCIe) | 1.09 s | 0.86 s (1.28×) | 0.68 s (1.60×) | 0.57 s | 1.90×\* | `0.0` |

*⚠️ marks are explained at the top of this page. \*Parity column reports `pred_head_max_diff` (max absolute difference over the first 8 predictions). On 50M and 10M RTX PRO 6000 rows, the 1/2/4-GPU columns match the pre-PR-#1156 sweep plotted in Figure 1B (`6.78 s → 1.23 s`, `5.53×` on 50M; `1.09 s → 0.64 s` on 10M), while the 8-GPU time and speedup show the paired post-PR-#1156 Level-0 construct grid fix (`6.80 s → 1.05 s`, `6.49×` on 50M; `1.09 s → 0.57 s`, `1.90×` on 10M). Reference 1-GPU XGBoost 3.5.0 fit times: 50M×64F takes `14.31 s` on RTX PRO 6000 and `15.46 s` on H100; 10M×64F takes `5.12 s` on RTX PRO 6000 and `5.76 s` on H100.*

### Do I Need NVLink?

**Provisionally, for most large tabular workloads: no.** The PCIe speedups on the largest data are in doubt (⚠️ᵃ); the 8-GPU times themselves do not depend on the doubtful 1-GPU times.

1. **Per-tree histogram traffic is small and independent of row count.** A depth-8, 64-feature quantized tree moves about **14.2 MiB/tree per GPU** (ring estimate reported by `FALCATA_NCCL_STATS=1`) whether the dataset has 10M rows or 200M rows, while histogram construction scales down with `N / num_gpu`.
2. **On 200M rows, both machines take about the same time with 8 GPUs:** 8× RTX PRO 6000 PCIe `2.10 s` (8.21× ⚠️ᵃ), 8× H100 NVLink `1.99 s` (6.76×). The PCIe machine has 96 GB VRAM per card (768 GB aggregate).
3. **Where NVLink still helps:** small-to-medium single models (e.g., 10M rows) or very wide dense trees (`256+` un-subsampled features per tree) where per-tree compute is `< 5 ms` and collective latency matters more than compute throughput. On 10M×64F, NVLink P2P reaches `2.53×` (`0.59 s`) vs. PCIe `1.90×` (`0.57 s`).

---

## Numerai-Shaped Workloads: Single-Model vs. Batched Ensembles

The workloads below use **synthetic integer 0–4 feature matrices** matching Numerai v5's shape and cardinality (`2.7M × 2,376F`, scaled up to `50M × 1,000F`). Why didn't a single 2.7M × 2,376F model speed up 8× across 8 GPUs? Because **1-GPU Falcata already finishes all 2,000 trees in 3.53 s on RTX PRO 6000 (4.52 s on H100)** — 36.6× faster than 1-GPU XGBoost 3.5.0 (`165.72 s`) on the H100 — leaving only `1.77 ms/tree`, right at the NCCL collective latency floor.

When you scale **either** dataset size **or** ensemble size (`k`-fold batched CV across GPUs), multi-GPU training was faster in these first runs:

![Numerai-Shaped Workloads: Data-Parallel Scaling vs. Batched Ensembles](docs/assets/images/multigpu_numerai_scaling.png)

*Provisional: the plot also shows the values marked ⚠️ in the table below.*

| Synthetic Numerai-Shaped Workload (8× RTX PRO 6000 PCIe) | 1 GPU | 2 GPUs | 4 GPUs | 8 GPUs | 8-GPU Speedup | 1-GPU Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **50M × 1,000F** (`col=0.2`, 300 trees) | 10.77 s | 5.25 s (2.05× ⚠️ᵃ) | 2.63 s (4.10× ⚠️ᵃ) | 1.57 s | 6.88× ⚠️ᵃ | `0.0` *(pred_head)* ⚠️ᵈ |
| **25M × 2,376F** (`col=0.5`, 200 trees) | 23.90 s | 13.13 s (1.82×) | 7.56 s (3.16×) | **4.55 s** | **5.25×** | `0.0` *(pred_head)* ⚠️ᵈ |
| **25M × 2,376F** (`col=0.1`, 500 trees) | 7.40 s | 4.01 s (1.85×) | 2.35 s (3.15×) | **1.70 s** | **4.36×** | `0.0` *(pred_head)* ⚠️ᵈ |
| **10M × 1,000F** (`col=0.2`, 1,000 trees) | 6.02 s | 4.03 s (1.49×) | 3.04 s (1.98×) | **2.57 s** | **2.35×** | `0.0` *(pred_head)* ⚠️ᵈ |
| **2.7M × 2,376F** — `k = 8` CV folds (`flc.cv`, 1,000 trees/fold) | 20.33 s | 10.87 s (1.87×) | 6.98 s (2.92×) | **5.40 s** (`0.68 s/fold`) | **3.76×** | `0.0` *(full OOF)* |
| **2.7M × 2,376F** — `k = 16` CV folds (`flc.cv`, 1,000 trees/fold) | 38.11 s | 21.18 s (1.80×) | 11.57 s (3.29×) | **8.23 s** (`0.51 s/fold`) | **4.63×** | `0.0` *(full OOF)* |

**Practical rule of thumb:**
- **Single model takes `< 5 s` on 1 GPU (e.g., < 10M rows):** keep `num_gpu=1` per model and parallelize across GPUs over CV folds, seeds, or HPO trials — e.g. `flc.cv({"device_type": "cuda", "num_gpu": N, ...}, dtrain, nfold=k, batched=True)` or multi-GPU `DiverseEnsemble`. Note that very small batched CV runs can peak below 8 GPUs (for example, 8-fold CV on 2M × 64F peaked at 4 GPUs: `1.95×` on H100 and `1.59×` on RTX PRO 6000, dropping to `1.44×` / `1.13×` at 8 GPUs); 8-GPU batched CV shines when per-fold work or `k` is larger.
- **Single model takes `≥ 5 s` on 1 GPU (e.g., 25M–200M+ rows, or doesn't fit in 1 GPU's VRAM):** use `num_gpu=N` data-parallel NCCL to cut wall time and pool VRAM across all GPUs.

---

## Wire Traffic & Transport Diagnostics (`FALCATA_NCCL_STATS=1`)

Set `FALCATA_NCCL_STATS=1` to print instrumented tree-learner collective counts, payload totals, and estimated **per-GPU** ring wire traffic (note: the logger's `MB` and `KB` field names report binary MiB = 1,024² B and KiB = 1,024 B):

```bash
FALCATA_NCCL_STATS=1 python train.py
# [nccl-traffic] ranks=8 trees=200 collectives=3603 hist_bytes=3355443200
#   split_bytes=49152000 meta_bytes=204816 payload_MB=3247.070 wire_MB=2841.357
#   wire_KB_per_tree=14547.75   # = 14.21 MiB/tree per GPU (ring estimate)
```

![NCCL Wire Traffic & Transport Impact](docs/assets/images/multigpu_wire_traffic_and_transport.png)

*Provisional, like all timings on this page.*

### Key Architectural Wins in v1.5
1. **NCCL P2P is now enabled by default** (v1.4 forced `NCCL_P2P_DISABLE=1`). On 8× H100 NVLink, P2P is **1.23×–1.63× faster** than host-staged SHM across 10M–50M rows (including 10M binary at `1.63×`) with **0 hangs across 20× repeated 8-GPU stress runs** (`repeat_max_diff = 0.0`). On PCIe topologies without P2P, NCCL selects the PCIe/SHM path automatically and stays within ~5% of explicit `NCCL_P2P_DISABLE=1` (`0.684 s` vs. `0.650 s` on 10M×64F 4-GPU; `2.57 s` vs. `2.53 s` on 10M×1,000F 8-GPU). You can still export `NCCL_P2P_DISABLE=1` if your host IOMMU/PCIe topology requires host staging.
2. **Quantization halves per-GPU wire traffic** (`28.2 → 14.2 MiB/tree/GPU` on 64F depth-8) while making integer histogram sums order-invariant across rank counts.
3. **Colsample-aware bin compaction** only ships active bins for the current tree's feature sample, shrinking a 2,376-feature Numerai-shaped tree at `feature_fraction=0.1` down to **1.23 MiB/tree/GPU**.
4. **ReduceScatter + Split AllGather**: when eligible, each rank reduces and searches only its `1/N` feature slice, cutting both collective traffic and split-finder compute.
5. **Opt-in FP32 non-quantized histograms**: export `FALCATA_NCCL_FP32_HIST=1` with `cuda_precision="fp32"` and `quant_mode="none"` to halve non-quantized histogram traffic on eligible dense scalar numerical histograms (excluding forced splits, large-bin fallback, and ordered constructs; all ranks run an `ncclMin` consensus check so mismatched env vars cannot hang).

---

## Feature Parity & Exceptions (`num_gpu > 1`)

As of Falcata v1.5, **nearly every single-GPU CUDA training mode, objective, sampling strategy, tree family, and `Booster` API works on `num_gpu > 1`** (both data-parallel `tree_learner="serial"` and single-node feature-parallel `tree_learner="feature"`):

| Category | Multi-GPU (`num_gpu > 1`) Support |
| --- | --- |
| **Boosting types** | `gbdt`, `rf` (including `rf_breiman_leaves=True` and CLI continuation), `dart` (standard & `xgboost_dart_mode`, uniform & weighted drop) |
| **Sampling strategies** | Full GPU Philox row bagging, balanced bagging, `bagging_by_query=True` *(row-partitioned query training requires at least one nonempty query per GPU; use fewer GPUs or `tree_learner="feature"` otherwise)*, `goss` (including RF+GOSS), `mvs`, `row_mult` |
| **Quantized & non-quantized** | `quant_mode="fixedpoint"`, `"stochastic"`, `"none"` everywhere single-GPU supports quantization (`split_axis="sparse_oblique"` and CUDA `era_split_mode` are non-quantized on both 1 and N GPUs) across both hybrid level-wise flow and classic leaf-wise per-split flow, unlimited depth, `feature_fraction_bynode`, `forcedsplits_filename`, and CEGB (including `cegb_penalty_feature_lazy`) |
| **Tree structures & split axes** | Axis-aligned leaf-wise, `tree_growth="oblivious"`, `split_axis="sparse_oblique"` (`histogram`/`adaptive`/`exact` split modes × `continuous`/`binary`/`mhld` weights), `linear_tree=True` & `linear_split_gain=True`, `honest=True`, `tree_mode="vector_leaf"` (quantized & non-quantized, SketchBoost `top_k`/`random_proj`/`random_sample`, full-T refit) |
| **Objectives & regularization** | All built-in CUDA objectives (regression, L1/quantile/MAPE/multi-quantile via cross-rank GPU radix selection, binary, multiclass, `multi_regression`, ranking, `survival_cox`, `distributional`, `fairgbm`, `era_corr`, `era_sharpe`), custom Python/C `fobj`, `langevin=True`, `model_shrink_rate > 0`, `nesterov=True`, `trees_per_gradient > 1`, `pgbm_leaf_variance=True`, `era_split_mode`, `feature_neutral_lambda > 0` |
| **GPU metrics & early stopping** | All built-in CUDA metrics — including GPU radix-sort AUC, PR-AUC, ranking metrics, fairness metrics, era metrics, and `cox_nll`/`c_index` — compute on GPU (feature-parallel training metrics and validation metrics stay device-resident; row-partitioned `tree_learner="serial"` training metrics gather per-rank scores through host memory before GPU evaluation) |
| **Booster lifecycle & views** | Python `Booster`: `set_feature_views(...)` (rotating multi-view training, bagging sync, CEGB sync, rollback), `refit(...)` *(same constraints as 1-GPU: rejects vector-leaf models and active feature views)*, `rollback_one_iter()`, `reset_parameter(...)`, `update(train_set=...)` (including switching Datasets), `shuffle_models()`; C++ `Boosting`: `SetAllowedFeatures()`, `MergeFrom()`, `GetTrainingScore()` |

### Remaining Single-GPU-Only Exceptions

The following combinations are explicitly rejected when `num_gpu > 1` (use `num_gpu=1` instead):

- `oob_early_stopping_window > 0`
- Missing (`NaN`) training labels in `multi_regression`, `multi_label`, and `multi_quantile`
- Custom per-node feature sampling/gain controls (`split_select_weights`, `always_split_variables`, `feature_groups`, `feature_group_weights`)
- Multi-target `tree_mode="vector_leaf"` with `boosting="rf"` or `"dart"`
- `tree_mode="vector_leaf"` with `tree_growth="oblivious"`
- `tree_mode="vector_leaf"` with `era_split_mode`
- `objective="era_corr"` or `"era_sharpe"` with `num_class > 1`

*(Additionally, `feature_fraction_bylevel` is expected to work with `num_gpu > 1`, but has not yet been verified on multi-GPU hardware.)*

### 1-GPU Parity Notes (Provisional Measurements)
- **Quantized constant-Hessian objectives** (e.g., data-parallel L2 regression, `multi_regression`, RF, DART, bagging, and axis-aligned feature-parallel leaf-wise): measured `pred_head_max_diff = 0.0` ⚠️ᵈ (and full `oof_max_diff = 0.0` on CV) across 2, 4, and 8 GPUs because integer histogram sums are order-invariant. Note that root statistics and `quant_train_renew_leaf=True` still use FP64 reductions, and feature-parallel with categoricals plus by-node sampling differed by `0.0736` ⚠️ᵉ on the pre-PR-#1167 8-GPU run.
- **Non-quantized FP64**: measured `2.1e-14` to `9.9e-14` max prediction diff on 10M rows (`5.6e-17` on 65,536 rows) due to cross-rank floating-point summation order.
- **Variable-Hessian quantized objectives** (e.g., binary logloss, multiclass): measured max prediction diffs were `0.004–0.012` on 10M/50M binary runs, up to `0.14` on 6-class multiclass, and `0.967` on a 1% imbalanced robust-scale q64 run (all ⚠️ᵉ). We suspect that the order of the per-chunk FP64 root sums breaks near-ties between splits differently for each number of GPUs, but have not confirmed it.
- **Verification scope**: 88/88 randomized multi-GPU parity configs passed with 0 failures on 8× RTX PRO 6000 PCIe on the PR `#1156` baseline (core data-parallel, feature-parallel, RF, DART, bagging, quantized/non-quantized). The additional modes lifted in PRs `#1167`, `#1172`, `#1180`, and `#1195` are verified by dedicated C++/CUDA tests, `compute-sanitizer` memcheck, and 2-GPU pytest parity suites.

---

## See Also

- [Multi-GPU & Distributed Training Guide](docs/guides/multi-gpu-and-distributed.md) — covers single-node multi-GPU alongside multi-machine CPU sockets/MPI and Dask integration.
- [Falcata 1.5.0 Release Notes](docs/release-notes/1.5.0.md)
