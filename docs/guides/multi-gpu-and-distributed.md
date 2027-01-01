# Multi-GPU & Distributed Training

Falcata supports three scaling tiers beyond a single GPU:

1. **Single-node multi-GPU via NCCL (Linux only)** (`device_type="cuda"`, `num_gpu > 1`, `boosting="gbdt"|"rf"|"dart"`)
2. **Multi-machine distributed learning on CPU** (`device_type="cpu"`, `tree_learner="data"|"voting"` via sockets or MPI)
3. **Dask distributed estimators on CPU** (`DaskFalcataRegressor`, `DaskFalcataClassifier`, `DaskFalcataRanker` with `device_type="cpu"`)

---

## Single-Node Multi-GPU Training (`num_gpu > 1`, Linux Only)

!!! note "Linux only"
    Single-node multi-GPU CUDA training (`num_gpu > 1`) is supported on **Linux only** (`USE_NCCL=ON` by default on Linux). Windows CUDA builds are single-GPU only (`USE_NCCL=OFF`, as NVIDIA NCCL has no official Windows distribution), and macOS uses single-GPU Apple Silicon Metal (`device_type="metal"`).

Partition large datasets across 2–8 GPUs on a single Linux host with `num_gpu` (and optionally `gpu_device_id` or `gpu_device_id_list`). For full 8× H100 NVLink vs. 8× RTX PRO 6000 PCIe scaling curves, Numerai batched-ensemble numbers, and wire-traffic diagnostics, see [`MULTI_GPU.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/MULTI_GPU.md).

```python
import falcata as flc

params = {
    "device_type": "cuda",
    "num_gpu": 4,                # number of GPUs on this node (requires num_threads >= num_gpu)
    "gpu_device_id": 0,          # master GPU ID (-1 = default device)
    # "gpu_device_id_list": "0,1,2,3",  # optional explicit GPU IDs
    # "tree_learner": "serial",  # default: row-split NCCL; "feature" = single-node feature-split
    "objective": "binary",
    "num_leaves": 127,
    "max_depth": 7,
    "quant_mode": "fixedpoint",
}
booster = flc.train(params, dtrain, num_boost_round=500)
```

- **Row-split vs. feature-split on a single node**: `tree_learner="serial"` (default) partitions rows across GPUs via NCCL (ReduceScatter + split AllGather when eligible, falling back to AllReduce); `tree_learner="feature"` with `num_gpu > 1` selects Falcata's in-process single-node **feature-parallel** multi-GPU strategy (full rows on each GPU, feature stripes across GPUs, lightweight host-side winner merge). Ensure `num_threads` is unset (auto) or at least `num_gpu`, or NCCL initialization will fail.
- **Near-complete feature parity (v1.5)**: `num_gpu > 1` supports nearly every single-GPU CUDA boosting type (`gbdt`, `rf` including `rf_breiman_leaves=True` and CLI continuation, `dart`), every sampling strategy (GPU Philox bagging, balanced bagging, `bagging_by_query=True` when each rank receives at least one nonempty query, `goss`, `mvs`, `row_mult`), quantized and non-quantized gradients everywhere single-GPU supports quantization (both hybrid level-wise flow and classic leaf-wise per-split flow, unlimited depth, `feature_fraction_bynode`, `forcedsplits_filename`, CEGB including `cegb_penalty_feature_lazy`), all tree families (`tree_growth="oblivious"`, `split_axis="sparse_oblique"`, `linear_tree=True` / `linear_split_gain=True`, `honest=True`, `tree_mode="vector_leaf"` with SketchBoost), all built-in CUDA objectives (including `regression_l1`, `quantile`, `mape`, `multi_quantile` via cross-rank GPU radix selection, `survival_cox`, `distributional`, `fairgbm`, `era_corr`, `era_sharpe`) plus custom `fobj`, all regularization/acceleration modes (`langevin`, `model_shrink_rate`, `nesterov`, `trees_per_gradient > 1`, `pgbm_leaf_variance=True`, `era_split_mode`, `feature_neutral_lambda`), GPU-computed metrics/early stopping (including GPU radix-sort AUC/PR-AUC), and full `Booster` lifecycle APIs (Python: `set_feature_views`, `refit`, `rollback_one_iter`, `reset_parameter`, `update(train_set=...)`, `shuffle_models`; C++ `Boosting`: `SetAllowedFeatures`, `MergeFrom`, `GetTrainingScore`). **Exceptions requiring `num_gpu=1`**: `oob_early_stopping_window > 0`, missing (`NaN`) training labels in `multi_regression`/`multi_label`/`multi_quantile`, custom per-node feature controls (`split_select_weights`, `always_split_variables`, `feature_groups`, `feature_group_weights`), multi-target `tree_mode="vector_leaf"` with `boosting="rf"` or `"dart"`, `tree_mode="vector_leaf"` with `tree_growth="oblivious"` or `era_split_mode`, and `objective="era_corr"` / `"era_sharpe"` with `num_class > 1`. Changing `num_gpu` via `reset_parameter()` is rejected cleanly.
- **`feature_fraction_bylevel`** is expected to work with `num_gpu > 1`, but has not been run there yet.
- **NCCL P2P default & wire-traffic telemetry**: v1.5 enables NCCL P2P transport by default (previously forced `NCCL_P2P_DISABLE=1` in 1.4.0), improving 8× H100 NVLink fit time by 1.23×–1.63× while staying within ~5% on measured PCIe topologies. Export `NCCL_P2P_DISABLE=1` only if a host IOMMU/PCIe topology requires host staging. Export `FALCATA_NCCL_STATS=1` to print instrumented tree-learner collective counts, payload totals, and estimated per-GPU ring wire traffic (logger `MB`/`KB` labels denote MiB/KiB).
- **Opt-in FP32 NCCL histograms (`FALCATA_NCCL_FP32_HIST`)**: By default, non-quantized multi-GPU NCCL keeps histograms in verified FP64. Set `FALCATA_NCCL_FP32_HIST=1` with `cuda_precision="fp32"` to halve non-quantized histogram traffic on eligible dense scalar numerical histograms (excluding forced splits, large-bin fallback, and ordered constructs; all ranks run an `ncclMin` consensus so mismatched env vars cannot diverge or hang).

### Installing the NCCL Runtime

`num_gpu > 1` dynamically loads `libnccl.so.2` via `dlopen` at runtime — Falcata does not hard-link against NCCL so single-GPU installs stay lightweight. Provide `libnccl.so.2` in any of these ways:

1. **Recommended**: install the `multigpu` extra:
   ```bash
   pip install "falcata[multigpu]"
   ```
   (Installs `nvidia-nccl-cu12`; verified on Falcata's CUDA 13 wheel.)
2. Install another NCCL 2.x wheel that places `libnccl.so.2` under `nvidia/nccl/lib` (such as `nvidia-nccl-cu13`).
3. Have a system `libnccl.so.2` available on the dynamic linker path (`LD_LIBRARY_PATH` / `/usr/lib`).

If `libnccl.so.2` is not found at runtime, Falcata logs a warning and **continues training on 1 GPU** rather than crashing.

### Scaling Guidance & Parity Notes

![Falcata v1.5 Multi-GPU Scaling: NVLink vs. PCIe Gen5](../assets/images/multigpu_scaling_nvlink_vs_pcie.png)

!!! tip "When to use data-parallel `num_gpu > 1` vs. multi-model parallelism (and NVLink vs. PCIe)"
    - **Large datasets (≥ 25M–200M rows, or exceeding single-GPU VRAM)**: Data-parallel NCCL scales near-linearly to super-linearly — **8.21×** on 8× RTX PRO 6000 PCIe (`17.27 s → 2.10 s`) and **6.76×** on 8× H100 SXM NVLink (`13.44 s → 1.99 s`) on 200M × 64F with measured `pred_head_max_diff = 0.0`. **NVLink is not required** for large datasets because per-tree histogram traffic is small and independent of row count (about `14.2 MiB/tree` per GPU on 64F depth-8 quantized; `1.23 MiB/tree` per GPU on 2,376F synthetic Numerai-shaped data with `feature_fraction=0.1`).
    - **Small/fast single models (< 5 s on 1 GPU)**: Keep `num_gpu=1` per model and scale across GPUs over CV folds, seeds, or HPO trials (e.g., 16-fold batched CV on synthetic 2.7M × 2,376F Numerai-shaped data with 1,000 trees/fold scales **4.63×** from `38.11 s → 8.23 s` across 8 GPUs with full `oof_max_diff = 0.0`).
    - **Without a depth limit** (`max_depth=-1`, the default): since 1.5.0 several GPUs grow whole levels at a time, as one GPU does, and give the same trees as the split-by-split loop they replace. Measured on L40S GPUs (PCIe, 100 trees, 63 leaves, default settings), Higgs: 3M rows `0.46 s` on 1 GPU, `0.56 s` on 2, `0.69 s` on 4 (split by split: `3.87 s` on 2); 21M rows (the same rows repeated with small noise) `4.23 s` on 1 GPU, `2.64 s` on 2, `1.92 s` on 4 (split by split: `29.0 s` on 2). Below a few million rows, one GPU is the faster choice.
    - **Repeatability**: with `quant_mode=none`, the last bits of a model can change from run to run (see `deterministic`), and equal gains can then pick another split. Set `deterministic=true` to compare models across GPU counts. `extra_trees` draws other random thresholds on several GPUs, so its trees differ from those of one GPU.
    - **1-GPU parity**: Measured `pred_head_max_diff = 0.0` on quantized constant-Hessian data-parallel workloads (and full `oof_max_diff = 0.0` on CV) because integer histogram sums are order-invariant; root statistics and `quant_train_renew_leaf=True` still use FP64 reductions, non-quantized FP64 measured `2.1e-14` to `9.9e-14` on 10M rows, and variable-Hessian quantized objectives (binary/multiclass) can diverge on razor-thin split ties across rank counts due to cross-rank FP64 root-sum reduction order (see [`MULTI_GPU.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/MULTI_GPU.md)).
    - **Sparse-to-dense threshold**: With `cuda_plan` key `dense_rowdata:on` (default), multi-GPU decides once across all ranks based on the largest rank's row count and the smallest GPU's VRAM.

---

## Distributed Learning

Multi-machine distributed training (sockets, MPI, and Dask) is **CPU-only**: the CUDA learner supports single-machine training only (`tree_learner="serial"`, or `tree_learner="feature"` with `num_gpu > 1`) and aborts with a fatal error if given multi-machine learners such as `data` or `voting`. Always pass **`device_type="cpu"`** on CUDA builds so Falcata does not auto-select CUDA.

| `tree_learner` | Aliases | Scope & Support | Best When |
| --- | --- | --- | --- |
| `"serial"` *(default)* | — | Single machine (CPU or CUDA with `num_gpu >= 1`). | Data fits on one node. |
| `"data"` | `data_parallel` | Multi-machine **CPU only** (Python, C API, Dask, CLI). Partitions rows across machines; all-reduces histograms per level using Reduce-Scatter. | Many rows, moderate number of features. |
| `"voting"` | `voting_parallel` | Multi-machine **CPU only** (Python, C API, Dask, CLI). Two-stage top-`k` (`top_k`, default `20`) voting across data-parallel workers. | Large row count **and** large feature count. |
| `"feature"` | `feature_parallel` | **Two distinct modes**: (1) Single-node **CUDA** with `num_gpu > 1` (in-process feature-split multi-GPU); (2) Multi-machine **CPU CLI only** (rejected in the Python / C API with `"Do not support feature parallel in c api"`). | Very wide feature matrices, moderate row count. |

### Network Configuration Parameters

When using socket-based distributed CPU training (no MPI build required):

```python
params = {
    "device_type": "cpu",
    "tree_learner": "data",
    "num_machines": 4,
    "local_listen_port": 12400,
    "machines": "10.0.0.1:12400,10.0.0.2:12400,10.0.0.3:12400,10.0.0.4:12400",
    "time_out": 120,
}
```

Or manage network lifecycle explicitly on `Booster`:

```python
booster.set_network(
    machines=["10.0.0.1:12400", "10.0.0.2:12400"],
    local_listen_port=12400,
    listen_time_out=120,
    num_machines=2,
)
# ... train with device_type="cpu" ...
booster.free_network()
```

For MPI clusters, build Falcata with `-DUSE_MPI=ON` and launch CPU workers via `mpirun`.

### Row Order and Bin Finding

Every machine finds the bins of a block of the features, from its own rows only, and sends them to the others. If the rows were sorted or grouped before they were divided among the machines (by a feature, by the label, by date or by customer), the bins of a feature cover only the range that one machine holds, and the model can be much less accurate. In a test with 20,000 rows on 2 workers, sorting the rows by an informative feature raised the root mean square error from 0.13 to 0.52.

Falcata compares the machines' samples of every feature while it builds the dataset. When they differ strongly, **every machine logs one warning** that names the features by index and name (largest difference first, as many as fit into one log line and at most 8, then the number of the others, with the machine that differs most; arrays and data frames show the default name `Column_<index>`, text files with a header their column names) and asks you to shuffle the rows before dividing them. This happens in every way into distributed training: Python and Dask, the C API and the command line, with data in memory or in text files. Bins and models are not changed. The warning is shown at `verbosity >= 0`. It is a rule of thumb for strong differences, not a statistical test: a mild order can stay unnoticed. A difference can be intended, for example one region per machine; then the warning can be ignored. Shuffle by `df.sample(frac=1, random_state=0)` before the split, and for ranking data shuffle whole queries together with their group sizes, never single rows.

---

## Dask Integration

Install the Dask extra:

```bash
pip install "falcata[dask]"
```

Falcata provides scikit-learn-compatible Dask estimators (and `DaskLGBM*` aliases) that orchestrate multi-worker **CPU** distributed training over `dask.array` and `dask.dataframe` collections across a `dask.distributed.Client`:

- `falcata.DaskFalcataRegressor` (alias `DaskLGBMRegressor`)
- `falcata.DaskFalcataClassifier` (alias `DaskLGBMClassifier`)
- `falcata.DaskFalcataRanker` (alias `DaskLGBMRanker`)

### Example

```python
import dask.array as da
from dask.distributed import Client, LocalCluster
import falcata as flc

cluster = LocalCluster(n_workers=2, threads_per_worker=2)
client = Client(cluster)

X = da.random.normal(size=(100_000, 32), chunks=(25_000, 32)).astype("float32")
y = (X[:, 0] + 0.5 * X[:, 1]).astype("float32")

model = flc.DaskFalcataRegressor(
    client=client,
    device_type="cpu",    # required on CUDA builds: multi-worker Dask training is CPU-only
    n_estimators=200,
    num_leaves=63,
    max_depth=6,
    learning_rate=0.05,
    tree_learner="data",
)
model.fit(X, y)

# Distributed Dask prediction
dask_preds = model.predict(X)

# Convert to a standard local FalcataRegressor for single-machine serving or saving
local_model = model.to_local()
local_model.booster_.save_model("dask_model.falb")
```

`DaskFalcataClassifier` finds the classes over all workers before training, so a worker may lack rows of a class. Only the distinct labels and their counts are sent to the client, and `class_weight="balanced"` uses the counts of all workers. Shuffle data that is sorted by the label or by a feature: the bin boundaries of a feature come from the rows of one worker, so sorted partitions cost accuracy (see [Row Order and Bin Finding](#row-order-and-bin-finding); Falcata warns about it).
