# Multi-GPU & Distributed Training

Falcata supports three scaling tiers beyond a single GPU:

1. **Single-node multi-GPU via NCCL** (`device_type="cuda"`, `num_gpu > 1`, `boosting="gbdt"|"rf"|"dart"`)
2. **Multi-machine distributed learning on CPU** (`device_type="cpu"`, `tree_learner="data"|"voting"` via sockets or MPI)
3. **Dask distributed estimators on CPU** (`DaskFalcataRegressor`, `DaskFalcataClassifier`, `DaskFalcataRanker` with `device_type="cpu"`)

---

## Single-Node Multi-GPU Training (`num_gpu > 1`)

When a dataset exceeds the VRAM of a single GPU, partition it across multiple GPUs on the same host with `num_gpu` (and optionally `gpu_device_id` or `gpu_device_id_list`):

```python
import falcata as flc

params = {
    "device_type": "cuda",
    "num_gpu": 4,                # number of GPUs on this node
    "gpu_device_id": 0,          # master GPU ID (-1 = default device)
    # "gpu_device_id_list": "0,1,2,3",  # optional explicit GPU IDs
    # "tree_learner": "serial",  # default: row-split across GPUs; "feature" = single-node feature-split
    "objective": "binary",
    "num_leaves": 127,
    "max_depth": 7,              # required when quantized gradients are active (2^7 <= 127 + 1)
    "quant_mode": "fixedpoint",
}
booster = flc.train(params, dtrain, num_boost_round=500)
```

- **Row-split vs feature-split on a single node**: `tree_learner="serial"` (default) partitions rows across GPUs; `tree_learner="feature"` with `num_gpu > 1` selects Falcata's in-process single-node **feature-parallel** multi-GPU strategy (full rows on each GPU, feature stripes across GPUs, small per-level winner merge).
- **1.4.0 NCCL execution overhaul**: Multi-GPU NCCL training runs on a persistent worker thread pool with dedicated non-blocking streams, packed collectives, and compacted level reductions, eliminating per-iteration thread spawn and legacy default-stream sync hazards.
- **Opt-in FP32 NCCL histograms (`FALCATA_NCCL_FP32_HIST`)**: By default, multi-GPU NCCL keeps histograms in verified FP64. Set `FALCATA_NCCL_FP32_HIST=1` to opt into FP32 histograms when `cuda_precision="fp32"` (all ranks run a cross-rank `ncclMin` consensus so mismatched per-node environment variables cannot diverge or hang).
- **Boosting types & row bagging**: Multi-GPU NCCL training supports `boosting="gbdt"`, `boosting="rf"`, and `boosting="dart"` (including standard and `xgboost_dart_mode`, uniform and weighted drop, GPU-native Philox row bagging, and balanced bagging; `bagging_by_query=True` is supported with `tree_learner="feature"` and rejected with row-partitioned `tree_learner="serial"`). Single-GPU-only features fail fast with `FalcataError` when `num_gpu > 1`, including `boosting="goss"` / `data_sample_strategy="goss"` / `"mvs"`, `rf_breiman_leaves=True`, `langevin=True`, `model_shrink_rate > 0`, `row_mult`, `nesterov=True`, `pgbm_leaf_variance=True`, `era_split_mode != "none"`, `feature_neutral_lambda > 0`, `linear_split_gain=True`, `tree_growth="oblivious"`, `split_axis="sparse_oblique"`, `tree_mode="vector_leaf"`, `cegb_penalty_feature_lazy` / `per_object_feature_penalties`, objectives `multi_quantile`, `distributional`, `fairgbm`, `era_corr`, `era_sharpe`, `mape`, and objectives requiring leaf-output renewal under `rf`/`dart`. Single-node multi-GPU also supports `objective="survival_cox"` (synchronizing global Breslow risk sets across ranks via time-bucket `NCCLAllReduce`) and `cox_nll` / `c_index`. Changing `num_gpu` from `<= 1` to `> 1` via `reset_parameter()` is rejected cleanly.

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

### Important Constraints & Performance Characteristics

!!! warning "Multi-GPU is for capacity, not small-data speed"
    - **Host-staged NCCL transport (`NCCL_P2P_DISABLE`)**: By default, the multi-GPU trainer sets `NCCL_P2P_DISABLE=1` (unless already explicitly set in your environment) and exchanges histograms over host-staged transport until full 2×GPU P2P hardware re-verification completes. Following the 1.4.0 non-blocking stream and persistent worker-pool overhaul, you can export `NCCL_P2P_DISABLE=0` to test P2P transport on P2P-capable topologies. Multi-GPU is designed for **datasets that do not fit on one GPU** — on small/medium data that fits on a single card, `num_gpu > 1` is typically several times slower than `num_gpu=1`.
    - **Quantized training requires depth-limited trees**: When `num_gpu > 1` and gradient quantization is active (`quant_mode` other than `"none"`, including via `use_quantized_grad=True` or `deterministic=True`), you **must** specify a depth-limited configuration:
      - a positive `max_depth` with `2^max_depth <= num_leaves + 1` (e.g., `num_leaves=127, max_depth=7`), or `num_leaves=2`,
      - no forced splits, and no CEGB.
      - Otherwise training fails fast with `"multi-GPU + quantized gradients requires the hybrid level flow"`.
    - **Determinism**: Models trained with `num_gpu > 1` differ from single-GPU models (due to cross-rank histogram reduction order) and are **not guaranteed run-to-run deterministic** even when `deterministic=True`.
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
