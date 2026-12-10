# Multi-GPU & Distributed Training

Falcata supports three scaling tiers beyond a single GPU:

1. **Single-node multi-GPU via NCCL** (`num_gpu > 1`)
2. **Multi-machine distributed learning** (`tree_learner="feature"|"data"|"voting"`, sockets or MPI)
3. **Dask distributed estimators** (`DaskFalcataRegressor`, `DaskFalcataClassifier`, `DaskFalcataRanker`)

---

## Single-Node Multi-GPU Training (`num_gpu > 1`)

When a dataset exceeds the VRAM of a single GPU, partition it across multiple GPUs on the same host with `num_gpu` and `gpu_device_id`:

```python
import falcata as flc

params = {
    "device_type": "cuda",
    "num_gpu": 4,          # number of GPUs on this node
    "gpu_device_id": 0,    # master GPU ID (-1 = default device)
    "objective": "binary",
    "num_leaves": 127,
    "max_depth": 7,        # required when quantized gradients are active (2^7 <= 127 + 1)
    "quant_mode": "fixedpoint",
}
booster = flc.train(params, dtrain, num_boost_round=500)
```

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
    - **Host-staged NCCL transport**: By default, the multi-GPU trainer sets `NCCL_P2P_DISABLE=1` (unless already explicitly set in your environment) and exchanges histograms over host-staged transport. Multi-GPU is designed for **datasets that do not fit on one GPU** — on small/medium data that fits on a single card, `num_gpu > 1` is typically several times slower than `num_gpu=1`.
    - **Quantized training requires depth-limited trees**: When `num_gpu > 1` and gradient quantization is active (`quant_mode` other than `"none"`, including via `use_quantized_grad=True` or `deterministic=True`), you **must** specify a depth-limited configuration:
      - a positive `max_depth` with `2^max_depth <= num_leaves + 1` (e.g., `num_leaves=127, max_depth=7`), or `num_leaves=2`,
      - no forced splits, and no CEGB.
      - Otherwise training fails fast with `"multi-GPU + quantized gradients requires the hybrid level flow"`.
    - **Determinism**: Models trained with `num_gpu > 1` differ from single-GPU models (due to cross-rank histogram reduction order) and are **not guaranteed run-to-run deterministic** even when `deterministic=True`.
    - **Sparse-to-dense threshold**: With `dense_rowdata=on`, multi-GPU decides once across all ranks based on the largest rank's row count and the smallest GPU's VRAM.

---

## Distributed Learning

For multi-machine training (CPU or multi-node GPU), set `tree_learner` along with network topology parameters:

| `tree_learner` | Aliases | How It Scales | Best When |
| --- | --- | --- | --- |
| `"serial"` *(default)* | — | Single machine (supports `num_gpu >= 1`). | Data fits on one node. |
| `"data"` | `data_parallel` | Partitions rows across machines; all-reduces histograms per level using Reduce-Scatter. | Many rows, moderate number of features. |
| `"feature"` | `feature_parallel` | Partitions features across machines; each worker finds local best splits and broadcasts winning row partitions. | Very wide feature matrices, moderate row count. |
| `"voting"` | `voting_parallel` | Two-stage top-`k` (`top_k`, default `20`) voting across data-parallel workers to reduce communication cost on both many rows and many features. | Large row count **and** large feature count. |

### Network Configuration Parameters

When using socket-based distributed training (no MPI build required):

```python
params = {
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
# ... train ...
booster.free_network()
```

For MPI clusters, build Falcata with `-DUSE_MPI=ON` and launch via `mpirun`. Each machine in a distributed job can also use a different `num_gpu` count.

---

## Dask Integration

Install the Dask extra:

```bash
pip install "falcata[dask]"
```

Falcata provides scikit-learn-compatible Dask estimators (and `DaskLGBM*` aliases) that orchestrate distributed training over `dask.array` and `dask.dataframe` collections across a `dask.distributed.Client`:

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
