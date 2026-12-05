# coding: utf-8
"""CUDA quantized init must not allocate dead CPU GradientDiscretizer buffers or RNG tables.

CUDA gradient discretization runs on device with in-kernel Philox noise and never reads the CPU
base class's per-row gradient/hessian vectors or std::mt19937 random tables. Both
SerialTreeLearner::Init (when IsCUDATreeLearner() is true) and CUDAGradientDiscretizer::Init /
ResetConfig must skip those host allocations.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

import falcata as flc

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)

_RSS_PROBE = """
import json, sys, numpy as np, falcata as flc
rows = int(sys.argv[1])
qm = sys.argv[2]
X = np.zeros((rows, 2), dtype=np.int8)
X[::2, 0] = 1
y = (X[:, 0] > 0).astype(np.float32)
params = {
    "device_type": "cuda",
    "objective": "binary",
    "num_leaves": 15,
    "max_depth": 4,
    "max_bin": 15,
    "quant_mode": qm,
    "verbose": -1,
    "seed": 3,
}
ds = flc.Dataset(X, label=y, params=params, free_raw_data=True)
ds.construct()
del X, y
bst = flc.Booster(params=params, train_set=ds)
bst.update()
vm_rss = vm_hwm = None
with open("/proc/self/status", "r", encoding="utf-8") as fh:
    for line in fh:
        if line.startswith("VmRSS:"):
            vm_rss = int(line.split()[1]) / 1024.0
        elif line.startswith("VmHWM:"):
            vm_hwm = int(line.split()[1]) / 1024.0
print(json.dumps({"vm_rss_mb": vm_rss, "vm_hwm_mb": vm_hwm}))
"""


@_REQUIRES_CUDA
def test_cuda_discretizer_init_skips_dead_host_buffers_cuda():
    """Quantized CUDA Booster init must not exceed non-quantized host RSS by dead 40 B/row tables."""
    if not os.path.exists("/proc/self/status"):
        pytest.skip("Linux /proc/self/status unavailable")

    rows = 4_000_000
    res = {}
    for qm in ("none", "stochastic"):
        proc = subprocess.run(
            [sys.executable, "-c", _RSS_PROBE, str(rows), qm],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        res[qm] = json.loads(proc.stdout.strip().splitlines()[-1])

    # Before the fix, SerialTreeLearner::Init + CUDAGradientDiscretizer::Init allocated
    # two copies of 20 B/row = 40 B/row (~160 MB for 4M rows) on host in quantized mode.
    delta_rss = res["stochastic"]["vm_rss_mb"] - res["none"]["vm_rss_mb"]
    delta_hwm = res["stochastic"]["vm_hwm_mb"] - res["none"]["vm_hwm_mb"]
    assert delta_rss < 64.0, f"Quantized VmRSS exceeded non-quantized by {delta_rss:.1f} MB ({res})"
    assert delta_hwm < 64.0, f"Quantized VmHWM exceeded non-quantized by {delta_hwm:.1f} MB ({res})"


@_REQUIRES_CUDA
@pytest.mark.parametrize("quant_mode", ["stochastic", "fixedpoint"])
def test_cuda_discretizer_reset_num_leaves_cuda(quant_mode):
    """Changing num_leaves up and down via reset_parameter must reinitialize leaf metadata cleanly."""
    rng = np.random.default_rng(19)
    X = rng.standard_normal((8000, 12)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] * X[:, 2] + 0.2 * rng.normal(size=len(X)) > 0).astype(np.float32)
    params = {
        "device_type": "cuda",
        "objective": "binary",
        "num_leaves": 15,
        "max_depth": 6,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "quant_mode": quant_mode,
        "verbose": -1,
        "seed": 5,
    }
    ds = flc.Dataset(X, label=y, params=params)
    schedule = [15, 15, 63, 63, 31, 31, 7, 7]
    bst = flc.train(
        params,
        ds,
        num_boost_round=len(schedule),
        callbacks=[flc.reset_parameter(num_leaves=schedule)],
    )
    assert bst.num_trees() == len(schedule)
    actual = [t["num_leaves"] for t in bst.dump_model()["tree_info"]]
    assert all(2 <= leaves <= cap for leaves, cap in zip(actual, schedule, strict=True)), actual
    # Verify the upward reset (15 -> 63) actually grew beyond the initial budget,
    # and the downward resets (63 -> 31 -> 7) capped leaves accordingly.
    assert actual[2] > 15, actual
    assert actual[3] > 15, actual
    assert actual[6] <= 7, actual
    assert actual[7] <= 7, actual
    preds = bst.predict(X[:256])
    assert np.all(np.isfinite(preds))
