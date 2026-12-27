# coding: utf-8
"""Bit-identity regression tests for cuda_plan key nonquant_fixed_prescale.

Verifies exact model MD5 parity between nonquant_fixed_prescale:on (default) and
nonquant_fixed_prescale:off (baseline per-row scalbnf + emulated carry atomics)
across dense 8-bit device_tree, 4-bit USE_REG_BINS (numerai-like), full-view
4-bit, 16-bit bins (max_bin=1023), carry/sign stress, bagging + feature_fraction,
multiclass, host level loop (device_tree:off), selective (max_depth=-1),
FALCATA_TEST_FORCE_NONQUANT_64K=1 fallback, and nonquant_hist_cost auto-selection.
"""

import hashlib
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest
from scipy import sparse

import falcata as flc

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def _model_md5(params, X, y, rounds):
    ds = flc.Dataset(X, label=y, params=params)
    booster = flc.train(params, ds, num_boost_round=rounds)
    text = booster.model_to_string().split("\nparameters:")[0]
    lines = [line for line in text.splitlines() if "cuda_plan" not in line]
    return hashlib.md5("\n".join(lines).encode()).hexdigest()


def _make_data(objective, rows, cols, seed=17, kind="dense"):
    rng = np.random.default_rng(seed)
    if kind == "discrete_5bin":
        X = rng.integers(0, 5, size=(rows, cols), dtype=np.int8).astype(np.float32)
        z = 0.4 * (X[:, 0] - 2.0) - 0.3 * (X[:, 1] - 2.0) + 0.2 * (X[:, 2] - 2.0) * (X[:, 3] - 2.0)
        z = z + 0.5 * rng.standard_normal(rows)
    elif kind == "carry_stress":
        # Low-cardinality bins + heavy-tailed both-sign targets to force repeated lo-word wraps
        # and negative two's-complement carries under shared-atomic contention.
        X = rng.integers(0, 7, size=(rows, cols), dtype=np.int8).astype(np.float32)
        sign = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=rows)
        mag = np.where(rng.random(rows) < 0.05, 1e4, 1.0)
        z = sign * mag * (0.5 * (X[:, 0] - 3.0) - 0.4 * (X[:, 1] - 3.0) + rng.standard_normal(rows))
    else:
        X = rng.standard_normal((rows, cols)).astype(np.float32)
        X[rng.random(X.shape) < 0.03] = np.nan
        Xn = np.nan_to_num(X)
        z = Xn[:, 0] + 0.5 * Xn[:, 1] * Xn[:, 2] - 0.3 * Xn[:, 3] + 0.3 * rng.standard_normal(rows)
    if objective == "multiclass":
        y = np.digitize(z, [-1.0, 0.0, 1.0]).astype(np.float32)
    elif objective == "binary":
        y = (z > np.median(z)).astype(np.float32)
    else:
        y = z.astype(np.float32)
    return X, y


def _subprocess_md5_and_diag(params, shape, rounds):
    """Run one training in a fresh process with FALCATA_DEBUG=diag; return (md5, stderr)."""
    code = (
        "import json, runpy, sys; "
        "mod = runpy.run_path(sys.argv[1]); "
        "p = json.loads(sys.argv[2]); "
        "rows, cols, kind = json.loads(sys.argv[3]); "
        "X, y = mod['_make_data'](p['objective'], rows, cols, seed=42, kind=kind); "
        "print(mod['_model_md5'](p, X, y, int(sys.argv[4])))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, __file__, json.dumps(params), json.dumps(list(shape)), str(rounds)],
        env=dict(os.environ, FALCATA_DEBUG="diag"),
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.splitlines()[-1], result.stderr


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    ("name", "objective", "shape", "base_plan", "extra"),
    [
        (
            "dense-8bit-device-tree",
            "regression",
            (40000, 28, "dense"),
            "auto,nonquant_deterministic:on",
            {"num_leaves": 63, "max_depth": 6, "max_bin": 255},
        ),
        (
            "4bit-reg-bins-numerai",
            "regression",
            (40000, 120, "discrete_5bin"),
            "auto,nonquant_deterministic:on",
            {"num_leaves": 127, "max_depth": 7, "max_bin": 15, "feature_fraction": 0.3},
        ),
        (
            "4bit-full-view",
            "binary",
            (40000, 20, "dense"),
            "auto,nonquant_deterministic:on",
            {"num_leaves": 63, "max_depth": 6, "max_bin": 15},
        ),
        (
            "uint16-bins-max-bin-1023",
            "regression",
            (30000, 12, "dense"),
            "auto,nonquant_deterministic:on",
            {"num_leaves": 63, "max_depth": 6, "max_bin": 1023},
        ),
        (
            "carry-and-sign-stress",
            "regression",
            (50000, 24, "carry_stress"),
            "auto,nonquant_deterministic:on",
            {"num_leaves": 63, "max_depth": 6, "max_bin": 15},
        ),
        (
            "bagging-feature-fraction",
            "binary",
            (40000, 80, "dense"),
            "auto,nonquant_deterministic:on",
            {
                "num_leaves": 127,
                "max_depth": 7,
                "max_bin": 255,
                "bagging_fraction": 0.7,
                "bagging_freq": 1,
                "feature_fraction": 0.4,
            },
        ),
        (
            "multiclass-device-tree",
            "multiclass",
            (30000, 24, "dense"),
            "auto,nonquant_deterministic:on",
            {"num_leaves": 63, "max_depth": 6, "num_class": 4, "max_bin": 255},
        ),
        (
            "host-level-device-tree-off",
            "regression",
            (30000, 100, "dense"),
            "auto,device_tree:off,nonquant_deterministic:on",
            {"num_leaves": 127, "max_depth": 7, "max_bin": 255, "feature_fraction": 0.4},
        ),
        (
            "selective-unbounded-depth",
            "regression",
            (30000, 30, "dense"),
            "auto,nonquant_deterministic:on",
            {"num_leaves": 63, "max_depth": -1, "max_bin": 255},
        ),
    ],
)
def test_nonquant_fixed_prescale_matches_baseline_cuda(name, objective, shape, base_plan, extra):
    rows, cols, kind = shape
    X, y = _make_data(objective, rows, cols, seed=42, kind=kind)
    params = {
        "device_type": "cuda",
        "objective": objective,
        "quant_mode": "none",
        "learning_rate": 0.1,
        "min_data_in_leaf": 5,
        "verbose": -1,
        "seed": 7,
        **extra,
    }
    on_md5 = _model_md5({**params, "cuda_plan": f"{base_plan},nonquant_fixed_prescale:on"}, X, y, 12)
    off_md5 = _model_md5({**params, "cuda_plan": f"{base_plan},nonquant_fixed_prescale:off"}, X, y, 12)
    assert on_md5 == off_md5, f"{name}: prescale:on ({on_md5}) != prescale:off ({off_md5})"


@_REQUIRES_CUDA
def test_nonquant_fixed_prescale_diag_engagement_cuda():
    # Confirm via FALCATA_DEBUG=diag that prescale:on actually activates the prescaled path and :off does not.
    base = {
        "device_type": "cuda",
        "objective": "regression",
        "quant_mode": "none",
        "num_leaves": 63,
        "max_depth": 6,
        "max_bin": 255,
        "learning_rate": 0.1,
        "min_data_in_leaf": 5,
        "verbose": -1,
        "seed": 7,
    }
    on_md5, on_diag = _subprocess_md5_and_diag(
        {**base, "cuda_plan": "auto,nonquant_deterministic:on,nonquant_fixed_prescale:on"},
        (30000, 24, "dense"),
        8,
    )
    off_md5, off_diag = _subprocess_md5_and_diag(
        {**base, "cuda_plan": "auto,nonquant_deterministic:on,nonquant_fixed_prescale:off"},
        (30000, 24, "dense"),
        8,
    )
    assert on_md5 == off_md5, (on_md5, off_md5)
    assert "[hybrid-diag] nonquant_fixed_prescale: active" in on_diag, on_diag[-2000:]
    assert "[hybrid-diag] nonquant_fixed_prescale: active" not in off_diag, off_diag[-2000:]


@_REQUIRES_CUDA
def test_nonquant_fixed_prescale_forced_64k_fallback_cuda(monkeypatch, capfd):
    # With 64 KiB shared-memory fault injection, fixed-point construct is unsupported and falls back to classic det.
    monkeypatch.setenv("FALCATA_TEST_FORCE_NONQUANT_64K", "1")
    X, y = _make_data("regression", 12000, 40, seed=23, kind="dense")
    params = {
        "device_type": "cuda",
        "objective": "regression",
        "quant_mode": "none",
        "num_leaves": 255,
        "max_depth": 8,
        "max_bin": 255,
        "min_data_in_leaf": 5,
        "feature_fraction": 0.5,
        "verbose": 1,
        "seed": 7,
        "num_threads": 4,
    }
    on_md5 = _model_md5({**params, "cuda_plan": "auto,nonquant_deterministic:on,nonquant_fixed_prescale:on"}, X, y, 10)
    off_md5 = _model_md5(
        {**params, "cuda_plan": "auto,nonquant_deterministic:on,nonquant_fixed_prescale:off"}, X, y, 10
    )
    ref_md5 = _model_md5({**params, "cuda_plan": "auto,hybrid:off,nonquant_deterministic:on"}, X, y, 10)
    assert on_md5 == off_md5 == ref_md5, (on_md5, off_md5, ref_md5)
    log = capfd.readouterr()
    assert "TEST ONLY: nonquant shared limit 65536 bytes, classic fallback=1" in log.out + log.err


@_REQUIRES_CUDA
def test_nonquant_fixed_simulated_64k_smem_cap_cuda():
    # Simulating a 64 KiB opt-in SMEM GPU (e.g. T4 sm_75) in both CUDARowData and InitNonquantFixed must:
    # (1) cap non-quantized partition bins so fixed-point stays active and bit-identical to uncapped >= 100 KiB GPUs;
    # (2) skip the cap when neither nonquant_deterministic nor nonquant_hist_cost is enabled;
    # (3) skip the cap when a single column exceeds the 64 KiB fit limit so it is not pushed into large_bin_partitions_.
    code = """
import hashlib, os, sys
import numpy as np
import falcata as lgb

rng = np.random.RandomState(23)
mode = sys.argv[1]
if mode in ("multi_col", "multi_col_off"):
    X = rng.randn(12000, 40).astype(np.float32)
    y = (X[:, 0] * 2.0 - X[:, 1] + rng.randn(12000) * 0.1).astype(np.float32)
    plan = (
        "auto,nonquant_deterministic:on,nonquant_fixed_prescale:on"
        if mode == "multi_col"
        else "auto,nonquant_hist_cost:off,nonquant_deterministic:off"
    )
    params = {
        "device_type": "cuda",
        "objective": "regression",
        "quant_mode": "none",
        "cuda_plan": plan,
        "num_leaves": 127,
        "max_depth": 7,
        "max_bin": 255,
        "min_data_in_leaf": 5,
        "verbose": 1,
        "seed": 7,
        "num_threads": 4,
    }
else:
    X = rng.randn(20000, 2).astype(np.float32)
    y = (X[:, 0] + rng.randn(20000) * 0.1).astype(np.float32)
    params = {
        "device_type": "cuda",
        "objective": "regression",
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_hist_cost:on",
        "num_leaves": 31,
        "max_depth": 5,
        "max_bin": 5000,
        "min_data_in_bin": 1,
        "min_data_in_leaf": 5,
        "verbose": 1,
        "seed": 7,
        "num_threads": 4,
    }
ds = lgb.Dataset(X, label=y, params=params, free_raw_data=False)
bst = lgb.train(params, ds, num_boost_round=8)
print("MD5:" + hashlib.md5(bst.model_to_string().encode("utf-8")).hexdigest())
"""
    base_env = os.environ.copy()
    base_env["FALCATA_DEBUG"] = "diag,dump"
    sim_env = base_env.copy()
    sim_env["FALCATA_TEST_SIMULATE_64K_SMEM"] = "1"

    def _run(mode, env):
        out = subprocess.check_output([sys.executable, "-c", code, mode], env=env, stderr=subprocess.STDOUT).decode()
        md5 = [ln.split("MD5:", 1)[1].strip() for ln in out.splitlines() if ln.startswith("MD5:")][-1]
        return md5, out

    ref_md5, _ = _run("multi_col", base_env)
    sim_md5, sim_out = _run("multi_col", sim_env)
    assert sim_md5 == ref_md5, (sim_md5, ref_md5)
    assert "shared_hist_size=12288(bins=6144)" not in sim_out, sim_out[-2000:]
    assert "[hybrid-diag] nonquant_fixed_prescale: active" in sim_out, sim_out[-2000:]
    assert "using the deterministic classic CUDA training loop" not in sim_out, sim_out[-2000:]
    assert "large_parts=0" in sim_out, sim_out[-2000:]

    _, off_out = _run("multi_col_off", sim_env)
    assert "shared_hist_size=12288(bins=6144)" in off_out, off_out[-2000:]

    _, lb_out = _run("large_col", sim_env)
    assert "shared_hist_size=12288(bins=6144)" in lb_out, lb_out[-2000:]
    m = re.search(r"max_part_bins=(\d+)", lb_out)
    assert m is not None, lb_out[-2000:]
    assert int(m.group(1)) > 4096, lb_out[-2000:]
    assert "large_parts=0" in lb_out, lb_out[-2000:]


@_REQUIRES_CUDA
def test_nonquant_fixed_prescale_graph_and_hist_cost_cuda():
    # Shape where nonquant_hist_cost auto-selects fixed-point without explicit nonquant_deterministic:on
    X, y = _make_data("regression", 80000, 12, seed=31)
    params = {
        "device_type": "cuda",
        "objective": "regression",
        "quant_mode": "none",
        "num_leaves": 63,
        "max_depth": 6,
        "max_bin": 15,
        "learning_rate": 0.1,
        "verbose": -1,
        "seed": 7,
    }
    auto_on = _model_md5({**params, "cuda_plan": "auto,nonquant_fixed_prescale:on"}, X, y, 10)
    auto_off = _model_md5({**params, "cuda_plan": "auto,nonquant_fixed_prescale:off"}, X, y, 10)
    no_graph = _model_md5({**params, "cuda_plan": "auto,device_level_graph:off,nonquant_fixed_prescale:on"}, X, y, 10)
    assert auto_on == auto_off == no_graph, (auto_on, auto_off, no_graph)


@_REQUIRES_CUDA
def test_nonquant_batched_dynamic_smem_float_double_sparse_cuda():
    """Dynamic shared memory for non-quantized float/double batched construct works cleanly across dense and sparse."""
    X, y = _make_data("regression", 6000, 48, seed=41)
    d_dense = flc.Dataset(X, label=y, params={"max_bin": 255, "verbose": -1, "device_type": "cuda"}).construct()
    base = {
        "device_type": "cuda",
        "objective": "regression",
        "quant_mode": "none",
        "num_leaves": 31,
        "max_depth": 5,
        "learning_rate": 0.1,
        "verbose": -1,
        "seed": 11,
    }
    cpu_bst = flc.train(
        {**base, "device_type": "cpu"},
        flc.Dataset(X, label=y, params={"max_bin": 255, "verbose": -1}),
        num_boost_round=8,
    )
    cpu_mse = float(np.mean((cpu_bst.predict(X) - y) ** 2))

    for extra in [
        {"cuda_precision": "fp32", "cuda_plan": "auto,nonquant_hist_cost:off"},
        {"cuda_precision": "fp32"},
        {"cuda_plan": "auto,nonquant_hist_cost:off"},
        {"gpu_use_dp": True, "cuda_plan": "auto,nonquant_hist_cost:off"},
    ]:
        bst = flc.train({**base, **extra}, d_dense, num_boost_round=8)
        preds = bst.predict(X)
        assert np.all(np.isfinite(preds)), extra
        gpu_mse = float(np.mean((preds - y) ** 2))
        assert gpu_mse <= cpu_mse * 1.05, (extra, gpu_mse, cpu_mse)

    rng = np.random.default_rng(43)
    Xs = X.copy()
    Xs[rng.random(Xs.shape) < 0.85] = 0.0
    cpu_sp = flc.train(
        {**base, "device_type": "cpu"},
        flc.Dataset(sparse.csr_matrix(Xs), label=y, params={"max_bin": 255, "verbose": -1}),
        num_boost_round=8,
    )
    cpu_sp_mse = float(np.mean((cpu_sp.predict(Xs) - y) ** 2))
    d_sparse = flc.Dataset(
        sparse.csr_matrix(Xs), label=y, params={"max_bin": 255, "verbose": -1, "device_type": "cuda"}
    ).construct()
    bst_sp = flc.train({**base, "cuda_plan": "auto,nonquant_hist_cost:off"}, d_sparse, num_boost_round=8)
    preds_sp = bst_sp.predict(Xs)
    assert np.all(np.isfinite(preds_sp))
    gpu_sp_mse = float(np.mean((preds_sp - y) ** 2))
    assert gpu_sp_mse <= cpu_sp_mse * 1.05, (gpu_sp_mse, cpu_sp_mse)

    # ResetTrainingData on a fresh compatible dataset must cleanly re-initialize dynamic SMEM state.
    X_narrow, y_narrow = _make_data("regression", 4000, 12, seed=47)
    d_narrow = flc.Dataset(
        X_narrow, label=y_narrow, params={"max_bin": 255, "verbose": -1, "device_type": "cuda"}
    ).construct()
    bst_reset = flc.Booster(
        params={**base, "max_bin": 255, "cuda_precision": "fp32", "cuda_plan": "auto,nonquant_hist_cost:off"},
        train_set=d_narrow,
    )
    for _ in range(4):
        bst_reset.update()
    X_next, y_next = _make_data("regression", 4000, 12, seed=53)
    d_next = flc.Dataset(
        X_next, label=y_next, reference=d_narrow, params={"max_bin": 255, "verbose": -1, "device_type": "cuda"}
    ).construct()
    bst_reset.update(train_set=d_next)
    assert np.all(np.isfinite(bst_reset.predict(X_next)))
