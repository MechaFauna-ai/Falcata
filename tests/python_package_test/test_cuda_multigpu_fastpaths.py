"""Multi-GPU rank-local fast-path parity & edge-case tests (requires >= 2 CUDA GPUs + NCCL)."""

import os
import subprocess
import sys

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="CUDA multi-GPU fast-path tests require TASK=cuda",
)


def _cuda_gpu_count() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        return len([ln for ln in out.splitlines() if ln.strip()])
    except Exception:
        return 0


def _skip_if_lt_2_gpus():
    if _cuda_gpu_count() < 2:
        pytest.skip("Requires at least 2 CUDA GPUs")


def _fit_and_predict(X_tr, y_tr, X_va, params, rounds=15, env_extra=None):
    """Run in-process or with env override to compare fastpaths ON vs OFF."""
    old_env = {}
    if env_extra:
        for k, v in env_extra.items():
            old_env[k] = os.environ.get(k)
            os.environ[k] = v
    try:
        d = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda"}).construct()
        m = flc.train(params, d, num_boost_round=rounds)
        return m.predict(X_va)
    finally:
        for k, prev in old_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


OFF_PLAN = "auto,partition_pack_gh:off,discretize_root_sums:off,fused_root_hist:off,tree_meta_batch:off"
ON_PLAN = "auto,partition_pack_gh:on,discretize_root_sums:on,fused_root_hist:on,tree_meta_batch:on"


@pytest.mark.parametrize("n_rows", [1023, 1024, 1025, 12001])
@pytest.mark.parametrize("apply_row_batch", ["on", "off"])
def test_multigpu_fastpaths_width_boundary_and_odd_shards(n_rows, apply_row_batch):
    """Verify ON vs OFF parity across 16/32-bit global width boundary (1023/1024/1025) and odd N."""
    _skip_if_lt_2_gpus()
    rng = np.random.default_rng(101 + n_rows)
    X = rng.standard_normal((n_rows + 512, 32)).astype(np.float32)
    y = (1.3 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2] * X[:, 3] + rng.normal(0, 0.4, len(X)) > 0).astype(np.float32)
    X_tr, y_tr, X_va = X[:n_rows], y[:n_rows], X[n_rows:]
    base = {
        "objective": "binary",
        "device_type": "cuda",
        "num_gpu": 2,
        "tree_learner": "data",
        "max_depth": 5,
        "num_leaves": 31,
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "learning_rate": 0.08,
        "seed": 17,
        "verbose": -1,
    }
    p_off = _fit_and_predict(X_tr, y_tr, X_va, {**base, "cuda_plan": f"{OFF_PLAN},apply_row_batch:{apply_row_batch}"})
    p_on = _fit_and_predict(X_tr, y_tr, X_va, {**base, "cuda_plan": f"{ON_PLAN},apply_row_batch:{apply_row_batch}"})
    assert float(np.max(np.abs(p_on - p_off))) < 1e-6


def test_multigpu_balanced_split_device_tree_off_all_rows_guard():
    """Guard against comparing global max_num_data_in_smaller_leaf against local num_data_ on a 50/50 split."""
    _skip_if_lt_2_gpus()
    n_rows = 8000
    rng = np.random.default_rng(77)
    X = rng.standard_normal((n_rows + 500, 16)).astype(np.float32)
    # Exact 50/50 binary feature so level-1 smaller child has global count == local shard size (4000).
    X[: n_rows // 2, 0] = -1.0
    X[n_rows // 2 : n_rows, 0] = 1.0
    y = (2.0 * X[:, 0] + 0.7 * X[:, 1] - 0.5 * X[:, 2] + rng.normal(0, 0.2, len(X))).astype(np.float32)
    X_tr, y_tr, X_va = X[:n_rows], y[:n_rows], X[n_rows:]
    base = {
        "objective": "regression",
        "device_type": "cuda",
        "num_gpu": 2,
        "tree_learner": "data",
        "max_depth": 4,
        "num_leaves": 15,
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "learning_rate": 0.1,
        "seed": 11,
        "verbose": -1,
    }
    p_direct_off = _fit_and_predict(
        X_tr, y_tr, X_va, {**base, "cuda_plan": f"{ON_PLAN},device_tree:off,all_rows_direct:off"}
    )
    p_direct_on = _fit_and_predict(
        X_tr, y_tr, X_va, {**base, "cuda_plan": f"{ON_PLAN},device_tree:off,all_rows_direct:on"}
    )
    assert float(np.max(np.abs(p_direct_on - p_direct_off))) < 1e-6


@pytest.mark.parametrize("rs_env", ["0", "1"])
def test_multigpu_fastpaths_bagging_and_feature_fraction(rs_env):
    """Verify bagged_code_view + feature_fraction + ReduceScatter on/off parity."""
    _skip_if_lt_2_gpus()
    rng = np.random.default_rng(2026)
    X = rng.standard_normal((12500, 40)).astype(np.float32)
    y = (1.1 * X[:, 0] - 0.9 * X[:, 1] + 0.5 * X[:, 3] + rng.normal(0, 0.5, len(X)) > 0).astype(np.float32)
    X_tr, y_tr, X_va = X[:10000], y[:10000], X[10000:]
    base = {
        "objective": "binary",
        "device_type": "cuda",
        "num_gpu": 2,
        "tree_learner": "data",
        "max_depth": 6,
        "num_leaves": 63,
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "bagging_fraction": 0.75,
        "bagging_freq": 1,
        "feature_fraction": 0.6,
        "learning_rate": 0.08,
        "seed": 29,
        "verbose": -1,
    }
    env = {"FALCATA_NCCL_REDUCE_SCATTER": rs_env}
    p_off = _fit_and_predict(X_tr, y_tr, X_va, {**base, "cuda_plan": OFF_PLAN}, rounds=12, env_extra=env)
    p_on = _fit_and_predict(X_tr, y_tr, X_va, {**base, "cuda_plan": ON_PLAN}, rounds=12, env_extra=env)
    assert float(np.max(np.abs(p_on - p_off))) < 1e-6


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
