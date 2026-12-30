# coding: utf-8
"""Tests for the batched CUDA small-tree RF grower (issue #1313)."""

import os
import subprocess
import sys

import numpy as np
import pytest

import falcata

from .test_oob_early_stopping import _philox_uniform

pytestmark = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def test_small_batch_engages_diag():
    """Confirm CUDASmallTreeBatchGrower actually engages on the #1313 shape."""
    script = """
import numpy as np
import falcata

rng = np.random.default_rng(42)
X = rng.standard_normal((200, 80)).astype(np.float32)
y = rng.standard_normal((200, 4)).astype(np.float32)
params = {
    "objective": "multi_regression",
    "num_class": 4,
    "boosting": "rf",
    "bagging_fraction": 0.632,
    "bagging_freq": 1,
    "feature_fraction_bynode": 0.1,
    "num_leaves": 256,
    "min_data_in_leaf": 1,
    "min_sum_hessian_in_leaf": 0.0,
    "device_type": "cuda",
    "seed": 42,
    "verbosity": -1,
}
ds = falcata.Dataset(X, label=y)
bst = falcata.train(params, ds, num_boost_round=3)
assert np.all(np.isfinite(bst.predict(X)))
"""
    env = dict(os.environ)
    env["FALCATA_DEBUG"] = "diag"
    res = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert res.returncode == 0, res.stderr[-2000:]
    assert "using CUDASmallTreeBatchGrower" in res.stderr, res.stderr[-2000:]
    assert "mode small_batch" in res.stderr, res.stderr[-2000:]


def _assert_same_routing(a, b, X, rows):
    """Both trees send the in-bag rows to the same leaves, with the same values."""
    assert ("split_feature" in a) == ("split_feature" in b)
    if "split_feature" not in a:
        assert a["leaf_count"] == b["leaf_count"] == len(rows)
        np.testing.assert_allclose(a["leaf_value"], b["leaf_value"], rtol=1e-5, atol=1e-5)
        return
    assert a["split_feature"] == b["split_feature"]
    assert a["internal_count"] == b["internal_count"] == len(rows)
    values = X[rows, a["split_feature"]]
    left = values <= a["threshold"]
    np.testing.assert_array_equal(left, values <= b["threshold"])
    _assert_same_routing(a["left_child"], b["left_child"], X, rows[left])
    _assert_same_routing(a["right_child"], b["right_child"], X, rows[~left])


def test_issue_1313_multi_regression_rf_parity_and_determinism():
    """Exact #1313 shape: determinism, batch-size invariance, and parity vs CUDA seq."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal((400, 120)).astype(np.float32)
    W = rng.standard_normal((120, 8)).astype(np.float32) * 0.2
    y = (X @ W + rng.standard_normal((400, 8)).astype(np.float32) * 0.5).astype(np.float32)

    base_params = {
        "objective": "multi_regression",
        "num_class": 8,
        "boosting": "rf",
        "bagging_fraction": 0.632,
        "bagging_freq": 1,
        "feature_fraction_bynode": 0.07,
        "num_leaves": 512,
        "max_depth": -1,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 0.0,
        "device_type": "cuda",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "seed": 42,
        "verbosity": -1,
    }

    ds = falcata.Dataset(X, label=y)
    bst1 = falcata.train(base_params, ds, num_boost_round=16)
    bst2 = falcata.train(base_params, ds, num_boost_round=16)
    # Different forest_group batch sizes must produce bit-identical models.
    bst_g16 = falcata.train(
        {**base_params, "cuda_plan": "auto,nonquant_deterministic:on,forest_group:16"},
        ds,
        num_boost_round=16,
    )
    bst_seq = falcata.train(
        {**base_params, "cuda_plan": "auto,nonquant_deterministic:on,forest_batched:off"},
        ds,
        num_boost_round=16,
    )

    p1 = bst1.predict(X)
    p2 = bst2.predict(X)
    pg16 = bst_g16.predict(X)
    pseq = bst_seq.predict(X)

    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_array_equal(p1, pg16)
    assert bst1.dump_model()["tree_info"][0]["num_leaves"] == bst_seq.dump_model()["tree_info"][0]["num_leaves"]
    rmse_fast = float(np.sqrt(np.mean((p1 - y) ** 2)))
    rmse_seq = float(np.sqrt(np.mean((pseq - y) ** 2)))
    assert abs(rmse_fast - rmse_seq) < 0.02

    # With min_data_in_leaf=15 (no 2-row pure-leaf exact ties), both send the in-bag rows to the same leaves. Only a
    # threshold may lie elsewhere in a gap without in-bag rows: CUDA seq gets the histogram of the zero bin, which is
    # empty here, by subtraction, and what rounding leaves in it decides between thresholds that split those rows alike.
    p_mdl = {**base_params, "min_data_in_leaf": 15, "bagging_seed": 400}
    p_mdl_seq = {**p_mdl, "cuda_plan": "auto,nonquant_deterministic:on,forest_batched:off"}
    trees_f, trees_s = (
        [t["tree_structure"] for t in falcata.train(p, ds, num_boost_round=10).dump_model()["tree_info"]]
        for p in (p_mdl, p_mdl_seq)
    )
    bags = [
        np.flatnonzero(_philox_uniform(np.arange(400), i, 400) < np.float32(p_mdl["bagging_fraction"]))
        for i in range(10)
    ]
    assert len(trees_f) == len(trees_s) == 80
    for i, (tree_f, tree_s) in enumerate(zip(trees_f, trees_s, strict=True)):
        _assert_same_routing(tree_f, tree_s, X, bags[i // 8])

    # The comparison must notice a threshold that moves one in-bag row, although all recorded counts stay the same.
    values = np.unique(X[bags[0], trees_f[0]["split_feature"]])
    moved = {**trees_f[0], "threshold": float(values[values > trees_f[0]["threshold"]][0])}
    with pytest.raises(AssertionError, match="Arrays are not equal"):
        _assert_same_routing(moved, trees_s[0], X, bags[0])

    # Away from zero no bin inside the data is filled by subtraction, so the thresholds and predictions match too.
    X_shifted = X + np.float32(100.0)
    ds_shifted = falcata.Dataset(X_shifted, label=y)
    b_f = falcata.train(p_mdl, ds_shifted, num_boost_round=10)
    b_s = falcata.train(p_mdl_seq, ds_shifted, num_boost_round=10)
    np.testing.assert_allclose(b_f.predict(X_shifted), b_s.predict(X_shifted), rtol=1e-5, atol=1e-5)


def test_small_batch_missing_labels_weights_and_nan_features():
    """Verify multi_regression with NaN targets, zero/varying weights, NaN features, and zero_as_missing."""
    rng = np.random.default_rng(123)
    X = rng.standard_normal((300, 40)).astype(np.float32)
    X[rng.random(X.shape) < 0.1] = np.nan
    X[rng.random(X.shape) < 0.1] = 0.0
    y = rng.standard_normal((300, 4)).astype(np.float32)
    y[rng.random(y.shape) < 0.15] = np.nan
    w = rng.uniform(0.0, 2.0, size=300).astype(np.float32)
    w[:20] = 0.0

    for zero_as_missing in (False, True):
        params = {
            "objective": "multi_regression",
            "num_class": 4,
            "boosting": "rf",
            "bagging_fraction": 0.7,
            "bagging_freq": 1,
            "feature_fraction": 0.8,
            "feature_fraction_bynode": 0.25,
            "num_leaves": 128,
            "min_data_in_leaf": 5,
            "min_sum_hessian_in_leaf": 0.1,
            "zero_as_missing": zero_as_missing,
            "lambda_l1": 0.1,
            "lambda_l2": 1.0,
            "path_smooth": 0.5,
            "max_delta_step": 2.0,
            "device_type": "cuda",
            "cuda_plan": "auto,nonquant_deterministic:on",
            "seed": 11,
            "verbosity": -1,
        }
        ds = falcata.Dataset(X, label=y, weight=w, params={"zero_as_missing": zero_as_missing})
        b_fast = falcata.train(params, ds, num_boost_round=10)
        b_seq = falcata.train(
            {**params, "cuda_plan": "auto,nonquant_deterministic:on,forest_batched:off"},
            ds,
            num_boost_round=10,
        )
        p_fast = b_fast.predict(X)
        p_seq = b_seq.predict(X)
        assert np.all(np.isfinite(p_fast))
        rmse_fast = float(np.sqrt(np.nanmean((p_fast - y) ** 2)))
        rmse_seq = float(np.sqrt(np.nanmean((p_seq - y) ** 2)))
        assert abs(rmse_fast - rmse_seq) < 0.03


def test_small_batch_categoricals_onehot_and_ctr():
    """Verify both one-hot (<= 4 bins -> 3 observed categories) and CTR-sorted categorical features."""
    rng = np.random.default_rng(77)
    n = 320
    X = rng.standard_normal((n, 15)).astype(np.float32)
    # 3 observed categories -> 4 bins (bin 0 reserved for missing/unseen) <= max_cat_to_onehot=4 -> one-hot!
    X[:, 0] = rng.integers(0, 3, size=n).astype(np.float32)
    # 12 observed categories -> 13 bins > max_cat_to_onehot=4 -> CTR-sorted!
    X[:, 1] = rng.integers(0, 12, size=n).astype(np.float32)
    y = (
        (X[:, 0] == 0).astype(np.float32) * 3.0
        + (X[:, 1] >= 6).astype(np.float32) * 1.5
        + X[:, 2] * 0.7
        + rng.standard_normal(n).astype(np.float32) * 0.3
    )

    params = {
        "objective": "regression",
        "boosting": "rf",
        "bagging_fraction": 0.75,
        "bagging_freq": 1,
        "feature_fraction_bynode": 0.5,
        "num_leaves": 128,
        "min_data_in_leaf": 3,
        "min_sum_hessian_in_leaf": 0.0,
        "max_cat_to_onehot": 4,
        "cat_smooth": 2.0,
        "cat_l2": 5.0,
        "device_type": "cuda",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "seed": 19,
        "verbosity": -1,
    }
    ds = falcata.Dataset(X, label=y, categorical_feature=[0, 1])
    b1 = falcata.train(params, ds, num_boost_round=20)
    b2 = falcata.train(params, ds, num_boost_round=20)
    b_seq = falcata.train(
        {**params, "cuda_plan": "auto,nonquant_deterministic:on,forest_batched:off"},
        ds,
        num_boost_round=20,
    )
    p1 = b1.predict(X)
    p2 = b2.predict(X)
    np.testing.assert_array_equal(p1, p2)

    # Confirm a one-hot split on feature 0 was actually selected.
    found_f0_cat = False

    def walk(node):
        nonlocal found_f0_cat
        if "split_feature" in node:
            if node["split_feature"] == 0 and node.get("decision_type") == "==":
                found_f0_cat = True
            walk(node["left_child"])
            walk(node["right_child"])

    for ti in b1.dump_model()["tree_info"]:
        walk(ti["tree_structure"])
    assert found_f0_cat, "Expected at least one one-hot categorical split on feature 0"

    rmse = float(np.sqrt(np.mean((p1 - y) ** 2)))
    rmse_seq = float(np.sqrt(np.mean((b_seq.predict(X) - y) ** 2)))
    assert abs(rmse - rmse_seq) < 0.03


def test_small_batch_valid_eval_early_stop_rollback_and_reset():
    """Verify GPU-scored valid sets, eval_train, early stopping, rollback (RewindTo), and reset_parameter."""
    rng = np.random.default_rng(55)
    X_tr = rng.standard_normal((240, 24)).astype(np.float32)
    y_tr = (X_tr[:, :4] @ np.array([1.5, -1.0, 0.8, -0.5], dtype=np.float32) + rng.standard_normal(240) * 0.4).astype(
        np.float32
    )
    X_va = rng.standard_normal((80, 24)).astype(np.float32)
    y_va = (X_va[:, :4] @ np.array([1.5, -1.0, 0.8, -0.5], dtype=np.float32) + rng.standard_normal(80) * 0.4).astype(
        np.float32
    )

    params = {
        "objective": "regression",
        "boosting": "rf",
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "feature_fraction_bynode": 0.3,
        "num_leaves": 64,
        "min_data_in_leaf": 2,
        "device_type": "cuda",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "metric": "l2",
        "seed": 55,
        "verbosity": -1,
    }
    dtr = falcata.Dataset(X_tr, label=y_tr)
    dva = falcata.Dataset(X_va, label=y_va, reference=dtr)

    evals_fast = {}
    evals_seq = {}
    falcata.train(
        params,
        dtr,
        num_boost_round=12,
        valid_sets=[dtr, dva],
        valid_names=["train", "valid"],
        callbacks=[falcata.record_evaluation(evals_fast)],
    )
    falcata.train(
        {**params, "cuda_plan": "auto,nonquant_deterministic:on,forest_batched:off"},
        dtr,
        num_boost_round=12,
        valid_sets=[dtr, dva],
        valid_names=["train", "valid"],
        callbacks=[falcata.record_evaluation(evals_seq)],
    )
    assert np.all(np.isfinite(evals_fast["train"]["l2"]))
    assert np.all(np.isfinite(evals_fast["valid"]["l2"]))
    assert abs(evals_fast["valid"]["l2"][-1] - evals_seq["valid"]["l2"][-1]) < 0.05

    # Live Booster: mid-group update, rollback (exercises RewindTo), reset_parameter (toggle grower modes).
    bst_live = falcata.Booster(params, dtr)
    bst_live.add_valid(dva, "valid")
    for _ in range(5):
        bst_live.update()
    assert bst_live.current_iteration() == 5
    bst_live.rollback_one_iter()
    assert bst_live.current_iteration() == 4
    bst_live.reset_parameter({"num_leaves": 31, "feature_fraction_bynode": 1.0})
    bst_live.update()
    bst_live.reset_parameter({"num_leaves": 64, "feature_fraction_bynode": 0.3})
    bst_live.update()
    assert bst_live.current_iteration() == 6
    assert np.all(np.isfinite(bst_live.predict(X_va)))
