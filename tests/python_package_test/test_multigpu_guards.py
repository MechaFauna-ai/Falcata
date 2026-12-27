# coding: utf-8
"""Tests verifying multi-GPU (num_gpu > 1) guards, RF/DART support, and reset safety."""

import os

import numpy as np
import pytest

import falcata as flc


def _train_expect_multigpu_error(params, ds, match):
    """Run flc.train expecting the multi-GPU guard error; skip on driverless/no-device CUDA builds."""
    with pytest.raises(
        flc.basic.FalcataError, match=f"({match}|needs the NVIDIA driver|libcuda|no CUDA-capable device)"
    ) as exc_info:
        flc.train(params, ds, num_boost_round=2)
    msg = str(exc_info.value)
    if "needs the NVIDIA driver" in msg or "libcuda" in msg.lower() or "no CUDA-capable device" in msg:
        pytest.skip(f"CUDA device/driver not available on this host: {msg}")
    assert match in msg, f"Expected {match!r} in error message, got: {msg!r}"


@pytest.mark.parametrize(
    ("extra_params", "match"),
    [
        (
            {
                "boosting": "gbdt",
                "num_machines": 2,
                "tree_mode": "vector_leaf",
                "objective": "multi_regression",
                "num_class": 2,
            },
            "single-machine only",
        ),
    ],
)
def test_multigpu_ineligible_configs_raise_loudly(extra_params, match):
    """Multi-machine-only limits still raise FalcataError instead of silently downgrading."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(64, 4)).astype(np.float32)
    y = rng.normal(size=(64, 2)).astype(np.float32)
    ds = flc.Dataset(X, y, params={"device_type": "cpu", "verbose": -1})

    params = {
        "device_type": "cuda",
        "num_gpu": 2,
        "verbose": -1,
        **extra_params,
    }
    _train_expect_multigpu_error(params, ds, match)


@pytest.mark.parametrize(
    "extra_params",
    [
        {"linear_tree": True},
        {"linear_tree": True, "linear_split_gain": True},
        {"split_axis": "sparse_oblique", "quant_mode": "none"},
        {"tree_mode": "vector_leaf", "objective": "multi_regression", "num_class": 2},
        {"boosting": "goss", "top_rate": 0.3, "other_rate": 0.2},
    ],
)
def test_multigpu_all_modes_accepted_at_config_parse(extra_params):
    """All lifted modes (linear_tree, linear_split_gain, sparse_oblique, vector_leaf, goss) accept num_gpu=2."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(32, 4)).astype(np.float32)
    y = rng.normal(size=(32, 2) if extra_params.get("num_class", 1) > 1 else 32).astype(np.float32)
    ds = flc.Dataset(X, y, params={"device_type": "cpu", "verbose": -1})
    # Verify config parsing no longer rejects num_gpu=2: succeeds on CUDA builds (or raises only
    # build/hardware errors on CPU-only builds, never a multi-GPU feature-limit rejection).
    try:
        m = flc.train({"device_type": "cuda", "num_gpu": 2, "verbose": -1, **extra_params}, ds, num_boost_round=1)
    except flc.basic.FalcataError as exc:
        msg = str(exc)
        assert "not supported with multi-GPU" not in msg
        assert "single-GPU" not in msg
        assert "not supported with data_sample_strategy=goss" not in msg
    else:
        assert m.num_trees() >= 1


@pytest.mark.parametrize(
    "extra",
    [
        {"boosting": "rf", "bagging_fraction": 0.8, "bagging_freq": 1},
        {"boosting": "dart"},
        {"boosting": "gbdt", "data_sample_strategy": "goss"},
    ],
)
def test_multigpu_cpu_device_still_allows_rf_dart_and_goss(extra):
    """Explicit device_type='cpu' ignores num_gpu and continues to train rf/dart/goss cleanly."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(64, 4)).astype(np.float32)
    y = (X[:, 0] + rng.normal(0, 0.1, size=64)).astype(np.float32)
    ds = flc.Dataset(X, y, params={"device_type": "cpu", "verbose": -1})

    m = flc.train(
        {"device_type": "cpu", "num_gpu": 2, "objective": "regression", "verbose": -1, **extra},
        ds,
        num_boost_round=3,
    )
    assert np.all(np.isfinite(m.predict(X)))


@pytest.mark.skipif(os.environ.get("TASK") != "cuda", reason="CUDA multi-GPU parity tests require TASK=cuda")
@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize(
    ("objective", "num_class"),
    [("regression", 1), ("binary", 1), ("multiclass", 3)],
)
def test_multigpu_rf_matches_single_gpu_parity(tree_learner, objective, num_class):
    """NCCLGBDT<RF> trains cleanly with row & feature bagging and matches single-GPU RF predictions."""
    rng = np.random.default_rng(101)
    n, p = 320, 8
    X = rng.normal(size=(n, p)).astype(np.float32)
    if objective == "regression":
        y = (1.5 * X[:, 0] - 0.8 * X[:, 1] + rng.normal(0, 0.2, size=n)).astype(np.float32)
    elif objective == "binary":
        y = ((X[:, 0] - 0.5 * X[:, 1] + rng.normal(0, 0.3, size=n)) > 0).astype(np.float32)
    else:
        logits = np.stack([X[:, 0], -X[:, 1], 0.5 * X[:, 2]], axis=1)
        y = np.argmax(logits + rng.normal(0, 0.2, size=logits.shape), axis=1).astype(np.float32)

    X_tr, y_tr = X[:240], y[:240]
    X_va, y_va = X[240:], y[240:]
    ds_tr = flc.Dataset(X_tr, y_tr, params={"device_type": "cuda", "verbose": -1})
    ds_va = ds_tr.create_valid(X_va, label=y_va)

    base = {
        "device_type": "cuda",
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "boosting": "rf",
        "objective": objective,
        "bagging_fraction": 0.75,
        "bagging_freq": 1,
        "feature_fraction": 0.75,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 5,
        "seed": 42,
        "bagging_seed": 17,
        "feature_fraction_seed": 23,
        "verbose": -1,
    }
    if num_class > 1:
        base["num_class"] = num_class

    evals_1 = {}
    m1 = flc.train(
        {**base, "num_gpu": 1},
        ds_tr,
        num_boost_round=10,
        valid_sets=[ds_va],
        valid_names=["val"],
        callbacks=[flc.record_evaluation(evals_1)],
    )
    evals_2 = {}
    m2 = flc.train(
        {**base, "num_gpu": 2, "tree_learner": tree_learner},
        ds_tr,
        num_boost_round=10,
        valid_sets=[ds_va],
        valid_names=["val"],
        callbacks=[flc.record_evaluation(evals_2)],
    )
    p1 = m1.predict(X_va)
    p2 = m2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-5, atol=1e-5)
    for met_name, vals1 in evals_1["val"].items():
        np.testing.assert_allclose(evals_2["val"][met_name], vals1, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(os.environ.get("TASK") != "cuda", reason="CUDA multi-GPU parity tests require TASK=cuda")
@pytest.mark.parametrize("xgboost_dart_mode", [False, True])
@pytest.mark.parametrize("uniform_drop", [False, True])
@pytest.mark.parametrize(("objective", "num_class"), [("regression", 1), ("binary", 1), ("multiclass", 3)])
def test_multigpu_dart_matches_single_gpu_parity(xgboost_dart_mode, uniform_drop, objective, num_class):
    """NCCLGBDT<DART> matches single-GPU DART across standard/xgboost modes, uniform/weighted drop, and bagging."""
    rng = np.random.default_rng(202)
    n, p = 320, 8
    X = rng.normal(size=(n, p)).astype(np.float32)
    if objective == "regression":
        y = (1.2 * X[:, 0] - 0.7 * X[:, 1] + rng.normal(0, 0.2, size=n)).astype(np.float32)
    elif objective == "binary":
        y = ((X[:, 0] + 0.6 * X[:, 1] + rng.normal(0, 0.3, size=n)) > 0).astype(np.float32)
    else:
        logits = np.stack([X[:, 0], X[:, 1], -X[:, 2]], axis=1)
        y = np.argmax(logits + rng.normal(0, 0.2, size=logits.shape), axis=1).astype(np.float32)

    X_tr, y_tr = X[:240], y[:240]
    X_va, y_va = X[240:], y[240:]
    ds_tr = flc.Dataset(X_tr, y_tr, params={"device_type": "cuda", "verbose": -1})
    ds_va = ds_tr.create_valid(X_va, label=y_va)

    base = {
        "device_type": "cuda",
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "boosting": "dart",
        "objective": objective,
        "xgboost_dart_mode": xgboost_dart_mode,
        "uniform_drop": uniform_drop,
        "drop_rate": 0.35,
        "skip_drop": 0.1,
        "drop_seed": 31,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 5,
        "learning_rate": 0.1,
        "seed": 42,
        "bagging_seed": 19,
        "feature_fraction_seed": 29,
        "verbose": -1,
    }
    if num_class > 1:
        base["num_class"] = num_class

    evals_1 = {}
    m1 = flc.train(
        {**base, "num_gpu": 1},
        ds_tr,
        num_boost_round=12,
        valid_sets=[ds_va],
        valid_names=["val"],
        callbacks=[flc.record_evaluation(evals_1)],
    )
    evals_2 = {}
    m2 = flc.train(
        {**base, "num_gpu": 2},
        ds_tr,
        num_boost_round=12,
        valid_sets=[ds_va],
        valid_names=["val"],
        callbacks=[flc.record_evaluation(evals_2)],
    )
    p1 = m1.predict(X_va)
    p2 = m2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-5, atol=1e-5)
    for met_name, vals1 in evals_1["val"].items():
        np.testing.assert_allclose(evals_2["val"][met_name], vals1, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(os.environ.get("TASK") != "cuda", reason="CUDA reset test requires TASK=cuda")
@pytest.mark.parametrize("boosting", ["gbdt", "rf", "dart"])
def test_multigpu_reset_parameter_raises_and_stays_usable(boosting):
    """reset_parameter({'num_gpu': 2}) on a single-GPU CUDA Booster fails cleanly and keeps training."""
    rng = np.random.default_rng(13)
    X = rng.normal(size=(64, 4)).astype(np.float32)
    y = (X[:, 0] + rng.normal(0, 0.1, size=64)).astype(np.float32)
    ds = flc.Dataset(X, y, params={"device_type": "cuda", "verbose": -1})

    params = {
        "device_type": "cuda",
        "num_gpu": 1,
        "boosting": boosting,
        "objective": "regression",
        "verbose": -1,
    }
    if boosting == "rf":
        params.update({"bagging_fraction": 0.8, "bagging_freq": 1})
    bst = flc.Booster(params, ds)
    bst.update()
    with pytest.raises(flc.basic.FalcataError, match="Cannot change num_gpu from 1 to 2 via ResetConfig"):
        bst.reset_parameter({"num_gpu": 2})
    bst.update()
    assert bst.current_iteration() == 2
    assert np.all(np.isfinite(bst.predict(X)))


@pytest.mark.skipif(os.environ.get("TASK") != "cuda", reason="CUDA multi-GPU edge tests require TASK=cuda")
def test_multigpu_empty_bag_and_renew_output_guards(capfd):
    """Verify ultra-low bagging_fraction (empty local bag) is safe and renew-output RF/DART is guarded."""
    rng = np.random.default_rng(77)
    X = rng.normal(size=(32, 4)).astype(np.float32)
    y = (X[:, 0] + rng.normal(0, 0.2, size=32)).astype(np.float32)
    ds = flc.Dataset(X, y, params={"device_type": "cuda", "min_data_in_bin": 1, "verbose": -1})

    # Tiny bagging_fraction can yield 0 in-bag rows on some rounds; must not crash with 0-block launches.
    for boosting in ("gbdt", "rf", "dart"):
        m = flc.train(
            {
                "device_type": "cuda",
                "num_gpu": 2,
                "boosting": boosting,
                "objective": "regression",
                "bagging_fraction": 0.05,
                "bagging_freq": 1,
                "bagging_seed": 7,
                "num_leaves": 4,
                "max_depth": 2,
                "min_data_in_leaf": 1,
                "verbose": -1,
            },
            ds,
            num_boost_round=6,
        )
        assert np.all(np.isfinite(m.predict(X)))

    # Renewal remains supported on a single GPU for both RF and DART.
    for boosting, extra in [
        ("rf", {"bagging_fraction": 0.8, "bagging_freq": 1}),
        ("dart", {}),
    ]:
        model = flc.train(
            {
                "device_type": "cuda",
                "num_gpu": 1,
                "boosting": boosting,
                "objective": "regression_l1",
                "verbose": -1,
                **extra,
            },
            ds,
            num_boost_round=2,
        )
        assert np.all(np.isfinite(model.predict(X)))

    # Renewal is now supported on both single-GPU and multi-GPU for GBDT, RF, and DART.
    for boosting, extra in [
        ("gbdt", {}),
        ("rf", {"bagging_fraction": 0.8, "bagging_freq": 1}),
        ("dart", {}),
    ]:
        model = flc.train(
            {
                "device_type": "cuda",
                "num_gpu": 2,
                "boosting": boosting,
                "objective": "regression_l1",
                "verbose": -1,
                **extra,
            },
            ds,
            num_boost_round=2,
        )
        assert np.all(np.isfinite(model.predict(X)))
