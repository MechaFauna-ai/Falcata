# coding: utf-8
"""Tests for Booster.reset_parameter across objective parameters (issue #1493)."""

import os

import numpy as np
import pytest

import falcata as flc

_RUN_CUDA = os.environ.get("TASK") == "cuda"
_DEVICES = ["cpu", "cuda"] if _RUN_CUDA else ["cpu"]


def _base_params(device: str, objective: str, **extra) -> dict:
    params = {
        "objective": objective,
        "device_type": device,
        "verbosity": -1,
        "num_threads": 2,
        "seed": 42,
    }
    if device == "cuda":
        params["cuda_plan"] = "auto,nonquant_deterministic:on"
    params.update(extra)
    return params


def _train_raw(X, y, base: dict, extra: dict, reset: dict | None = None, rounds: int = 5, **ds_kwargs):
    params = {**base, **extra}
    ds = flc.Dataset(X, label=y, **ds_kwargs)
    bst = flc.Booster(params, ds)
    if reset is not None:
        bst.reset_parameter(reset)
    for _ in range(rounds):
        bst.update()
    return bst, bst.predict(X, raw_score=True)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "option",
    [
        {"negbin_dispersion": 4.0},
        {"negbin_theta": 4.0},
        {"negbin_size": 4.0},
        {"nb_dispersion": 4.0},
        {"negbin_estimate_dispersion": True},
        {"estimate_negbin_dispersion": True},
        {"auto_negbin_dispersion": True},
    ],
)
def test_reset_parameter_negbin(device: str, option: dict) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1200, 3))
    count = np.floor(2 * np.exp(X[:, 0]))
    base = _base_params(device, "negative_binomial")

    _, without = _train_raw(X, count, base, {})
    bst_start, at_start = _train_raw(X, count, base, option)
    bst_reset, with_reset = _train_raw(X, count, base, {}, option)

    np.testing.assert_array_equal(with_reset, at_start)
    assert not np.array_equal(with_reset, without)
    assert bst_reset.negbin_dispersion == pytest.approx(bst_start.negbin_dispersion, rel=1e-12)


@pytest.mark.parametrize("device", _DEVICES)
def test_reset_parameter_negbin_mid_training_and_state_preservation(device: str) -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(1000, 3))
    count = rng.negative_binomial(2, 2.0 / (2.0 + np.exp(0.5 + 0.4 * X[:, 0]))).astype(np.float64)
    ds = flc.Dataset(X, label=count)

    # 1. Mid-training reset of negbin_dispersion takes effect on both objective and metric.
    bst = flc.Booster(_base_params(device, "negative_binomial", metric="negbin", negbin_dispersion=1.0), ds)
    for _ in range(3):
        bst.update()
    assert bst.negbin_dispersion == pytest.approx(1.0)
    eval_before = bst.eval_train()[0][2]

    bst.reset_parameter({"negbin_dispersion": 5.0})
    assert bst.negbin_dispersion == pytest.approx(5.0)
    eval_after = bst.eval_train()[0][2]
    assert eval_after != pytest.approx(eval_before, rel=1e-4)
    # Rolling back an iteration after changing fixed dispersion must not revert dispersion to 1.0.
    bst.rollback_one_iter()
    assert bst.negbin_dispersion == pytest.approx(5.0)
    for _ in range(3):
        bst.update()
    assert bst.negbin_dispersion == pytest.approx(5.0)

    # 2. Unrelated objective parameter reset (or changing unused negbin_dispersion while estimating)
    # preserves MLE-estimated dispersion.
    bst_est = flc.Booster(
        _base_params(device, "negative_binomial", negbin_estimate_dispersion=True),
        flc.Dataset(X, label=count),
    )
    for _ in range(12):
        bst_est.update()
    est_r = bst_est.negbin_dispersion
    assert est_r is not None
    assert est_r != pytest.approx(1.0, rel=1e-2)

    bst_est.reset_parameter({"poisson_max_delta_step": 0.9})
    assert bst_est.negbin_dispersion == pytest.approx(est_r, rel=1e-12)
    bst_est.reset_parameter({"negbin_dispersion": 3.0})
    assert bst_est.negbin_dispersion == pytest.approx(est_r, rel=1e-12)

    # 3. Disabling negbin_estimate_dispersion reverts to configured negbin_dispersion (3.0).
    bst_est.reset_parameter({"negbin_estimate_dispersion": False})
    assert bst_est.negbin_dispersion == pytest.approx(3.0, rel=1e-12)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
def test_reset_parameter_ordinal_before_and_after_training(device: str, tree_mode: str) -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(1200, 3))
    y = X[:, 0]
    base = _base_params(device, "ordinal_cdf", tree_mode=tree_mode)

    # Shrink default 16 thresholds -> 4 before training starts.
    _, without = _train_raw(X, y, base, {})
    bst_start, at_start = _train_raw(X, y, base, {"ordinal_num_thresholds": 4})
    bst_reset, with_reset = _train_raw(X, y, base, {}, {"ordinal_num_thresholds": 4})
    assert with_reset.shape == at_start.shape
    assert with_reset.shape != without.shape
    np.testing.assert_array_equal(with_reset, at_start)
    np.testing.assert_array_equal(bst_reset.ordinal_info()["thresholds"], bst_start.ordinal_info()["thresholds"])

    # Grow 4 -> 8 before training starts, with a validation set attached.
    dtrain = flc.Dataset(X[:900], label=y[:900])
    dvalid = flc.Dataset(X[900:], label=y[900:], reference=dtrain)
    bst_grow = flc.Booster({**base, "ordinal_num_thresholds": 4}, dtrain)
    bst_grow.add_valid(dvalid, "val")
    bst_grow.reset_parameter({"ordinal_num_thresholds": 8})

    bst_grow_ref = flc.Booster({**base, "ordinal_num_thresholds": 8}, flc.Dataset(X[:900], label=y[:900]))
    bst_grow_ref.add_valid(flc.Dataset(X[900:], label=y[900:], reference=bst_grow_ref.train_set), "val")
    for _ in range(4):
        bst_grow.update()
        bst_grow_ref.update()
    np.testing.assert_array_equal(bst_grow.predict(X, raw_score=True), bst_grow_ref.predict(X, raw_score=True))
    assert bst_grow.eval_valid()[0][2] == pytest.approx(bst_grow_ref.eval_valid()[0][2], rel=1e-12)

    # Custom feval on both shrunk and grown ordinal boosters must see the refreshed __num_class.
    expected_grow_k = len(bst_grow.ordinal_info()["thresholds"])
    eval_grow = bst_grow.eval_train(feval=lambda preds, _ds: ("ncols", float(preds.size // len(y[:900])), True))
    assert eval_grow[-1][1] == "ncols"
    assert eval_grow[-1][2] == pytest.approx(expected_grow_k)
    expected_shrink_k = len(bst_reset.ordinal_info()["thresholds"])
    eval_shrink = bst_reset.eval_train(feval=lambda preds, _ds: ("ncols", float(preds.size // len(y)), True))
    assert eval_shrink[-1][1] == "ncols"
    assert eval_shrink[-1][2] == pytest.approx(expected_shrink_k)

    # Vector-leaf target_weights length mismatch must be rejected when ordinal_num_thresholds changes.
    if tree_mode == "vector_leaf":
        d_tw = flc.Dataset(X[:400], label=y[:400])
        bst_tw = flc.Booster({**base, "ordinal_num_thresholds": 4}, d_tw)
        k_init = len(bst_tw.ordinal_info()["thresholds"])
        bst_tw.reset_parameter({"target_weights": [1.0] * k_init})
        with pytest.raises(flc.basic.FalcataError, match="target_weights"):
            bst_tw.reset_parameter({"ordinal_num_thresholds": 8})
        assert len(bst_tw.ordinal_info()["thresholds"]) == k_init

    # After training starts, changing ordinal_num_thresholds or ordinal_threshold_method must fail atomically.
    thresh_before = bst_grow.ordinal_info()["thresholds"].copy()
    with pytest.raises(flc.basic.FalcataError, match="ordinal_num_thresholds"):
        bst_grow.reset_parameter({"ordinal_num_thresholds": 4})
    with pytest.raises(flc.basic.FalcataError, match="ordinal_threshold_method"):
        bst_grow.reset_parameter({"ordinal_threshold_method": "tick"})
    # Idempotent reset to same value succeeds.
    bst_grow.reset_parameter({"ordinal_num_thresholds": 8})
    bst_grow.update()
    np.testing.assert_array_equal(bst_grow.ordinal_info()["thresholds"], thresh_before)


@pytest.mark.parametrize("device", _DEVICES)
def test_reset_parameter_ordinal_threshold_method(device: str) -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(1200, 3))
    # Skewed 10-value integer target: "auto" picks "tick" (9 thresholds), while "quantile" picks weight-spaced
    # thresholds that differ from tick midpoints.
    y = np.where(rng.random(1200) < 0.75, 0.0, rng.integers(1, 10, size=1200).astype(np.float64))
    base = _base_params(device, "ordinal_cdf")

    bst_without, without = _train_raw(X, y, base, {})
    bst_start, at_start = _train_raw(X, y, base, {"ordinal_threshold_method": "quantile", "ordinal_num_thresholds": 4})
    bst_reset, with_reset = _train_raw(
        X, y, base, {}, {"ordinal_threshold_method": "quantile", "ordinal_num_thresholds": 4}
    )
    np.testing.assert_array_equal(with_reset, at_start)
    assert not np.array_equal(bst_reset.ordinal_info()["thresholds"], bst_without.ordinal_info()["thresholds"])
    np.testing.assert_array_equal(bst_reset.ordinal_info()["thresholds"], bst_start.ordinal_info()["thresholds"])

    # Also test switching explicit ordinal_thresholds before training starts (different count) and rollback on invalid.
    dtrain = flc.Dataset(X, label=y)
    bst = flc.Booster(base, dtrain)
    orig_thresholds = bst.ordinal_info()["thresholds"].copy()
    with pytest.raises(flc.basic.FalcataError, match="ordinal_threshold_method"):
        bst.reset_parameter({"ordinal_threshold_method": "invalid_method"})
    np.testing.assert_array_equal(bst.ordinal_info()["thresholds"], orig_thresholds)

    bst.reset_parameter({"ordinal_thresholds": [0.5, 2.5, 5.5]})
    np.testing.assert_allclose(bst.ordinal_info()["thresholds"], [0.5, 2.5, 5.5])
    bst.update()
    assert bst.predict(X, raw_score=True).shape == (len(y), 3)


@pytest.mark.parametrize("device", _DEVICES)
def test_reset_parameter_other_audited_objective_params(device: str) -> None:
    """Spot-check audited objective parameters across v1.5 and classic objectives."""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(800, 4))
    y_reg = X[:, 0] + 0.5 * X[:, 1] + 0.3 * rng.normal(size=800)
    y_pos = np.exp(0.5 * X[:, 0]) + 0.1
    y_bin = (y_reg > 0.0).astype(np.float64)
    era = np.repeat(np.arange(8, dtype=np.int32), 100)

    cases = [
        ("tweedie", y_pos, {"tweedie_variance_power": 1.2}, {}),
        ("huber", y_reg, {"alpha": 0.3}, {}),
        ("fair", y_reg, {"fair_c": 0.3}, {}),
        ("quantile", y_reg, {"alpha": 0.25}, {}),
        ("poisson", y_pos, {"poisson_max_delta_step": 0.2}, {}),
        ("binary", y_bin, {"focal_gamma": 2.0}, {}),
        ("binary", y_bin, {"asl_gamma_neg": 2.0}, {}),
        ("binary", y_bin, {"binary_pos_margin": 0.5}, {}),
        ("binary", y_bin, {"sigmoid": 0.5}, {}),
        ("binary", y_bin, {"scale_pos_weight": 3.0}, {}),
        ("distributional", y_reg, {"dist_natural_gradient": False}, {"dist_family": "normal"}),
        ("era_corr", y_reg, {"era_corr_eps": 0.5}, {"era": era}),
        ("era_sharpe", y_reg, {"era_sharpe_eps": 0.5}, {"era": era}),
    ]
    for obj, y, option, extra_kw in cases:
        ds_kw = {}
        init_extra = {}
        if "era" in extra_kw:
            ds_kw["era"] = extra_kw["era"]
        else:
            init_extra.update(extra_kw)
        base = _base_params(device, obj, **init_extra)
        _, without = _train_raw(X, y, base, {}, **ds_kw)
        _, at_start = _train_raw(X, y, base, option, **ds_kw)
        _, with_reset = _train_raw(X, y, base, {}, option, **ds_kw)
        np.testing.assert_array_equal(with_reset, at_start, err_msg=f"device={device} obj={obj} opt={option}")
        assert not np.array_equal(with_reset, without), f"device={device} obj={obj} opt={option} had no effect"
