# coding: utf-8
"""Regression tests for set_row_mult zero-multiplicity isolation and multiplicity weighting (#1455)."""

import os

import numpy as np
import pytest

import falcata as flc

skip_unless_cuda = pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA tests require TASK=cuda")
DEVICES = ["cpu", pytest.param("cuda", marks=skip_unless_cuda)]
DETERMINISTIC = {"cuda_plan": "auto,nonquant_deterministic:on"}


def _make_data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)).astype(np.float32)
    mask = (rng.random(n) < 0.3).astype(np.uint8)
    s = X[:, 0] + rng.normal(size=n)
    y = np.digitize(s, [-0.5, 0.6]).astype(np.float32)
    y2 = np.where(mask == 0, rng.integers(0, 3, n), y).astype(np.float32)
    y_rare = np.where(mask == 0, y, np.minimum(y, 1)).astype(np.float32)
    y_none = np.minimum(y, 1).astype(np.float32)
    y_none[np.flatnonzero(mask == 0)[0]] = 2.0
    yb = (s > 0.5).astype(np.float32)
    yb2 = np.where(mask == 0, 1.0 - yb, yb).astype(np.float32)
    return X, mask, y, y2, y_rare, y_none, yb, yb2


def _train_raw(X, label, mask, device, num_rounds=20, **p):
    opts = {"num_leaves": 7, "verbose": -1, "device_type": device, "boost_from_average": False}
    opts.update(p)
    if device == "cuda":
        opts.update(DETERMINISTIC)
    b = flc.Booster(opts, flc.Dataset(X, label, params=opts))
    b.set_row_mult(mask)
    for _ in range(num_rounds):
        b.update()
    return b.predict(X, raw_score=True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("boost_from_average", [False, True])
def test_zero_row_mult_labels_do_not_leak_issue_1455(device, boost_from_average):
    """Mutating labels where row_mult == 0 produces exact 0 diff across is_unbalance, nesterov, and multiclass RF."""
    X, mask, y, y2, y_rare, y_none, yb, yb2 = _make_data()
    cases = [
        ("multiclass", y, y2, {"objective": "multiclass", "num_class": 3}),
        ("multiclassova", y, y2, {"objective": "multiclassova", "num_class": 3}),
        ("multiclassova_unbal", y, y2, {"objective": "multiclassova", "num_class": 3, "is_unbalance": True}),
        ("binary_unbal", yb, yb2, {"objective": "binary", "is_unbalance": True}),
        ("multiclass_nesterov", y, y2, {"objective": "multiclass", "num_class": 3, "nesterov": True}),
        ("binary_nesterov", yb, yb2, {"objective": "binary", "nesterov": True}),
        (
            "rf_absent_class",
            y_rare,
            y_none,
            {"objective": "multiclass", "num_class": 3, "boosting": "rf", "bagging_freq": 1, "bagging_fraction": 0.7},
        ),
        (
            "binary_rf_unbal_breiman",
            yb,
            yb2,
            {
                "objective": "binary",
                "boosting": "rf",
                "is_unbalance": True,
                "rf_breiman_leaves": True,
                "bagging_freq": 1,
                "bagging_fraction": 0.7,
            },
        ),
    ]
    for name, a, b, p in cases:
        pa = _train_raw(X, a, mask, device, boost_from_average=boost_from_average, **p)
        pb = _train_raw(X, b, mask, device, boost_from_average=boost_from_average, **p)
        diff = float(np.abs(pa - pb).max())
        assert diff == 0.0, f"{device} {name} (bfa={boost_from_average}) leaked: max_diff={diff}"


@pytest.mark.parametrize("device", DEVICES)
def test_row_mult_gt1_multiplicity_matches_row_replication_for_is_unbalance_and_nesterov(device):
    """row_mult > 1 multiplicity weights match exact row replication for is_unbalance and nesterov."""
    rng = np.random.default_rng(42)
    n = 240
    # Use discrete integer feature values so bin boundaries are identical between original and replicated datasets.
    X = rng.integers(-5, 6, size=(n, 4)).astype(np.float32)
    yb = ((X[:, 0] + X[:, 1]) > 3).astype(np.float32)
    ym = np.where(X[:, 0] < -2, 0, np.where(X[:, 0] > 2, 2, 1)).astype(np.float32)
    mult = np.where(yb > 0, 4, np.where(np.arange(n) % 3 == 0, 0, 1)).astype(np.uint8)
    idx_rep = np.repeat(np.arange(n), mult)

    base = {
        "num_leaves": 5,
        "min_data_in_leaf": 1,
        "max_bin": 63,
        "feature_pre_filter": False,
        "verbose": -1,
        "device_type": device,
        "boost_from_average": False,
    }
    if device == "cuda":
        base.update(DETERMINISTIC)

    for label, extra in (
        (yb, {"objective": "binary", "is_unbalance": True}),
        (ym, {"objective": "multiclassova", "num_class": 3, "is_unbalance": True}),
        (yb, {"objective": "binary", "nesterov": True}),
        (ym, {"objective": "multiclass", "num_class": 3, "nesterov": True}),
    ):
        p = {**base, **extra}
        b_rm = flc.Booster(p, flc.Dataset(X, label, params=p))
        b_rm.set_row_mult(mult)
        b_rep = flc.Booster(p, flc.Dataset(X[idx_rep], label[idx_rep], params=p))
        for _ in range(12):
            b_rm.update()
            b_rep.update()
        np.testing.assert_allclose(
            b_rm.predict(X, raw_score=True),
            b_rep.predict(X, raw_score=True),
            rtol=1e-5,
            atol=1e-5,
        )


@pytest.mark.parametrize("device", DEVICES)
def test_set_row_mult_none_reset_parameter_and_divergence_baseline(device):
    """set_row_mult(None) resets is_unbalance & divergence floor; reset_parameter preserves row_mult."""
    X, mask, y, _, _, _, yb, yb2 = _make_data(n=400, seed=7)
    base = {"num_leaves": 7, "verbose": -1, "device_type": device, "boost_from_average": False}
    if device == "cuda":
        base.update(DETERMINISTIC)

    # 1. set_row_mult(mask) then set_row_mult(None) before updates matches never setting row_mult
    for label, extra in (
        (yb, {"objective": "binary", "is_unbalance": True}),
        (y, {"objective": "multiclassova", "num_class": 3, "is_unbalance": True}),
    ):
        p = {**base, **extra}
        ds = flc.Dataset(X, label, params=p).construct()
        b_ref = flc.Booster(p, ds)
        b_rst = flc.Booster(p, ds)
        b_rst.set_row_mult(mask)
        b_rst.set_row_mult(None)
        for _ in range(10):
            b_ref.update()
            b_rst.update()
        np.testing.assert_array_equal(b_ref.predict(X, raw_score=True), b_rst.predict(X, raw_score=True))

    # 2. reset_parameter enabling is_unbalance after set_row_mult still ignores row_mult == 0 labels
    p0 = {**base, "objective": "binary", "is_unbalance": False}
    preds = []
    for label in (yb, yb2):
        b = flc.Booster(p0, flc.Dataset(X, label, params=p0))
        b.set_row_mult(mask)
        for _ in range(3):
            b.update()
        b.reset_parameter({"is_unbalance": True})
        for _ in range(8):
            b.update()
        preds.append(b.predict(X, raw_score=True))
    np.testing.assert_array_equal(preds[0], preds[1])

    # 3. Switching row_mult after iteration 64 resets divergence_grad_floor_ (no false fatal abort)
    y_reg = np.where(mask == 1, np.sign(X[:, 0]), 2.0 * np.sign(X[:, 0])).astype(np.float32)
    p_reg = {**base, "objective": "regression", "learning_rate": 0.15}
    b_reg = flc.Booster(p_reg, flc.Dataset(X, y_reg, params=p_reg))
    b_reg.set_row_mult(mask)
    for _ in range(96):
        b_reg.update()
    b_reg.set_row_mult(None)
    for _ in range(40):
        b_reg.update()
    assert np.all(np.isfinite(b_reg.predict(X)))

    # 4. negbin with negbin_estimate_dispersion=True rejects row_mult cleanly
    y_cnt = (np.arange(len(X)) % 5).astype(np.float32)
    p_nb = {**base, "objective": "negbin", "negbin_estimate_dispersion": True}
    b_nb = flc.Booster(p_nb, flc.Dataset(X, y_cnt, params=p_nb))
    with pytest.raises(flc.basic.FalcataError, match="negbin"):
        b_nb.set_row_mult(mask)
