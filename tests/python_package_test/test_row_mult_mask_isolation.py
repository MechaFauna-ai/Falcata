# coding: utf-8
"""Regression tests for row_mult=0 label isolation (issue #1455)."""

import ctypes
import os

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _LIB, _safe_call

DEVICES = ["cpu", "cuda"] if os.environ.get("TASK", "") == "cuda" else ["cpu"]


def _train_masked(X, y, mask, device, num_boost_round=20, **params):
    num_class = params.pop("num_class", 3)
    full_params = {
        "num_class": num_class,
        "num_leaves": 7,
        "verbose": -1,
        "device_type": device,
        "boost_from_average": False,
        "deterministic": True,
        "seed": 7,
        **params,
    }
    ds = flc.Dataset(X, y, params=full_params).construct()
    bst = flc.Booster(full_params, ds)
    bst.set_row_mult(mask)
    for _ in range(num_boost_round):
        bst.update()
    return bst.predict(X, raw_score=True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("name", "extra_params"),
    [
        ("multiclass", {"objective": "multiclass"}),
        ("multiclassova", {"objective": "multiclassova"}),
        ("multiclassova_unbalance", {"objective": "multiclassova", "is_unbalance": True}),
        (
            "multiclassova_unbalance_bfa",
            {"objective": "multiclassova", "is_unbalance": True, "boost_from_average": True},
        ),
        ("multiclass_nesterov", {"objective": "multiclass", "nesterov": True}),
        (
            "multiclass_nesterov_bag",
            {"objective": "multiclass", "nesterov": True, "bagging_freq": 1, "bagging_fraction": 0.7},
        ),
        ("multiclassova_nesterov_unbalance", {"objective": "multiclassova", "is_unbalance": True, "nesterov": True}),
    ],
)
def test_row_mult_zero_multiclass_label_isolation(device, name, extra_params):
    """Changing labels only on row_mult==0 rows must not change multiclass models."""
    rng = np.random.default_rng(0)
    n = 600
    X = rng.normal(size=(n, 4))
    mask = (rng.random(n) < 0.3).astype(np.uint8)
    s = X[:, 0] + rng.normal(size=n)
    y = np.digitize(s, [-0.5, 0.6]).astype(np.float32)
    y2 = np.where(mask == 0, rng.integers(0, 3, n), y).astype(np.float32)

    p1 = _train_masked(X, y, mask, device, **extra_params)
    p2 = _train_masked(X, y2, mask, device, **extra_params)
    np.testing.assert_allclose(p1, p2, rtol=0.0, atol=1e-12, err_msg=f"{device} {name}")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("name", "extra_params"),
    [
        ("binary_unbalance", {"objective": "binary", "num_class": 1, "is_unbalance": True}),
        (
            "binary_unbalance_bfa",
            {"objective": "binary", "num_class": 1, "is_unbalance": True, "boost_from_average": True},
        ),
        (
            "binary_unbalance_focal",
            {
                "objective": "binary",
                "num_class": 1,
                "is_unbalance": True,
                "focal_gamma": 1.5,
                "boost_from_average": True,
            },
        ),
        ("binary_nesterov", {"objective": "binary", "num_class": 1, "nesterov": True}),
        ("binary_unbalance_nesterov", {"objective": "binary", "num_class": 1, "is_unbalance": True, "nesterov": True}),
    ],
)
def test_row_mult_zero_binary_label_isolation(device, name, extra_params):
    """Changing labels only on row_mult==0 rows must not change binary is_unbalance or nesterov models."""
    rng = np.random.default_rng(11)
    n = 600
    X = rng.normal(size=(n, 4))
    mask = (rng.random(n) < 0.3).astype(np.uint8)
    y = ((X[:, 0] + 0.8 * rng.normal(size=n)) > 0.7).astype(np.float32)
    y2 = np.where(mask == 0, 1.0 - y, y).astype(np.float32)

    p1 = _train_masked(X, y, mask, device, **extra_params)
    p2 = _train_masked(X, y2, mask, device, **extra_params)
    np.testing.assert_allclose(p1, p2, rtol=0.0, atol=1e-12, err_msg=f"{device} {name}")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", ["multiclass", "multiclassova"])
@pytest.mark.parametrize("is_unbalance", [False, True])
def test_row_mult_zero_rf_absent_class_isolation(device, objective, is_unbalance):
    """In RF, an absent active class (present only in row_mult==0 rows) must ignore masked class counts."""
    if objective == "multiclass" and is_unbalance:
        pytest.skip("is_unbalance applies to binary/multiclassova")
    rng = np.random.default_rng(0)
    n = 600
    X = rng.normal(size=(n, 4))
    mask = (rng.random(n) < 0.3).astype(np.uint8)
    s = X[:, 0] + rng.normal(size=n)
    y = np.digitize(s, [-0.5, 0.6]).astype(np.float32)
    # Class 2 appears ONLY where mask == 0: many masked rows in y_rare vs 1 masked row in y_none.
    y_rare = np.where(mask == 0, y, np.minimum(y, 1)).astype(np.float32)
    y_none = np.minimum(y, 1).astype(np.float32)
    y_none[np.flatnonzero(mask == 0)[0]] = 2.0

    params = {
        "objective": objective,
        "boosting": "rf",
        "bagging_freq": 1,
        "bagging_fraction": 0.7,
        "is_unbalance": is_unbalance,
    }
    p1 = _train_masked(X, y_rare, mask, device, **params)
    p2 = _train_masked(X, y_none, mask, device, **params)
    np.testing.assert_allclose(p1, p2, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_row_mult_zero_regression_nesterov_and_divergence_poison(device):
    """Extreme poisoned labels on row_mult==0 rows must not leak into Nesterov restart or divergence checks."""
    rng = np.random.default_rng(42)
    n = 500
    X = rng.normal(size=(n, 5)).astype(np.float32)
    mask = (rng.random(n) < 0.4).astype(np.uint8)
    y_clean = (2.0 * X[:, 0] - X[:, 1] + 0.3 * rng.normal(size=n)).astype(np.float32)
    y_poison = np.where(mask == 0, 1e6, y_clean).astype(np.float32)

    # Run >= 105 iterations so CheckGradientNormForDivergence executes past warmup (64) and check (96).
    p1 = _train_masked(
        X,
        y_clean,
        mask,
        device,
        num_boost_round=105,
        objective="regression",
        num_class=1,
        nesterov=True,
        learning_rate=0.1,
    )
    p2 = _train_masked(
        X,
        y_poison,
        mask,
        device,
        num_boost_round=105,
        objective="regression",
        num_class=1,
        nesterov=True,
        learning_rate=0.1,
    )
    np.testing.assert_allclose(p1, p2, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_row_mult_switch_resets_divergence_floor(device):
    """Switching row_mult mid-training to higher-scale active rows must not false-trigger divergence guard."""
    rng = np.random.default_rng(123)
    n = 400
    X = rng.normal(size=(n, 4)).astype(np.float32)
    mask_a = np.zeros(n, dtype=np.uint8)
    mask_a[: n // 2] = 1
    mask_b = 1 - mask_a
    # Group A has tiny scale (~1e-3); group B has scale ~1e3 (>50x larger gradients).
    y = np.where(mask_a == 1, 1e-3 * X[:, 0], 1e3 * X[:, 0]).astype(np.float32)

    params = {
        "objective": "regression",
        "num_class": 1,
        "num_leaves": 7,
        "learning_rate": 0.1,
        "boost_from_average": False,
        "device_type": device,
        "deterministic": True,
        "seed": 7,
        "verbose": -1,
    }
    bst = flc.Booster(params, flc.Dataset(X, y, params=params).construct())
    bst.set_row_mult(mask_a)
    # Pass iter 64 & 96 so divergence_grad_floor_ is recorded on tiny-scale rows A.
    for _ in range(98):
        bst.update()
    # Now switch to high-scale rows B and cross the next divergence check (iter 128).
    bst.set_row_mult(mask_b)
    for _ in range(35):
        bst.update()
    preds = bst.predict(X, raw_score=True)
    assert np.all(np.isfinite(preds))


@pytest.mark.parametrize("device", DEVICES)
def test_row_mult_periodic_and_prefix_masked_still_catches_divergence(device):
    """Divergence guard must still catch runaway training on odd-only or suffix-only masks (>65536 rows)."""
    rng = np.random.default_rng(77)
    n = 131072
    X = rng.normal(size=(n, 2)).astype(np.float32)
    y = (X[:, 0] + 0.1 * rng.normal(size=n)).astype(np.float32)
    # Only odd indices in the second half (>65536) are active: defeats both stride-2 CPU aliasing
    # and 65536-prefix CUDA sampling if the guard does not sample active rows properly.
    mask = np.zeros(n, dtype=np.uint8)
    mask[65537::2] = 1

    params = {
        "objective": "regression",
        "num_class": 1,
        "num_leaves": 2,
        "min_data_in_leaf": 1,
        "learning_rate": 2.5,
        "boost_from_average": False,
        "device_type": device,
        "deterministic": True,
        "seed": 3,
        "verbose": -1,
    }
    bst = flc.Booster(params, flc.Dataset(X, y, params=params).construct())
    bst.set_row_mult(mask)

    def _run_updates():
        for _ in range(160):
            bst.update()

    with pytest.raises(flc.basic.FalcataError, match="mean gradient magnitude|diverged|growing more wrong|non-finite"):
        _run_updates()


@pytest.mark.parametrize("device", DEVICES)
def test_row_mult_gt1_multiplicity_label_isolation(device):
    """Masked labels must remain isolated when active rows have multiplicities > 1."""
    rng = np.random.default_rng(55)
    n = 500
    X = rng.normal(size=(n, 4)).astype(np.float32)
    active = rng.random(n) < 0.35
    mask = np.where(active, rng.integers(1, 4, size=n), 0).astype(np.uint8)
    y = np.digitize(X[:, 0] + rng.normal(size=n), [-0.4, 0.7]).astype(np.float32)
    y2 = np.where(mask == 0, rng.integers(0, 3, size=n), y).astype(np.float32)

    p1 = _train_masked(X, y, mask, device, objective="multiclassova", is_unbalance=True, nesterov=True)
    p2 = _train_masked(X, y2, mask, device, objective="multiclassova", is_unbalance=True, nesterov=True)
    np.testing.assert_allclose(p1, p2, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_row_mult_unchanged_setter_preserves_divergence_guard(device):
    """Repeatedly reapplying an unchanged mask (or None) must not disable the divergence guard."""
    rng = np.random.default_rng(79)
    n = 300
    X = rng.normal(size=(n, 3)).astype(np.float32)
    y = (X[:, 0] + 0.1 * rng.normal(size=n)).astype(np.float32)
    params = {
        "objective": "regression",
        "num_class": 1,
        "num_leaves": 15,
        "learning_rate": 2.5,
        "boost_from_average": False,
        "device_type": device,
        "deterministic": True,
        "seed": 3,
        "verbose": -1,
    }
    bst = flc.Booster(params, flc.Dataset(X, y, params=params).construct())

    ones = np.ones(n, dtype=np.uint8)

    def _run_with_equivalent_masks():
        for i in range(160):
            # Alternate between None and an all-ones mask (identical active row set).
            bst.set_row_mult(None if i % 2 == 0 else ones)
            bst.update()

    with pytest.raises(flc.basic.FalcataError, match="diverged|growing more wrong|non-finite"):
        _run_with_equivalent_masks()


@pytest.mark.parametrize("device", DEVICES)
def test_row_mult_in_place_poisson_refit_stays_finite(device):
    """In-place FLC_BoosterRefit on an actively masked Poisson booster must keep outputs finite."""
    rng = np.random.default_rng(88)
    n = 300
    X = rng.normal(size=(n, 4)).astype(np.float32)
    mask = (rng.random(n) < 0.5).astype(np.uint8)
    y = np.where(mask == 1, rng.poisson(2.0, size=n), 5000.0).astype(np.float32)

    params = {
        "objective": "poisson",
        "num_class": 1,
        "num_leaves": 7,
        "learning_rate": 0.05,
        "boost_from_average": True,
        "device_type": device,
        "deterministic": True,
        "seed": 7,
        "verbose": -1,
    }
    ds = flc.Dataset(X, y, params=params).construct()
    bst = flc.Booster(params, ds)
    bst.set_row_mult(mask)
    for _ in range(5):
        bst.update()
    leaf_preds = np.ascontiguousarray(bst.predict(X, pred_leaf=True).astype(np.int32))
    _safe_call(
        _LIB.FLC_BoosterRefit(
            bst._handle,
            leaf_preds.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(leaf_preds.shape[0]),
            ctypes.c_int32(leaf_preds.shape[1]),
        )
    )
    preds = bst.predict(X, raw_score=True)
    assert np.all(np.isfinite(preds))
    # Subsequent training on the same masked booster must also stay finite and valid.
    bst.update()
    assert np.all(np.isfinite(bst.predict(X, raw_score=True)))


@pytest.mark.parametrize("device", DEVICES)
def test_row_mult_dart_in_place_refit_uses_full_row_weights(device):
    """In-place FLC_BoosterRefit on DART must use full-dataset is_unbalance weights consistently."""
    rng = np.random.default_rng(101)
    n = 240
    X = rng.normal(size=(n, 4)).astype(np.float32)
    y = (np.arange(n) < n // 2).astype(np.float32)
    mask = np.zeros(n, dtype=np.uint8)
    mask[:12] = 1
    mask[n // 2 : n // 2 + 108] = 1  # skewed 10% pos vs 50% full dataset

    params = {
        "boosting": "dart",
        "objective": "binary",
        "num_class": 1,
        "is_unbalance": True,
        "num_leaves": 7,
        "learning_rate": 0.1,
        "boost_from_average": True,
        "device_type": device,
        "deterministic": True,
        "seed": 7,
        "verbose": -1,
    }
    b_unmasked = flc.Booster(params, flc.Dataset(X, y, params=params).construct())
    b_masked = flc.Booster(params, flc.Dataset(X, y, params=params).construct())
    for _ in range(4):
        b_unmasked.update()
        b_masked.update()
    leaf_preds = np.ascontiguousarray(b_unmasked.predict(X, pred_leaf=True).astype(np.int32))
    # Install a skewed mask right before in-place full-row refit; DART refit must match unmasked.
    b_masked.set_row_mult(mask)
    for b in (b_unmasked, b_masked):
        _safe_call(
            _LIB.FLC_BoosterRefit(
                b._handle,
                leaf_preds.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int32(leaf_preds.shape[0]),
                ctypes.c_int32(leaf_preds.shape[1]),
            )
        )
    np.testing.assert_allclose(
        b_masked.predict(X, raw_score=True),
        b_unmasked.predict(X, raw_score=True),
        rtol=0.0,
        atol=1e-12,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_row_mult_rejects_mismatched_replacement_length(device):
    """Replacing an active row_mult with a longer or shorter array must fail cleanly without OOB reads."""
    rng = np.random.default_rng(19)
    n = 120
    X = rng.normal(size=(n, 3)).astype(np.float32)
    y = rng.normal(size=n).astype(np.float32)
    params = {"objective": "regression", "num_leaves": 7, "device_type": device, "verbose": -1}
    bst = flc.Booster(params, flc.Dataset(X, y, params=params).construct())
    bst.set_row_mult(np.ones(n, dtype=np.uint8))
    with pytest.raises(flc.basic.FalcataError, match="does not match"):
        bst.set_row_mult(np.ones(n + 64, dtype=np.uint8))
    with pytest.raises(flc.basic.FalcataError, match="does not match"):
        bst.set_row_mult(np.ones(n - 10, dtype=np.uint8))


@pytest.mark.parametrize("device", DEVICES)
def test_row_mult_rf_multiclassova_in_place_refit_preserves_absent_class(device):
    """In-place FLC_BoosterRefit on masked multiclassova RF must preserve absent-class isolation."""
    rng = np.random.default_rng(31)
    n = 400
    X = rng.normal(size=(n, 4)).astype(np.float32)
    mask = (rng.random(n) < 0.35).astype(np.uint8)
    s = X[:, 0] + rng.normal(size=n)
    y = np.digitize(s, [-0.5, 0.6]).astype(np.float32)
    y_absent_all = np.minimum(y, 1).astype(np.float32)
    y_masked_only = np.where(mask == 0, y, np.minimum(y, 1)).astype(np.float32)

    params = {
        "boosting": "rf",
        "objective": "multiclassova",
        "num_class": 3,
        "num_leaves": 7,
        "bagging_freq": 1,
        "bagging_fraction": 0.7,
        "boost_from_average": False,
        "device_type": device,
        "deterministic": True,
        "seed": 7,
        "verbose": -1,
    }
    b1 = flc.Booster(params, flc.Dataset(X, y_absent_all, params=params).construct())
    b2 = flc.Booster(params, flc.Dataset(X, y_masked_only, params=params).construct())
    b1.set_row_mult(mask)
    b2.set_row_mult(mask)
    for _ in range(6):
        b1.update()
        b2.update()
    leaf_preds = np.ascontiguousarray(b1.predict(X, pred_leaf=True).astype(np.int32))
    for b in (b1, b2):
        _safe_call(
            _LIB.FLC_BoosterRefit(
                b._handle,
                leaf_preds.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int32(leaf_preds.shape[0]),
                ctypes.c_int32(leaf_preds.shape[1]),
            )
        )
    np.testing.assert_allclose(b1.predict(X, raw_score=True), b2.predict(X, raw_score=True), rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_row_mult_stochastic_quant_imbalance_isolation(device):
    """Stochastic quantization auto-raise (>=100k rows) must ignore labels of row_mult==0 rows."""
    rng = np.random.default_rng(2026)
    n = 110000
    X = rng.normal(size=(n, 2)).astype(np.float32)
    mask = np.ones(n, dtype=np.uint8)
    mask[102000:] = 0
    # Active rows (102k) have extreme imbalance (100:1); masked rows (8k) flip from all-0 to all-1.
    y1 = np.zeros(n, dtype=np.float32)
    y1[:1000] = 1.0
    y2 = y1.copy()
    y2[mask == 0] = 1.0

    params = {
        "objective": "binary",
        "num_class": 1,
        "num_leaves": 63,
        "use_quantized_grad": True,
        "quant_mode": "stochastic",
        "boost_from_average": False,
        "device_type": device,
        "deterministic": False,
        "seed": 17,
        "verbose": -1,
    }
    p1 = _train_masked(X, y1, mask, device, num_boost_round=3, **params)
    p2 = _train_masked(X, y2, mask, device, num_boost_round=3, **params)
    np.testing.assert_allclose(p1, p2, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_row_mult_is_unbalance_preserved_across_reset_and_clear(device):
    """is_unbalance class weights must survive reset_parameter and restore cleanly on set_row_mult(None)."""
    rng = np.random.default_rng(99)
    n = 500
    X = rng.normal(size=(n, 4)).astype(np.float32)
    mask = (rng.random(n) < 0.35).astype(np.uint8)
    y = np.digitize(X[:, 0] + rng.normal(size=n), [-0.5, 0.7]).astype(np.float32)
    y2 = np.where(mask == 0, rng.integers(0, 3, n), y).astype(np.float32)

    params = {
        "objective": "multiclassova",
        "num_class": 3,
        "num_leaves": 7,
        "is_unbalance": True,
        "boost_from_average": False,
        "device_type": device,
        "deterministic": True,
        "seed": 5,
        "verbose": -1,
    }
    b1 = flc.Booster(params, flc.Dataset(X, y, params=params).construct())
    b2 = flc.Booster(params, flc.Dataset(X, y2, params=params).construct())
    b1.set_row_mult(mask)
    b2.set_row_mult(mask)
    for _ in range(5):
        b1.update()
        b2.update()
    # Trigger objective rebuild via reset_parameter; row_mult must stay active for is_unbalance weights.
    b1.reset_parameter({"learning_rate": 0.05, "sigmoid": 1.2})
    b2.reset_parameter({"learning_rate": 0.05, "sigmoid": 1.2})
    for _ in range(5):
        b1.update()
        b2.update()
    np.testing.assert_allclose(b1.predict(X, raw_score=True), b2.predict(X, raw_score=True), rtol=0.0, atol=1e-12)

    # Clearing row_mult must restore full-data class weights so training matches a fresh booster.
    b_clear = flc.Booster(params, flc.Dataset(X, y, params=params).construct())
    b_clear.set_row_mult(mask)
    b_clear.set_row_mult(None)
    b_fresh = flc.Booster(params, flc.Dataset(X, y, params=params).construct())
    for _ in range(10):
        b_clear.update()
        b_fresh.update()
    np.testing.assert_allclose(
        b_clear.predict(X, raw_score=True), b_fresh.predict(X, raw_score=True), rtol=0.0, atol=1e-12
    )
