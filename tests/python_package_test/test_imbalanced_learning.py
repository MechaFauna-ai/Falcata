# coding: utf-8
"""Tests for unified uint8 row_mult sampling, Tomek Links, and Imbalanced Learning (#825, #823)."""

import multiprocessing as mp
import os
import socket

import numpy as np
import pytest

import falcata as flc

CUDA_AVAILABLE = os.getenv("TASK", "") == "cuda"
DEVICES = ["cpu", "cuda"] if CUDA_AVAILABLE else ["cpu"]


def _make_imbalanced_binary(n: int = 800, f: int = 12, pos_rate: float = 0.08, seed: int = 123):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, f)).astype(np.float32)
    logits = 1.4 * X[:, 0] - 1.1 * X[:, 1] + 0.7 * X[:, 2] * X[:, 3]
    thresh = np.quantile(logits, 1.0 - pos_rate)
    y = (logits + 0.4 * rng.standard_normal(n) > thresh).astype(np.float32)
    return X, y


def _make_regression(n: int = 600, f: int = 10, seed: int = 77):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, f)).astype(np.float32)
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.5 * X[:, 2] ** 2 + 0.2 * rng.standard_normal(n)).astype(np.float32)
    return X, y


def _brute_force_tomek_links(X: np.ndarray, y: np.ndarray, standardize: bool, remove: str):
    """Reference O(N^2 * F) exact mutual 1-NN oracle."""
    X_f = np.asarray(X, dtype=np.float32).copy()
    if standardize:
        for col in range(X_f.shape[1]):
            v = X_f[:, col]
            finite = np.isfinite(v)
            if finite.any():
                vals = v[finite].astype(np.float64)
                mean = vals.mean()
                var = (vals * vals).mean() - mean * mean
                sd = np.sqrt(var) if var > 1e-16 else 0.0
                inv_sd = (1.0 / sd) if sd > 1e-8 else 0.0
                out = np.zeros_like(v, dtype=np.float32)
                out[finite] = ((vals - mean) * inv_sd).astype(np.float32)
                X_f[:, col] = out
            else:
                X_f[:, col] = 0.0
    else:
        X_f[~np.isfinite(X_f)] = 0.0

    n = X_f.shape[0]
    y_bin = y > 0.5
    nn = np.full(n, -1, dtype=np.int32)
    for i in range(n):
        diff = X_f - X_f[i]
        d2 = np.sum(diff * diff, axis=1, dtype=np.float32)
        d2[i] = np.inf
        nn[i] = int(np.argmin(d2))

    n_pos = int(y_bin.sum())
    n_neg = n - n_pos
    min_is_pos = n_pos <= n_neg
    keep = np.ones(n, dtype=np.uint8)
    links = 0
    for i in range(n):
        j = int(nn[i])
        if j > i and nn[j] == i and y_bin[i] != y_bin[j]:
            links += 1
            if remove == "both":
                keep[i] = 0
                keep[j] = 0
            else:
                maj = j if (y_bin[i] == min_is_pos) else i
                keep[maj] = 0
    return keep, links


def test_row_mult_generators_and_composition():
    _, y = _make_imbalanced_binary(n=1000, pos_rate=0.05, seed=7)
    n = y.shape[0]

    # Determinism across repeated calls
    m1 = flc.build_row_mult(y, rows=flc.Subsample(0.6), seed=42, stream_id=3)
    m2 = flc.build_row_mult(y, rows=flc.Subsample(0.6), seed=42, stream_id=3)
    m3 = flc.build_row_mult(y, rows=flc.Subsample(0.6), seed=42, stream_id=4)
    assert m1.dtype == np.uint8
    assert m1.shape == (n,)
    np.testing.assert_array_equal(m1, m2)
    assert not np.array_equal(m1, m3)
    assert 0.50 < m1.mean() < 0.70

    # Bootstrap Poisson(1): mean ~ 1.0, has 0s, 1s, and >=2s
    mb = flc.build_row_mult(num_data=5000, rows=flc.Bootstrap(), seed=99)
    assert mb.dtype == np.uint8
    assert 0.90 < mb.mean() < 1.10
    assert (mb == 0).any()
    assert (mb == 1).any()
    assert (mb >= 2).any()

    # FoldMask
    fold_ids = (np.arange(n) % 5).astype(np.uint8)
    mf = flc.build_row_mult(num_data=n, rows=flc.FoldMask(fold_ids, holdout_fold=2))
    np.testing.assert_array_equal(mf, (fold_ids != 2).astype(np.uint8))

    # BalancedRUS keeps ALL minority rows and reduces majority
    rus = flc.build_row_mult(y, rows=flc.BalancedRUS(ratio=1.0), seed=11)
    assert (rus[y > 0.5] == 1).all()
    assert 0.5 * (y > 0.5).sum() < rus[y <= 0.5].sum() < 2.0 * (y > 0.5).sum()

    # BalancedRUS(ratio="auto") keeps significantly more majority rows on 5% positive data than 1:1
    rus_auto = flc.build_row_mult(y, rows=flc.BalancedRUS(ratio="auto"), seed=11)
    assert (rus_auto[y > 0.5] == 1).all()
    assert rus_auto[y <= 0.5].sum() > rus[y <= 0.5].sum()

    # BalancedROS keeps ALL majority at 1 and replicates minority >= 1
    ros_det = flc.build_row_mult(y, rows=flc.BalancedROS(ratio=1.0, stochastic=False), seed=11)
    assert (ros_det[y <= 0.5] == 1).all()
    assert (ros_det[y > 0.5] >= 1).all()
    assert abs(ros_det[y > 0.5].sum() - (y <= 0.5).sum()) / (y <= 0.5).sum() < 0.15

    ros_sto = flc.build_row_mult(y, rows=flc.BalancedROS(ratio=1.0, stochastic=True), seed=11)
    assert (ros_sto[y <= 0.5] == 1).all()
    assert (ros_sto[y > 0.5] >= 1).all()

    # Saturating composition
    a = np.array([0, 1, 20, 200], dtype=np.uint8)
    b = np.array([5, 3, 20, 2], dtype=np.uint8)
    np.testing.assert_array_equal(flc.compose_row_mult(a, b), np.array([0, 3, 255, 255], dtype=np.uint8))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("standardize", [True, False])
@pytest.mark.parametrize("remove", ["majority", "both"])
def test_find_tomek_links_matches_bruteforce(device, standardize, remove):
    rng = np.random.default_rng(42)
    X = rng.standard_normal((220, 11)).astype(np.float32)
    # Inject a few NaNs to verify non-finite handling matches oracle
    X[5, 2] = np.nan
    X[17, 7] = np.inf
    y = (rng.random(220) < 0.15).astype(np.float32)
    # Force two tight opposite-class pairs so links > 0 guaranteed
    X[0] = np.full(11, 10.0, dtype=np.float32)
    X[1] = np.full(11, 10.001, dtype=np.float32)
    y[0] = 1.0
    y[1] = 0.0

    ref_keep, ref_links = _brute_force_tomek_links(X, y, standardize=standardize, remove=remove)
    keep, num_links, elapsed_ms = flc.find_tomek_links(X, y, standardize=standardize, remove=remove, device=device)
    assert keep.dtype == np.uint8
    assert elapsed_ms >= 0.0
    assert num_links == ref_links
    assert num_links >= 1
    np.testing.assert_array_equal(keep, ref_keep)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA not enabled")
def test_find_tomek_links_cpu_cuda_exact_parity():
    X, y = _make_imbalanced_binary(n=500, f=19, pos_rate=0.06, seed=314)
    k_cpu, n_cpu, _ = flc.find_tomek_links(X, y, standardize=True, remove="majority", device="cpu")
    k_gpu, n_gpu, _ = flc.find_tomek_links(X, y, standardize=True, remove="majority", device="cuda")
    assert n_gpu == n_cpu
    np.testing.assert_array_equal(k_gpu, k_cpu)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", ["binary", "focal", "regression"])
def test_row_mult_mask_matches_weighted_dataset_exact(device, objective):
    """A uint8 row_mult (both 0/1 exclusions and 2..255 multiplicities) must match explicit
    subset + sample_weight Dataset training on the exact same bin mappers."""
    if objective == "regression":
        X, y = _make_regression(n=500, f=10, seed=19)
        row_mult = flc.build_row_mult(num_data=len(y), rows=flc.Bootstrap(), seed=55)
    else:
        X, y = _make_imbalanced_binary(n=500, f=10, pos_rate=0.12, seed=21)
        # Mix of 0 (excluded), 1 (majority), and >=2 (ROS minority)
        fold_ids = (np.arange(len(y)) % 5).astype(np.uint8)
        row_mult = flc.build_row_mult(
            y,
            rows=flc.BalancedROS(ratio=0.8, stochastic=False),
            fold_ids=fold_ids,
            holdout_fold=0,
            seed=21,
        )
    assert (row_mult == 0).any()
    assert (row_mult > 1).any()

    params = {
        "objective": objective,
        "device": device,
        "learning_rate": 0.1,
        "num_leaves": 5,
        "min_data_in_leaf": 5,
        "min_sum_hessian_in_leaf": 1e-3,
        "deterministic": True,
        "seed": 42,
        "verbosity": -1,
    }
    if device == "cuda":
        params["quant_mode"] = "none"

    ds_params = {"device": device, "min_data_in_leaf": 5, "feature_pre_filter": False}
    d_full = flc.Dataset(X, label=y, params=ds_params).construct()
    b_mult = flc.train(params, d_full, num_boost_round=15, row_mult=row_mult)

    # Reference: subset to active rows using the SAME bin mappers (reference=d_full),
    # with float sample weights equal to row_mult[active].
    active = row_mult > 0
    d_ref = flc.Dataset(
        X[active],
        label=y[active],
        weight=row_mult[active].astype(np.float32),
        reference=d_full,
        params=ds_params,
    ).construct()
    b_ref = flc.train(params, d_ref, num_boost_round=15)

    p_mult = b_mult.predict(X)
    p_ref = b_ref.predict(X)
    np.testing.assert_allclose(p_mult, p_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_row_mult_quantized_no_heldout_leakage(device):
    """Held-out rows (row_mult == 0) with extreme labels must not affect quantized training."""
    X, y = _make_regression(n=400, f=8, seed=101)
    fold_ids = (np.arange(len(y)) % 4).astype(np.uint8)
    row_mult = flc.build_row_mult(num_data=len(y), rows=flc.FoldMask(fold_ids, holdout_fold=0))

    y_poisoned = y.copy()
    y_poisoned[row_mult == 0] = 1e6  # extreme label ONLY on excluded fold

    params = {
        "objective": "regression",
        "device": device,
        "learning_rate": 0.1,
        "num_leaves": 5,
        "min_data_in_leaf": 5,
        "deterministic": True,
        "seed": 42,
        "verbosity": -1,
    }
    if device == "cuda":
        params["quant_mode"] = "stochastic"

    ds_params = {"device": device, "min_data_in_leaf": 5, "feature_pre_filter": False}
    d_clean = flc.Dataset(X, label=y, params=ds_params).construct()
    d_poison = flc.Dataset(X, label=y_poisoned, reference=d_clean, params=ds_params).construct()

    b_clean = flc.train(params, d_clean, num_boost_round=12, row_mult=row_mult)
    b_poison = flc.train(params, d_poison, num_boost_round=12, row_mult=row_mult)

    np.testing.assert_allclose(b_clean.predict(X), b_poison.predict(X), rtol=0, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_row_mult_composes_with_bagging_and_reset_parameter(device):
    """row_mult must compose cleanly with bagging_fraction < 1.0, reset_parameter, and clearing."""
    X, y = _make_imbalanced_binary(n=500, f=10, pos_rate=0.15, seed=88)
    row_mult = flc.build_row_mult(y, rows=flc.BalancedROS(ratio=0.8, stochastic=False), seed=88)

    params = {
        "objective": "binary",
        "device": device,
        "learning_rate": 0.1,
        "num_leaves": 5,
        "min_data_in_leaf": 5,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "bagging_seed": 7,
        "verbosity": -1,
    }
    dtrain = flc.Dataset(
        X, label=y, params={"device": device, "min_data_in_leaf": 5, "feature_pre_filter": False}
    ).construct()
    booster = flc.Booster(params=params, train_set=dtrain)
    booster.set_row_mult(row_mult)
    for _ in range(5):
        booster.update()
    # Preserve row_mult across reset_parameter (including objective/focal parameter change)
    booster.reset_parameter({"learning_rate": 0.05, "focal_gamma": 1.5})
    for _ in range(5):
        booster.update()
    # Clear row_mult and continue training on all rows
    booster.set_row_mult(None)
    for _ in range(3):
        booster.update()
    preds = booster.predict(X)
    assert np.all(np.isfinite(preds))
    assert preds.min() > 0.0
    assert preds.max() < 1.0


def test_recalibrate_prior_exact_bayes():
    p_true = 0.02
    p_train = 0.50
    probs = np.array([0.1, 0.5, 0.9], dtype=np.float64)
    cal = flc.recalibrate_prior(probs, true_prior=p_true, train_prior=p_train)
    # At p_raw = 0.5 under 50/50 training, Bayes posterior must equal true_prior exactly
    assert cal[1] == pytest.approx(p_true, rel=1e-12)
    # Round-trip back to train_prior must recover original probabilities
    roundtrip = flc.recalibrate_prior(cal, true_prior=p_train, train_prior=p_true)
    np.testing.assert_allclose(roundtrip, probs, rtol=1e-12, atol=1e-12)
    # Raw margin equivalence
    logits = np.log(probs / (1.0 - probs))
    cal_raw = flc.recalibrate_prior(logits, true_prior=p_true, train_prior=p_train, is_raw_score=True)
    np.testing.assert_allclose(1.0 / (1.0 + np.exp(-cal_raw)), cal, rtol=1e-12)


def test_row_mult_validation_errors():
    X, y = _make_imbalanced_binary(n=100, f=5, pos_rate=0.2, seed=5)
    dtrain = flc.Dataset(X, label=y).construct()
    booster = flc.Booster(params={"objective": "binary", "verbosity": -1}, train_set=dtrain)
    with pytest.raises(flc.basic.FalcataError, match="non-zero"):
        booster.set_row_mult(np.zeros(100, dtype=np.uint8))  # all zero rejected
    with pytest.raises(flc.basic.FalcataError, match="length"):
        booster.set_row_mult(np.ones(50, dtype=np.uint8))  # wrong length rejected
    with pytest.raises(ValueError, match="255"):
        booster.set_row_mult(np.array([300] * 100, dtype=np.int32))  # > 255 rejected
    with pytest.raises(ValueError, match="ratio"):
        flc.BalancedRUS(ratio="invalid")
    with pytest.raises(ValueError, match="remove"):
        flc.find_tomek_links(X, y, remove="invalid")
    # GOSS rejects row_mult cleanly
    goss_booster = flc.Booster(
        params={"objective": "binary", "data_sample_strategy": "goss", "verbosity": -1},
        train_set=dtrain,
    )
    with pytest.raises(flc.basic.FalcataError, match="bagging"):
        goss_booster.set_row_mult(np.ones(100, dtype=np.uint8))


@pytest.mark.parametrize("device", DEVICES)
def test_row_mult_with_rf_and_tomek_focal(device):
    X, y = _make_imbalanced_binary(n=400, f=8, pos_rate=0.12, seed=64)
    tomek_keep, _, _ = flc.find_tomek_links(X, y, remove="majority", device=device)
    rus = flc.build_row_mult(y, rows=flc.BalancedRUS(ratio="auto"), base_mask=tomek_keep, seed=64)

    ds_params = {"device": device, "min_data_in_leaf": 5, "feature_pre_filter": False}
    dtrain = flc.Dataset(X, label=y, params=ds_params).construct()

    # Focal + Tomek + RUS
    b_focal = flc.train(
        {
            "objective": "focal",
            "focal_gamma": 1.5,
            "device": device,
            "learning_rate": 0.1,
            "num_leaves": 15,
            "min_data_in_leaf": 5,
            "verbosity": -1,
        },
        dtrain,
        num_boost_round=10,
        row_mult=rus,
    )
    p_focal = b_focal.predict(X)
    assert np.all(np.isfinite(p_focal))
    assert p_focal.min() > 0.0
    assert p_focal.max() < 1.0

    # RF + row_mult
    b_rf = flc.train(
        {
            "boosting": "rf",
            "objective": "binary",
            "device": device,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "feature_fraction": 0.8,
            "num_leaves": 15,
            "min_data_in_leaf": 5,
            "verbosity": -1,
        },
        dtrain,
        num_boost_round=8,
        row_mult=rus,
        keep_training_booster=True,
    )
    p_rf = b_rf.predict(X)
    assert np.all(np.isfinite(p_rf))
    assert p_rf.min() > 0.0
    assert p_rf.max() < 1.0
    # Changing row_mult on RF after trees are trained must be rejected cleanly
    with pytest.raises(flc.basic.FalcataError, match="already been trained"):
        b_rf.set_row_mult(np.ones(len(y), dtype=np.uint8))


@pytest.mark.parametrize("device", DEVICES)
def test_find_tomek_links_large_finite_overflow(device):
    """Squared float distances overflowing to +inf must still detect mutual 1-NN Tomek links."""
    X = np.array([[0.0], [1e20]], dtype=np.float32)
    y = np.array([0.0, 1.0], dtype=np.float32)
    keep, num_links, _ = flc.find_tomek_links(X, y, standardize=False, remove="both", device=device)
    assert num_links == 1
    np.testing.assert_array_equal(keep, np.array([0, 0], dtype=np.uint8))


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA not enabled")
def test_build_row_mult_cpu_cuda_parity():
    """Verify CPU and CUDA CUDAGenerateRowMult* produce identical masks across all policies."""
    _, y = _make_imbalanced_binary(n=2000, f=8, pos_rate=0.08, seed=91)
    fold_ids = (np.arange(len(y)) % 5).astype(np.uint8)
    policies = [
        flc.Subsample(0.65),
        flc.Bootstrap(),
        flc.FoldMask(fold_ids, holdout_fold=3),
        flc.BalancedRUS(ratio=0.5),
        flc.BalancedROS(ratio=0.8, stochastic=False),
        flc.BalancedROS(ratio=0.8, stochastic=True),
    ]
    for pol in policies:
        m_cpu = flc.build_row_mult(y, rows=pol, seed=123, stream_id=5, device="cpu")
        m_gpu = flc.build_row_mult(y, rows=pol, seed=123, stream_id=5, device="cuda")
        np.testing.assert_array_equal(m_gpu, m_cpu)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", ["regression_l1", "quantile"])
def test_row_mult_derived_regression_init_and_gt1_rejection(device, objective):
    """Derived L1/quantile objectives must use median/quantile init_score on {0,1} masks and reject >1."""
    X, y = _make_regression(n=300, f=6, seed=33)
    # Strongly skewed labels so mean != median != 0.8-quantile
    y = np.exp(np.clip(y, -2.0, 3.0)).astype(np.float32)
    fold_ids = (np.arange(len(y)) % 4).astype(np.uint8)
    mask = flc.build_row_mult(num_data=len(y), rows=flc.FoldMask(fold_ids, holdout_fold=0))

    ds_params = {"device": device, "min_data_in_leaf": 5, "feature_pre_filter": False}
    d_full = flc.Dataset(X, label=y, params=ds_params).construct()
    active = mask > 0
    d_sub = flc.Dataset(X[active], label=y[active], reference=d_full, params=ds_params).construct()

    params = {
        "objective": objective,
        "alpha": 0.8,
        "device": device,
        "learning_rate": 0.1,
        "num_leaves": 7,
        "min_data_in_leaf": 5,
        "deterministic": True,
        "verbosity": -1,
    }
    if device == "cuda":
        params["quant_mode"] = "none"

    b_mask = flc.train(params, d_full, num_boost_round=5, row_mult=mask)
    b_sub = flc.train(params, d_sub, num_boost_round=5)
    np.testing.assert_allclose(b_mask.predict(X), b_sub.predict(X), rtol=1e-5, atol=1e-5)

    # Multiplicities > 1 must be cleanly rejected for RenewTreeOutput objectives
    mult_gt1 = np.full(len(y), 2, dtype=np.uint8)
    b_err = flc.Booster(params=params, train_set=d_full)
    with pytest.raises(flc.basic.FalcataError, match="not supported"):
        b_err.set_row_mult(mult_gt1)


def test_python_label_and_fold_validation():
    X = np.ones((10, 3), dtype=np.float32)
    y_nan = np.array([0, 1, np.nan] + [0] * 7, dtype=np.float32)
    y_mc = np.array([0, 1, 2] + [0] * 7, dtype=np.float32)
    fold_ids = np.zeros(10, dtype=np.uint8)
    with pytest.raises(ValueError, match="finite"):
        flc.find_tomek_links(X, y_nan)
    with pytest.raises(ValueError, match="binary"):
        flc.find_tomek_links(X, y_mc)
    with pytest.raises(ValueError, match="binary"):
        flc.build_row_mult(y_mc, rows=flc.BalancedRUS())
    with pytest.raises(ValueError, match="finite"):
        flc.build_row_mult(y_nan, rows=flc.BalancedROS())
    with pytest.raises(ValueError, match="holdout_fold"):
        flc.build_row_mult(num_data=10, fold_ids=fold_ids, holdout_fold=256)
    with pytest.raises(ValueError, match="holdout_fold"):
        flc.build_row_mult(num_data=10, fold_ids=fold_ids, holdout_fold=-1)


@pytest.mark.parametrize("device", DEVICES)
def test_row_mult_multiclass_matches_weighted_dataset_exact(device):
    """Multiclass softmax must use row_mult-weighted class priors and match weighted subset training."""
    rng = np.random.default_rng(77)
    X = rng.standard_normal((360, 8)).astype(np.float32)
    # Give clear class signal plus small label noise so leaves are non-degenerate
    y = np.argmax(
        X[:, :3] + np.array([0.0, 0.2, -0.2], dtype=np.float32) + 0.35 * rng.standard_normal((360, 3)),
        axis=1,
    ).astype(np.float32)
    # Skew class counts heavily via 0 exclusions and >1 multiplicities
    row_mult = np.ones(len(y), dtype=np.uint8)
    row_mult[y == 1] = np.where(np.arange((y == 1).sum()) % 3 == 0, 2, 0).astype(np.uint8)
    row_mult[y == 2] = np.where(np.arange((y == 2).sum()) % 4 == 0, 3, 0).astype(np.uint8)

    ds_params = {"device": device, "min_data_in_leaf": 5, "feature_pre_filter": False}
    d_full = flc.Dataset(X, label=y, params=ds_params).construct()
    active = row_mult > 0
    d_ref = flc.Dataset(
        X[active],
        label=y[active],
        weight=row_mult[active].astype(np.float32),
        reference=d_full,
        params=ds_params,
    ).construct()

    # 1. Exact init_score match on a constant stump (min_data_in_leaf > N)
    stump_params = {
        "objective": "multiclass",
        "num_class": 3,
        "device": device,
        "min_data_in_leaf": 1000,
        "verbosity": -1,
    }
    b_stump_mult = flc.train(stump_params, d_full, num_boost_round=1, row_mult=row_mult)
    b_stump_ref = flc.train(stump_params, d_ref, num_boost_round=1)
    np.testing.assert_allclose(
        b_stump_mult.predict(X[:5], raw_score=True),
        b_stump_ref.predict(X[:5], raw_score=True),
        rtol=1e-6,
        atol=1e-6,
    )

    # 2. Multi-round training parity against weighted subset Dataset
    params = {
        "objective": "multiclass",
        "num_class": 3,
        "device": device,
        "learning_rate": 0.1,
        "num_leaves": 5,
        "min_data_in_leaf": 5,
        "deterministic": True,
        "verbosity": -1,
    }
    if device == "cuda":
        params["quant_mode"] = "none"

    b_mult = flc.train(params, d_full, num_boost_round=8, row_mult=row_mult)
    b_ref = flc.train(params, d_ref, num_boost_round=8)
    np.testing.assert_allclose(b_mult.predict(X), b_ref.predict(X), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", ["multiclass", "multiclassova"])
def test_row_mult_multiclass_drops_entire_class_exact(device, objective):
    """When row_mult excludes every row of a class, ClassNeedTrain must skip that class just like a subset Dataset."""
    rng = np.random.default_rng(109)
    X = rng.standard_normal((240, 6)).astype(np.float32)
    y = np.argmax(X[:, :3] + 0.3 * rng.standard_normal((240, 3)), axis=1).astype(np.float32)
    # Exclude ALL rows of class 2
    mask = (y != 2).astype(np.uint8)
    assert (mask == 0).any()
    assert (mask > 0).any()

    ds_params = {"device": device, "min_data_in_leaf": 5, "feature_pre_filter": False}
    d_full = flc.Dataset(X, label=y, params=ds_params).construct()
    active = mask > 0
    d_sub = flc.Dataset(X[active], label=y[active], reference=d_full, params=ds_params).construct()

    params = {
        "objective": objective,
        "num_class": 3,
        "device": device,
        "learning_rate": 0.1,
        "num_leaves": 5,
        "min_data_in_leaf": 5,
        "deterministic": True,
        "verbosity": -1,
    }
    if device == "cuda":
        params["quant_mode"] = "none"

    b_mask = flc.train(params, d_full, num_boost_round=6, row_mult=mask, keep_training_booster=True)
    b_sub = flc.train(params, d_sub, num_boost_round=6)
    np.testing.assert_allclose(b_mask.predict(X), b_sub.predict(X), rtol=1e-5, atol=1e-5)

    # Every tree for absent class 2 must be a 1-leaf constant tree
    tree_info = b_mask.dump_model()["tree_info"]
    for it in range(6):
        assert tree_info[it * 3 + 2]["num_leaves"] == 1

    # Clearing row_mult before training must re-enable class 2
    b_cleared = flc.Booster(params=params, train_set=d_full)
    b_cleared.set_row_mult(mask)
    b_cleared.set_row_mult(None)
    b_cleared.update()
    cleared_info = b_cleared.dump_model()["tree_info"]
    assert cleared_info[2]["num_leaves"] > 1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("next_mode", ["clear", "binary_mask"])
def test_row_mult_clearing_or_masking_invalidates_const_hess_cache(device, next_mode):
    """Clearing row_mult or switching to {0,1} after >1 multiplicities must restore unit hessians."""
    X, y = _make_regression(n=512, f=8, seed=211)
    rng = np.random.default_rng(212)
    # Strong >1 multiplicities so stale scaled hessians would noticeably shift later splits/leaves
    mult_gt1 = rng.choice(np.array([0, 1, 5, 9], dtype=np.uint8), size=len(y), p=[0.2, 0.3, 0.25, 0.25])
    if (mult_gt1 == 0).all() or not (mult_gt1 > 1).any():
        mult_gt1[0] = 5
    binary_mask = (np.arange(len(y)) % 3 != 0).astype(np.uint8)

    ds_params = {"device": device, "min_data_in_leaf": 5, "feature_pre_filter": False}
    d_full = flc.Dataset(X, label=y, params=ds_params).construct()

    params = {
        "objective": "regression",
        "device": device,
        "learning_rate": 0.2,
        "num_leaves": 7,
        "min_data_in_leaf": 5,
        "deterministic": True,
        "verbosity": -1,
    }
    if device == "cuda":
        params["quant_mode"] = "none"

    # Train 3 iterations with >1 multiplicities, then clear or switch to binary mask and train 4 more
    b_test = flc.Booster(params=params, train_set=d_full)
    b_test.set_row_mult(mult_gt1)
    for _ in range(3):
        b_test.update()
    phase1_preds = b_test.predict(X)

    if next_mode == "clear":
        b_test.set_row_mult(None)
        d_phase2 = flc.Dataset(X, label=y, init_score=phase1_preds, reference=d_full, params=ds_params).construct()
    else:
        b_test.set_row_mult(binary_mask)
        active = binary_mask > 0
        d_phase2 = flc.Dataset(
            X[active],
            label=y[active],
            init_score=phase1_preds[active],
            reference=d_full,
            params=ds_params,
        ).construct()
    for _ in range(4):
        b_test.update()

    # Reference booster starts from phase1_preds with clean unit hessians (boost_from_average=False)
    ref_params = {**params, "boost_from_average": False}
    b_ref = flc.train(ref_params, d_phase2, num_boost_round=4)
    expected = phase1_preds + b_ref.predict(X)
    np.testing.assert_allclose(b_test.predict(X), expected, rtol=1e-5, atol=1e-5)


def _free_local_ports(n: int):
    socks = [socket.socket(socket.AF_INET, socket.SOCK_STREAM) for _ in range(n)]
    for s in socks:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in socks]
    for s in socks:
        s.close()
    return ports


def _distributed_empty_bag_worker(rank: int, ports, rank1_uses_row_mult: bool, queue):
    rng = np.random.default_rng(300 + rank)
    n = 200
    X = rng.integers(0, 8, size=(n, 4)).astype(np.float32)
    y = (X[:, 0] - 0.5 * X[:, 1] + 0.1 * rng.standard_normal(n)).astype(np.float32)
    # Rank 0 has only 1 active row in row_mult, so bagging_fraction=0.05 draws an empty local bag
    # on most iterations while rank 1 remains non-empty (with or without row_mult set).
    if rank == 0:
        row_mult = np.zeros(n, dtype=np.uint8)
        row_mult[0] = 1
    elif rank1_uses_row_mult:
        row_mult = np.ones(n, dtype=np.uint8)
    else:
        row_mult = None
    params = {
        "objective": "regression",
        "device_type": "cpu",
        "tree_learner": "data",
        "num_machines": 2,
        "machines": ",".join(f"127.0.0.1:{p}" for p in ports),
        "local_listen_port": ports[rank],
        "pre_partition": True,
        "bagging_fraction": 0.05,
        "bagging_freq": 1,
        "bagging_seed": 7,
        "num_leaves": 7,
        "min_data_in_leaf": 2,
        "num_threads": 1,
        "deterministic": True,
        "verbose": -1,
    }
    ds = flc.Dataset(X, label=y, params=params)
    bst = flc.train(params, ds, num_boost_round=12, row_mult=row_mult)
    X_eval = np.random.default_rng(999).integers(0, 8, size=(16, 4)).astype(np.float32)
    queue.put((rank, bst.num_trees(), bst.predict(X_eval)))


@pytest.mark.parametrize("rank1_uses_row_mult", [True, False])
def test_row_mult_distributed_asymmetric_empty_bag_does_not_hang(rank1_uses_row_mult):
    """Distributed CPU GBDT with row_mult + bagging must synchronize empty-bag skip decisions."""
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    ports = _free_local_ports(2)
    procs = [
        ctx.Process(target=_distributed_empty_bag_worker, args=(r, ports, rank1_uses_row_mult, queue)) for r in range(2)
    ]
    for p in procs:
        p.start()
    try:
        items = [queue.get(timeout=60) for _ in procs]
    finally:
        for p in procs:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
                p.join()
    assert [p.exitcode for p in procs] == [0, 0]
    results = {rank: (num_trees, preds) for rank, num_trees, preds in items}
    assert results[0][0] == 12
    assert results[1][0] == 12
    assert np.std(results[0][1]) > 0.0
    np.testing.assert_allclose(results[0][1], results[1][1], rtol=1e-12, atol=1e-12)
