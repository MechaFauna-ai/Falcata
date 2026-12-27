# coding: utf-8
"""Tests for PR 8: native C++ skewed-target regression profiling, Huber, and log1p Duan smearing."""

import os
import pickle

import numpy as np
import pytest

import falcata as flc
from falcata.diverse_ensemble import (
    _duan_smearing_cv_native,
    _regression_target_profile_native,
    _skewed_regression_specs_native,
)


def test_native_regression_target_profile_and_catalog():
    rng = np.random.default_rng(42)
    y_sym = rng.normal(loc=10.0, scale=2.0, size=200).astype(np.float32)
    y_min, skew, h_alpha, rec_log1p, rec_huber = _regression_target_profile_native(y_sym)
    assert y_min == pytest.approx(float(y_sym.min()), rel=1e-5)
    mad = float(np.median(np.abs(y_sym - np.median(y_sym))))
    assert h_alpha == pytest.approx(1.345 * (mad / 0.67448975), rel=1e-4)
    assert abs(skew) < 0.8
    assert rec_log1p is False
    assert rec_huber is False

    # Two-row target still computes valid scale (fallback to std when MAD is equal).
    _, skew_2, alpha_2, rl_2, rh_2 = _regression_target_profile_native(np.array([0.0, 100.0], dtype=np.float32))
    assert skew_2 == 0.0
    assert alpha_2 > 50.0
    assert rl_2 is False
    assert rh_2 is False

    # Heavy right-skew positive target (lognormal): recommends both log1p and huber.
    y_pos_skew = np.exp(rng.normal(loc=1.0, scale=1.1, size=500)).astype(np.float32)
    y_min2, skew2, h_alpha2, rec_log1p2, rec_huber2 = _regression_target_profile_native(y_pos_skew)
    assert y_min2 > 0.0
    assert h_alpha2 > 1.0
    assert skew2 > 1.5
    assert rec_log1p2 is True
    assert rec_huber2 is True

    # Heavy negative-skew / signed target: recommends huber only (not log1p).
    y_neg_skew = -y_pos_skew
    y_min3, skew3, _h_alpha3, rec_log1p3, rec_huber3 = _regression_target_profile_native(y_neg_skew)
    assert y_min3 < 0.0
    assert skew3 < -1.5
    assert rec_log1p3 is False
    assert rec_huber3 is True

    # Non-finite target raises cleanly.
    y_nan = y_sym.copy()
    y_nan[5] = np.nan
    with pytest.raises(flc.basic.FalcataError, match="non-finite"):
        _regression_target_profile_native(y_nan)

    # Native catalog sizing by preset.
    fast_specs = _skewed_regression_specs_native("fast", True, True, False, 10.0, 500, 50)
    assert [s.name for s in fast_specs] == ["gbdt_huber", "gbdt_log1p"]
    assert fast_specs[0].params["alpha"] == pytest.approx(10.0)
    std_specs = _skewed_regression_specs_native("standard", True, True, True, 10.0, 500, 50)
    assert [s.name for s in std_specs] == ["gbdt_huber", "gbdt_log1p", "gbdt_log1p_deep", "oblique_gbdt_log1p"]
    assert std_specs[1].target_transform == "log1p"
    assert std_specs[3].oblique is True
    automl_specs = _skewed_regression_specs_native("automl", True, True, False, 10.0, 500, 50)
    assert [s.name for s in automl_specs] == ["gbdt_huber", "gbdt_log1p", "gbdt_log1p_deep", "et_gbdt_log1p"]
    # Explicit custom budget disables round expansion.
    custom_specs = _skewed_regression_specs_native("standard", True, True, True, 10.0, 80, 15)
    assert all(s.num_boost_round is None for s in custom_specs)


def test_native_duan_smearing_cv_exactness():
    rng = np.random.default_rng(7)
    n = 300
    fids = (np.arange(n) % 5).astype(np.uint8)
    z_true = rng.normal(loc=2.0, scale=0.6, size=n)
    eps = rng.normal(loc=0.0, scale=0.4, size=n)
    y_log = z_true + eps
    smear_g, oof_inv, z_lo, z_hi = _duan_smearing_cv_native(y_log, z_true, fids, 5)
    expected_global = float(np.mean(np.exp(eps)))
    assert smear_g == pytest.approx(expected_global, rel=1e-10)
    assert z_lo <= 0.0
    assert z_hi >= float(y_log.max())
    # Verify fold-clean leave-one-fold-out smearing for fold 0.
    s_f0 = float(np.mean(np.exp(eps[fids != 0])))
    expected_f0 = np.exp(np.clip(z_true[fids == 0], z_lo, z_hi)) * s_f0 - 1.0
    np.testing.assert_allclose(oof_inv[fids == 0], expected_f0, rtol=1e-12, atol=1e-12)

    # Held-out label perturbation must NEVER affect that fold's OOF prediction (zero clamp leakage).
    fids2 = np.array([0, 1], dtype=np.uint8)
    _, oof_a, _, _ = _duan_smearing_cv_native(np.array([1.0, 2.0]), np.array([10.0, 2.0]), fids2, 2)
    _, oof_b, _, _ = _duan_smearing_cv_native(np.array([10.0, 2.0]), np.array([10.0, 2.0]), fids2, 2)
    assert oof_a[0] == pytest.approx(oof_b[0], rel=1e-15, abs=1e-15)

    # Complementary fold summation avoids catastrophic cancellation under huge residual ratios.
    _, oof_c, _, _ = _duan_smearing_cv_native(np.array([30.0, 0.0]), np.array([20.0, 10.0]), fids2, 2)
    expected_c0 = np.exp(min(2.0, 20.0)) * np.exp(-10.0) - 1.0
    assert oof_c[0] == pytest.approx(expected_c0, rel=1e-12, abs=1e-12)

    # Empty fold and invalid float/out-of-range fold_ids are rejected.
    with pytest.raises(flc.basic.FalcataError, match="fold"):
        _duan_smearing_cv_native(np.array([1.0, 2.0]), np.array([1.0, 2.0]), np.array([0, 0], dtype=np.uint8), 2)
    with pytest.raises(ValueError, match="integer"):
        _duan_smearing_cv_native(np.array([1.0, 2.0]), np.array([1.0, 2.0]), np.array([0.0, 1.0]), 2)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_diverse_ensemble_skewed_target_end_to_end(device_type):
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")
    rng = np.random.default_rng(99)
    n = 1000
    X = rng.normal(size=(n, 6)).astype(np.float32)
    z = 5.0 + 1.2 * X[:, 0] + 0.9 * X[:, 1] - 0.7 * X[:, 2] * X[:, 3]
    y = np.exp(z + rng.normal(scale=0.15, size=n)).astype(np.float32)
    X_tr, X_te = X[:750], X[750:]
    y_tr, y_te = y[:750], y[750:]

    is_cpu = device_type == "cpu"
    common = {
        "task": "regression",
        "preset": "fast",
        "nfold": 3,
        "include_oblique": False,
        "include_linear_trees": False,
        "feature_interactions": False,
        "groupby_aggs": False,
        "num_boost_round": 250,
        "early_stopping_rounds": 25,
        "base_params": {"num_threads": 2} if is_cpu else {},
        "device_type": device_type,
        "seed": 42,
    }

    ens_off = flc.DiverseEnsemble(skewed_target=False, **common).fit(X_tr, y_tr)
    assert ens_off.skewed_target_applied_ is False
    assert ens_off.target_skewness_ is None
    rmse_off = float(np.sqrt(np.mean((y_te - ens_off.predict(X_te)) ** 2)))

    ens_on = flc.DiverseEnsemble(skewed_target="auto", **common).fit(X_tr, y_tr)
    assert ens_on.skewed_target_applied_ is True
    assert ens_on.target_skewness_ is not None
    assert ens_on.target_skewness_ > 1.5
    names = [s.name for s in ens_on.specs_]
    assert "gbdt_huber" in names
    assert "gbdt_log1p" in names
    pred_on = ens_on.predict(X_te)
    assert np.all(np.isfinite(pred_on))
    rmse_on = float(np.sqrt(np.mean((y_te - pred_on) ** 2)))
    # On strongly exponential target, log1p family should improve both OOF and held-out RMSE.
    assert ens_on.selection_.oof_metric < ens_off.selection_.oof_metric
    assert rmse_on < rmse_off

    # Native CompositeBoosting export, compression, and pickle roundtrip preserve exact predictions when log1p survives.
    assert len(ens_on.log_target_boosters_) >= 1
    bst_hyb = ens_on.to_booster()
    assert bst_hyb.is_composite is True
    assert bst_hyb.composite_kind == "hybrid_additive"
    np.testing.assert_allclose(bst_hyb.predict(X_te), pred_on, rtol=1e-10, atol=1e-10)
    bst_bin = bst_hyb.model_to_binary()
    assert bst_bin[:4] == b"FLCC"
    np.testing.assert_allclose(flc.Booster(model_bin=bst_bin).predict(X_te), pred_on, rtol=1e-10, atol=1e-10)
    with pytest.raises(ValueError, match="pred_contrib"):
        ens_on.predict(X_te, pred_contrib=True)
    ens_on.compress("lossless-encoding")
    pred_comp = ens_on.predict(X_te)
    np.testing.assert_allclose(pred_comp, pred_on, rtol=1e-5, atol=1e-4)
    with pytest.raises(ValueError, match="pred_contrib"):
        ens_on.predict(X_te, pred_contrib=True)
    ens_rt = pickle.loads(pickle.dumps(ens_on))
    np.testing.assert_allclose(ens_rt.predict(X_te), pred_on, rtol=1e-5, atol=1e-4)


def test_skewed_target_validation():
    with pytest.raises(ValueError, match="skewed_target"):
        flc.DiverseEnsemble(task="binary", skewed_target=True)
    with pytest.raises(ValueError, match="skewed_target"):
        flc.DiverseEnsemble(task="regression", skewed_target="invalid")
    with pytest.raises(ValueError, match="target_transform"):
        flc.ModelSpec("bad", {}, target_transform="sqrt")
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 3)).astype(np.float32)
    y_neg = rng.normal(loc=-5.0, scale=1.0, size=40).astype(np.float32)
    with pytest.raises(ValueError, match="non-negative"):
        flc.DiverseEnsemble(
            task="regression",
            specs=[flc.ModelSpec("log_bad", {"num_leaves": 15}, target_transform="log1p")],
            nfold=2,
            include_oblique=False,
            device_type="cpu",
        ).fit(X, y_neg)
    y_pos = np.exp(rng.normal(size=40)).astype(np.float32)
    with pytest.raises(ValueError, match="reg_sqrt"):
        flc.DiverseEnsemble(
            task="regression",
            skewed_target=True,
            nfold=2,
            include_oblique=False,
            base_params={"reg_sqrt": True, "num_threads": 2},
            device_type="cpu",
        ).fit(X, y_pos)
    with pytest.raises(ValueError, match="identity-scale"):
        flc.DiverseEnsemble(
            task="regression",
            skewed_target=True,
            nfold=2,
            include_oblique=False,
            base_params={"objective": "poisson", "num_threads": 2},
            device_type="cpu",
        ).fit(X, y_pos)


def test_mixed_l2_and_huber_merges_into_single_booster_and_rejects_reg_sqrt():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(250, 4)).astype(np.float32)
    y = (3.0 * X[:, 0] - 2.0 * X[:, 1] + rng.normal(scale=0.5, size=250)).astype(np.float32)
    y[:8] += 40.0
    specs = [
        flc.ModelSpec("gbdt_l2", {"boosting": "gbdt", "num_leaves": 15, "learning_rate": 0.05}),
        flc.ModelSpec(
            "gbdt_huber",
            {"boosting": "gbdt", "objective": "huber", "alpha": 5.0, "num_leaves": 15, "learning_rate": 0.05},
        ),
    ]
    ens = flc.DiverseEnsemble(
        task="regression",
        specs=specs,
        nfold=3,
        num_boost_round=60,
        early_stopping_rounds=10,
        include_oblique=False,
        include_linear_trees=False,
        selector="mean",
        base_params={"num_threads": 2},
        device_type="cpu",
        seed=42,
    ).fit(X, y)
    bst = ens.to_booster()
    # Compare merged Booster against an independent weighted sum of the individual fold boosters.
    assert ens.selection_ is not None
    expected = np.full(len(X), float(ens.selection_.intercept), dtype=np.float64)
    for fam_i, w_f in enumerate(ens.selection_.weights):
        fold_bsts = ens.family_boosters_[fam_i]
        for fb in fold_bsts:
            bi = fb.best_iteration if fb.best_iteration > 0 else fb.num_trees()
            expected += (float(w_f) / len(fold_bsts)) * np.asarray(fb.predict(X, num_iteration=bi), dtype=np.float64)
    np.testing.assert_allclose(bst.predict(X), expected, rtol=1e-6, atol=1e-6)

    # Incompatible reg_sqrt=True vs ordinary regression must be rejected by merge_boosters.
    y_pos = np.abs(y) + 1.0
    ds = flc.Dataset(X, label=y_pos, params={"verbose": -1}).construct()
    b_sqrt = flc.train(
        {"objective": "regression", "reg_sqrt": True, "num_leaves": 7, "verbose": -1}, ds, num_boost_round=5
    )
    b_l2 = flc.train({"objective": "regression", "num_leaves": 7, "verbose": -1}, ds, num_boost_round=5)
    with pytest.raises(flc.basic.FalcataError, match="BuildMergedEnsemble"):
        flc.merge_boosters([b_sqrt, b_l2], weights=[0.5, 0.5])


def test_linear_plus_log1p_only_hybrid_compression():
    rng = np.random.default_rng(21)
    X = rng.normal(size=(180, 4)).astype(np.float32)
    y = np.exp(2.0 + 0.7 * X[:, 0] - 0.5 * X[:, 1] + rng.normal(scale=0.1, size=180)).astype(np.float32)
    specs = [
        flc.ModelSpec("lin", {"linear_tree": True, "max_depth": 3, "num_leaves": 7, "learning_rate": 0.08}),
        flc.ModelSpec("log", {"num_leaves": 15, "learning_rate": 0.08}, target_transform="log1p"),
    ]
    ens = flc.DiverseEnsemble(
        task="regression",
        specs=specs,
        nfold=3,
        num_boost_round=40,
        early_stopping_rounds=10,
        include_oblique=False,
        selector="mean",
        base_params={"num_threads": 2},
        device_type="cpu",
        seed=42,
    ).fit(X, y)
    pred_before = ens.predict(X)
    ens.compress("lossless-encoding")
    np.testing.assert_allclose(ens.predict(X), pred_before, rtol=1e-5, atol=1e-4)
    ens_rt = pickle.loads(pickle.dumps(ens))
    np.testing.assert_allclose(ens_rt.predict(X), pred_before, rtol=1e-5, atol=1e-4)
