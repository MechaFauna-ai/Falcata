# coding: utf-8
"""Tests for PR 9: native C++ auc_blend selector (method_kind=14) and binary-cat promotion."""

import os

import numpy as np
import pandas as pd
import pytest

import falcata as flc


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = (np.asarray(y_true) > 0.5).astype(np.float64)
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    n_pos = float(np.sum(y_sorted))
    n_neg = float(len(y_sorted) - n_pos)
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1.0 - y_sorted)
    return float(np.trapezoid(tp / n_pos, fp / n_neg))


def test_native_auc_blend_selector_and_logloss_guard():
    rng = np.random.default_rng(7)
    n = 800
    y = (rng.random(n) < 0.25).astype(np.float64)
    signal = np.where(y > 0.5, 1.3, -1.3)
    # Candidate 0: well-calibrated logloss model with moderate ranking.
    # Candidate 1: stronger rank ordering but uncalibrated scale/shift (benefits from Platt + blend).
    # Candidate 2: noisy distractor.
    oof = np.column_stack(
        [
            signal + rng.normal(scale=1.1, size=n),
            2.5 * signal + 1.5 + rng.normal(scale=1.3, size=n),
            rng.normal(scale=2.0, size=n),
        ]
    )
    fids = (np.arange(n) % 5).astype(np.uint8)

    res_log = flc.select_ensemble_weights(oof, y, task="binary", method="nn_logistic", fold_ids=fids)
    res_auc = flc.select_ensemble_weights(oof, y, task="binary", method="auc_blend", fold_ids=fids)

    assert res_auc.prediction_space == "raw"
    assert res_auc.n_selected >= 1
    assert np.all(res_auc.weights >= 0.0)
    z_log = oof @ res_log.weights + res_log.intercept
    z_auc = oof @ res_auc.weights + res_auc.intercept
    # auc_blend must preserve LogLoss within the 0.5% guard while matching or improving ROC-AUC.
    assert res_auc.oof_metric <= res_log.oof_metric * 1.005 + 1e-9
    assert _roc_auc(y, z_auc) >= _roc_auc(y, z_log) - 1e-7

    with pytest.raises(ValueError, match="binary"):
        flc.select_ensemble_weights(oof, y, task="regression", method="auc_blend", fold_ids=fids)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_binary_cat_promotion_oblique_single_booster_and_auc_blend(device_type, tmp_path):
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")
    rng = np.random.default_rng(42)
    n = 500
    # 12 binary string categoricals (like NATICUSdroid) + 1 multi-level categorical (card=6).
    raw_bits = rng.integers(0, 2, size=(n, 12))
    data = {
        f"b{j}": pd.Categorical(np.where(raw_bits[:, j] == 1, "yes", "no"), categories=["no", "yes"]) for j in range(12)
    }
    multi_codes = rng.integers(0, 6, size=n)
    data["multi"] = pd.Categorical([f"c{v}" for v in multi_codes], categories=[f"c{i}" for i in range(6)])
    df = pd.DataFrame(data)
    # Linear combination of binary indicators (ideal for oblique projections & linear trees).
    logit = (
        1.2 * raw_bits[:, 0]
        + 1.1 * raw_bits[:, 1]
        - 1.3 * raw_bits[:, 2]
        + 1.0 * raw_bits[:, 3]
        - 0.9 * raw_bits[:, 4]
        + 0.4 * (multi_codes >= 4)
        - 0.6
        + rng.normal(scale=0.5, size=n)
    )
    y = (logit > 0.0).astype(np.int32)
    X_tr, X_te = df.iloc[:400].copy(), df.iloc[400:].copy()
    y_tr = y[:400]

    is_cpu = device_type == "cpu"
    ens = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        selector="auc_blend",
        promote_binary_cats=True,
        include_oblique=True,
        include_linear_trees=False,
        num_boost_round=40,
        early_stopping_rounds=10,
        base_params={"num_threads": 2} if is_cpu else {},
        device_type=device_type,
        seed=42,
    ).fit(X_tr, y_tr)

    # All 12 binary cats were promoted, unlocking ObliquePool on pure-categorical input.
    assert ens.promoted_binary_cat_indices_ == list(range(12))
    assert ens.oblique_pool_ is not None
    assert ens.cat_ctr_applied_ is False

    # Export single flat native Booster and verify parity even with REORDERED test categories & .falb roundtrip.
    bst = ens.to_booster()
    preds_ens = ens.predict(X_te)
    preds_bst = bst.predict(X_te)
    np.testing.assert_allclose(preds_bst, preds_ens, rtol=1e-5, atol=1e-5)

    # Reorder categories on test DataFrame ("yes", "no" instead of "no", "yes") -> must stay bit-exact!
    X_te_swapped = X_te.copy()
    for j in range(12):
        X_te_swapped[f"b{j}"] = X_te_swapped[f"b{j}"].cat.reorder_categories(["yes", "no"])
    np.testing.assert_allclose(bst.predict(X_te_swapped), preds_ens, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(ens.predict(X_te_swapped), preds_ens, rtol=1e-5, atol=1e-5)

    falb_path = str(tmp_path / f"bin_cat_{device_type}.falb")
    bst.save_model(falb_path)
    bst_loaded = flc.Booster(model_file=falb_path)
    np.testing.assert_allclose(bst_loaded.predict(X_te_swapped), preds_ens, rtol=1e-5, atol=1e-5)

    # Disabling promote_binary_cats leaves promoted_binary_cat_indices_ empty and skips numeric oblique.
    ens_off = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        promote_binary_cats=False,
        cat_ctr=False,
        include_oblique=True,
        include_linear_trees=False,
        num_boost_round=20,
        early_stopping_rounds=5,
        base_params={"num_threads": 2} if is_cpu else {},
        device_type=device_type,
        seed=42,
    ).fit(X_tr, y_tr)
    assert ens_off.promoted_binary_cat_indices_ == []
    assert ens_off.oblique_pool_ is None


def test_compact_mixed_table_keeps_ctr_and_handles_missing_unseen():
    """Compact mixed tables (<= 12 cats with multi-level + binary cats) keep binary cats in CatCTRPool
    while still promoting them for ObliquePool, and match to_booster() on reordered/unseen/missing categories."""
    rng = np.random.default_rng(123)
    n = 450
    state = rng.integers(0, 20, size=n)
    plan = rng.integers(0, 2, size=n)
    vmail = rng.integers(0, 2, size=n)
    x0 = rng.normal(size=n).astype(np.float32)
    x1 = rng.normal(size=n).astype(np.float32)
    df = pd.DataFrame(
        {
            "state": pd.Categorical([f"s{v}" for v in state], categories=[f"s{i}" for i in range(20)]),
            "plan": pd.Categorical(np.where(plan == 1, "yes", "no"), categories=["no", "yes"]),
            "vmail": pd.Categorical(np.where(vmail == 1, "on", "off"), categories=["off", "on"]),
            "x0": x0,
            "x1": x1,
        }
    )
    # Inject NaNs in binary cat on train and test.
    df.loc[[0, 10, 410], "plan"] = np.nan
    logit = 1.5 * ((state < 5) & (plan == 1)) + 0.9 * x0 - 0.8 * x1 + 0.7 * vmail - 0.8 + rng.normal(scale=0.4, size=n)
    y = (logit > 0.0).astype(np.int32)
    X_tr, X_te = df.iloc[:380].copy(), df.iloc[380:].copy()
    y_tr = y[:380]

    ens = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        selector="auc_blend",
        promote_binary_cats=True,
        cat_ctr="auto",
        include_oblique=True,
        include_linear_trees=False,
        num_boost_round=30,
        early_stopping_rounds=10,
        base_params={"num_threads": 2},
        device_type="cpu",
        seed=42,
    ).fit(X_tr, y_tr)

    assert ens.promoted_binary_cat_indices_ == [1, 2]
    assert ens.cat_ctr_applied_ is True
    assert ens.oblique_pool_ is not None

    # Test with reordered categories + unseen category value in test data.
    X_te_mod = X_te.copy()
    X_te_mod["plan"] = pd.Categorical(
        X_te_mod["plan"].astype(object).fillna("unseen_lvl"),
        categories=["yes", "no", "unseen_lvl"],
    )
    X_te_mod["vmail"] = X_te_mod["vmail"].cat.reorder_categories(["on", "off"])

    bst = ens.to_booster()
    preds_ens = ens.predict(X_te_mod)
    preds_bst = bst.predict(X_te_mod)
    assert np.all(np.isfinite(preds_bst))
    np.testing.assert_allclose(preds_bst, preds_ens, rtol=1e-5, atol=1e-5)


def test_numpy_binary_cat_promotion():
    rng = np.random.default_rng(99)
    n = 300
    b0 = rng.integers(0, 2, size=n).astype(np.float32)
    b1 = rng.integers(0, 2, size=n).astype(np.float32)
    m0 = rng.integers(0, 5, size=n).astype(np.float32)
    X = np.column_stack([b0, b1, m0])
    y = (1.3 * b0 - 1.1 * b1 + 0.5 * (m0 >= 3) - 0.3 + rng.normal(scale=0.5, size=n) > 0).astype(np.int32)
    ens = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        selector="auc_blend",
        promote_binary_cats=True,
        include_oblique=True,
        include_linear_trees=False,
        num_boost_round=25,
        early_stopping_rounds=8,
        base_params={"categorical_feature": [0, 1, 2], "num_threads": 2},
        device_type="cpu",
        seed=42,
    ).fit(X[:240], y[:240])
    assert ens.promoted_binary_cat_indices_ == [0, 1]
    assert ens.oblique_pool_ is not None
    bst = ens.to_booster()
    np.testing.assert_allclose(bst.predict(X[240:]), ens.predict(X[240:]), rtol=1e-5, atol=1e-5)
