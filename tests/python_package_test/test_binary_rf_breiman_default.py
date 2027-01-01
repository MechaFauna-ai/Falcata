# coding: utf-8
"""Tests for default Breiman binary RF leaves (#1594) and GPU wide-learner Breiman renewal."""

import os
import pickle

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, log_loss

import falcata as flc

_DEVICES = ["cpu", "cuda"] if os.environ.get("TASK", "") == "cuda" else ["cpu"]


def _base_rf_params(device: str, **extra):
    params = {
        "objective": "binary",
        "boosting": "rf",
        "device_type": device,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "num_leaves": 15,
        "max_depth": 5,
        "min_data_in_leaf": 5,
        "seed": 7,
        "deterministic": True,
        "verbose": -1,
    }
    params.update(extra)
    return params


def _assert_leaves_match_breiman_formula(
    booster: flc.Booster,
    X: np.ndarray,
    y: np.ndarray,
    *,
    weights: np.ndarray | None,
    is_unbalance: bool,
    scale_pos_weight: float,
    sigmoid: float,
    smoothing: float,
) -> None:
    """Verify every leaf matches log(clip(p_hat, 1e-6, 1-1e-6) / (1 - clip)) / sigmoid."""
    pos = y > 0.5
    w_base = np.ones(len(y), dtype=np.float64) if weights is None else weights.astype(np.float64)
    w_pos = 1.0
    w_neg = 1.0
    if is_unbalance:
        cnt_pos = float(np.sum(pos))
        cnt_neg = float(np.sum(~pos))
        if cnt_pos > 0.0 and cnt_neg > 0.0:
            if cnt_pos > cnt_neg:
                w_neg = cnt_pos / cnt_neg
            else:
                w_pos = cnt_neg / cnt_pos
    w_pos *= scale_pos_weight
    w_eff = np.where(w_base > 0.0, w_base * np.where(pos, w_pos, w_neg), 0.0)
    tot_w = float(np.sum(w_eff))
    prior = float(np.sum(w_eff[pos]) / tot_w) if tot_w > 0.0 else 0.5
    safe_prior = float(np.clip(prior, 1e-6, 1.0 - 1e-6))

    leaf_ids = np.asarray(booster.predict(X, pred_leaf=True, device="cpu"))
    if leaf_ids.ndim == 1:
        leaf_ids = leaf_ids[:, None]
    for t in range(booster.num_trees()):
        pred_t = np.asarray(
            booster.predict(X, start_iteration=t, num_iteration=1, raw_score=True, device="cpu"),
            dtype=np.float64,
        )
        for leaf in np.unique(leaf_ids[:, t]):
            mask = leaf_ids[:, t] == leaf
            wy = float(np.sum(w_eff[mask & pos]))
            wt = float(np.sum(w_eff[mask]))
            denom = wt + smoothing
            p_hat = (wy + smoothing * safe_prior) / denom if denom > 0.0 else safe_prior
            p_clamped = float(np.clip(p_hat, 1e-6, 1.0 - 1e-6))
            expected = float(np.log(p_clamped / (1.0 - p_clamped)) / sigmoid)
            np.testing.assert_allclose(pred_t[mask], expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device", _DEVICES)
def test_rare_positive_default_binary_rf_avoids_prob_one_saturation(device: str) -> None:
    """Regression test for #1594: default binary RF must not saturate rare positives to 1.0."""
    rng = np.random.default_rng(1)
    n_tr, n_te, p = 20000, 10000, 10
    X = rng.standard_normal((n_tr + n_te, p)).astype(np.float32)
    # Cleanly separable rare-positive regime (~0.2% positives) so Newton leaves saturate to 1.0 and collapse PR-AUC.
    signal = X[:, 0] + 0.8 * X[:, 1]
    thresh = float(np.quantile(signal, 0.998))
    y = (signal + 0.08 * rng.standard_normal(n_tr + n_te) > thresh).astype(np.float32)
    X_tr, y_tr, X_te, y_te = X[:n_tr], y[:n_tr], X[n_tr:], y[n_tr:]

    base = _base_rf_params(
        device,
        max_depth=8,
        num_leaves=63,
        bagging_fraction=0.632,
        feature_fraction=1.0,
        feature_fraction_bynode=0.4,
        quant_mode="none",
        seed=1,
    )
    ds = flc.Dataset(X_tr, label=y_tr, params=base).construct()

    bst_default = flc.train(base, ds, num_boost_round=60)
    bst_breiman = flc.train({**base, "rf_breiman_leaves": True}, ds, num_boost_round=60)
    bst_newton = flc.train({**base, "rf_breiman_leaves": False}, ds, num_boost_round=60)

    prob_default = bst_default.predict(X_te)
    raw_default = bst_default.predict(X_te, raw_score=True)
    prob_breiman = bst_breiman.predict(X_te)
    prob_newton = bst_newton.predict(X_te)
    raw_newton = bst_newton.predict(X_te, raw_score=True)

    # Default matches explicit rf_breiman_leaves=True bit-for-bit and persists [rf_breiman_leaves: 1].
    np.testing.assert_array_equal(prob_default, prob_breiman)
    assert "[rf_breiman_leaves: 1]" in bst_default.model_to_string()
    assert "[rf_breiman_leaves: 0]" in bst_newton.model_to_string()

    # Default avoids probability saturation to exact 1.0 and preserves raw-score ranking.
    assert int(np.sum(prob_default == 1.0)) == 0
    assert int(np.sum(prob_newton == 1.0)) > 10
    ap_def = average_precision_score(y_te, prob_default)
    ap_def_raw = average_precision_score(y_te, raw_default)
    ap_newt = average_precision_score(y_te, prob_newton)
    ap_newt_raw = average_precision_score(y_te, raw_newton)
    assert abs(ap_def - ap_def_raw) < 1e-12
    assert ap_def > ap_newt + 0.05
    assert ap_newt_raw > ap_newt + 0.02

    ll_def = log_loss(y_te, np.clip(prob_default, 1e-15, 1.0 - 1e-15))
    ll_newt = log_loss(y_te, np.clip(prob_newton, 1e-15, 1.0 - 1e-15))
    assert ll_def < ll_newt * 0.25


@pytest.mark.parametrize("device", _DEVICES)
def test_default_rf_breiman_auto_disabled_on_incompatible_modes(device: str) -> None:
    """Incompatible modes work cleanly when rf_breiman_leaves is unset, and still reject explicit True."""
    rng = np.random.default_rng(11)
    n, p = 400, 6
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = ((X[:, 0] - 0.5 * X[:, 1] + 0.3 * rng.standard_normal(n)) > 0.0).astype(np.float32)

    incompatible_cases = [
        ("honest", {"honest": True}),
        ("linear_tree", {"linear_tree": True}),
        ("monotone_constraints", {"monotone_constraints": [1] + [0] * (p - 1)}),
        ("focal_gamma", {"focal_gamma": 2.0}),
        ("focal_alias", {"objective": "focal"}),
        ("focal_alpha", {"focal_alpha": 0.25}),
        ("asl_gamma_neg", {"asl_gamma_neg": 1.0}),
        ("binary_pos_margin", {"binary_pos_margin": 0.5}),
        ("cross_entropy", {"objective": "cross_entropy"}),
    ]
    for name, extra in incompatible_cases:
        params = _base_rf_params(device, **extra)
        ds = flc.Dataset(X, label=y, params=params).construct()
        bst = flc.train(params, ds, num_boost_round=5)
        preds = bst.predict(X)
        assert np.all(np.isfinite(preds)), f"{name} produced non-finite predictions"
        assert "[rf_breiman_leaves: 0]" in bst.model_to_string(), f"{name} unexpectedly enabled rf_breiman_leaves"

    # Explicit rf_breiman_leaves=True must still fail loudly on unsupported modes.
    for key, extra in (
        ("honest", {"honest": True}),
        ("linear_tree", {"linear_tree": True}),
        ("monotone_constraints", {"monotone_constraints": [1] + [0] * (p - 1)}),
    ):
        params = _base_rf_params(device, rf_breiman_leaves=True, **extra)
        ds = flc.Dataset(X, label=y, params=params).construct()
        with pytest.raises(flc.basic.FalcataError, match=key):
            flc.train(params, ds, num_boost_round=2)

    # Soft-label sklearn classifier with boosting_type="rf" must also work by default.
    y_soft = 1.0 / (1.0 + np.exp(-(X[:, 0] - 0.5 * X[:, 1])))
    clf = flc.FalcataClassifier(
        boosting_type="rf",
        soft_labels=True,
        n_estimators=5,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        num_leaves=7,
        min_child_samples=5,
        device_type=device,
        verbose=-1,
        random_state=3,
    )
    clf.fit(X, y_soft)
    proba = clf.predict_proba(X)
    assert proba.shape == (n, 2)
    assert np.all(np.isfinite(proba))


@pytest.mark.parametrize("device", _DEVICES)
def test_rf_breiman_reset_parameter_preserves_explicit_and_adapts_auto(device: str) -> None:
    """Partial reset_parameter keeps explicit False and adapts auto mode when incompatibilities appear."""
    rng = np.random.default_rng(29)
    n, p = 300, 6
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = ((X[:, 0] + 0.4 * X[:, 1] + 0.2 * rng.standard_normal(n)) > 0.0).astype(np.float32)

    # 1. Explicit False stays False across unrelated reset_parameter calls.
    params_false = _base_rf_params(device, rf_breiman_leaves=False)
    ds = flc.Dataset(X, label=y, params=params_false, free_raw_data=False).construct()
    bst_false = flc.Booster(params_false, ds)
    bst_false.update()
    bst_false.reset_parameter({"num_leaves": 9})
    bst_false.update()
    assert "[rf_breiman_leaves: 0]" in bst_false.model_to_string()

    # 2. Auto-enabled Breiman RF adapts cleanly when monotone_constraints or honest is turned on via reset_parameter.
    params_auto = _base_rf_params(device)
    ds_auto = flc.Dataset(X, label=y, params=params_auto, free_raw_data=False).construct()
    bst_auto = flc.Booster(params_auto, ds_auto)
    bst_auto.update()
    assert "[rf_breiman_leaves: 1]" in bst_auto.model_to_string()
    bst_auto.reset_parameter({"monotone_constraints": [1] + [0] * (p - 1)})
    bst_auto.update()
    assert "[rf_breiman_leaves: 0]" in bst_auto.model_to_string()
    assert np.all(np.isfinite(bst_auto.predict(X)))

    # 3. Auto-enabled Breiman RF can be explicitly turned off mid-training and stays off.
    ds_off = flc.Dataset(X, label=y, params=params_auto, free_raw_data=False).construct()
    bst_off = flc.Booster(params_auto, ds_off)
    bst_off.update()
    bst_off.reset_parameter({"rf_breiman_leaves": False})
    bst_off.reset_parameter({"num_leaves": 9})
    bst_off.update()
    assert "[rf_breiman_leaves: 0]" in bst_off.model_to_string()


@pytest.mark.parametrize("device", _DEVICES)
def test_rf_breiman_default_save_load_refit_and_legacy_model_text(device: str) -> None:
    """Saved default models keep Breiman leaves across refit; legacy text without the key stays Newton."""
    rng = np.random.default_rng(43)
    n, p = 400, 6
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = ((X[:, 0] - 0.8 * X[:, 1]) > 0.4).astype(np.float32)

    params = _base_rf_params(device, bagging_fraction=1.0, bagging_freq=0, quant_mode="none")
    ds = flc.Dataset(X, label=y, params=params).construct()

    bst_def = flc.train(params, ds, num_boost_round=4)
    reloaded_def = flc.Booster(model_str=bst_def.model_to_string())
    refit_def = reloaded_def.refit(X, y, decay_rate=0.0)
    _assert_leaves_match_breiman_formula(
        refit_def,
        X,
        y,
        weights=None,
        is_unbalance=False,
        scale_pos_weight=1.0,
        sigmoid=1.0,
        smoothing=1.0,
    )

    # Simulate a pre-1.4 / LightGBM binary RF model text lacking [rf_breiman_leaves: ...].
    bst_newt = flc.train({**params, "rf_breiman_leaves": False}, ds, num_boost_round=4)
    legacy_str = "\n".join(
        line for line in bst_newt.model_to_string().splitlines() if not line.startswith("[rf_breiman_leaves:")
    )
    reloaded_legacy = flc.Booster(model_str=legacy_str)
    refit_legacy = reloaded_legacy.refit(X, y, decay_rate=0.0)
    np.testing.assert_allclose(refit_legacy.predict(X), bst_newt.predict(X), rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA-only wide learner test")
@pytest.mark.parametrize("use_weights", [False, True])
@pytest.mark.parametrize("is_unbalance", [False, True])
@pytest.mark.parametrize("smoothing", [0.0, 2.5])
def test_cuda_wide_tree_learner_breiman_rf_exact(use_weights: bool, is_unbalance: bool, smoothing: float) -> None:
    """CUDAWideTreeLearner supports default and explicit rf_breiman_leaves with exact analytical leaf values."""
    rng = np.random.default_rng(77)
    n, p = 240, 1100
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = ((2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.3 * rng.standard_normal(n)) > 0.6).astype(np.float32)
    w = None
    if use_weights:
        w = rng.uniform(0.2, 2.5, size=n).astype(np.float32)
        w[::13] = 0.0

    spw = 1.0 if is_unbalance else 1.8
    sig = 1.3
    params = {
        "objective": "binary",
        "boosting": "rf",
        "device_type": "cuda",
        "wide_bynode_histograms": True,
        "feature_fraction_bynode": 0.1,
        "bagging_fraction": 1.0,
        "bagging_freq": 0,
        "num_leaves": 7,
        "max_depth": 3,
        "min_data_in_leaf": 5,
        "rf_leaf_smoothing": smoothing,
        "is_unbalance": is_unbalance,
        "scale_pos_weight": spw,
        "sigmoid": sig,
        "cuda_plan": "auto,nonquant_deterministic:on",
        "seed": 5,
        "verbose": -1,
    }
    ds = flc.Dataset(X, label=y, weight=w, params=params).construct()
    bst_default = flc.train(params, ds, num_boost_round=4)
    bst_explicit = flc.train({**params, "rf_breiman_leaves": True}, ds, num_boost_round=4)
    bst_newton = flc.train({**params, "rf_breiman_leaves": False}, ds, num_boost_round=4)

    p_def = bst_default.predict(X)
    p_exp = bst_explicit.predict(X)
    p_newt = bst_newton.predict(X)
    assert np.all(np.isfinite(p_def))
    assert np.all(np.isfinite(p_newt))
    np.testing.assert_allclose(p_def, p_exp, rtol=1e-12, atol=1e-12)
    _assert_leaves_match_breiman_formula(
        bst_default,
        X,
        y,
        weights=w,
        is_unbalance=is_unbalance,
        scale_pos_weight=spw,
        sigmoid=sig,
        smoothing=smoothing,
    )


@pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA-only wide learner test")
def test_cuda_wide_custom_bio_controls_and_streaming_with_default_binary_rf(monkeypatch: pytest.MonkeyPatch) -> None:
    """Custom per-node controls (split_select_weights, always_split_variables, feature_groups) + streaming work with default binary RF on CUDA."""
    rng = np.random.default_rng(91)
    n, p = 200, 1100
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = ((X[:, 0] + X[:, 3] - 0.5 * X[:, 7]) > 0.2).astype(np.float32)
    weights_f = np.ones(p, dtype=np.float64)
    weights_f[:10] = 5.0

    monkeypatch.setenv("FALCATA_WIDE_GPU_COL_BUDGET_MB", "0")
    params = {
        "objective": "binary",
        "boosting": "rf",
        "device_type": "cuda",
        "wide_bynode_histograms": True,
        "feature_fraction_bynode": 0.08,
        "bagging_fraction": 0.75,
        "bagging_freq": 1,
        "split_select_weights": weights_f.tolist(),
        "always_split_variables": [0, 3],
        "num_leaves": 7,
        "min_data_in_leaf": 5,
        "seed": 11,
        "verbose": -1,
    }
    ds = flc.Dataset(X, label=y, params=params).construct()
    bst = flc.train(params, ds, num_boost_round=5)
    preds = bst.predict(X)
    assert np.all(np.isfinite(preds))
    assert np.all((preds >= 0.0) & (preds <= 1.0))
    assert "[rf_breiman_leaves: 1]" in bst.model_to_string()


@pytest.mark.parametrize("device", _DEVICES)
def test_rf_breiman_auto_disabled_on_leaf_regularizers_and_goss(device: str) -> None:
    """Explicit leaf regularizers and GOSS keep 1-step Newton leaves by default."""
    rng = np.random.default_rng(123)
    n, p = 400, 6
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = ((X[:, 0] - 0.5 * X[:, 1]) > 1.2).astype(np.float32)

    # max_delta_step=0.1 must bound raw Newton steps (not be overwritten by Breiman log-odds).
    p_cap = _base_rf_params(device, max_delta_step=0.1, quant_mode="none", boost_from_average=False)
    bst_cap = flc.train(p_cap, flc.Dataset(X, label=y, params=p_cap).construct(), num_boost_round=4)
    assert "[rf_breiman_leaves: 0]" in bst_cap.model_to_string()
    for t in range(bst_cap.num_trees()):
        raw_t = bst_cap.predict(X, start_iteration=t, num_iteration=1, raw_score=True)
        assert float(np.max(np.abs(raw_t))) <= 0.1 + 1e-6

    for extra in (
        {"lambda_l1": 1.0},
        {"lambda_l2": 100.0},
        {"path_smooth": 10.0},
    ):
        params = _base_rf_params(device, quant_mode="none", **extra)
        bst = flc.train(params, flc.Dataset(X, label=y, params=params).construct(), num_boost_round=4)
        assert "[rf_breiman_leaves: 0]" in bst.model_to_string()

    # GOSS: keep Newton leaves by default so GOSS importance weighting is preserved.
    p_goss = {
        "objective": "binary",
        "boosting": "rf",
        "data_sample_strategy": "goss",
        "top_rate": 0.1,
        "other_rate": 0.1,
        "device_type": device,
        "num_leaves": 2,
        "min_data_in_leaf": n,
        "min_gain_to_split": 1e9,
        "quant_mode": "none",
        "deterministic": True,
        "seed": 5,
        "verbose": -1,
    }
    bst_goss = flc.train(p_goss, flc.Dataset(X, label=y, params=p_goss).construct(), num_boost_round=3)
    assert "[rf_breiman_leaves: 0]" in bst_goss.model_to_string()
    pred_goss = bst_goss.predict(X)
    assert abs(float(np.mean(pred_goss)) - float(np.mean(y))) < 0.05


@pytest.mark.parametrize("device", _DEVICES)
def test_merged_heterogeneous_binary_forests_refit_preserves_leaf_policy(device: str) -> None:
    """Merging a default Breiman RF with an honest/linear/monotone/Newton RF preserves per-member refit policy."""
    rng = np.random.default_rng(151)
    n, p = 400, 5
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = ((X[:, 0] - 0.6 * X[:, 1] + 0.25 * rng.standard_normal(n)) > 0.3).astype(np.float32)

    p_plain = _base_rf_params(device, quant_mode="none", num_leaves=7, max_depth=3, seed=1)
    rf_plain = flc.train(p_plain, flc.Dataset(X, label=y, params=p_plain).construct(), num_boost_round=4)

    for extra in (
        {"rf_breiman_leaves": False},
        {"honest": True},
        {"monotone_constraints": [1] + [0] * (p - 1)},
        {"linear_tree": True},
    ):
        p_other = _base_rf_params(device, quant_mode="none", num_leaves=7, max_depth=3, seed=2, **extra)
        rf_other = flc.train(p_other, flc.Dataset(X, label=y, params=p_other).construct(), num_boost_round=4)
        merged = flc.merge_boosters([rf_plain, rf_other], weights=[0.5, 0.5])
        refit_merged = merged.refit(X, y, decay_rate=0.0)
        refit_indep = flc.merge_boosters(
            [rf_plain.refit(X, y, decay_rate=0.0), rf_other.refit(X, y, decay_rate=0.0)],
            weights=[0.5, 0.5],
        )
        np.testing.assert_allclose(refit_merged.predict(X), refit_indep.predict(X), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _DEVICES)
def test_pickled_legacy_newton_booster_refit_preserves_newton(device: str) -> None:
    """A pre-1.5 pickled binary RF whose params dict omits rf_breiman_leaves keeps Newton leaves on refit."""
    rng = np.random.default_rng(177)
    n, p = 300, 5
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = ((X[:, 0] - 0.5 * X[:, 1]) > 0.4).astype(np.float32)

    params = _base_rf_params(device, rf_breiman_leaves=False, bagging_fraction=1.0, bagging_freq=0, quant_mode="none")
    bst = flc.train(params, flc.Dataset(X, label=y, params=params).construct(), num_boost_round=4)
    # Simulate an older pickle whose saved params dict had no rf_breiman_leaves key.
    bst.params.pop("rf_breiman_leaves", None)
    unpickled = pickle.loads(pickle.dumps(bst))
    assert "rf_breiman_leaves" not in unpickled.params
    refit_bst = unpickled.refit(X, y, decay_rate=0.0)
    np.testing.assert_allclose(refit_bst.predict(X), bst.predict(X), rtol=1e-6, atol=1e-6)
    refit_many_bst = unpickled.refit_many(X, [y], decay_rate=0.0)[0]
    np.testing.assert_allclose(refit_many_bst.predict(X), bst.predict(X), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", _DEVICES)
def test_rf_breiman_internal_node_values_match_leaves(device: str) -> None:
    """Trained Breiman binary RF internal node values reflect the Breiman leaves rather than stale Newton steps."""
    rng = np.random.default_rng(199)
    n, p = 500, 5
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = ((X[:, 0] + X[:, 1]) > 2.0).astype(np.float32)  # ~10% positive -> negative prior log-odds ~ -2.2

    params = _base_rf_params(device, quant_mode="none", num_leaves=7, max_depth=3)
    bst = flc.train(params, flc.Dataset(X, label=y, params=params).construct(), num_boost_round=3)
    df = bst.trees_to_dataframe()
    roots = df.loc[df["node_depth"] == 1, "value"].to_numpy()
    # Prior log-odds is around -2.2; stale unrenewed Newton roots were near 0.
    assert np.all(roots < -1.0), roots


@pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA-only wide learner test")
def test_cuda_wide_breiman_rf_exact_with_bagging_and_row_mult() -> None:
    """GPU-native CUDAWideTreeLearner Breiman renewal handles row_mult (0/1/2) and bagging accurately."""
    rng = np.random.default_rng(211)
    n, p = 240, 1100
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = ((2.0 * X[:, 0] - 1.2 * X[:, 1]) > 0.3).astype(np.float32)
    row_mult = rng.choice(np.array([0, 1, 2], dtype=np.uint8), size=n, p=[0.2, 0.6, 0.2])

    params = {
        "objective": "binary",
        "boosting": "rf",
        "device_type": "cuda",
        "wide_bynode_histograms": True,
        "feature_fraction_bynode": 0.1,
        "bagging_fraction": 1.0,
        "bagging_freq": 0,
        "num_leaves": 7,
        "max_depth": 3,
        "min_data_in_leaf": 5,
        "rf_leaf_smoothing": 1.5,
        "cuda_plan": "auto,nonquant_deterministic:on",
        "seed": 9,
        "verbose": -1,
    }
    ds = flc.Dataset(X, label=y, params=params).construct()
    bst = flc.Booster(params, ds)
    bst.set_row_mult(row_mult)
    for _ in range(3):
        bst.update()
    # Verify exact analytical Breiman formula accounting for row_mult.
    pos = y > 0.5
    rm_f = row_mult.astype(np.float64)
    prior = float(np.sum(rm_f[pos]) / np.sum(rm_f))
    safe_prior = float(np.clip(prior, 1e-6, 1.0 - 1e-6))
    leaf_ids = np.asarray(bst.predict(X, pred_leaf=True, device="cpu"))
    for t in range(bst.num_trees()):
        pred_t = np.asarray(
            bst.predict(X, start_iteration=t, num_iteration=1, raw_score=True, device="cpu"), dtype=np.float64
        )
        for leaf in np.unique(leaf_ids[:, t]):
            mask = leaf_ids[:, t] == leaf
            wy = float(np.sum(rm_f[mask & pos]))
            wt = float(np.sum(rm_f[mask]))
            p_hat = (wy + 1.5 * safe_prior) / (wt + 1.5)
            p_clamped = float(np.clip(p_hat, 1e-6, 1.0 - 1e-6))
            expected = float(np.log(p_clamped / (1.0 - p_clamped)))
            np.testing.assert_allclose(pred_t[mask], expected, rtol=1e-10, atol=1e-10)


@pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA-only small-batch grower test")
def test_cuda_small_batch_breiman_exact_parity() -> None:
    """Small-batch CUDA forest grower supports default Breiman binary RF with exact analytical leaves."""
    rng = np.random.default_rng(223)
    n, p = 1024, 32
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = ((X[:, 0] - 0.7 * X[:, 1] + 0.3 * rng.standard_normal(n)) > 1.2).astype(np.float32)
    w = rng.uniform(0.3, 2.0, size=n).astype(np.float32)
    w[::19] = 0.0

    # Unbagged check: every leaf grown by CUDASmallTreeBatchGrower matches the exact analytical Breiman formula.
    base_unbag = {
        "objective": "binary",
        "boosting": "rf",
        "device_type": "cuda",
        "num_leaves": 63,
        "max_depth": 6,
        "bagging_fraction": 1.0,
        "bagging_freq": 0,
        "feature_fraction_bynode": 0.25,
        "min_data_in_leaf": 5,
        "rf_leaf_smoothing": 2.0,
        "scale_pos_weight": 1.7,
        "sigmoid": 1.25,
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "seed": 13,
        "verbose": -1,
    }
    ds_unbag = flc.Dataset(X, label=y, weight=w, params=base_unbag).construct()
    bst_small = flc.train(base_unbag, ds_unbag, num_boost_round=8)
    assert "[rf_breiman_leaves: 1]" in bst_small.model_to_string()
    _assert_leaves_match_breiman_formula(
        bst_small,
        X,
        y,
        weights=w,
        is_unbalance=False,
        scale_pos_weight=1.7,
        sigmoid=1.25,
        smoothing=2.0,
    )

    # Bagged check: small-batch and sequential produce calibrated probabilities with matching quality and no saturation.
    base_bag = {**base_unbag, "bagging_fraction": 0.632, "bagging_freq": 1}
    ds_bag = flc.Dataset(X, label=y, weight=w, params=base_bag).construct()
    bst_bag_small = flc.train(base_bag, ds_bag, num_boost_round=12)
    bst_bag_seq = flc.train(
        {**base_bag, "cuda_plan": "auto,forest_batched:off,nonquant_deterministic:on"}, ds_bag, num_boost_round=12
    )
    p_small = bst_bag_small.predict(X)
    p_seq = bst_bag_seq.predict(X)
    assert np.all(np.isfinite(p_small))
    assert int(np.sum(p_small == 1.0)) == 0
    np.testing.assert_allclose(p_small, p_seq, rtol=0.05, atol=0.05)


@pytest.mark.parametrize("device", _DEVICES)
def test_feature_views_use_training_labels_not_view_labels(device: str) -> None:
    """Rotating feature_views must renew Breiman leaves from the training Dataset's labels, not view labels."""
    rng = np.random.default_rng(301)
    n, p = 300, 5
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0.0).astype(np.float32)
    y_inverted = 1.0 - y

    params = {
        "objective": "binary",
        "boosting": "rf",
        "device_type": device,
        "feature_fraction_bynode": 0.8,
        "bagging_fraction": 1.0,
        "bagging_freq": 0,
        "num_leaves": 7,
        "max_depth": 3,
        "min_data_in_leaf": 10,
        "rf_leaf_smoothing": 1.0,
        "seed": 7,
        "verbose": -1,
    }
    if device == "cuda":
        params["cuda_plan"] = "auto,nonquant_deterministic:on"
    ds_train = flc.Dataset(X, label=y, params=params).construct()
    ds_view = flc.Dataset(X, label=y_inverted, reference=ds_train, params=params).construct()
    bst = flc.Booster(params, ds_train)
    bst.set_feature_views([ds_train, ds_view])
    for _ in range(4):
        bst.update()
    assert "[rf_breiman_leaves: 1]" in bst.model_to_string()
    # Every tree (including odd trees grown on ds_view) must predict high prob on y==1, not inverted!
    pos = y > 0.5
    for t in range(bst.num_trees()):
        p_t = bst.predict(X, start_iteration=t, num_iteration=1)
        assert float(np.mean(p_t[pos])) > 0.70, f"tree {t} used inverted view labels: mean_pos={np.mean(p_t[pos])}"
        assert float(np.mean(p_t[~pos])) < 0.30, f"tree {t} used inverted view labels: mean_neg={np.mean(p_t[~pos])}"
    _assert_leaves_match_breiman_formula(
        bst,
        X,
        y,
        weights=None,
        is_unbalance=False,
        scale_pos_weight=1.0,
        sigmoid=1.0,
        smoothing=1.0,
    )


def test_merged_breiman_and_newton_rare_positive_refit_no_step_clipping() -> None:
    """Refitting a merged Breiman + Newton forest on rare positives must not apply GBDT's auto max_delta_step."""
    rng = np.random.default_rng(307)
    n, p = 2000, 10
    X = rng.standard_normal((n, p)).astype(np.float32)
    # ~1.8% positives
    logits = 2.4 * X[:, 0] + 1.5 * X[:, 1] - 6.0
    y = (logits > 0.0).astype(np.float32)
    assert 0.01 < float(np.mean(y)) < 0.03

    base = {
        "objective": "binary",
        "boosting": "rf",
        "device_type": "cpu",
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "seed": 17,
        "verbose": -1,
    }
    ds = flc.Dataset(X, label=y, params=base).construct()
    m_breiman = flc.train(base, ds, num_boost_round=4)
    m_newton = flc.train({**base, "rf_breiman_leaves": False, "seed": 29}, ds, num_boost_round=4)

    merged = flc.merge_boosters([m_breiman, m_newton], weights=[0.5, 0.5])
    assert "[max_delta_step: -1]" in merged.model_to_string()

    r_breiman = m_breiman.refit(X, y, decay_rate=0.0)
    r_newton = m_newton.refit(X, y, decay_rate=0.0)
    r_merged = merged.refit(X, y, decay_rate=0.0)

    expected_raw = 0.5 * (r_breiman.predict(X, raw_score=True) / 4.0) + 0.5 * (
        r_newton.predict(X, raw_score=True) / 4.0
    )
    actual_raw = r_merged.predict(X, raw_score=True)
    # Newton member's unclipped rare-positive raw scores exceed GBDT's auto cap of 10.
    assert float(np.max(r_newton.predict(X, raw_score=True) / 4.0)) > 10.0
    np.testing.assert_allclose(actual_raw, expected_raw, rtol=1e-6, atol=1e-6)

    # Nested mixed merge with a GBDT must preserve automatic step limits for the GBDT member in any order.
    m_gbdt = flc.train(
        {
            "objective": "binary",
            "boosting": "gbdt",
            "device_type": "cpu",
            "learning_rate": 0.1,
            "num_leaves": 15,
            "min_data_in_leaf": 5,
            "seed": 31,
            "verbose": -1,
        },
        ds,
        num_boost_round=4,
    )
    nested_first = flc.merge_boosters([merged, m_gbdt], weights=[0.6, 0.4])
    nested_second = flc.merge_boosters([m_gbdt, merged], weights=[0.4, 0.6])
    flat = flc.merge_boosters([m_breiman, m_newton, m_gbdt], weights=[0.3, 0.3, 0.4])
    r_first = nested_first.refit(X, y, decay_rate=0.0).predict(X, raw_score=True)
    r_second = nested_second.refit(X, y, decay_rate=0.0).predict(X, raw_score=True)
    r_flat = flat.refit(X, y, decay_rate=0.0).predict(X, raw_score=True)
    np.testing.assert_allclose(r_first, r_flat, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(r_second, r_flat, rtol=1e-6, atol=1e-6)


def test_merged_linear_rf_and_linear_gbdt_rare_positive_refit() -> None:
    """Linear RF members inside a mixed refit must not inherit GBDT's automatic linear max_delta_step cap."""
    rng = np.random.default_rng(353)
    n, p = 2000, 8
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = ((2.4 * X[:, 0] + 1.5 * X[:, 1] - 6.0) > 0.0).astype(np.float32)
    assert 0.01 < float(np.mean(y)) < 0.03

    base_rf = {
        "objective": "binary",
        "boosting": "rf",
        "device_type": "cpu",
        "linear_tree": True,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "num_leaves": 7,
        "min_data_in_leaf": 10,
        "seed": 17,
        "verbose": -1,
    }
    base_gbdt = {
        "objective": "binary",
        "boosting": "gbdt",
        "device_type": "cpu",
        "linear_tree": True,
        "learning_rate": 0.1,
        "num_leaves": 7,
        "min_data_in_leaf": 10,
        "seed": 23,
        "verbose": -1,
    }
    ds = flc.Dataset(X, label=y, params=base_rf).construct()
    m_rf = flc.train(base_rf, ds, num_boost_round=3)
    m_gbdt = flc.train(base_gbdt, ds, num_boost_round=3)
    merged = flc.merge_boosters([m_gbdt, m_rf], weights=[0.5, 0.5])

    r_rf = m_rf.refit(X, y, decay_rate=0.0)
    r_gbdt = m_gbdt.refit(X, y, decay_rate=0.0)
    r_merged = merged.refit(X, y, decay_rate=0.0)

    expected_raw = 0.5 * r_gbdt.predict(X, raw_score=True) + 0.5 * (r_rf.predict(X, raw_score=True) / 3.0)
    actual_raw = r_merged.predict(X, raw_score=True)
    np.testing.assert_allclose(actual_raw, expected_raw, rtol=1e-5, atol=1e-5)


def test_merged_multiclass_class_share_rf_different_boost_from_average_refit() -> None:
    """Merging multiclass class_share RFs with different boost_from_average must stay on a valid RF refit path."""
    rng = np.random.default_rng(311)
    X = rng.standard_normal((240, 6)).astype(np.float32)
    y = rng.integers(0, 3, size=240).astype(np.float32)
    base = {
        "objective": "multiclass",
        "num_class": 3,
        "boosting": "rf",
        "device_type": "cpu",
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "num_leaves": 7,
        "seed": 3,
        "verbose": -1,
    }
    ds = flc.Dataset(X, label=y, params={"device_type": "cpu"}).construct()
    m1 = flc.train({**base, "boost_from_average": True}, ds, num_boost_round=3)
    m2 = flc.train({**base, "boost_from_average": False, "seed": 5}, ds, num_boost_round=3)
    merged = flc.merge_boosters([m1, m2], weights=[0.4, 0.6])
    r_keep = merged.refit(X, y, decay_rate=1.0)
    np.testing.assert_allclose(r_keep.predict(X), merged.predict(X), rtol=1e-10, atol=1e-10)
    r_new = merged.refit(X, y, decay_rate=0.0)
    assert np.all(np.isfinite(r_new.predict(X)))
    np.testing.assert_allclose(np.sum(r_new.predict(X), axis=1), 1.0, rtol=1e-6, atol=1e-6)


def test_continued_newton_forest_preserves_leaf_type_across_reset_parameter() -> None:
    """Unrelated reset_parameter() on a continued/merged Newton forest must not flip it to Breiman."""
    rng = np.random.default_rng(313)
    X = rng.standard_normal((200, 6)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0.2).astype(np.float32)
    ds = flc.Dataset(X, label=y).construct()

    newton_src = flc.train(
        {
            "objective": "binary",
            "boosting": "rf",
            "rf_breiman_leaves": False,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "num_leaves": 7,
            "seed": 11,
            "verbose": -1,
        },
        ds,
        num_boost_round=3,
    )
    # Continue via Booster + FLC_BoosterMerge omitting rf_breiman_leaves, then reset unrelated param and update.
    cont_params = {
        "objective": "binary",
        "boosting": "rf",
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "num_leaves": 7,
        "seed": 11,
        "verbose": -1,
    }
    cont = flc.Booster(cont_params, ds)
    flc.basic._safe_call(flc.basic._LIB.FLC_BoosterMerge(cont._handle, newton_src._handle))
    cont.reset_parameter({"num_leaves": 9, "verbosity": -1})
    cont.update()
    assert "[rf_breiman_leaves: 0]" in cont.model_to_string()

    # Legacy pre-1.4 model text (no [rf_breiman_leaves: ...] line) through refit -> reset_parameter -> refit.
    legacy_text = "\n".join(
        line for line in newton_src.model_to_string().splitlines() if not line.startswith("[rf_breiman_leaves:")
    )
    legacy = flc.Booster(model_str=legacy_text)
    r1 = legacy.refit(X, y, decay_rate=0.0)
    assert "[rf_breiman_leaves: 0]" in r1.model_to_string()
    r1.reset_parameter({"verbosity": -1})
    assert "[rf_breiman_leaves: 0]" in r1.model_to_string()
    r2 = r1.refit(X, y, decay_rate=0.0)
    assert "[rf_breiman_leaves: 0]" in r2.model_to_string()
    np.testing.assert_allclose(r2.predict(X, raw_score=True), r1.predict(X, raw_score=True), rtol=1e-10, atol=1e-10)


def test_explicit_breiman_with_regularizers_preserved_on_merge_and_refit_many() -> None:
    """Explicit Breiman forest with leaf regularizers keeps Breiman when key is omitted on continuation/refit_many."""
    rng = np.random.default_rng(317)
    X = rng.standard_normal((240, 6)).astype(np.float32)
    y = (X[:, 0] - 0.5 * X[:, 1] > 0.3).astype(np.float32)
    ds = flc.Dataset(X, label=y).construct()

    for reg_key, reg_val in [("lambda_l2", 1.0), ("max_delta_step", 0.5), ("path_smooth", 1.0)]:
        train_params = {
            "objective": "binary",
            "boosting": "rf",
            "rf_breiman_leaves": True,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "num_leaves": 7,
            reg_key: reg_val,
            "seed": 19,
            "verbose": -1,
        }
        src = flc.train(train_params, ds, num_boost_round=3)
        assert "[rf_breiman_leaves: 1]" in src.model_to_string()

        # Omit rf_breiman_leaves on continuation FLC_BoosterMerge + reset_parameter.
        omitted = {k: v for k, v in train_params.items() if k != "rf_breiman_leaves"}
        cont = flc.Booster(omitted, ds)
        flc.basic._safe_call(flc.basic._LIB.FLC_BoosterMerge(cont._handle, src._handle))
        cont.reset_parameter({"verbosity": -1})
        assert "[rf_breiman_leaves: 1]" in cont.model_to_string()

        # refit_many with rf_breiman_leaves stripped from src.params preserves Breiman leaves.
        src_no_key = flc.Booster(model_str=src.model_to_string())
        src_no_key.params.pop("rf_breiman_leaves", None)
        refitted = src_no_key.refit_many(X, [y], decay_rate=0.0)[0]
        assert "[rf_breiman_leaves: 1]" in refitted.model_to_string()
        _assert_leaves_match_breiman_formula(
            refitted,
            X,
            y,
            weights=None,
            is_unbalance=False,
            scale_pos_weight=1.0,
            sigmoid=1.0,
            smoothing=1.0,
        )


def test_shuffled_mixed_forest_preserves_refit_metadata() -> None:
    """Shuffling a merged heterogeneous forest must keep per-tree member metadata for refit(decay_rate=0)."""
    rng = np.random.default_rng(331)
    X = rng.standard_normal((240, 6)).astype(np.float32)
    y = (X[:, 0] + 0.8 * X[:, 1] > 0.2).astype(np.float32)
    y2 = (X[:, 0] - 0.6 * X[:, 2] > 0.0).astype(np.float32)
    base = {
        "objective": "binary",
        "boosting": "rf",
        "device_type": "cpu",
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "num_leaves": 7,
        "verbose": -1,
    }
    ds = flc.Dataset(X, label=y, params={"device_type": "cpu"}).construct()
    m1 = flc.train({**base, "rf_leaf_smoothing": 1.0, "seed": 1}, ds, num_boost_round=4)
    m2 = flc.train({**base, "rf_leaf_smoothing": 5.0, "seed": 2}, ds, num_boost_round=4)

    merged = flc.merge_boosters([m1, m2], weights=[0.4, 0.6])
    merged_shuf = flc.Booster(model_str=merged.model_to_string())
    merged_shuf.shuffle_models(0, -1)

    np.testing.assert_allclose(merged_shuf.predict(X), merged.predict(X), rtol=1e-10, atol=1e-10)
    r_unshuf = merged.refit(X, y2, decay_rate=0.0)
    r_shuf = merged_shuf.refit(X, y2, decay_rate=0.0)
    np.testing.assert_allclose(
        r_shuf.predict(X, raw_score=True), r_unshuf.predict(X, raw_score=True), rtol=1e-10, atol=1e-10
    )


def test_merged_forest_retains_missing_scale_guard_for_legacy_merged_forest() -> None:
    """Merging a pre-1.5 scaleless merged forest with a Breiman forest must still reject refit(decay_rate<1)."""
    rng = np.random.default_rng(337)
    X = rng.standard_normal((200, 6)).astype(np.float32)
    y = (X[:, 0] > 0.0).astype(np.float32)
    base = {
        "objective": "binary",
        "boosting": "rf",
        "device_type": "cpu",
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "num_leaves": 7,
        "verbose": -1,
    }
    ds = flc.Dataset(X, label=y, params={"device_type": "cpu"}).construct()
    m_n1 = flc.train({**base, "rf_breiman_leaves": False, "seed": 1}, ds, num_boost_round=3)
    m_n2 = flc.train({**base, "rf_breiman_leaves": False, "seed": 2}, ds, num_boost_round=3)
    m_b = flc.train({**base, "rf_breiman_leaves": True, "seed": 3}, ds, num_boost_round=3)

    # Simulate a pre-1.5 weighted merged forest by stripping merged_forest= from model text
    # (unequal weights prevent LoadModelFromString from inferring uniform 1/N scales).
    merged_newton = flc.merge_boosters([m_n1, m_n2], weights=[0.3, 0.7])
    assert "merged_forest=" in merged_newton.model_to_string()
    legacy_merged_text = "\n".join(
        line for line in merged_newton.model_to_string().splitlines() if not line.startswith("merged_forest=")
    )
    legacy_merged = flc.Booster(model_str=legacy_merged_text)
    with pytest.raises(flc.basic.FalcataError, match="does not say how its forests were merged"):
        legacy_merged.refit(X, y, decay_rate=0.0)

    for pair in ([legacy_merged, m_b], [m_b, legacy_merged]):
        combined = flc.merge_boosters(pair, weights=[0.5, 0.5])
        with pytest.raises(flc.basic.FalcataError, match="does not say how its forests were merged"):
            combined.refit(X, y, decay_rate=0.0)


@pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA-only Ensemble internal value test")
def test_cuda_ensemble_binary_rf_internal_values_match_breiman() -> None:
    """Batched CUDAEnsembleTrainer binary RF members must refresh internal node values after Breiman renewal."""
    rng = np.random.default_rng(347)
    n, p = 400, 8
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = ((X[:, 0] + 0.5 * X[:, 1]) > 1.3).astype(np.float32)

    ens = flc.Ensemble(
        params={
            "objective": "binary",
            "boosting": "rf",
            "device_type": "cuda",
            "num_leaves": 7,
            "max_depth": 3,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "verbose": -1,
        },
        members=[{"seed": 11}, {"seed": 13}],
        num_boost_round=4,
    )
    ens.fit(X, y)
    for member in ens.boosters_:
        assert "[rf_breiman_leaves: 1]" in member.model_to_string()
        df = member.trees_to_dataframe()
        roots = df.loc[df["node_depth"] == 1, "value"].to_numpy()
        # Rare-positive prior log-odds is ~-2.1; unrenewed Newton roots would sit near 0.
        assert np.all(roots < -1.0), roots


def test_inherited_breiman_adapts_on_incompatible_reset_and_failed_merge_rolls_back() -> None:
    """Inherited auto-Breiman adapts to honest/monotone/max_delta_step resets; failed merge restores auto policy."""
    rng = np.random.default_rng(359)
    X = rng.standard_normal((200, 6)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0.1).astype(np.float32)
    base = {
        "objective": "binary",
        "boosting": "rf",
        "device_type": "cpu",
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "num_leaves": 7,
        "seed": 7,
        "verbose": -1,
    }
    ds = flc.Dataset(X, label=y, params=base).construct()
    auto_breiman = flc.train(base, ds, num_boost_round=3)
    assert "[rf_breiman_leaves: 1]" in auto_breiman.model_to_string()

    # Refit strips/inherits policy; incompatible resets must adapt to Newton rather than raising.
    for reset_cfg in [
        {"honest": True},
        {"monotone_constraints": [1, 0, 0, 0, 0, 0]},
        {"max_delta_step": 0.5},
    ]:
        r = auto_breiman.refit(X, y, decay_rate=0.0)
        r.reset_parameter(reset_cfg)
        assert "[rf_breiman_leaves: 0]" in r.model_to_string()

    # Failed FLC_BoosterMerge must roll back inherited Breiman state so a subsequent Newton merge inherits Newton.
    X_wide = rng.standard_normal((200, 8)).astype(np.float32)
    ds_wide = flc.Dataset(X_wide, label=y, params=base).construct()
    wide_breiman = flc.train(base, ds_wide, num_boost_round=2)
    newton_src = flc.train({**base, "rf_breiman_leaves": False}, ds, num_boost_round=2)

    empty = flc.Booster(base, ds)
    with pytest.raises(flc.basic.FalcataError, match="feature"):
        flc.basic._safe_call(flc.basic._LIB.FLC_BoosterMerge(empty._handle, wide_breiman._handle))
    flc.basic._safe_call(flc.basic._LIB.FLC_BoosterMerge(empty._handle, newton_src._handle))
    empty.reset_parameter({"verbosity": -1})
    assert "[rf_breiman_leaves: 0]" in empty.model_to_string()


def test_merged_forest_unknown_scales_survives_text_roundtrip() -> None:
    """A newly merged forest with unknown scales must persist merged_forest=unknown across text round-trips."""
    rng = np.random.default_rng(367)
    X = rng.standard_normal((200, 6)).astype(np.float32)
    y = (X[:, 0] > 0.0).astype(np.float32)
    base = {
        "objective": "binary",
        "boosting": "rf",
        "device_type": "cpu",
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "num_leaves": 7,
        "verbose": -1,
    }
    ds = flc.Dataset(X, label=y, params=base).construct()
    m_n = flc.train({**base, "rf_breiman_leaves": False, "seed": 1}, ds, num_boost_round=1)
    m_b = flc.train({**base, "rf_breiman_leaves": True, "seed": 2}, ds, num_boost_round=1)

    # 1-tree merged forest with intercept stripped of merged_forest= cannot recover scales.
    legacy_with_intercept = flc.merge_boosters([m_n], weights=[1.0], intercept=0.3)
    legacy_text = "\n".join(
        line for line in legacy_with_intercept.model_to_string().splitlines() if not line.startswith("merged_forest=")
    )
    legacy_model = flc.Booster(model_str=legacy_text)
    with pytest.raises(flc.basic.FalcataError, match="does not say how its forests were merged"):
        legacy_model.refit(X, y, decay_rate=0.0)

    combined = flc.merge_boosters([legacy_model, m_b], weights=[0.5, 0.5])
    combined_str = combined.model_to_string()
    assert "merged_forest=unknown" in combined_str
    reloaded = flc.Booster(model_str=combined_str)
    with pytest.raises(flc.basic.FalcataError, match="does not say how its forests were merged"):
        reloaded.refit(X, y, decay_rate=0.0)
