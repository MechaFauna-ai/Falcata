# coding: utf-8
"""Regression tests for DiverseEnsemble(task='regression') with non-identity objective links (#1314)."""

import os
import pickle

import numpy as np
import pytest

import falcata as flc
from falcata.basic import FalcataError
from falcata.ensemble import select_and_merge_ensemble

try:
    import pandas as pd

    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False


def _rmse(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(pred, dtype=np.float64) - np.asarray(y, dtype=np.float64)) ** 2)))


def _skip_if_no_cuda(device_type: str) -> None:
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_issue_1314_poisson_repro_all_selectors(device_type: str) -> None:
    """Exact #1314 repro: poisson families select and blend on response scale without exp blow-up."""
    _skip_if_no_cuda(device_type)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 4))
    y = rng.poisson(np.exp(1.0 + 0.5 * x[:, 0])).astype(float)
    base = {"device_type": device_type, "verbose": -1}
    specs = [
        flc.ModelSpec("a", {"objective": "poisson", "num_leaves": 7}),
        flc.ModelSpec("b", {"objective": "poisson", "num_leaves": 15}),
    ]
    model = flc.DiverseEnsemble(
        task="regression",
        specs=specs,
        nfold=3,
        num_boost_round=60,
        base_params=base,
        include_oblique=False,
    ).fit(x, y)

    assert model.oof_raw_ is not None
    # oof_raw_ stays on raw log-scale (matching Booster.predict(..., raw_score=True)).
    assert 0.5 < float(model.oof_raw_.mean()) < 1.6
    # Per-family oof_metric in family_stats_ must match response-scale RMSE(exp(oof_raw_), y).
    oof_resp = np.exp(model.oof_raw_)
    y_fit = model.y_train_
    assert y_fit is not None
    for j in range(len(specs)):
        np.testing.assert_allclose(
            model.family_stats_[j]["oof_metric"], _rmse(oof_resp[:, j], y_fit), rtol=1e-10, atol=1e-10
        )

    single = flc.train({**base, "objective": "poisson", "num_leaves": 7}, flc.Dataset(x, y), 60).predict(x)
    single_rmse = _rmse(single, y)

    for method in ("best", "mean", "top_k", "caruana", "nn_ridge", "nn_ridge_simplex"):
        res = model.select(method)
        expected_oof = oof_resp @ res.weights + res.intercept
        np.testing.assert_allclose(res.oof_metric, _rmse(expected_oof, y_fit), rtol=1e-10, atol=1e-10)

        pred = model.predict(x)
        assert np.all(np.isfinite(pred))
        # Predictions must stay calibrated near y.mean() and competitive with single poisson booster.
        assert abs(float(pred.mean()) - float(y.mean())) < 0.25
        assert _rmse(pred, y) < single_rmse * 1.15

        # Pickle round-trip preserves exact predictions.
        rt = pickle.loads(pickle.dumps(model))
        np.testing.assert_allclose(rt.predict(x), pred, rtol=1e-12, atol=1e-12)

    # selector="best" compiles to a single native poisson Booster supporting to_booster() & raw_score=True.
    model.select("best")
    bst = model.to_booster()
    np.testing.assert_allclose(bst.predict(x), model.predict(x), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.exp(model.predict(x, raw_score=True)), model.predict(x), rtol=1e-12, atol=1e-12)

    # Response-space blend across multiple link families refuses to_booster()/compress()/pred_contrib cleanly.
    model.select("mean")
    with pytest.raises(FalcataError, match="non-identity link"):
        model.to_booster()
    with pytest.raises(FalcataError, match="non-identity link"):
        model.compress("lossless-encoding")
    with pytest.raises(ValueError, match="pred_contrib"):
        model.predict(x, pred_contrib=True)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
@pytest.mark.parametrize("objective", ["gamma", "tweedie", "negative_binomial"])
def test_log_link_objectives_gamma_tweedie_negbin(device_type: str, objective: str) -> None:
    """Gamma, Tweedie, and Negative Binomial families blend on response scale on CPU & CUDA."""
    _skip_if_no_cuda(device_type)
    rng = np.random.default_rng(17)
    x = rng.normal(size=(1200, 4)).astype(np.float32)
    mu = np.exp(1.0 + 0.4 * x[:, 0] - 0.2 * x[:, 1])
    if objective == "gamma":
        y = rng.gamma(shape=5.0, scale=mu / 5.0).astype(np.float64)
    else:
        y = rng.poisson(mu).astype(np.float64)

    base = {"device_type": device_type, "verbose": -1}
    specs = [
        flc.ModelSpec("a", {"objective": objective, "num_leaves": 7}),
        flc.ModelSpec("b", {"objective": objective, "num_leaves": 15}),
    ]
    model = flc.DiverseEnsemble(
        task="regression",
        specs=specs,
        nfold=3,
        num_boost_round=50,
        base_params=base,
        include_oblique=False,
    ).fit(x, y)

    assert model.oof_raw_ is not None
    assert model.y_train_ is not None
    oof_resp = np.exp(model.oof_raw_)
    single = flc.train({**base, "objective": objective, "num_leaves": 7}, flc.Dataset(x, y), 50).predict(x)
    single_rmse = _rmse(single, y)

    for method in ("best", "mean", "nn_ridge"):
        res = model.select(method)
        np.testing.assert_allclose(
            res.oof_metric, _rmse(oof_resp @ res.weights + res.intercept, model.y_train_), rtol=1e-10, atol=1e-10
        )
        pred = model.predict(x)
        assert np.all(np.isfinite(pred))
        assert abs(float(pred.mean()) - float(y.mean())) < 0.3
        assert _rmse(pred, y) < single_rmse * 1.15


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_mixed_regression_and_link_families(device_type: str) -> None:
    """Mixed L2 + poisson + gamma + tweedie + huber + reg_sqrt + log1p ensembles blend cleanly on response scale."""
    _skip_if_no_cuda(device_type)
    rng = np.random.default_rng(23)
    x = rng.normal(size=(1200, 5)).astype(np.float32)
    y = rng.gamma(shape=4.0, scale=np.exp(0.8 + 0.45 * x[:, 0] - 0.3 * x[:, 1]) / 4.0).astype(np.float64)
    base = {"device_type": device_type, "verbose": -1}
    specs = [
        flc.ModelSpec("l2", {"objective": "regression", "num_leaves": 7}),
        flc.ModelSpec("huber", {"objective": "huber", "num_leaves": 7}),
        flc.ModelSpec("pois", {"objective": "poisson", "num_leaves": 7}),
        flc.ModelSpec("gamma", {"objective": "gamma", "num_leaves": 7}),
        flc.ModelSpec("tw", {"objective": "tweedie", "num_leaves": 7}),
        flc.ModelSpec("sqrt", {"objective": "regression", "reg_sqrt": True, "num_leaves": 7}),
        flc.ModelSpec("log1p", {"num_leaves": 7}, target_transform="log1p"),
    ]
    model = flc.DiverseEnsemble(
        task="regression",
        specs=specs,
        nfold=3,
        num_boost_round=40,
        base_params=base,
        include_oblique=False,
    ).fit(x, y)

    assert model.oof_raw_ is not None
    oof_resp = model._regression_selection_oof()
    # Columns 0 (l2), 1 (huber), 6 (log1p) are identity/already response-scale; 2,3,4 are exp(); 5 is sign*x^2.
    np.testing.assert_allclose(oof_resp[:, 0], model.oof_raw_[:, 0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(oof_resp[:, 1], model.oof_raw_[:, 1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(oof_resp[:, 2], np.exp(model.oof_raw_[:, 2]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(oof_resp[:, 3], np.exp(model.oof_raw_[:, 3]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(oof_resp[:, 4], np.exp(model.oof_raw_[:, 4]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        oof_resp[:, 5], np.sign(model.oof_raw_[:, 5]) * (model.oof_raw_[:, 5] ** 2), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(oof_resp[:, 6], model.oof_raw_[:, 6], rtol=1e-12, atol=1e-12)

    assert model.y_train_ is not None
    for method in ("mean", "nn_ridge", "nn_ridge_simplex", "caruana"):
        res = model.select(method)
        np.testing.assert_allclose(
            res.oof_metric, _rmse(oof_resp @ res.weights + res.intercept, model.y_train_), rtol=1e-10, atol=1e-10
        )
        pred = model.predict(x)
        assert np.all(np.isfinite(pred))
        assert abs(float(pred.mean()) - float(y.mean())) < 0.3
        rt = pickle.loads(pickle.dumps(model))
        np.testing.assert_allclose(rt.predict(x), pred, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_base_params_poisson_custom_and_default_specs(device_type: str) -> None:
    """base_params={'objective': 'poisson'} works cleanly with both custom specs and default preset='fast'."""
    _skip_if_no_cuda(device_type)
    rng = np.random.default_rng(31)
    x = rng.normal(size=(800, 4)).astype(np.float32)
    y = rng.poisson(np.exp(0.9 + 0.5 * x[:, 0])).astype(np.float64)
    base = {"device_type": device_type, "objective": "poisson", "verbose": -1}

    m_custom = flc.DiverseEnsemble(
        task="regression",
        specs=[flc.ModelSpec("a", {"num_leaves": 7}), flc.ModelSpec("b", {"num_leaves": 15})],
        nfold=3,
        num_boost_round=40,
        base_params=base,
        include_oblique=False,
    ).fit(x, y)
    p_custom = m_custom.predict(x)
    assert np.all(np.isfinite(p_custom))
    assert abs(float(p_custom.mean()) - float(y.mean())) < 0.3

    m_auto = flc.DiverseEnsemble(
        task="regression",
        preset="fast",
        nfold=3,
        num_boost_round=30,
        base_params=base,
        include_oblique=False,
        include_linear_trees=False,
        feature_interactions=False,
        groupby_aggs=False,
        rff_kernel=False,
        neural_tabular=False,
    ).fit(x, y)
    p_auto = m_auto.predict(x)
    assert np.all(np.isfinite(p_auto))
    assert abs(float(p_auto.mean()) - float(y.mean())) < 0.3


def test_constant_target_intercept_only_poisson_and_legacy_pickle() -> None:
    """Constant target with poisson specs produces constant response (not exp(c)), and legacy pickles re-select cleanly."""
    rng = np.random.default_rng(7)
    x = rng.normal(size=(240, 3)).astype(np.float32)
    y_const = np.full(240, 3.0, dtype=np.float64)
    specs = [
        flc.ModelSpec("a", {"objective": "poisson", "num_leaves": 7}),
        flc.ModelSpec("b", {"objective": "poisson", "num_leaves": 15}),
    ]
    model = flc.DiverseEnsemble(
        task="regression",
        specs=specs,
        nfold=3,
        num_boost_round=20,
        base_params={"device_type": "cpu", "verbose": -1},
        include_oblique=False,
    ).fit(x, y_const)
    pred = model.predict(x)
    np.testing.assert_allclose(pred, y_const, rtol=1e-6, atol=1e-6)
    rt = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(rt.predict(x), y_const, rtol=1e-6, atol=1e-6)

    # Simulate unpickling a pre-fix pickle lacking the new link_target_* attributes and calling select().
    y_pois = rng.poisson(np.exp(1.0 + 0.5 * x[:, 0])).astype(np.float64)
    m2 = flc.DiverseEnsemble(
        task="regression",
        specs=specs,
        nfold=3,
        num_boost_round=30,
        base_params={"device_type": "cpu", "verbose": -1},
        include_oblique=False,
    ).fit(x, y_pois)
    state = m2.__getstate__()
    for k in ("link_target_boosters_", "_link_target_only_intercept", "_is_intercept_only_link_", "_l2_link_entries"):
        state.pop(k, None)
    m_legacy = flc.DiverseEnsemble.__new__(flc.DiverseEnsemble)
    m_legacy.__setstate__(state)
    res_leg = m_legacy.select("nn_ridge")
    pred_leg = m_legacy.predict(x)
    assert np.all(np.isfinite(pred_leg))
    assert abs(float(pred_leg.mean()) - float(y_pois.mean())) < 0.4
    assert res_leg.oof_metric < _rmse(m_legacy.oof_raw_[:, 0], y_pois)


@pytest.mark.parametrize("l2_eval_mode", ["fast", "nested"])
def test_l2_residual_stacker_and_repeated_cv_and_linear_tree_with_poisson(l2_eval_mode: str) -> None:
    """L2 residual stacking (fast & nested), n_repeats=2, and linear_tree+poisson stay calibrated."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500, 4)).astype(np.float32)
    y = rng.poisson(np.exp(0.8 + 0.5 * x[:, 0] - 0.3 * x[:, 1])).astype(np.float64)
    specs = [
        flc.ModelSpec("l2", {"objective": "regression", "num_leaves": 7}),
        flc.ModelSpec("pois", {"objective": "poisson", "num_leaves": 7}),
        flc.ModelSpec("lin_pois", {"linear_tree": True, "objective": "poisson", "num_leaves": 5, "max_depth": 3}),
    ]
    model = flc.DiverseEnsemble(
        task="regression",
        specs=specs,
        nfold=3,
        num_boost_round=30,
        meta_learner="gbdt_residual",
        l2_eval_mode=l2_eval_mode,
        base_params={"device_type": "cpu", "verbose": -1},
        include_oblique=False,
    ).fit(x, y)
    pred = model.predict(x)
    assert np.all(np.isfinite(pred))
    assert abs(float(pred.mean()) - float(y.mean())) < 0.4
    rt = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(rt.predict(x), pred, rtol=1e-12, atol=1e-12)

    if l2_eval_mode == "fast":
        m_rep = flc.DiverseEnsemble(
            task="regression",
            specs=specs[:2],
            nfold=3,
            n_repeats=2,
            num_boost_round=30,
            base_params={"device_type": "cpu", "verbose": -1},
            include_oblique=False,
        ).fit(x, y)
        p_rep = m_rep.predict(x)
        assert np.all(np.isfinite(p_rep))
        assert abs(float(p_rep.mean()) - float(y.mean())) < 0.3


@pytest.mark.skipif(not PANDAS_AVAILABLE, reason="pandas required")
def test_dataframe_categoricals_and_pools_with_poisson() -> None:
    """DataFrame with categoricals, CatCTRPool/FeaturePool/ObliquePool works cleanly with mixed poisson."""
    rng = np.random.default_rng(55)
    n = 400
    cat = rng.choice(["a", "b", "c", "d"], size=n)
    x0 = rng.normal(size=n).astype(np.float32)
    x1 = rng.normal(size=n).astype(np.float32)
    eff = np.where(cat == "a", 0.4, np.where(cat == "b", -0.3, 0.1))
    y = rng.poisson(np.exp(1.0 + 0.4 * x0 + eff)).astype(np.float64)
    df = pd.DataFrame({"x0": x0, "x1": x1, "cat": pd.Categorical(cat)})
    specs = [
        flc.ModelSpec("l2", {"objective": "regression", "num_leaves": 7}),
        flc.ModelSpec("pois", {"objective": "poisson", "num_leaves": 7}),
        flc.ModelSpec("pois_ob", {"objective": "poisson", "num_leaves": 7}, oblique=True),
    ]
    model = flc.DiverseEnsemble(
        task="regression",
        specs=specs,
        nfold=3,
        num_boost_round=30,
        include_oblique=True,
        oblique_projections=4,
        cat_ctr=True,
        base_params={"device_type": "cpu", "verbose": -1},
    ).fit(df, y)
    for method in ("best", "mean", "nn_ridge"):
        model.select(method)
        p = model.predict(df)
        assert np.all(np.isfinite(p))
        assert abs(float(p.mean()) - float(y.mean())) < 0.4


def test_identity_regression_binary_and_multiclass_unchanged() -> None:
    """Standard identity regression, binary, and multiclass do not engage link_target_boosters_."""
    rng = np.random.default_rng(9)
    x = rng.normal(size=(300, 4)).astype(np.float32)
    y_reg = 2.0 * x[:, 0] - x[:, 1] + rng.normal(scale=0.3, size=300)
    y_bin = (x[:, 0] + x[:, 1] > 0).astype(np.float32)
    y_mc = np.digitize(x[:, 0], [-0.4, 0.4]).astype(np.int32)
    base = {"device_type": "cpu", "verbose": -1}

    m_reg = flc.DiverseEnsemble(
        task="regression",
        specs=[flc.ModelSpec("a", {"num_leaves": 7}), flc.ModelSpec("b", {"objective": "huber", "num_leaves": 7})],
        nfold=3,
        num_boost_round=25,
        base_params=base,
        include_oblique=False,
    ).fit(x, y_reg)
    assert m_reg.link_target_boosters_ == []
    bst_reg = m_reg.to_booster()
    np.testing.assert_allclose(bst_reg.predict(x), m_reg.predict(x), rtol=1e-12, atol=1e-12)

    m_bin = flc.DiverseEnsemble(
        task="binary",
        specs=[flc.ModelSpec("a", {"num_leaves": 7}), flc.ModelSpec("b", {"num_leaves": 15})],
        nfold=3,
        num_boost_round=25,
        base_params=base,
        include_oblique=False,
    ).fit(x, y_bin)
    assert m_bin.link_target_boosters_ == []
    assert m_bin.predict(x).shape == (300,)

    m_mc = flc.DiverseEnsemble(
        task="multiclass",
        specs=[flc.ModelSpec("a", {"num_leaves": 7}), flc.ModelSpec("b", {"num_leaves": 15})],
        nfold=3,
        num_boost_round=25,
        base_params=base,
        include_oblique=False,
    ).fit(x, y_mc)
    assert m_mc.link_target_boosters_ == []
    assert m_mc.predict(x).shape == (300, 3)


def test_native_select_and_merge_handles_poisson_response_scale() -> None:
    """Native C++ select_and_merge_ensemble converts link-family raw OOF to response scale and avoids corrupt merges."""
    rng = np.random.default_rng(101)
    x = rng.normal(size=(800, 4)).astype(np.float32)
    y = rng.poisson(np.exp(1.0 + 0.5 * x[:, 0])).astype(np.float64)
    specs = [
        flc.ModelSpec("a", {"objective": "poisson", "num_leaves": 7}),
        flc.ModelSpec("b", {"objective": "poisson", "num_leaves": 15}),
    ]
    model = flc.DiverseEnsemble(
        task="regression",
        specs=specs,
        nfold=3,
        num_boost_round=40,
        base_params={"device_type": "cpu", "verbose": -1},
        include_oblique=False,
    ).fit(x, y)
    assert model.oof_raw_ is not None
    assert model.y_train_ is not None

    flat_bsts = [b for fb in model.family_boosters_ for b in fb]
    flat_fids = [fi for fi, fb in enumerate(model.family_boosters_) for _ in fb]

    # nn_ridge through native C++ API: converts raw log-scores -> exp(), fits response-scale weights,
    # and returns merged_booster=None (never folding response-scale weights into log-scale leaves).
    res_nr = select_and_merge_ensemble(
        model.oof_raw_,
        model.y_train_,
        task="regression",
        method="nn_ridge",
        fold_ids=model.fold_ids_,
        member_boosters=flat_bsts,
        member_family_ids=flat_fids,
    )
    oof_resp = np.exp(model.oof_raw_)
    np.testing.assert_allclose(
        res_nr["oof_metric"], _rmse(oof_resp @ res_nr["weights"] + res_nr["intercept"], model.y_train_), rtol=1e-10
    )
    assert res_nr["merged_booster"] is None
    assert 0.5 < float(np.sum(res_nr["weights"])) < 1.5

    # selector="best" returns an exact single merged poisson Booster whose predictions are on response scale.
    res_best = select_and_merge_ensemble(
        model.oof_raw_,
        model.y_train_,
        task="regression",
        method="best",
        fold_ids=model.fold_ids_,
        member_boosters=flat_bsts,
        member_family_ids=flat_fids,
    )
    assert res_best["merged_booster"] is not None
    pred_best = res_best["merged_booster"].predict(x)
    assert abs(float(pred_best.mean()) - float(y.mean())) < 0.3


def test_linear_tree_poisson_extrapolation_clipping_and_pred_interactions_guard() -> None:
    """Linear-tree + poisson clips out-of-range predictions (no inf blow-up), and pred_interactions is rejected."""
    rng = np.random.default_rng(77)
    x = rng.normal(size=(400, 3)).astype(np.float32)
    y = rng.poisson(np.exp(0.8 + 0.6 * x[:, 0])).astype(np.float64)
    x_far = np.full((10, 3), 50.0, dtype=np.float32)

    specs = [
        flc.ModelSpec("lin_pois", {"linear_tree": True, "objective": "poisson", "num_leaves": 7, "max_depth": 3}),
        flc.ModelSpec("gbdt_pois", {"objective": "poisson", "num_leaves": 7}),
    ]
    model = flc.DiverseEnsemble(
        task="regression",
        specs=specs,
        nfold=3,
        num_boost_round=40,
        base_params={"device_type": "cpu", "verbose": -1},
        include_oblique=False,
    ).fit(x, y)

    y_span = float(y.max() - y.min())
    clip_hi = float(y.max()) + 0.5 * y_span
    for method in ("best", "mean", "nn_ridge"):
        model.select(method)
        p_far = model.predict(x_far)
        assert np.all(np.isfinite(p_far)), f"non-finite extrapolation for method={method}: {p_far}"
        assert float(np.max(p_far)) <= clip_hi * 2.5 + abs(float(model.selection_.intercept)) + 1.0

    model.select("mean")
    with pytest.raises(ValueError, match="pred_interactions"):
        model.predict(x, pred_interactions=True)

    # Pure linear_tree + poisson on selector="best" must also stay clipped (not unclipped single Booster).
    m_lin_only = flc.DiverseEnsemble(
        task="regression",
        specs=[specs[0]],
        nfold=3,
        num_boost_round=40,
        selector="best",
        base_params={"device_type": "cpu", "verbose": -1},
        include_oblique=False,
    ).fit(x, y)
    p_lin_far = m_lin_only.predict(x_far)
    assert np.all(np.isfinite(p_lin_far))
    assert float(np.max(p_lin_far)) <= clip_hi + 1e-6


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_negbin_estimate_dispersion_and_rf_poisson_and_cpu_cuda_parity(device_type: str) -> None:
    """Fold-estimated negative_binomial dispersion merges cleanly, RF+poisson stays calibrated."""
    _skip_if_no_cuda(device_type)
    rng = np.random.default_rng(88)
    x = rng.normal(size=(500, 4)).astype(np.float32)
    y = rng.poisson(np.exp(0.9 + 0.45 * x[:, 0])).astype(np.float64)
    base = {"device_type": device_type, "verbose": -1}

    specs_nb = [
        flc.ModelSpec("l2", {"objective": "regression", "num_leaves": 7}),
        flc.ModelSpec(
            "nb_est",
            {"objective": "negative_binomial", "negbin_estimate_dispersion": True, "num_leaves": 7},
        ),
    ]
    m_nb = flc.DiverseEnsemble(
        task="regression",
        specs=specs_nb,
        nfold=3,
        num_boost_round=35,
        base_params=base,
        include_oblique=False,
    ).fit(x, y)
    for method in ("best", "mean", "nn_ridge"):
        m_nb.select(method)
        p = m_nb.predict(x)
        assert np.all(np.isfinite(p))
        assert abs(float(p.mean()) - float(y.mean())) < 0.35

    specs_rf = [
        flc.ModelSpec(
            "rf_pois",
            {
                "objective": "poisson",
                "boosting": "rf",
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "feature_fraction": 0.8,
                "num_leaves": 15,
            },
        ),
        flc.ModelSpec("gbdt_pois", {"objective": "poisson", "num_leaves": 7}),
    ]
    m_rf = flc.DiverseEnsemble(
        task="regression",
        specs=specs_rf,
        nfold=3,
        num_boost_round=30,
        base_params=base,
        include_oblique=False,
    ).fit(x, y)
    for method in ("best", "mean", "nn_ridge"):
        res_rf = m_rf.select(method)
        oof_resp = np.exp(m_rf.oof_raw_)
        np.testing.assert_allclose(
            res_rf.oof_metric, _rmse(oof_resp @ res_rf.weights + res_rf.intercept, m_rf.y_train_), rtol=1e-10
        )
        p_rf = m_rf.predict(x)
        assert np.all(np.isfinite(p_rf))
        assert abs(float(p_rf.mean()) - float(y.mean())) < 0.4


def test_compression_reselect_unpickle_rows_guard_and_intercept_only_file_guard() -> None:
    """Reselecting after compressed best-poisson unpickles cleanly; rows/file-path/halving guards work."""
    rng = np.random.default_rng(66)
    x = rng.normal(size=(300, 3)).astype(np.float32)
    y = rng.poisson(np.exp(0.9 + 0.5 * x[:, 0])).astype(np.float64)
    specs = [
        flc.ModelSpec("a", {"objective": "poisson", "num_leaves": 7}),
        flc.ModelSpec("b", {"objective": "poisson", "num_leaves": 15}),
    ]
    m = flc.DiverseEnsemble(
        task="regression",
        specs=specs,
        nfold=3,
        num_boost_round=25,
        selector="best",
        compression="lossless-encoding",
        base_params={"device_type": "cpu", "verbose": -1},
        include_oblique=False,
    ).fit(x, y)
    assert m.compressed_model_ is not None
    # Reselecting to mean clears compression; pickle round-trip must succeed without trying to re-compress.
    m.select("mean")
    p_mean = m.predict(x)
    m_rt = pickle.loads(pickle.dumps(m))
    np.testing.assert_allclose(m_rt.predict(x), p_mean, rtol=1e-12, atol=1e-12)

    # Row policies on alternative-objective regression specs raise ValueError instead of being silently ignored.
    with pytest.raises(ValueError, match="row policies"):
        flc.DiverseEnsemble(
            task="regression",
            specs=[flc.ModelSpec("sub_pois", {"objective": "poisson", "num_leaves": 7}, rows=flc.Subsample(0.5))],
            nfold=3,
            num_boost_round=10,
            base_params={"device_type": "cpu", "verbose": -1},
            include_oblique=False,
        ).fit(x, y)

    # successive_halving=True warns instead of silently no-oping on non-L2 regression bases.
    with pytest.warns(UserWarning, match="successive_halving"):
        flc.DiverseEnsemble(
            task="regression",
            specs=specs,
            nfold=3,
            num_boost_round=10,
            successive_halving=True,
            base_params={"device_type": "cpu", "objective": "poisson", "verbose": -1},
            include_oblique=False,
        ).fit(x, y)

    # Constant-target intercept-only link model rejects string file paths cleanly.
    y_const = np.full(300, 2.5, dtype=np.float64)
    m_const = flc.DiverseEnsemble(
        task="regression",
        specs=specs,
        nfold=3,
        num_boost_round=10,
        base_params={"device_type": "cpu", "verbose": -1},
        include_oblique=False,
    ).fit(x, y_const)
    with pytest.raises(ValueError, match="file paths"):
        m_const.predict("some_dataset.csv")
    with pytest.raises(ValueError, match="pred_interactions"):
        m_const.predict(x, pred_interactions=True)


def test_direct_cpu_cuda_poisson_parity() -> None:
    """Deterministic CPU and CUDA DiverseEnsemble(poisson) predictions and OOF metrics agree closely."""
    _skip_if_no_cuda("cuda")
    rng = np.random.default_rng(123)
    x = rng.normal(size=(1000, 4)).astype(np.float32)
    y = rng.poisson(np.exp(1.0 + 0.5 * x[:, 0] - 0.3 * x[:, 1])).astype(np.float64)
    specs = [
        flc.ModelSpec("a", {"objective": "poisson", "num_leaves": 7}),
        flc.ModelSpec("b", {"objective": "poisson", "num_leaves": 15}),
    ]
    m_cpu = flc.DiverseEnsemble(
        task="regression",
        specs=specs,
        nfold=3,
        num_boost_round=40,
        base_params={"device_type": "cpu", "deterministic": True, "verbose": -1},
        include_oblique=False,
        seed=7,
    ).fit(x, y)
    m_cuda = flc.DiverseEnsemble(
        task="regression",
        specs=specs,
        nfold=3,
        num_boost_round=40,
        base_params={
            "device_type": "cuda",
            "deterministic": True,
            "cuda_plan": "auto,nonquant_deterministic:on",
            "verbose": -1,
        },
        include_oblique=False,
        seed=7,
    ).fit(x, y)
    for method in ("best", "mean", "nn_ridge"):
        r_cpu = m_cpu.select(method)
        r_cuda = m_cuda.select(method)
        np.testing.assert_allclose(r_cpu.oof_metric, r_cuda.oof_metric, rtol=0.02, atol=0.05)
        p_cpu = m_cpu.predict(x, device="cpu")
        p_cpu_on_cuda = m_cpu.predict(x, device="cuda")
        # Exact CPU vs CUDA inference parity on the same fitted link-regression ensemble.
        np.testing.assert_allclose(p_cpu, p_cpu_on_cuda, rtol=1e-10, atol=1e-10)
        p_cuda = m_cuda.predict(x, device="cuda")
        assert abs(float(p_cpu.mean()) - float(p_cuda.mean())) < 0.15
        assert abs(_rmse(p_cpu, y) - _rmse(p_cuda, y)) < 0.1
