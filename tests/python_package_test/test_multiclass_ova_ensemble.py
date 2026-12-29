# coding: utf-8
"""Multiclass DiverseEnsemble with multiclassova families predicts the softmax it scored (#1462)."""

import os
import pickle

import numpy as np
import pytest

import falcata as flc
from falcata import DiverseEnsemble, ModelSpec

skip_unless_cuda = pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA tests require TASK=cuda")
DEVICES = ["cpu", pytest.param("cuda", marks=skip_unless_cuda)]


def _data(n=3000, n_classes=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    s = X[:, 0] * X[:, 1] + np.sin(2 * X[:, 2]) + 0.5 * rng.normal(size=n)
    edges = np.quantile(s, np.arange(1, n_classes) / n_classes) if n_classes != 3 else [-0.5, 0.7]
    y = np.digitize(s, edges)
    return X, y


def _softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _logloss(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-15, None)).mean())


def _fit(specs, X, y, *, selector="nn_logistic", device="cpu", base_params=None, **kwargs):
    bp = {"num_threads": 2, "verbosity": -1, **(base_params or {})}
    options = {
        "nfold": 3,
        "num_boost_round": 40,
        "seed": 0,
        "include_oblique": False,
        "feature_interactions": False,
        "groupby_aggs": False,
        "rff_kernel": False,
        "neural_tabular": False,
        **kwargs,
    }
    return DiverseEnsemble(
        specs=specs, task="multiclass", selector=selector, device_type=device, base_params=bp, **options
    ).fit(X, y)


def _family_raw(ens, idx, X):
    """Average raw output of one family's fold boosters (accounting for RF average_output)."""
    out = 0.0
    for booster in ens.family_boosters_[idx]:
        n_iter = booster.best_iteration if booster.best_iteration > 0 else booster.current_iteration()
        raw = booster.predict(X, raw_score=True, num_iteration=n_iter)
        if "\naverage_output\n" in booster.model_to_string():
            raw = raw / n_iter
        out = out + raw / len(ens.family_boosters_[idx])
    return out


def _reference_raw(ens, X):
    return ens.class_intercepts_[None, :] + sum(
        w * _family_raw(ens, i, X) for i, w in enumerate(ens.selection_.weights) if w > 0
    )


def _assert_softmax_consistency(ens, X_test, y_test, tmp_path, device="cpu"):
    assert ens.multiclass_output_ == "softmax"
    ref_raw = _reference_raw(ens, X_test)
    p = ens.predict_proba(X_test)
    raw = ens.predict(X_test, raw_score=True)
    expected = _softmax(ref_raw)

    # Merged raw margins match the exact weighted sum of individual family boosters + class_intercepts.
    np.testing.assert_allclose(raw, ref_raw, rtol=1e-10, atol=1e-10)
    # Probabilities sum to 1 and match softmax(ref_raw) everywhere.
    np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p, expected, rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(ens.predict_classes(X_test), expected.argmax(axis=1))

    # Common per-row offset cancels in softmax.
    offset = np.linspace(-0.5, 0.5, len(X_test))
    np.testing.assert_allclose(ens.predict(X_test, offset=offset), expected, rtol=1e-10, atol=1e-10)

    # Exported Booster, text, FALB, pickle, compress, and refit all preserve softmax.
    booster = ens.to_booster()
    text = booster.model_to_string()
    assert "objective=multiclass num_class:" in text
    assert "objective=multiclassova" not in text
    np.testing.assert_allclose(booster.predict(X_test), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(booster.predict(X_test, raw_score=True), raw, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(booster.predict(X_test, offset=offset), expected, rtol=1e-10, atol=1e-10)
    if device == "cuda":
        np.testing.assert_allclose(booster.predict(X_test, device="cuda"), expected, rtol=1e-5, atol=1e-5)

    loaded_txt = flc.Booster(model_str=text)
    np.testing.assert_allclose(loaded_txt.predict(X_test), expected, rtol=1e-11, atol=1e-11)

    falb_path = tmp_path / "ova_softmax.falb"
    booster.save_model(str(falb_path), format="falb")
    loaded_falb = flc.Booster(model_file=str(falb_path))
    np.testing.assert_allclose(loaded_falb.predict(X_test), expected, rtol=1e-11, atol=1e-11)

    unpickled = pickle.loads(pickle.dumps(ens))
    np.testing.assert_allclose(unpickled.predict_proba(X_test), expected, rtol=1e-11, atol=1e-11)

    # Refit of the exported Booster stays softmax (not multiclassova).
    refit1 = booster.refit(X_test, y_test, decay_rate=1.0)
    np.testing.assert_allclose(refit1.predict(X_test), expected, rtol=1e-11, atol=1e-11)
    refit05 = booster.refit(X_test, y_test, decay_rate=0.5)
    p_r05 = refit05.predict(X_test)
    np.testing.assert_allclose(p_r05.sum(axis=1), 1.0, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(p_r05, _softmax(refit05.predict(X_test, raw_score=True)), rtol=1e-11, atol=1e-11)

    ens.compress("auto")
    np.testing.assert_allclose(ens.predict_proba(X_test), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("selector", ["nn_logistic", "nn_logistic_simplex"])
def test_all_multiclassova_specs_predict_softmax_and_match_oof_metric(selector, device, tmp_path):
    X, y = _data(n=3000)
    X_tr, y_tr, X_te, y_te = X[:1500], y[:1500], X[1500:], y[1500:]
    specs = [ModelSpec(f"m{i}", {"objective": "multiclassova", "num_leaves": 7 + 8 * i}) for i in range(2)]
    ens = _fit(specs, X_tr, y_tr, selector=selector, device=device)

    oof = ens.class_intercepts_ + np.tensordot(ens.oof_raw_, ens.selection_.weights, (1, 0))
    oof_softmax_ll = _logloss(_softmax(oof), y_tr)
    assert ens.selection_.oof_metric == pytest.approx(oof_softmax_ll, rel=0.05)

    p_te = ens.predict_proba(X_te)
    raw_te = ens.predict(X_te, raw_score=True)
    # Before #1462, held-out log loss was 0.6806 / 0.7035 (sigmoid) vs 0.6569 / 0.6680 (softmax).
    assert _logloss(p_te, y_te) == pytest.approx(_logloss(_softmax(raw_te), y_te), abs=1e-12)
    assert _logloss(p_te, y_te) < 0.675
    _assert_softmax_consistency(ens, X_te, y_te, tmp_path, device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mc_temp", [False, True])
def test_mixed_multiclass_and_multiclassova_both_weighted_and_ova_only(mc_temp, device, tmp_path):
    X, y = _data(n=1200)
    X_tr, y_tr, X_te, y_te = X[:800], y[:800], X[800:], y[800:]
    specs = [
        ModelSpec("mc0", {"objective": "multiclass", "num_leaves": 7}),
        ModelSpec("ova0", {"objective": "multiclassova", "num_leaves": 15}),
        ModelSpec("ova1", {"objective": "multiclassova", "num_leaves": 11}),
    ]
    ens = _fit(specs, X_tr, y_tr, device=device, num_boost_round=25, multiclass_temperature=mc_temp)
    _assert_softmax_consistency(ens, X_te, y_te, tmp_path, device)

    # Force only multiclassova families to receive weight: penalizing the true class makes dL/dw0 > 0 at w0 = 0.
    ens.oof_raw_[:, 0, :] = -10.0 * np.eye(3)[y_tr]
    ens.select("nn_logistic")
    assert ens.selection_.weights[0] == 0.0
    assert ens.selection_.weights[1:].sum() > 0.0
    _assert_softmax_consistency(ens, X_te, y_te, tmp_path, device)


@pytest.mark.parametrize("device", DEVICES)
def test_multiclassova_with_rf_and_rf_ova_specs(device, tmp_path):
    X, y = _data(n=900)
    X_tr, y_tr, X_te, y_te = X[:600], y[:600], X[600:], y[600:]
    rf_params = {"boosting": "rf", "bagging_fraction": 0.6, "bagging_freq": 1, "num_leaves": 31}
    # Mixed OVA + multiclass RF (class_share), ensuring both families get positive weight.
    specs_mix = [
        ModelSpec("ova", {"objective": "multiclassova", "num_leaves": 4, "learning_rate": 0.05}),
        ModelSpec("rf", {"objective": "multiclass", **rf_params}),
    ]
    ens_mix = _fit(specs_mix, X_tr, y_tr, device=device, num_boost_round=25, selector="nn_logistic")
    assert ens_mix.selection_.weights[0] > 0.0
    assert ens_mix.selection_.weights[1] > 0.0
    _assert_softmax_consistency(ens_mix, X_te, y_te, tmp_path, device)

    # All-RF with objective=multiclassova (including Stage-1 successive halving screening).
    specs_rf_ova = [
        ModelSpec(f"rf_ova{i}", {"objective": "multiclassova", **rf_params, "num_leaves": 7 + 8 * i}) for i in range(4)
    ]
    ens_rf_ova = _fit(
        specs_rf_ova,
        X_tr,
        y_tr,
        device=device,
        num_boost_round=20,
        successive_halving=True,
        stage2_top_k=2,
        stage1_rounds=20,
    )
    assert ens_rf_ova.successive_halving_applied_
    for sp, st in zip(ens_rf_ova.specs_, ens_rf_ova.family_stats_, strict=True):
        s1_row = next(r for r in ens_rf_ova.stage1_screened_stats_ if r["name"] == sp.name)
        assert s1_row["stage1_loss"] == pytest.approx(st["oof_metric"], rel=0.15)
    _assert_softmax_consistency(ens_rf_ova, X_te, y_te, tmp_path, device)


def test_multiclassova_with_base_params_aliases_and_rff_hybrid(tmp_path):
    X, y = _data(n=900)
    X_tr, y_tr, X_te, y_te = X[:600], y[:600], X[600:], y[600:]
    for alias in ("multiclassova", "ova", "ovr"):
        specs = [ModelSpec("m0", {"num_leaves": 7}), ModelSpec("m1", {"num_leaves": 15})]
        ens = _fit(specs, X_tr, y_tr, num_boost_round=20, base_params={"objective": alias})
        _assert_softmax_consistency(ens, X_te, y_te, tmp_path)

    # Hybrid with RFF kernel alongside multiclassova
    specs = [ModelSpec("ova0", {"objective": "multiclassova", "num_leaves": 11})]
    ens_rff = _fit(specs, X_tr, y_tr, num_boost_round=20, rff_kernel=True)
    p = ens_rff.predict_proba(X_te)
    raw = ens_rff.predict(X_te, raw_score=True)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(p, _softmax(raw), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(ens_rff.to_booster().predict(X_te), p, rtol=1e-5, atol=1e-5)


def test_direct_merge_boosters_preserves_multiclassova_unless_softmax_output():
    X, y = _data(n=600)
    p_ova = {"objective": "multiclassova", "num_class": 3, "num_leaves": 7, "verbosity": -1, "device_type": "cpu"}
    b1 = flc.train({**p_ova, "seed": 1}, flc.Dataset(X, y), 10)
    b2 = flc.train({**p_ova, "seed": 2}, flc.Dataset(X, y), 10)

    # Default merge_boosters keeps multiclassova (independent sigmoids).
    merged_ova = flc.merge_boosters([b1, b2], weights=[0.5, 0.5])
    raw_ova = merged_ova.predict(X, raw_score=True)
    np.testing.assert_allclose(merged_ova.predict(X), 1.0 / (1.0 + np.exp(-raw_ova)), rtol=1e-12, atol=1e-12)

    # softmax_output=True switches merged output to softmax (also with differing sigmoids).
    b2_sig2 = flc.train({**p_ova, "sigmoid": 2.0, "seed": 2}, flc.Dataset(X, y), 10)
    cb = [0.1, -0.2, 0.1]
    merged_sm = flc.merge_boosters([b1, b2_sig2], weights=[0.5, 0.5], class_intercepts=cb, softmax_output=True)
    ref_raw = 0.5 * b1.predict(X, raw_score=True) + 0.5 * b2_sig2.predict(X, raw_score=True) + np.asarray(cb)
    np.testing.assert_allclose(merged_sm.predict(X, raw_score=True), ref_raw, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(merged_sm.predict(X), _softmax(ref_raw), rtol=1e-11, atol=1e-11)

    for bad in ({"strided_members": True}, {"intercept": 0.5}):
        with pytest.raises(ValueError, match="softmax_output"):
            flc.merge_boosters([b1, b2], softmax_output=True, **bad)
