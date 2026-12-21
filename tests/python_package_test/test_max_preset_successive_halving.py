# coding: utf-8
"""Tests for PR 20: native C++ 2-stage GPU batched successive-halving portfolio (preset='max'/'tabarena')."""

import os
import pickle

import numpy as np
import pytest

import falcata as flc
from falcata.diverse_ensemble import _score_stage1_oof_native, _select_diverse_top_k_native


def test_native_select_diverse_top_k_core_archetypes_and_edge_cases():
    # 12 families across 4 archetypes:
    # arch 0 dominates losses 0.10..0.15; arch 1 has 0.25; arch 2 has 0.30; arch 3 has 0.40 & NaN.
    losses = [0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.25, 0.50, 0.30, 0.60, 0.40, float("nan")]
    archs = [0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3]
    sel = _select_diverse_top_k_native(losses, archs, top_k=6, min_per_archetype=1)
    assert sel.shape == (6,)
    # Sorted ascending.
    assert list(sel) == sorted(sel.tolist())
    # Core top 3 (indices 0, 1, 2) MUST survive, plus champions of archs 1 (6), 2 (8), 3 (10)!
    assert set(sel.tolist()) == {0, 1, 2, 6, 8, 10}

    # Non-finite losses are excluded completely (even if top_k > n_finite).
    losses_nan = [float("nan"), float("inf"), 0.5, 0.2, 0.1]
    sel_nan = _select_diverse_top_k_native(losses_nan, [0, 1, 1, 2, 2], top_k=5, min_per_archetype=1)
    assert sel_nan.tolist() == [2, 3, 4]

    # Extreme min_per_archetype (INT_MAX) must not overflow or hang.
    sel_big_quota = _select_diverse_top_k_native(
        [0.1, 0.3, 0.2, 0.4], [0, 0, 1, 1], top_k=3, min_per_archetype=2**31 - 1
    )
    assert sel_big_quota.tolist() == [0, 1, 2]

    # All-NaN losses fail cleanly.
    with pytest.raises(flc.basic.FalcataError, match="non-finite"):
        _select_diverse_top_k_native([float("nan"), float("inf")], [0, 1], top_k=1)

    # C int32 range checks prevent ctypes wrap-around.
    with pytest.raises(ValueError, match="2147483647"):
        _select_diverse_top_k_native([0.1, 0.2], [0, 1], top_k=2**31)
    with pytest.raises(ValueError, match="2147483647"):
        _select_diverse_top_k_native([0.1, 0.2], [0, 1], top_k=1, min_per_archetype=2**31)
    with pytest.raises(ValueError, match="2147483647"):
        _select_diverse_top_k_native([0.1, 0.2], [0, 1], top_k=0)
    with pytest.raises(ValueError, match="2147483647"):
        _select_diverse_top_k_native([0.1, 0.2], [0, 1], top_k=1, min_per_archetype=-1)

    # top_k >= n_families returns all indices in order.
    sel_all = _select_diverse_top_k_native(losses[:4], archs[:4], top_k=10, min_per_archetype=1)
    assert sel_all.tolist() == [0, 1, 2, 3]

    # archetype_ids=None ranks purely by OOF loss.
    sel_plain = _select_diverse_top_k_native([0.4, 0.1, 0.3, 0.2], None, top_k=2, min_per_archetype=1)
    assert sel_plain.tolist() == [1, 3]


def test_native_score_stage1_oof_metrics():
    # Regression RMSE
    y_reg = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    oof_reg = np.column_stack([y_reg, y_reg + 1.0, np.array([1.0, np.nan, 3.0, 4.0])])
    losses_reg = _score_stage1_oof_native(oof_reg, y_reg, task="regression", selector="nn_ridge")
    np.testing.assert_allclose(losses_reg[:2], [0.0, 1.0], atol=1e-12)
    assert np.isinf(losses_reg[2])

    # Binary ROC-AUC (calibrating selector) and PR-AUC (pr_auc_blend selector) ignore monotonic margin shift!
    y_bin = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    good_raw = np.array([-2.0, -1.0, 1.0, 2.0])
    shifted_good = good_raw + 2.0  # worse raw logloss, identical perfect ranking!
    bad_raw = np.array([2.0, 1.0, -1.0, -2.0])
    oof_bin = np.column_stack([good_raw, shifted_good, bad_raw])
    l_auc = _score_stage1_oof_native(oof_bin, y_bin, task="binary", selector="auc_blend")
    np.testing.assert_allclose(l_auc, [0.0, 0.0, 1.0], atol=1e-12)
    l_pr = _score_stage1_oof_native(oof_bin, y_bin, task="binary", selector="pr_auc_blend")
    assert l_pr[0] == pytest.approx(0.0, abs=1e-12)
    assert l_pr[1] == pytest.approx(0.0, abs=1e-12)
    assert l_pr[2] > 0.4
    # Non-calibrating logloss selector penalizes uncalibrated shift; calibrating nn_logistic ranks by ROC-AUC.
    l_ll = _score_stage1_oof_native(oof_bin, y_bin, task="binary", selector="nn_logistic_simplex")
    assert l_ll[0] < l_ll[1] < l_ll[2]
    l_cal = _score_stage1_oof_native(oof_bin, y_bin, task="binary", selector="nn_logistic")
    np.testing.assert_allclose(l_cal, [0.0, 0.0, 1.0], atol=1e-12)

    # Multiclass logloss
    y_mc = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    oof_mc = np.zeros((3, 2, 3), dtype=np.float64)
    oof_mc[:, 0, :] = np.eye(3) * 4.0  # strong correct logits
    oof_mc[:, 1, :] = 0.0  # uniform
    l_mc = _score_stage1_oof_native(oof_mc, y_mc, task="multiclass", selector="nn_logistic")
    assert l_mc[0] < 0.1
    assert np.isclose(l_mc[1], np.log(3.0), atol=1e-6)


def test_max_and_tabarena_catalogs_and_defaults():
    for task in ("binary", "regression", "multiclass"):
        sp_automl = flc.default_diverse_specs(task=task, preset="automl", include_oblique=True)
        sp_max = flc.default_diverse_specs(task=task, preset="max", include_oblique=True)
        sp_tab = flc.default_diverse_specs(task=task, preset="tabarena", include_oblique=True)
        assert len(sp_max) > len(sp_automl), f"{task}: expected max > automl"
        assert [s.name for s in sp_max] == [s.name for s in sp_tab]
        assert len({s.name for s in sp_max}) == len(sp_max), f"Duplicate family names in {task} max catalog"

    imb_automl = flc.imbalanced_diverse_specs(preset="automl")
    imb_max = flc.imbalanced_diverse_specs(preset="max")
    imb_tab = flc.imbalanced_diverse_specs(preset="tabarena")
    assert len(imb_max) == len(imb_automl) + 4
    assert [s.name for s in imb_max] == [s.name for s in imb_tab]

    # Preset default wiring: standard stays conservative; max/tabarena enables auto RFF + L2 + small-N seed bagging.
    de_std = flc.DiverseEnsemble(task="regression", preset="standard")
    assert de_std.meta_learner == "linear"
    assert de_std.rff_kernel is False
    assert de_std.n_repeats == 1

    de_max = flc.DiverseEnsemble(task="regression", preset="max")
    assert de_max.meta_learner == "auto"
    assert de_max.rff_kernel == "auto"
    assert de_max.n_repeats == "auto"

    de_tab = flc.DiverseEnsemble(task="binary", preset="tabarena")
    assert de_tab.meta_learner == "auto"
    assert de_tab.rff_kernel == "auto"
    assert de_tab.n_repeats == "auto"

    # Compression preset disables non-tree meta_learner/rff_kernel so pure-tree compression stays valid.
    de_comp = flc.DiverseEnsemble(task="regression", preset="max", compression="lossless")
    assert de_comp.meta_learner == "linear"
    assert de_comp.rff_kernel is False

    # Explicit overrides on preset="max" are always respected.
    de_override = flc.DiverseEnsemble(
        task="binary",
        preset="max",
        meta_learner="linear",
        rff_kernel=False,
        n_repeats=1,
        successive_halving=False,
    )
    assert de_override.meta_learner == "linear"
    assert de_override.rff_kernel is False
    assert de_override.n_repeats == 1
    assert de_override.successive_halving is False


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_diverse_ensemble_max_preset_successive_halving_regression_and_binary(device_type):
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")
    rng = np.random.default_rng(1202)
    n_tr, n_te, d = 320, 100, 8
    X = rng.normal(size=(n_tr + n_te, d)).astype(np.float32)
    y_reg = (
        2.0 * np.sin(X[:, 0])
        + 0.8 * (X[:, 1] ** 2)
        - 0.7 * X[:, 2] * X[:, 3]
        + rng.normal(scale=0.15, size=n_tr + n_te)
    )

    is_cpu = device_type == "cpu"
    de_reg = flc.DiverseEnsemble(
        task="regression",
        preset="max",
        nfold=3,
        num_boost_round=30 if is_cpu else 60,
        early_stopping_rounds=10,
        stage1_nfold=2,
        stage1_rounds=15,
        stage1_early_stopping=8,
        stage2_top_k=8,
        include_oblique=not is_cpu,
        include_linear_trees=False,
        skewed_target=False,
        rff_kernel=False,
        neural_tabular=False,
        meta_learner="linear",
        n_repeats=1,
        base_params={"num_threads": 2} if is_cpu else {},
        device_type=device_type,
        seed=42,
    ).fit(X[:n_tr], y_reg[:n_tr])

    assert de_reg.successive_halving_applied_ is True
    assert de_reg.stage1_n_candidates_ > 20
    assert de_reg.stage2_n_promoted_ == 8
    assert len(de_reg.stage1_screened_stats_) == de_reg.stage1_n_candidates_
    assert sum(1 for r in de_reg.stage1_screened_stats_ if r["promoted"]) == 8
    # Structural diversity preserved across >= 3 distinct archetypes!
    promoted_archs = {r["archetype"] for r in de_reg.stage1_screened_stats_ if r["promoted"]}
    assert len(promoted_archs) >= 3
    assert de_reg.timings_["stage1_screen_s"] > 0.0

    preds = de_reg.predict(X[n_tr:])
    assert preds.shape == (n_te,)
    assert np.all(np.isfinite(preds))
    # Pure-tree overrides allow single-Booster export + pickle parity.
    bst = de_reg.to_booster()
    np.testing.assert_allclose(bst.predict(X[n_tr:]), preds, rtol=1e-6, atol=1e-6)
    restored = pickle.loads(pickle.dumps(de_reg))
    np.testing.assert_allclose(restored.predict(X[n_tr:]), preds, rtol=1e-10, atol=1e-10)

    # Binary imbalanced with preset="tabarena" (alias of "max") and pr_auc_blend + seed_bagging on small-N.
    logits = 2.5 * X[:, 0] - 2.0 * X[:, 1] + 1.5 * X[:, 2] * X[:, 3] - 2.4
    y_bin = (rng.uniform(size=n_tr + n_te) < 1.0 / (1.0 + np.exp(-logits))).astype(np.int32)
    # Ensure at least 20 positives in train
    if int(y_bin[:n_tr].sum()) < 20:
        y_bin[np.argsort(-logits[:n_tr])[:25]] = 1

    de_bin = flc.DiverseEnsemble(
        task="binary",
        preset="tabarena",
        selector="pr_auc_blend",
        nfold=3,
        num_boost_round=25 if is_cpu else 50,
        early_stopping_rounds=10,
        stage1_nfold=2,
        stage1_rounds=15,
        stage1_early_stopping=8,
        stage2_top_k=10,
        include_oblique=False,
        include_linear_trees=False,
        base_params={"num_threads": 2} if is_cpu else {},
        device_type=device_type,
        seed=42,
    ).fit(X[:n_tr], y_bin[:n_tr])

    assert de_bin.successive_halving_applied_ is True
    assert de_bin.stage2_n_promoted_ == 10
    assert de_bin.repeated_cv_mode_ == "true_repeated"
    assert de_bin.n_repeats_ == 2
    p_bin = de_bin.predict(X[n_tr:])
    assert p_bin.shape == (n_te,)
    assert np.all((p_bin >= 0.0) & (p_bin <= 1.0))


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_diverse_ensemble_max_preset_multiclass_and_explicit_folds(device_type):
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")
    rng = np.random.default_rng(1303)
    n = 360
    X = rng.normal(size=(n, 6)).astype(np.float32)
    z = np.column_stack([1.8 * X[:, 0] + X[:, 1], -1.5 * X[:, 0] + X[:, 2], 1.4 * X[:, 3] - X[:, 1]])
    y = np.argmax(z + rng.normal(scale=0.35, size=z.shape), axis=1).astype(np.int32)
    # Explicit fold IDs (e.g. group CV) must be respected without error.
    fids = (np.arange(300) % 3).astype(np.int32)
    is_cpu = device_type == "cpu"

    de_mc = flc.DiverseEnsemble(
        task="multiclass",
        num_class=3,
        preset="max",
        nfold=3,
        num_boost_round=25 if is_cpu else 50,
        early_stopping_rounds=10,
        stage1_nfold=2,
        stage1_rounds=15,
        stage1_early_stopping=8,
        stage2_top_k=8,
        include_oblique=False,
        rff_kernel=False,
        neural_tabular=False,
        n_repeats=1,
        base_params={"num_threads": 2} if is_cpu else {},
        device_type=device_type,
        seed=42,
    ).fit(X[:300], y[:300], fold_ids=fids)

    assert de_mc.successive_halving_applied_ is True
    assert de_mc.stage2_n_promoted_ == 8
    probs = de_mc.predict_proba(X[300:])
    assert probs.shape == (60, 3)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-5, atol=1e-5)
    bst = de_mc.to_booster()
    np.testing.assert_allclose(bst.predict(X[300:]), probs, rtol=1e-5, atol=1e-5)


def test_diverse_ensemble_max_preset_encoders_special_families_and_hybrid_pickle():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(1404)
    n_tr, n_te = 260, 60
    n = n_tr + n_te
    x0 = rng.normal(size=n).astype(np.float32)
    x1 = rng.normal(size=n).astype(np.float32)
    x2 = rng.normal(size=n).astype(np.float32)
    # Sparse/mostly-NaN column to trigger sparse_pruning families alongside Stage 1.
    x_sparse = np.where(rng.uniform(size=n) < 0.96, np.nan, rng.normal(size=n)).astype(np.float32)
    cat = pd.Categorical(rng.choice(["alpha", "beta", "gamma", "delta"], size=n))
    df = pd.DataFrame({"x0": x0, "x1": x1, "x2": x2, "x_sparse": x_sparse, "cat": cat})

    # Skewed positive regression target -> triggers CatCTR + FeaturePool + skewed_target (log1p/Huber) +
    # linear_tree + sparse_pruning + active hybrid RFF/L2!
    y = np.exp(0.9 * x0 + 0.5 * (cat.codes == 0).astype(float) - 0.4 * x1) + rng.uniform(0.0, 0.2, size=n)

    de = flc.DiverseEnsemble(
        task="regression",
        preset="max",
        nfold=3,
        num_boost_round=25,
        early_stopping_rounds=10,
        stage1_nfold=2,
        stage1_rounds=12,
        stage1_early_stopping=6,
        stage2_top_k=6,
        include_oblique=False,
        include_linear_trees=True,
        cat_ctr=True,
        feature_interactions=True,
        groupby_aggs=True,
        skewed_target=True,
        sparse_pruning=True,
        n_repeats=1,
        base_params={"num_threads": 2},
        device_type="cpu",
        seed=42,
    ).fit(df.iloc[:n_tr], y[:n_tr])

    assert de.successive_halving_applied_ is True
    assert de.stage2_n_promoted_ == 6
    assert de.cat_ctr_applied_ is True
    # Special families (linear_tree / skewed_target) survive Stage 1 alongside promoted non-linear specs.
    assert len(de.specs_) > 6
    p = de.predict(df.iloc[n_tr:])
    assert p.shape == (n_te,)
    assert np.all(np.isfinite(p))
    # Hybrid pickle parity (including CatCTR, FeaturePool, skewed_target, RFF/L2).
    restored = pickle.loads(pickle.dumps(de))
    np.testing.assert_allclose(restored.predict(df.iloc[n_tr:]), p, rtol=1e-10, atol=1e-10)
