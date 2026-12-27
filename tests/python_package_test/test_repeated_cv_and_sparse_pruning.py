# coding: utf-8
"""Tests for PR 17: native repeated CV (small-N), sparse/constant feature masking, and shallow imbalanced families."""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

import falcata as flc
from falcata.diverse_ensemble import (
    _auto_n_repeats_native,
    _build_repeated_fold_ids_native,
    _sparse_feature_mask_native,
    _sparse_pruned_specs_native,
)

HAS_CUDA = os.environ.get("TASK", "") == "cuda"
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def test_auto_n_repeats_native_contract():
    assert _auto_n_repeats_native("fast", 500, 5) == 1
    assert _auto_n_repeats_native("standard", 500, 5) == 3
    assert _auto_n_repeats_native("standard", 1000, 8) == 3
    assert _auto_n_repeats_native("standard", 1001, 8) == 2
    assert _auto_n_repeats_native("standard", 3000, 8) == 2
    assert _auto_n_repeats_native("standard", 3001, 8) == 1
    assert _auto_n_repeats_native("automl", 800, 5) == 3
    # Tiny n_rows < 2 * nfold falls back to 1 repeat.
    assert _auto_n_repeats_native("standard", 10, 8) == 1

    with pytest.raises(flc.basic.FalcataError, match="unknown preset"):
        _auto_n_repeats_native("invalid", 500, 5)
    with pytest.raises(flc.basic.FalcataError, match="n_rows"):
        _auto_n_repeats_native("standard", 1, 5)
    with pytest.raises(flc.basic.FalcataError, match="nfold"):
        _auto_n_repeats_native("standard", 100, 1)


def test_repeated_fold_ids_native_determinism_and_stratification():
    rng = np.random.default_rng(7)
    n = 300
    y = (rng.random(n) < 0.2).astype(np.float64)
    mat1 = _build_repeated_fold_ids_native(n, 5, 3, mode=1, seed=42, labels=y)
    mat2 = _build_repeated_fold_ids_native(n, 5, 3, mode=1, seed=42, labels=y)
    assert mat1.shape == (3, n)
    assert mat1.dtype == np.uint8
    np.testing.assert_array_equal(mat1, mat2)

    # Repeat 0 matches single-repeat FLC_BuildFoldIds bit-for-bit.
    single = flc.diverse_ensemble._build_fold_ids_native(n, 5, mode=1, shuffle=True, seed=42, labels=y).astype(np.uint8)
    np.testing.assert_array_equal(mat1[0], single)

    # Distinct repeats are genuinely distinct permutations and preserve stratification.
    assert not np.array_equal(mat1[0], mat1[1])
    assert not np.array_equal(mat1[1], mat1[2])
    pos_rate = y.mean()
    for r in range(3):
        for f in range(5):
            mask = mat1[r] == f
            assert mask.sum() == n // 5
            assert abs(y[mask].mean() - pos_rate) < 0.03


def test_sparse_feature_mask_native_numeric_and_categorical():
    rng = np.random.default_rng(123)
    n = 400
    X = rng.normal(size=(n, 10)).astype(np.float32)
    # Col 1: constant
    X[:, 1] = 3.14
    # Col 3: 98% NaN
    X[rng.random(n) < 0.98, 3] = np.nan
    # Col 7: 96% NaN
    X[rng.random(n) < 0.96, 7] = np.nan
    # Col 5: 50% NaN (should be kept at 0.95 threshold)
    X[rng.random(n) < 0.50, 5] = np.nan
    y = rng.normal(size=n).astype(np.float32)

    ds = flc.Dataset(X, label=y, params={"feature_pre_filter": False, "verbose": -1}).construct()
    mask, n_pruned, ratio = _sparse_feature_mask_native(ds, max_missing_rate=0.95, min_keep_features=2)
    assert mask.shape == (10,)
    assert n_pruned == 3
    assert np.isclose(ratio, 0.3)
    assert mask[1] == 0
    assert mask[3] == 0
    assert mask[7] == 0
    assert mask[5] == 1
    assert mask[0] == 1

    # feature_limit leaves engineered suffix untouched
    mask_lim, n_pruned_lim, ratio_lim = _sparse_feature_mask_native(
        ds, max_missing_rate=0.95, min_keep_features=2, feature_limit=5
    )
    assert n_pruned_lim == 2  # only cols 1 and 3 within [0, 5)
    assert np.isclose(ratio_lim, 0.4)
    assert mask_lim[7] == 1  # outside feature_limit=5

    # All-sparse table respects min_keep_features fallback (never all zeros)
    X_all_sparse = np.full((n, 6), np.nan, dtype=np.float32)
    X_all_sparse[:5, 2] = [1.0, 2.0, 3.0, 4.0, 5.0]
    X_all_sparse[:10, 4] = np.arange(10, dtype=np.float32)
    ds_sp = flc.Dataset(X_all_sparse, label=y, params={"feature_pre_filter": False, "verbose": -1}).construct()
    mask_fb, n_pruned_fb, _ = _sparse_feature_mask_native(ds_sp, max_missing_rate=0.95, min_keep_features=2)
    assert int(mask_fb.sum()) == 2
    assert mask_fb[2] == 1
    assert mask_fb[4] == 1
    assert n_pruned_fb <= 4

    # zero_as_missing=True counts zeros as missing
    X_zm = rng.normal(loc=5.0, scale=1.0, size=(n, 4)).astype(np.float32)
    X_zm[: int(0.98 * n), 0] = 0.0
    ds_zm = flc.Dataset(
        X_zm, label=y, params={"feature_pre_filter": False, "zero_as_missing": True, "verbose": -1}
    ).construct()
    mask_zm, n_pruned_zm, _ = _sparse_feature_mask_native(ds_zm, max_missing_rate=0.95, min_keep_features=1)
    assert mask_zm[0] == 0
    assert n_pruned_zm == 1

    # Dataset subset with constant column despite nontrivial parent bin mapper
    X_sub = rng.normal(size=(n, 4)).astype(np.float32)
    X_sub[: n // 2, 2] = 1.0
    X_sub[n // 2 :, 2] = 2.0
    ds_parent = flc.Dataset(X_sub, label=y, params={"feature_pre_filter": False, "verbose": -1}).construct()
    ds_child = ds_parent.subset(list(range(n // 2))).construct()
    mask_sub, n_pruned_sub, _ = _sparse_feature_mask_native(ds_child, max_missing_rate=0.95, min_keep_features=1)
    assert mask_sub[2] == 0
    assert n_pruned_sub == 1

    # Categorical DataFrame with 98% missing category column
    cat_vals = np.array([None] * n, dtype=object)
    cat_vals[:6] = ["a", "b", "c", "a", "b", "c"]
    df_cat = pd.DataFrame(
        {
            "x0": rng.normal(size=n).astype(np.float32),
            "x1": rng.normal(size=n).astype(np.float32),
            "cat_sparse": pd.Categorical(cat_vals),
            "cat_dense": pd.Categorical(rng.choice(["x", "y", "z"], size=n)),
        }
    )
    ds_cat = flc.Dataset(df_cat, label=y, params={"feature_pre_filter": False, "verbose": -1}).construct()
    mask_cat, n_pruned_cat, _ = _sparse_feature_mask_native(ds_cat, max_missing_rate=0.95, min_keep_features=1)
    assert mask_cat[2] == 0
    assert mask_cat[3] == 1
    assert n_pruned_cat == 1


def test_imbalanced_and_sparse_pruned_catalogs():
    imb_std = flc.imbalanced_diverse_specs("standard")
    names = {sp.name for sp in imb_std}
    assert "gbdt_imb_shallow_reg" in names
    assert "gbdt_imb_d2_reg" in names

    sp_bin = _sparse_pruned_specs_native("binary", "standard", include_imbalanced=True, n_rows=50000, nfold=5)
    assert [sp.name for sp in sp_bin] == [
        "gbdt_sparse_pruned",
        "gbdt_imb_sparse_reg",
        "oblivious_sparse_pruned",
    ]
    assert all(sp.sparse_pruned for sp in sp_bin)

    sp_reg = _sparse_pruned_specs_native("regression", "standard", include_imbalanced=False, n_rows=1000, nfold=5)
    assert [sp.name for sp in sp_reg] == ["gbdt_sparse_pruned"]
    assert sp_reg[0].sparse_pruned
    # Small-N scaling reduces min_data_in_leaf below 50 on n_rows=1000
    assert int(sp_reg[0].params["min_data_in_leaf"]) < 50


@pytest.mark.parametrize("device", DEVICES)
def test_diverse_ensemble_repeated_cv_true_repeated_and_single_booster(device):
    rng = np.random.default_rng(17)
    n = 360
    X = rng.normal(size=(n, 8)).astype(np.float32)
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.5 * X[:, 2] ** 2 + rng.normal(0, 0.5, size=n)).astype(np.float32)

    specs = [
        flc.ModelSpec(name="gbdt_a", params={"max_depth": 4, "num_leaves": 15, "learning_rate": 0.08}),
        flc.ModelSpec(name="gbdt_b", params={"max_depth": 6, "num_leaves": 31, "learning_rate": 0.05}),
    ]
    ens = flc.DiverseEnsemble(
        task="regression",
        specs=specs,
        nfold=4,
        n_repeats=3,
        num_boost_round=40,
        early_stopping_rounds=10,
        include_oblique=False,
        feature_interactions=False,
        groupby_aggs=False,
        device_type=device,
        seed=42,
    ).fit(X, y)

    assert ens.n_repeats_ == 3
    assert ens.repeated_cv_mode_ == "true_repeated"
    assert ens.repeated_fold_ids_ is not None
    assert ens.repeated_fold_ids_.shape == (3, n)
    assert len(ens.family_boosters_[0]) == 4 * 3
    assert len(ens.family_boosters_[1]) == 4 * 3

    bst = ens.to_booster()
    preds_ens = ens.predict(X[:20])
    preds_bst = bst.predict(X[:20])
    np.testing.assert_allclose(preds_ens, preds_bst, rtol=1e-5, atol=1e-5)

    # Exact numerical reconstruction from all R * K stored fold boosters
    assert ens.selection_ is not None
    manual = np.full(20, float(ens.selection_.intercept), dtype=np.float64)
    for fam_i, w_f in enumerate(ens.selection_.weights):
        if float(w_f) == 0.0:
            continue
        fbs = ens.family_boosters_[fam_i]
        fam_pred = np.mean([b.predict(X[:20], raw_score=True, num_iteration=b.best_iteration) for b in fbs], axis=0)
        manual += float(w_f) * fam_pred
    np.testing.assert_allclose(preds_ens, manual, rtol=1e-5, atol=1e-5)

    # Save and reload compiled single Booster (.txt and .falb)
    with tempfile.TemporaryDirectory() as tmp:
        p_txt = os.path.join(tmp, "rep.txt")
        p_falb = os.path.join(tmp, "rep.falb")
        bst.save_model(p_txt)
        bst.save_model(p_falb)
        b_txt = flc.Booster(model_file=p_txt)
        b_falb = flc.Booster(model_file=p_falb)
        np.testing.assert_allclose(b_txt.predict(X[:20]), preds_bst, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(b_falb.predict(X[:20]), preds_bst, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_repeated_cv_falls_back_to_seed_bagging_when_fold_oof_encoder_active(device):
    rng = np.random.default_rng(19)
    n = 300
    cats = pd.Categorical(rng.integers(0, 20, size=n))
    df = pd.DataFrame(
        {
            "c0": cats,
            "x0": rng.normal(size=n).astype(np.float32),
            "x1": rng.normal(size=n).astype(np.float32),
        }
    )
    y = ((df["x0"].to_numpy() + (cats.codes > 10).astype(np.float32) + rng.normal(0, 0.5, size=n)) > 0.5).astype(
        np.float32
    )
    ens = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=4,
        n_repeats=2,
        num_boost_round=30,
        early_stopping_rounds=10,
        cat_ctr=True,
        include_oblique=False,
        device_type=device,
        seed=11,
    ).fit(df, y)

    assert ens.cat_ctr_applied_ is True
    assert ens.n_repeats_ == 2
    assert ens.repeated_cv_mode_ == "seed_bagging"
    assert ens.repeated_fold_ids_ is None
    assert all(len(fb) == 8 for fb in ens.family_boosters_)
    probs = ens.predict(df.iloc[:15])
    assert np.all((probs > 0.0) & (probs < 1.0))


@pytest.mark.parametrize("device", DEVICES)
def test_repeated_cv_log1p_linear_and_multiclass(device):
    rng = np.random.default_rng(23)
    n = 320
    X = rng.normal(size=(n, 6)).astype(np.float32)

    # Skewed log1p + Huber + linear_tree regression with n_repeats=2
    y_skew = np.expm1(np.clip(2.0 + 0.8 * X[:, 0] - 0.5 * X[:, 1] + rng.normal(0, 0.25, size=n), 0.0, 6.0)).astype(
        np.float32
    )
    specs_reg = [
        flc.ModelSpec(name="gbdt_l2", params={"max_depth": 4, "num_leaves": 15, "learning_rate": 0.08}),
        flc.ModelSpec(name="gbdt_huber", params={"objective": "huber", "alpha": 5.0, "max_depth": 4, "num_leaves": 15}),
        flc.ModelSpec(
            name="gbdt_log1p",
            params={"max_depth": 4, "num_leaves": 15, "learning_rate": 0.08},
            target_transform="log1p",
        ),
        flc.ModelSpec(
            name="gbdt_lin",
            params={"linear_tree": True, "max_depth": 3, "num_leaves": 7, "min_data_in_leaf": 25},
        ),
    ]
    ens_reg = flc.DiverseEnsemble(
        task="regression",
        specs=specs_reg,
        nfold=4,
        n_repeats=2,
        num_boost_round=35,
        early_stopping_rounds=10,
        include_oblique=False,
        feature_interactions=False,
        groupby_aggs=False,
        device_type=device,
        seed=5,
    ).fit(X, y_skew)
    assert ens_reg.n_repeats_ == 2
    assert ens_reg.repeated_cv_mode_ == "true_repeated"
    assert all(len(fb) == 8 for fb in ens_reg.family_boosters_)
    preds = ens_reg.predict(X[:15])
    assert np.all(np.isfinite(preds))

    # Verify exact per-repeat log1p estimator parity (no Jensen discrepancy between OOF & predict)
    ens_log_only = flc.DiverseEnsemble(
        task="regression",
        specs=[
            flc.ModelSpec(
                name="gbdt_log1p",
                params={"max_depth": 4, "num_leaves": 15, "learning_rate": 0.08},
                target_transform="log1p",
            )
        ],
        nfold=4,
        n_repeats=2,
        num_boost_round=35,
        early_stopping_rounds=10,
        include_oblique=False,
        feature_interactions=False,
        groupby_aggs=False,
        device_type=device,
        seed=5,
    ).fit(X, y_skew)
    assert len(ens_log_only.log_target_boosters_) == 2
    assert ens_log_only.selection_ is not None
    w_log = float(ens_log_only.selection_.weights[0])
    b_log = float(ens_log_only.selection_.intercept)
    manual_log = np.full(15, b_log, dtype=np.float64)
    for rep_i in range(2):
        rep_fbs = ens_log_only.family_boosters_[0][rep_i * 4 : (rep_i + 1) * 4]
        z_r = np.mean([b.predict(X[:15], raw_score=True, num_iteration=b.best_iteration) for b in rep_fbs], axis=0)
        s_r, zlo_r, zhi_r = ens_log_only._log_target_params[0][rep_i]
        manual_log += (w_log / 2.0) * (np.exp(np.clip(z_r, zlo_r, zhi_r)) * s_r - 1.0)
    np.testing.assert_allclose(ens_log_only.predict(X[:15]), manual_log, rtol=1e-5, atol=1e-5)

    # Multiclass with n_repeats=2
    logits = np.column_stack([X[:, 0], X[:, 1], -X[:, 0] - X[:, 1]])
    y_mc = np.argmax(logits + rng.normal(0, 0.3, size=logits.shape), axis=1).astype(np.float32)
    ens_mc = flc.DiverseEnsemble(
        task="multiclass",
        specs=[
            flc.ModelSpec(name="mc_a", params={"max_depth": 4, "num_leaves": 15, "learning_rate": 0.1}),
            flc.ModelSpec(name="mc_b", params={"max_depth": 6, "num_leaves": 31, "learning_rate": 0.08}),
        ],
        nfold=3,
        n_repeats=2,
        num_boost_round=25,
        early_stopping_rounds=8,
        include_oblique=False,
        feature_interactions=False,
        groupby_aggs=False,
        device_type=device,
        seed=9,
    ).fit(X, y_mc)
    assert ens_mc.n_repeats_ == 2
    assert ens_mc.repeated_cv_mode_ == "true_repeated"
    assert all(len(fb) == 6 for fb in ens_mc.family_boosters_)
    p_mc = ens_mc.predict_proba(X[:10])
    assert p_mc.shape == (10, 3)
    np.testing.assert_allclose(p_mc.sum(axis=1), 1.0, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_diverse_ensemble_auto_sparse_pruning_and_imbalanced_shallow(device):
    rng = np.random.default_rng(31)
    n = 600
    n_dense = 6
    n_sparse = 14
    X_dense = rng.normal(size=(n, n_dense)).astype(np.float32)
    X_sparse = np.full((n, n_sparse), np.nan, dtype=np.float32)
    # 98% NaN noise in 12 columns + 2 constant columns
    for j in range(12):
        idx = rng.choice(n, size=10, replace=False)
        X_sparse[idx, j] = rng.normal(size=10).astype(np.float32)
    X_sparse[:, 12] = 0.0
    X_sparse[:, 13] = 7.0
    X = np.hstack([X_dense, X_sparse])
    logits = 1.6 * X_dense[:, 0] - 1.4 * X_dense[:, 1] + 0.8 * X_dense[:, 2] - 3.6
    probs_true = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < probs_true).astype(np.float32)

    ens = flc.DiverseEnsemble(
        task="binary",
        preset="standard",
        nfold=4,
        n_repeats=1,
        num_boost_round=40,
        early_stopping_rounds=10,
        include_oblique=False,
        include_linear_trees=False,
        device_type=device,
        seed=42,
    ).fit(X, y)

    assert ens.imbalance_applied_ is True
    assert ens.sparse_pruning_applied_ is True
    # Col 12 (all-zero) is already dropped by Dataset (InnerFeatureIndex < 0); 13 active columns are newly pruned
    # (12 ultra-sparse 98%-NaN cols + 1 non-zero constant col 7.0) out of 19 active raw columns.
    assert ens.sparse_features_pruned_ == n_sparse - 1
    assert np.isclose(ens.sparse_pruned_ratio_, (n_sparse - 1) / (n_dense + n_sparse - 1))
    spec_names = [sp.name for sp in ens.specs_]
    assert "gbdt_imb_shallow_reg" in spec_names
    assert "gbdt_imb_d2_reg" in spec_names
    assert "gbdt_sparse_pruned" in spec_names
    assert "gbdt_imb_sparse_reg" in spec_names

    # Verify sparse-pruned families NEVER split on any of the pruned feature indices [n_dense .. n_dense + n_sparse).
    sp_idx = spec_names.index("gbdt_sparse_pruned")
    pruned_set = set(range(n_dense, n_dense + n_sparse))
    for b in ens.family_boosters_[sp_idx]:
        df_trees = b.trees_to_dataframe()
        used_feats = {
            int(str(f).split("_")[-1])
            for f in df_trees["split_feature"].dropna().unique()
            if str(f).startswith("Column_")
        }
        assert used_feats.isdisjoint(pruned_set), f"Sparse-pruned tree used pruned features: {used_feats & pruned_set}"

    bst = ens.to_booster()
    np.testing.assert_allclose(ens.predict(X[:20]), bst.predict(X[:20]), rtol=1e-5, atol=1e-5)


def test_pr17_parameter_validation():
    with pytest.raises(ValueError, match="n_repeats"):
        flc.DiverseEnsemble(n_repeats=0)
    with pytest.raises(ValueError, match="n_repeats"):
        flc.DiverseEnsemble(n_repeats=101)
    with pytest.raises(ValueError, match="n_repeats"):
        flc.DiverseEnsemble(n_repeats=True)
    with pytest.raises(ValueError, match="n_repeats"):
        flc.DiverseEnsemble(n_repeats="bad")
    with pytest.raises(ValueError, match="sparse_pruning"):
        flc.DiverseEnsemble(sparse_pruning="bad")
    with pytest.raises(ValueError, match="sparse_missing_threshold"):
        flc.DiverseEnsemble(sparse_missing_threshold=0.0)
    with pytest.raises(ValueError, match="sparse_missing_threshold"):
        flc.DiverseEnsemble(sparse_missing_threshold=1.5)
    with pytest.raises(ValueError, match="sparse_missing_threshold"):
        flc.DiverseEnsemble(sparse_missing_threshold=float("nan"))

    # Backward-compatible __setstate__ populates PR 17 defaults
    legacy = flc.DiverseEnsemble(task="regression")
    st = legacy.__getstate__()
    for k in (
        "n_repeats",
        "sparse_pruning",
        "sparse_missing_threshold",
        "n_repeats_",
        "repeated_cv_mode_",
        "repeated_fold_ids_",
        "sparse_pruning_applied_",
        "sparse_features_pruned_",
        "sparse_pruned_ratio_",
    ):
        st.pop(k, None)
    restored = flc.DiverseEnsemble.__new__(flc.DiverseEnsemble)
    restored.__setstate__(st)
    assert restored.n_repeats == 1
    assert restored.sparse_pruning == "auto"
    assert restored.sparse_missing_threshold == 0.95
    assert restored.n_repeats_ == 1
    assert restored.repeated_cv_mode_ == "single"

    # L2 stacker is safely disabled under true_repeated CV
    rng = np.random.default_rng(77)
    X_l2 = rng.normal(size=(240, 6)).astype(np.float32)
    y_l2 = (X_l2[:, 0] - X_l2[:, 1] + rng.normal(0, 0.3, size=240)).astype(np.float32)
    ens_l2 = flc.DiverseEnsemble(
        task="regression",
        specs=[
            flc.ModelSpec("a", {"max_depth": 3, "num_leaves": 7}),
            flc.ModelSpec("b", {"max_depth": 5, "num_leaves": 15}),
        ],
        nfold=4,
        n_repeats=2,
        num_boost_round=25,
        meta_learner="gbdt_residual",
        include_oblique=False,
        feature_interactions=False,
        groupby_aggs=False,
        device_type="cpu",
    ).fit(X_l2, y_l2)
    assert ens_l2.repeated_cv_mode_ == "true_repeated"
    assert ens_l2.l2_applied_ is False
